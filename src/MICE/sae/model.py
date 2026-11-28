"""Top-k Sparse Autoencoder (SAE) neural module matching the LightOn SlideOn-SAE pretraining recipe."""

import logging
import math
from pathlib import Path
import random
from typing import List, Optional, Tuple

import safetensors.torch
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("mice.sae.model")


def compute_binary_sae_auxk_loss(
    x_norm: torch.Tensor,
    recon: torch.Tensor,
    logits: torch.Tensor,
    W_dec: torch.Tensor,
    steps_since_fired: torch.Tensor,
    dead_steps: int,
    aux_k: int,
) -> torch.Tensor:
    """Spherical Tangent-Space AuxK dead-latent recovery loss for BinaryTopKSAE.

    Detaches both ``x_norm`` and ``recon`` so AuxK revives dead latents without
    distorting bottom-layer representations during joint training.
    """
    dead = steps_since_fired > dead_steps
    if not aux_k or not dead.any():
        return logits.new_zeros(())

    x_det = x_norm.detach().float()
    recon_det = recon.detach().float()
    proj = (x_det * recon_det).sum(dim=-1, keepdim=True) * recon_det
    r = x_det - proj
    r_norm = F.normalize(r, p=2, dim=-1, eps=1e-8)

    dead_count = min(aux_k, int(dead.sum()))
    dead_logits = logits.float().masked_fill(~dead, -float("inf"))
    aux_logits, aux_indices = dead_logits.topk(dead_count, dim=-1)

    aux_g_soft = torch.sigmoid(aux_logits)
    # STE Trick: backprop sigmoid gradients even if forward outputs exact ones.
    aux_g = 1.0 - aux_g_soft.detach() + aux_g_soft

    # Chunking in blocks of 32 bounds memory without changing summation
    W_dec_f = W_dec.float()
    aux_recon_raw = sum(
        (
            aux_g[:, start : start + 32].unsqueeze(-1)
            * W_dec_f[aux_indices[:, start : start + 32]]
        ).sum(dim=1)
        for start in range(0, dead_count, 32)
    )
    aux_recon = F.normalize(aux_recon_raw, p=2, dim=-1, eps=1e-8)
    return (1.0 - (r_norm * aux_recon).sum(dim=-1)).mean()


def compute_binary_sae_scale_loss(W_dec: torch.Tensor) -> torch.Tensor:
    """Dictionary mean-norm regularizer anchoring average ||d_i||_2^2 to 1.0."""
    atom_norms_sq = W_dec.float().square().sum(dim=-1)
    return (atom_norms_sq.mean() - 1.0).square()


@torch.no_grad()
def update_steps_since_fired_(
    steps_since_fired: torch.Tensor,
    indices_or_mask: torch.Tensor,
    sync_ddp: bool = False,
) -> None:
    """Increment dead-latent counters and reset latents that fired this step.

    Args:
        steps_since_fired: Long buffer of shape ``(num_features,)``.
        indices_or_mask: Either a boolean mask of shape ``(num_features,)`` or
            an integer index tensor of fired latent IDs.
        sync_ddp: If True and ``torch.distributed`` is initialized, OR-syncs
            fired latents across all ranks via ``all_reduce(MAX)``.
    """
    if (
        indices_or_mask.dtype == torch.bool
        and indices_or_mask.shape == steps_since_fired.shape
    ):
        fired = indices_or_mask.to(device=steps_since_fired.device, dtype=torch.int32)
    else:
        fired = torch.zeros(
            steps_since_fired.shape,
            dtype=torch.int32,
            device=steps_since_fired.device,
        )
        if indices_or_mask.numel() > 0:
            fired[indices_or_mask.reshape(-1).unique()] = 1

    if sync_ddp and dist.is_available() and dist.is_initialized():
        dist.all_reduce(fired, op=dist.ReduceOp.MAX)

    steps_since_fired.add_(1)
    steps_since_fired[fired.bool()] = 0


@torch.no_grad()
def clamp_binary_sae_params_(
    b_enc: Optional[torch.Tensor],
    log_tau: Optional[torch.Tensor],
    clamp_b_enc: float,
    tau_max: float,
) -> None:
    """Apply numerical bounds to BinaryTopKSAE encoder bias and log-temperature."""
    if b_enc is not None and clamp_b_enc > 0:
        b_enc.clamp_(-clamp_b_enc, clamp_b_enc)
    if log_tau is not None and tau_max > 0:
        log_tau.clamp_(max=math.log(tau_max))


class TopKSAE(nn.Module):
    """Top-k Sparse Autoencoder with unit-sphere manifold projection and AuxK loss.

    Follows LightOn's exact implementation:
    - Atom initialization from normalized token representations.
    - Pre-bias centering: x - b_dec.
    - Top-k ReLU activation.
    - Decoder codebook normalized to unit L2 norm per atom.
    - AuxK loss for dead latents (latents inactive for > dead_steps) on reconstruction residual.
    - Gradient manifold projection: removes components parallel to W_dec before optimizer step.
    - Post-step re-normalization of W_dec and activity tracking.
    """

    def __init__(
        self,
        d_model: int,
        features: int = 32768,
        k: int = 32,
        aux_k: int = 1024,
        aux_coef: float = 0.0625,
        dead_steps: int = 2500,
        balance_weight: float = 0.0,
        balance_temperature: float = 1.0,
        seed: int = 42,
        normalize_reconstruction: bool = False,
        hierarchical_cutoffs: Optional[List[int]] = None,
        hierarchical_mode: str = "mean",
    ):
        super().__init__()
        self.d_model = d_model
        self.features = features
        self.k = k
        self.aux_k = aux_k
        self.aux_coef = aux_coef
        self.dead_steps = dead_steps
        self.balance_weight = balance_weight
        self.balance_temperature = balance_temperature
        self.seed = seed
        self.normalize_reconstruction = normalize_reconstruction
        self.hierarchical_mode = hierarchical_mode
        if hierarchical_cutoffs:
            self.hierarchical_cutoffs: Optional[List[int]] = sorted(
                set([c for c in hierarchical_cutoffs if 1 <= c <= self.k] + [self.k])
            )
        else:
            self.hierarchical_cutoffs = None

        # Decoder codebook: (features, d_model), unit L2 norm per row
        decoder = F.normalize(torch.randn(features, d_model), dim=-1)
        self.W_dec = nn.Parameter(decoder)

        # Encoder: (d_model, features), initialized as transpose of W_dec
        self.W_enc = nn.Parameter(decoder.t().contiguous().clone())
        self.b_enc = nn.Parameter(torch.zeros(features))
        self.b_dec = nn.Parameter(torch.zeros(d_model))

        # Dead latent tracker: counts steps since each latent fired
        self.register_buffer(
            "steps_since_fired", torch.zeros(features, dtype=torch.long)
        )

    @torch.no_grad()
    def initialize(
        self, tokens: torch.Tensor, rng: Optional[random.Random] = None
    ) -> None:
        """Data-driven atom initialization from sampled token representations."""
        rng = rng or random.Random(self.seed)
        tokens_float = tokens.float()

        num_available = len(tokens_float)
        if num_available < self.features:
            logger.warning(
                f"[TopKSAE] Available tokens ({num_available}) < features ({self.features}); sampling with replacement."
            )
            indices = rng.choices(range(num_available), k=self.features)
        else:
            indices = rng.sample(range(num_available), self.features)

        atoms = F.normalize(tokens_float[indices], dim=-1).to(self.W_dec.device)
        self.W_dec.copy_(atoms)
        self.W_enc.copy_(atoms.t().contiguous())
        logger.info(
            f"[TopKSAE] Initialized {self.features} dictionary atoms from {num_available} token samples."
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Forward pass computing reconstruction and auxiliary dead-latent loss.

        Args:
            x: Input token representations of shape (batch_size, d_model).

        Returns:
            Tuple of:
            - total loss
            - reconstructed representations (batch_size, d_model)
            - top-k activation values (batch_size, k)
            - top-k latent indices (batch_size, k)
            - detached MSE loss
            - detached AuxK loss
            - detached balance loss
        """
        # Centering before encoder projection
        centered = x - self.b_dec
        pre = centered @ self.W_enc + self.b_enc

        # Top-k selection and ReLU non-linearity
        values, indices = pre.topk(self.k, dim=-1)
        values = values.relu()

        # Reconstruction: sum_k values_k * W_dec[indices_k] + b_dec
        terms = values.unsqueeze(-1) * self.W_dec[indices]
        if not self.hierarchical_cutoffs:
            recon = terms.sum(dim=1) + self.b_dec
            if self.normalize_reconstruction:
                recon = F.normalize(recon, dim=-1, eps=1e-12)
            mse = (recon.float() - x.float()).square().mean()
        else:
            cum_recon = terms.cumsum(dim=1) + self.b_dec
            if self.normalize_reconstruction:
                cum_recon = F.normalize(cum_recon, dim=-1, eps=1e-12)
            recon = cum_recon[:, -1]

            mse_list = [
                (cum_recon[:, c - 1].float() - x.float()).square().mean()
                for c in self.hierarchical_cutoffs
            ]
            if self.hierarchical_mode == "sum":
                mse = sum(mse_list)
            else:
                mse = sum(mse_list) / len(mse_list)

        aux = mse.new_zeros(())
        balance = mse.new_zeros(())

        # AuxK dead latent recovery on reconstruction residual
        dead = self.steps_since_fired > self.dead_steps
        if self.aux_k and dead.any():
            count = min(self.aux_k, int(dead.sum()))
            av, ai = pre.masked_fill(~dead, -float("inf")).topk(count, dim=-1)
            # Chunking in blocks of 32 bounds memory without changing summation
            residual_hat = sum(
                (
                    av[:, start : start + 32].relu().unsqueeze(-1)
                    * self.W_dec[ai[:, start : start + 32]]
                ).sum(dim=1)
                for start in range(0, count, 32)
            )
            residual = (x - recon).detach().float()
            aux = (residual_hat.float() - residual).square().mean()

        # Optional activation balance loss
        if self.balance_weight > 0.0:
            counts = torch.bincount(
                indices.detach().flatten(), minlength=self.features
            ).float()
            frequency = counts / counts.sum().clamp_min(1.0)
            probabilities = (
                (pre.float() / self.balance_temperature).softmax(dim=-1).mean(dim=0)
            )
            balance = self.features * (frequency * probabilities).sum()

        loss = mse + self.aux_coef * aux + self.balance_weight * balance
        return (
            loss,
            recon,
            values,
            indices,
            mse.detach(),
            aux.detach(),
            balance.detach(),
        )

    @torch.no_grad()
    def project_decoder_gradient(self) -> None:
        """Projects decoder gradients orthogonal to W_dec to remain on the unit sphere manifold.

        G <- G - (G . W_dec) * W_dec
        """
        if self.W_dec.grad is not None:
            projection = (self.W_dec.grad * self.W_dec).sum(
                dim=-1, keepdim=True
            ) * self.W_dec
            self.W_dec.grad.sub_(projection)

    @torch.no_grad()
    def after_step(self, values: torch.Tensor, indices: torch.Tensor) -> None:
        """Re-normalizes decoder atoms to unit L2 norm and updates the steps_since_fired buffer."""
        # 1. Enforce exact unit norm
        self.W_dec.copy_(F.normalize(self.W_dec, dim=-1))

        # 2. Update latent firing buffer
        fired = torch.zeros_like(self.steps_since_fired)
        active_indices = indices[values > 0].unique()
        fired[active_indices] = 1

        self.steps_since_fired.add_(1)
        self.steps_since_fired[fired.bool()] = 0

    def save_bottleneck_state(self, output_path: Path) -> None:
        """Saves weights matching MICE V2 SparseTopKSAEDocumentBottleneck format."""
        state = {
            "head.W_enc": self.W_enc.detach().cpu().contiguous(),  # (d_model, features)
            "head.b_enc": self.b_enc.detach().cpu().contiguous(),  # (features,)
            "head.b_dec": self.b_dec.detach().cpu().contiguous(),  # (d_model,)
            "head.W_dec": self.W_dec.detach().cpu().contiguous(),  # (features, d_model)
        }
        safetensors.torch.save_file(state, str(output_path))
        logger.info(f"[TopKSAE] Saved bottleneck state to {output_path}")


class BinaryTopKSAE(nn.Module):
    """Binary Top-k Sparse Autoencoder with Straight-Through Estimator and multi-scale decoder norms.

    Key Architectural Properties:
    - Inputs on unit sphere S^(d-1) (L2 normalized).
    - Encoder: dynamically row-normalized W_enc, bounded b_enc, learnable temperature log_tau.
      h = tau * (Norm_row(W_enc) @ x + b_enc)
    - Straight-Through Estimator (STE) binary gates:
      S_k = argtopk(h, k)
      g_soft = sigmoid(h[S_k])
      g = 1.0 - sg(g_soft) + g_soft  (1.0 forward, passes gradient backward)
    - Decoder: unconstrained row norms ||d_i||_2 (no unit-norm re-normalization).
      x_tilde = sum_{i in S_k} g_i * d_i
      x_hat = x_tilde / (||x_tilde||_2 + eps)
    - Loss objectives:
      L_rec = 1.0 - <x, x_hat>
      L_aux: Spherical tangent-space AuxK loss on dead latents (steps_since_fired > dead_steps).
      L_scale: ( (1/K) sum ||d_i||_2^2 - 1.0 )^2 anchors the mean squared norm to 1.0.
    """

    def __init__(
        self,
        d_model: int,
        features: int = 32768,
        k: int = 4,
        aux_k: int = 32,
        aux_coef: float = 0.1,
        scale_coef: float = 1e-3,
        dead_steps: int = 2500,
        tau_init: float = 10.0,
        tau_max: float = 20.0,
        clamp_b_enc: float = 2.0,
        seed: int = 42,
        hierarchical_cutoffs: Optional[List[int]] = None,
        hierarchical_mode: str = "mean",
        hierarchical_weights: Optional[List[float]] = None,
        detached_norm_ste: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.features = features
        self.k = k
        self.aux_k = aux_k
        self.aux_coef = aux_coef
        self.scale_coef = scale_coef
        self.dead_steps = dead_steps
        self.tau_init = tau_init
        self.tau_max = tau_max
        self.clamp_b_enc = clamp_b_enc
        self.seed = seed
        self.detached_norm_ste = detached_norm_ste
        self.hierarchical_mode = hierarchical_mode

        if hierarchical_cutoffs:
            if hierarchical_weights is not None:
                if len(hierarchical_weights) != len(hierarchical_cutoffs):
                    raise ValueError(
                        f"hierarchical_weights length ({len(hierarchical_weights)}) must match "
                        f"hierarchical_cutoffs length ({len(hierarchical_cutoffs)})."
                    )
                pairs = sorted(
                    {
                        c: float(w)
                        for c, w in zip(hierarchical_cutoffs, hierarchical_weights)
                        if c <= k
                    }.items(),
                    key=lambda item: item[0],
                )
                self.hierarchical_cutoffs: Optional[List[int]] = [c for c, _ in pairs]
                self.hierarchical_weights: Optional[List[float]] = [w for _, w in pairs]
            else:
                self.hierarchical_cutoffs = sorted(
                    set([c for c in hierarchical_cutoffs if c <= k])
                )
                self.hierarchical_weights = None
        else:
            self.hierarchical_cutoffs = None
            self.hierarchical_weights = None

        # Decoder codebook: (features, d_model), initialized unit norm, unconstrained thereafter
        decoder = F.normalize(torch.randn(features, d_model), dim=-1)
        self.W_dec = nn.Parameter(decoder)

        # Encoder: (features, d_model), row-normalized on the fly
        self.W_enc = nn.Parameter(decoder.clone())
        self.b_enc = nn.Parameter(torch.zeros(features))
        self.log_tau = nn.Parameter(
            torch.tensor(math.log(tau_init), dtype=torch.float32)
        )

        # Dead latent tracker: counts steps since each latent fired
        self.register_buffer(
            "steps_since_fired", torch.zeros(features, dtype=torch.long)
        )

    @torch.no_grad()
    def initialize(
        self, tokens: torch.Tensor, rng: Optional[random.Random] = None
    ) -> None:
        """Data-driven atom initialization from sampled token representations."""
        rng = rng or random.Random(self.seed)
        tokens_float = tokens.float()

        num_available = len(tokens_float)
        if num_available < self.features:
            logger.warning(
                f"[BinaryTopKSAE] Available tokens ({num_available}) < features ({self.features}); sampling with replacement."
            )
            indices = rng.choices(range(num_available), k=self.features)
        else:
            indices = rng.sample(range(num_available), self.features)

        atoms = F.normalize(tokens_float[indices], dim=-1).to(self.W_dec.device)
        self.W_dec.copy_(atoms)
        self.W_enc.copy_(atoms)
        logger.info(
            f"[BinaryTopKSAE] Initialized {self.features} dictionary atoms from {num_available} token samples."
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Forward pass computing binary STE reconstruction, spherical tangent AuxK, and scale loss.

        Args:
            x: Input token representations of shape (batch_size, d_model).

        Returns:
            Tuple of:
            - total loss
            - reconstructed representations on S^(d-1) (batch_size, d_model)
            - soft sigmoid gate values for diagnostics (batch_size, k)
            - top-k latent indices (batch_size, k)
            - detached reconstruction loss (1 - <x, x_hat>)
            - detached AuxK loss
            - detached scale loss
        """
        # 1. Input normalization onto unit sphere S^(d-1)
        x_norm = F.normalize(x.float(), p=2, dim=-1, eps=1e-8)

        # 2. Encoder projection with on-the-fly row-normalized W_enc and temperature scaling
        W_enc_norm = F.normalize(self.W_enc, p=2, dim=-1, eps=1e-8)
        tau = self.log_tau.exp().clamp(max=self.tau_max)
        logits = tau * (F.linear(x_norm, W_enc_norm) + self.b_enc)

        # 3. Top-k selection and Straight-Through Estimator (STE) binary gating
        eff_k = min(self.k, self.features)
        top_logits, indices = logits.topk(eff_k, dim=-1)
        g_soft = torch.sigmoid(top_logits)
        # STE: forward pass is exactly 1.0, backward pass passes gradient d(g_soft)/d(logits)
        g = 1.0 - g_soft.detach() + g_soft

        # 4. Decoder reconstruction: unweighted sum + spherical normalization
        active_atoms = self.W_dec[indices]  # (B, k, d_model)

        if not self.hierarchical_cutoffs:
            if self.detached_norm_ste:
                # Forward value is identical (g == 1.0 -> gate_delta == 0.0).
                # Decoder gets exact spherical gradient; gate g gets detached-norm gradient d_i / sg(||x_tilde||_2).
                raw_dec = active_atoms.sum(dim=1)
                recon_dec = F.normalize(raw_dec, p=2, dim=-1, eps=1e-8)
                norm_det = (
                    raw_dec.norm(p=2, dim=-1, keepdim=True).detach().clamp_min(1e-8)
                )
                gate_delta = ((g - 1.0).unsqueeze(-1) * active_atoms.detach()).sum(
                    dim=1
                ) / norm_det
                recon = recon_dec + gate_delta
            else:
                terms = g.unsqueeze(-1) * active_atoms
                recon_raw = terms.sum(dim=1)
                recon = F.normalize(recon_raw, p=2, dim=-1, eps=1e-8)
            # 5. Cosine reconstruction loss: 1 - <x, x_hat>
            rec_loss = (1.0 - (x_norm * recon).sum(dim=-1)).mean()
        else:
            if self.detached_norm_ste:
                cum_raw_dec = active_atoms.cumsum(dim=1)
                cum_recon_dec = F.normalize(cum_raw_dec, p=2, dim=-1, eps=1e-8)
                cum_norm_det = (
                    cum_raw_dec.norm(p=2, dim=-1, keepdim=True).detach().clamp_min(1e-8)
                )
                cum_gate_delta = (
                    (g - 1.0).unsqueeze(-1) * active_atoms.detach()
                ).cumsum(dim=1) / cum_norm_det
                cum_recon = cum_recon_dec + cum_gate_delta
            else:
                terms = g.unsqueeze(-1) * active_atoms
                cum_recon_raw = terms.cumsum(dim=1)
                cum_recon = F.normalize(cum_recon_raw, p=2, dim=-1, eps=1e-8)
            recon = cum_recon[:, -1]

            # Compute cosine reconstruction loss at each hierarchical cutoff
            active_cutoff_indices = [
                idx for idx, c in enumerate(self.hierarchical_cutoffs) if c <= eff_k
            ]
            if not active_cutoff_indices:
                rec_loss = (1.0 - (x_norm * recon).sum(dim=-1)).mean()
            elif self.hierarchical_weights is not None:
                rec_loss = sum(
                    self.hierarchical_weights[idx]
                    * (
                        1.0
                        - (
                            x_norm
                            * cum_recon[
                                :, min(self.hierarchical_cutoffs[idx], eff_k) - 1
                            ]
                        ).sum(dim=-1)
                    ).mean()
                    for idx in active_cutoff_indices
                )
            else:
                rec_loss_list = [
                    (
                        1.0
                        - (
                            x_norm
                            * cum_recon[
                                :, min(self.hierarchical_cutoffs[idx], eff_k) - 1
                            ]
                        ).sum(dim=-1)
                    ).mean()
                    for idx in active_cutoff_indices
                ]
                if self.hierarchical_mode == "sum":
                    rec_loss = sum(rec_loss_list)
                else:
                    rec_loss = sum(rec_loss_list) / len(rec_loss_list)

        # 6. Spherical Tangent-Space AuxK loss on dead latents
        aux_loss = compute_binary_sae_auxk_loss(
            x_norm=x_norm,
            recon=recon,
            logits=logits,
            W_dec=self.W_dec,
            steps_since_fired=self.steps_since_fired,
            dead_steps=self.dead_steps,
            aux_k=self.aux_k,
        )

        # 7. Dictionary mean-norm regularizer: anchors average ||d_i||_2^2 to 1.0
        scale_loss = compute_binary_sae_scale_loss(self.W_dec)

        total_loss = rec_loss + self.aux_coef * aux_loss + self.scale_coef * scale_loss
        return (
            total_loss,
            recon.to(x.dtype),
            g_soft.detach(),
            indices,
            rec_loss.detach(),
            aux_loss.detach(),
            scale_loss.detach(),
        )

    @torch.no_grad()
    def project_decoder_gradient(self) -> None:
        """No-op for BinaryTopKSAE: decoder atom norms are unconstrained."""
        pass

    @torch.no_grad()
    def after_step(self, values: torch.Tensor, indices: torch.Tensor) -> None:
        """Updates firing counters and clamps encoder parameters (no W_dec normalization)."""
        update_steps_since_fired_(self.steps_since_fired, indices, sync_ddp=False)
        clamp_binary_sae_params_(
            self.b_enc, self.log_tau, self.clamp_b_enc, self.tau_max
        )

    def save_bottleneck_state(self, output_path: Path) -> None:
        """Saves weights matching MICE V2 SparseTopKSAEDocumentBottleneck format."""
        W_enc_norm = F.normalize(self.W_enc.detach(), p=2, dim=-1, eps=1e-8)
        state = {
            "head.W_enc": W_enc_norm.t().cpu().contiguous(),  # (d_model, features)
            "head.b_enc": self.b_enc.detach().cpu().contiguous(),  # (features,)
            "head.log_tau": self.log_tau.detach().cpu().contiguous(),  # (1,)
            "head.W_dec": self.W_dec.detach().cpu().contiguous(),  # (features, d_model)
        }
        safetensors.torch.save_file(state, str(output_path))
        logger.info(f"[BinaryTopKSAE] Saved bottleneck state to {output_path}")
