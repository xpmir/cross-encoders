"""Top-k Sparse Autoencoder (SAE) neural module matching the LightOn SlideOn-SAE pretraining recipe."""

import logging
from pathlib import Path
import random
from typing import List, Optional, Tuple

import safetensors.torch
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("mice.sae.model")


def default_hierarchical_cutoffs(k: int) -> List[int]:
    """Return default power-of-two cutoffs starting at 4 up to k."""
    return sorted(set([c for c in [4, 8, 16, 32, 64, 128] if c <= k] + [k]))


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
