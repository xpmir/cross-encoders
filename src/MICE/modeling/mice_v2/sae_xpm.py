"""
Experimaestro training hooks for joint Binary Top-k SAE + MICE V2 fine-tuning.

Shares core Spherical Tangent-Space AuxK, scale regularization, dead-latent tracking,
and parameter clamping with standalone ``BinaryTopKSAE`` in ``MICE.sae.model``.
"""

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from experimaestro import Constant, Meta, Param, field
from xpm_torch.losses import Loss
from xpm_torch.metrics import ScalarMetric
from xpm_torch.trainers import TrainerContext, TrainingHook
from xpm_torch.trainers.context import StepTrainingHook

from MICE.modeling.mice_v2.modernbert_hf import (
    BinaryTopKSAEDocumentBottleneck,
    NativeSparseSAEDecoder,
    SparsifyTritonSAEDecoder,
    _SAEBottleneckOutputs,
)
from MICE.modeling.mice_v2.sae_math import (
    clamp_binary_sae_params_,
    compute_binary_sae_auxk_loss,
    compute_binary_sae_scale_loss,
    update_steps_since_fired_,
)

logger = logging.getLogger(__name__)


def _unwrap_hf_model(model: Optional[nn.Module]) -> Optional[nn.Module]:
    """Unwrap Lightning Fabric / ModernBertMiceScorer wrappers to the HF model."""
    if model is None:
        return None
    cur = model
    for _ in range(4):
        if hasattr(cur, "hf_model") and cur.hf_model is not None:
            cur = cur.hf_model
        elif hasattr(cur, "module") and isinstance(cur.module, nn.Module):
            cur = cur.module
        else:
            break
    return cur


def _get_decoder_weight(bottleneck: BinaryTopKSAEDocumentBottleneck) -> torch.Tensor:
    """Return decoder dictionary matrix of shape (num_features, d_model)."""
    if isinstance(bottleneck.decompress, NativeSparseSAEDecoder):
        return bottleneck.decompress.codebook.weight
    if isinstance(bottleneck.decompress, SparsifyTritonSAEDecoder):
        return bottleneck.decompress.W_dec_T.t()
    raise TypeError(
        f"Unsupported SAE decoder type in BinarySAERegularizer: {type(bottleneck.decompress)}"
    )


class BinarySAERegularizer(TrainingHook):
    """Training hook injecting Spherical Tangent-Space AuxK and scale loss during joint MICE training."""

    __xpmid__ = "mice.modeling.mice_v2.sae_xpm.binarysaeregularizer"

    aux_coef: Param[float] = field(default=0.05)
    """Weight coefficient for Spherical Tangent-Space AuxK dead-latent loss."""

    aux_k: Param[int] = field(default=16)
    """Number of dead latents to activate for residual tangent reconstruction."""

    dead_steps: Param[int] = field(default=1500)
    """Number of optimizer steps without firing before a latent is declared dead."""

    scale_coef: Param[float] = field(default=1e-4)
    """Weight coefficient for dictionary mean-norm regularizer (mean(||d_i||_2^2) - 1)^2."""

    sparsity_threshold: Meta[float] = field(default=0.5)
    """Minimum utility score for a token to be treated as active when soft utilities are present."""

    version: Constant[str] = "1.0.0"

    def __call__(
        self,
        info: TrainerContext,
        sae_aux: Optional[_SAEBottleneckOutputs],
        doc_mask: Optional[torch.Tensor] = None,
        utilities: Optional[torch.Tensor] = None,
        hf_model: Optional[nn.Module] = None,
    ) -> None:
        if sae_aux is None:
            return

        model = _unwrap_hf_model(hf_model or getattr(info, "model", None))
        bottleneck = getattr(model, "bottleneck", None)
        if not isinstance(bottleneck, BinaryTopKSAEDocumentBottleneck):
            logger.warning(
                "[BinarySAERegularizer] Expected BinaryTopKSAEDocumentBottleneck, got %s; skipping.",
                type(bottleneck),
            )
            return

        x_in = sae_aux.x_in
        x_out = sae_aux.x_out
        top_indices = sae_aux.top_indices
        pre_acts = sae_aux.pre_acts

        token_shape = x_in.shape[:-1]
        active_mask = torch.ones(token_shape, dtype=torch.bool, device=x_in.device)

        # Exclude padding tokens in 3D padded (SDPA) mode
        if doc_mask is not None and tuple(doc_mask.shape) == tuple(token_shape):
            active_mask = active_mask & doc_mask.bool().to(x_in.device)

        # Exclude low/zero-utility tokens when soft-gating utilities match token_shape
        if utilities is not None:
            u = utilities.squeeze(-1) if utilities.ndim == len(token_shape) + 1 else utilities
            if tuple(u.shape) == tuple(token_shape):
                active_mask = active_mask & (u.to(x_in.device) >= self.sparsity_threshold)

        # Always exclude zero-norm pruned vectors (e.g. post_process Hard Concrete exact zeros)
        x_norms = x_in.detach().float().norm(p=2, dim=-1)
        active_mask = active_mask & (x_norms > 1e-6)

        flat_mask = active_mask.reshape(-1)
        if not flat_mask.any():
            logger.debug("[BinarySAERegularizer] No active document tokens in microbatch; skipping.")
            return

        x_in_active = x_in.reshape(-1, x_in.shape[-1])[flat_mask]
        x_out_active = x_out.reshape(-1, x_out.shape[-1])[flat_mask]
        indices_active = top_indices.reshape(-1, top_indices.shape[-1])[flat_mask]

        # Accumulate fired latents into gradient-accumulation-safe boolean mask
        if (
            bottleneck._step_fired_mask is None
            or bottleneck._step_fired_mask.device != bottleneck.steps_since_fired.device
        ):
            bottleneck._step_fired_mask = torch.zeros(
                bottleneck.num_features,
                dtype=torch.bool,
                device=bottleneck.steps_since_fired.device,
            )
        unique_fired = indices_active.reshape(-1).unique()
        bottleneck._step_fired_mask[unique_fired] = True

        W_dec = _get_decoder_weight(bottleneck)
        encoder_trainable = any(
            p.requires_grad for p in bottleneck.compress.parameters()
        )

        # 1. Spherical Tangent-Space AuxK loss (only when encoder is trainable & dead latents exist)
        # Recompute logits on detached x_norm_active so AuxK revives dead SAE latents without
        # pulling bottom contextualization layers (and avoids retaining (N_tok, M) pre_acts in forward).
        aux_loss_val = 0.0
        dead = bottleneck.steps_since_fired > self.dead_steps
        if (
            self.aux_coef > 0.0
            and self.aux_k > 0
            and encoder_trainable
            and dead.any()
        ):
            x_norm_active = F.normalize(
                x_in_active.detach().float(), p=2, dim=-1, eps=1e-8
            )
            w_enc_norm = F.normalize(
                bottleneck.compress.W_enc.weight.float(), p=2, dim=-1, eps=1e-8
            )
            tau = bottleneck.compress.log_tau.exp().clamp(
                max=bottleneck.compress.tau_max
            )
            logits_active = tau * (
                F.linear(x_norm_active, w_enc_norm)
                + bottleneck.compress.W_enc.bias.float()
            )
            aux_loss = compute_binary_sae_auxk_loss(
                x_norm=x_norm_active,
                recon=x_out_active,
                logits=logits_active,
                W_dec=W_dec,
                steps_since_fired=bottleneck.steps_since_fired,
                dead_steps=self.dead_steps,
                aux_k=self.aux_k,
            )
            aux_loss_val = float(aux_loss.detach().item())
            if aux_loss.requires_grad:
                info.add_loss(Loss("sae_aux", aux_loss, self.aux_coef))

        # 2. Dictionary mean-norm regularizer on W_dec
        scale_loss_val = 0.0
        if self.scale_coef > 0.0 and W_dec.requires_grad:
            scale_loss = compute_binary_sae_scale_loss(W_dec)
            scale_loss_val = float(scale_loss.detach().item())
            info.add_loss(Loss("sae_scale", scale_loss, self.scale_coef))

        # 3. Zero-grad diagnostic metrics
        with torch.no_grad():
            x_norm_det = F.normalize(x_in_active.float(), p=2, dim=-1, eps=1e-8)
            cos_sim = (x_norm_det * x_out_active.float()).sum(dim=-1).mean().item()
            dead_frac = (
                (bottleneck.steps_since_fired > self.dead_steps).float().mean().item()
            )
            tau_val = (
                bottleneck.compress.log_tau.exp()
                .clamp(max=bottleneck.compress.tau_max)
                .item()
            )
            w_dec_norm_mean = W_dec.float().norm(p=2, dim=-1).mean().item()
            w_enc_norms = bottleneck.compress.W_enc.weight.float().norm(p=2, dim=-1)
            w_enc_norm_mean = w_enc_norms.mean().item()
            w_enc_norm_max = w_enc_norms.max().item()
            n_active_batch = int(unique_fired.numel())

        info.add_metric(ScalarMetric("sae/cos_sim", cos_sim, 1))
        info.add_metric(ScalarMetric("sae/aux_loss", aux_loss_val, 1))
        info.add_metric(ScalarMetric("sae/scale_loss", scale_loss_val, 1))
        info.add_metric(ScalarMetric("sae/dead_frac", dead_frac, 1))
        info.add_metric(ScalarMetric("sae/active_features_batch", n_active_batch, 1))
        info.add_metric(ScalarMetric("sae/tau", tau_val, 1))
        info.add_metric(ScalarMetric("sae/w_dec_norm_mean", w_dec_norm_mean, 1))
        info.add_metric(ScalarMetric("sae/w_enc_norm_mean", w_enc_norm_mean, 1))
        info.add_metric(ScalarMetric("sae/w_enc_norm_max", w_enc_norm_max, 1))


class BinarySAEStepHook(StepTrainingHook):
    """Per-step maintenance hook for joint Binary Top-k SAE training.

    - ``before``: enables auxiliary tensor capture on the HF model and resets the
      per-step microbatch firing mask.
    - ``after``: updates ``steps_since_fired`` (DDP-synced) and clamps ``b_enc`` / ``log_tau``.
    """

    __xpmid__ = "mice.modeling.mice_v2.sae_xpm.binarysaestephook"

    clamp_b_enc: Param[float] = field(default=0.25)
    """Symmetric clamp bound for encoder bias b_enc (<= 0 disables clamping)."""

    tau_max: Param[float] = field(default=5.0)
    """Maximum temperature clamp for exp(log_tau)."""

    dead_steps: Param[int] = field(default=1500)
    """Dead-latent step threshold mirrored to the HF model for conditional logits capture."""

    version: Constant[str] = "1.1.0"

    def before(self, state: TrainerContext) -> None:
        model = _unwrap_hf_model(getattr(state, "model", None))
        if model is None:
            return
        bottleneck = getattr(model, "bottleneck", None)
        if not isinstance(bottleneck, BinaryTopKSAEDocumentBottleneck):
            return
        model._collect_sae_aux = True
        model._sae_dead_steps = self.dead_steps
        bottleneck._step_fired_mask = None

    def after(self, state: TrainerContext) -> None:
        model = _unwrap_hf_model(getattr(state, "model", None))
        if model is None:
            return
        bottleneck = getattr(model, "bottleneck", None)
        if not isinstance(bottleneck, BinaryTopKSAEDocumentBottleneck):
            return

        if bottleneck._step_fired_mask is not None:
            update_steps_since_fired_(
                bottleneck.steps_since_fired,
                bottleneck._step_fired_mask,
                sync_ddp=True,
            )
            bottleneck._step_fired_mask = None

        if any(p.requires_grad for p in bottleneck.compress.parameters()):
            clamp_binary_sae_params_(
                bottleneck.compress.W_enc.bias,
                bottleneck.compress.log_tau,
                self.clamp_b_enc,
                self.tau_max,
            )
            bottleneck.normalize_encoder_weights_()
