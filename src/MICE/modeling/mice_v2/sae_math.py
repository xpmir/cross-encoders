"""Pure-PyTorch Binary Top-k SAE math helpers shared by standalone BinaryTopKSAE and joint MICE hooks."""

import math
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F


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
