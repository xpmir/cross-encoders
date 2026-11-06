"""
Experimaestro training hooks and metric calculation utilities for token utility gating and regularization in MICE V2.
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

from .scheduling import update_utility_temperature

logger = logging.getLogger(__name__)


def compute_model_norm_metrics(
    hf_model: nn.Module,
) -> dict:
    """Compute Frobenius norms of W_V and W_O weights."""
    metrics = {}
    if hasattr(hf_model, "get_wv_matrices"):
        wv_list = hf_model.get_wv_matrices()
        if wv_list:
            norms = [torch.norm(w, p="fro") for w in wv_list]
            metrics["wv_norm/mean"] = torch.stack(norms).mean()
            metrics["wv_norm/layer_0"] = norms[0]

    if hasattr(hf_model, "get_wo_matrices"):
        wo_list = hf_model.get_wo_matrices()
        if wo_list:
            norms = [torch.norm(w, p="fro") for w in wo_list]
            metrics["wo_norm/mean"] = torch.stack(norms).mean()
            metrics["wo_norm/layer_0"] = norms[0]

    return metrics


def compute_token_split_metrics(
    valid_utilities: torch.Tensor,
    sparsity_threshold: float = 0.5,
    valid_doc_hidden: Optional[torch.Tensor] = None,
) -> dict:
    """Compute token-level metrics split by sparsity_threshold (kept vs suppressed)."""
    metrics = {}
    utils = valid_utilities.view(-1)
    kept_mask = utils >= sparsity_threshold
    suppressed_mask = utils < sparsity_threshold

    if kept_mask.any():
        metrics["utility/mean_kept"] = utils[kept_mask].mean()
    if suppressed_mask.any():
        metrics["utility/mean_suppressed"] = utils[suppressed_mask].mean()

    if valid_doc_hidden is not None:
        doc_h = valid_doc_hidden.view(-1, valid_doc_hidden.shape[-1])
        if doc_h.shape[0] == utils.shape[0]:
            per_token_doc_norm = torch.norm(doc_h, p=2, dim=-1)
            per_token_gated_norm = torch.norm(utils.unsqueeze(-1) * doc_h, p=2, dim=-1)

            metrics["doc_hidden_norm/mean"] = per_token_doc_norm.mean()
            metrics["gated_doc_norm/mean"] = per_token_gated_norm.mean()

            if kept_mask.any():
                metrics["doc_hidden_norm/mean_kept"] = per_token_doc_norm[
                    kept_mask
                ].mean()
                metrics["gated_doc_norm/mean_kept"] = per_token_gated_norm[
                    kept_mask
                ].mean()

            if suppressed_mask.any():
                metrics["doc_hidden_norm/mean_suppressed"] = per_token_doc_norm[
                    suppressed_mask
                ].mean()
                metrics["gated_doc_norm/mean_suppressed"] = per_token_gated_norm[
                    suppressed_mask
                ].mean()

            if kept_mask.any() and suppressed_mask.any():
                gated_kept = metrics["gated_doc_norm/mean_kept"]
                gated_suppressed = metrics["gated_doc_norm/mean_suppressed"]
                metrics["gated_contrast_ratio"] = gated_kept / (gated_suppressed + 1e-6)

    return metrics


class UtilityRegularizer(TrainingHook):
    """Training hook for computing token utility L1 regularization loss and sparsity metrics"""

    __xpmid__ = "mice.modeling.mice_v2.modernbert_xpm.utilityregularizer"

    lambda_reg: Param[float] = field(default=0.1)
    """Regularization weight for utility predictor L1 loss"""

    budget: Param[Optional[float]] = field(default=None, ignore_default=True)
    """Optional target retention budget (e.g. 0.3 for 30% retention). If set, loss is relu(mean_utility - budget), halting regularization when mean_utility <= budget."""

    l2_reg: Param[bool] = field(default=False, ignore_default=True)
    """Whether to square the regularization loss (L2 penalty instead of L1). Provides smoother gradients especially when combined with budget."""

    temp_start: Param[float] = field(default=1.0, ignore_default=True)
    """Starting temperature for utility predictor sigmoid (default 1.0)"""

    temp_end: Param[Optional[float]] = field(default=None, ignore_default=True)
    """Ending temperature for linear annealing (e.g. 0.1). If None, temperature remains fixed at temp_start."""

    temp_anneal_steps: Param[Optional[int]] = field(default=None, ignore_default=True)
    """Number of steps over which to anneal temperature. If None, anneals over total training steps (max_epoch * steps_per_epoch)."""

    temp_schedule: Param[str] = field(default="linear", ignore_default=True)
    """Temperature annealing schedule: 'linear' (default), 'cosine', or 'exp'."""

    sparsity_threshold: Meta[float] = field(default=0.5)
    """Threshold below which a token utility score is considered suppressed / sparse (default 0.5) affects sparsity metric computation only"""

    histogram_interval: Meta[int] = field(default=0)
    """Interval in steps for writing utility distribution histograms to TensorBoard (0 to disable)"""

    version: Constant[str] = "1.0.0"

    def __call__(
        self,
        info: TrainerContext,
        utilities: torch.Tensor,
        doc_mask: Optional[torch.Tensor] = None,
        p_active: Optional[torch.Tensor] = None,
        doc_hidden: Optional[torch.Tensor] = None,
        hf_model: Optional[nn.Module] = None,
    ):
        if utilities is None:
            return

        if (
            doc_mask is not None
            and utilities.ndim == 3
            and utilities.shape[0] == doc_mask.shape[0]
            and utilities.shape[1] == doc_mask.shape[1]
        ):  # we are using sdpa - need to mask tokens
            mask = doc_mask.unsqueeze(-1).bool()
            valid_utilities = utilities.masked_select(mask)
            if valid_utilities.numel() > 0:
                mean_utility = valid_utilities.mean()
                sparsity = (valid_utilities < self.sparsity_threshold).float().mean()
            else:
                mean_utility = utilities.mean()
                sparsity = (utilities < self.sparsity_threshold).float().mean()
        else:
            # under FA2, padding tokens are already removed, so we can just take the mean over all tokens
            mean_utility = utilities.mean()
            sparsity = (utilities < self.sparsity_threshold).float().mean()
            valid_utilities = utilities.view(-1)

        target_model = hf_model or getattr(info, "model", None)
        model_to_inspect = getattr(target_model, "hf_model", target_model)
        if p_active is None:
            p_active = getattr(model_to_inspect, "last_p_active", None)

        if p_active is not None:
            # Hard Concrete L0 loss formulation over exact retention probability
            if (
                doc_mask is not None
                and p_active.ndim == 3
                and p_active.shape[0] == doc_mask.shape[0]
                and p_active.shape[1] == doc_mask.shape[1]
            ):
                mask = doc_mask.unsqueeze(-1).bool()
                valid_p_active = p_active.masked_select(mask)
                mean_p_active = (
                    valid_p_active.mean()
                    if valid_p_active.numel() > 0
                    else p_active.mean()
                )
            else:
                mean_p_active = p_active.mean()

            if self.budget is not None:
                diff = F.relu(mean_p_active - self.budget)
            else:
                diff = mean_p_active

            reg_loss = diff**2 if self.l2_reg else diff
        else:
            if self.budget is not None:
                diff = F.relu(mean_utility - self.budget)
            else:
                diff = mean_utility

            reg_loss = diff**2 if self.l2_reg else diff

        if self.lambda_reg > 0.0:
            info.add_loss(Loss("utility_reg", reg_loss, self.lambda_reg))

        nrecords = doc_mask.shape[0] if doc_mask is not None else 1

        update_utility_temperature(
            target_model,
            info,
            self.temp_start,
            self.temp_end,
            self.temp_anneal_steps,
            schedule=self.temp_schedule,
            nrecords=nrecords,
        )

        if getattr(info, "metrics", None) is not None:
            if self.lambda_reg > 0.0:
                info.metrics.add(
                    ScalarMetric(
                        "utility_reg",
                        float((self.lambda_reg * reg_loss).item()),
                        nrecords,
                    )
                )
            info.metrics.add(
                ScalarMetric("utility/mean", float(mean_utility.item()), nrecords)
            )
            info.metrics.add(
                ScalarMetric("utility/sparsity", float(sparsity.item()), nrecords)
            )
            if self.budget is not None:
                info.metrics.add(
                    ScalarMetric("utility/budget", float(self.budget), nrecords)
                )
                info.metrics.add(
                    ScalarMetric("utility/over_budget", float(diff.item()), nrecords)
                )

            if p_active is not None:
                info.metrics.add(
                    ScalarMetric(
                        "l0/p_active_mean", float(mean_p_active.item()), nrecords
                    )
                )
                info.metrics.add(
                    ScalarMetric(
                        "l0/exact_zeros",
                        float((valid_utilities == 0.0).float().mean().item()),
                        nrecords,
                    )
                )
                info.metrics.add(
                    ScalarMetric(
                        "l0/exact_ones",
                        float((valid_utilities == 1.0).float().mean().item()),
                        nrecords,
                    )
                )
                info.metrics.add(
                    ScalarMetric(
                        "l0/intermediate",
                        float(
                            ((valid_utilities > 0.0) & (valid_utilities < 1.0))
                            .float()
                            .mean()
                            .item()
                        ),
                        nrecords,
                    )
                )

            # Monitor Model Matrix Norms (W_V, W_O, Classifier Head)
            if target_model is not None:
                if hasattr(target_model, "hf_model"):
                    target_model = target_model.hf_model
                norm_metrics = compute_model_norm_metrics(target_model)
                for k, v in norm_metrics.items():
                    info.metrics.add(ScalarMetric(k, float(v.item()), nrecords))

            # Monitor Token-Level Diagnostics (Kept vs Suppressed)
            doc_h = (
                doc_hidden
                if doc_hidden is not None
                else (
                    getattr(target_model, "last_doc_hidden", None)
                    if target_model is not None
                    else None
                )
            )
            split_metrics = compute_token_split_metrics(
                valid_utilities,
                sparsity_threshold=self.sparsity_threshold,
                valid_doc_hidden=doc_h,
            )
            for k, v in split_metrics.items():
                info.metrics.add(ScalarMetric(k, float(v.item()), nrecords))

        # Log histogram at interval boundaries
        metrics_logger = getattr(info, "metrics_logger", None)
        if (
            self.histogram_interval > 0
            and metrics_logger is not None
            and (info.state.step % self.histogram_interval == 0)
            and valid_utilities.numel() > 0
        ):
            metrics_logger.log_histogram(
                "train/utility/distribution",
                valid_utilities.detach().float().cpu().numpy(),
                step=info.state.step,
            )


class GatedValueRegularizer(TrainingHook):
    """Training hook for regularizing the norm of gated document value representations (u * W_V * h)"""

    __xpmid__ = "mice.modeling.mice_v2.modernbert_xpm.gatedvalueregularizer"

    lambda_reg: Param[float] = field(default=0.1)
    """Regularization weight for gated value norm loss"""

    budget: Param[Optional[float]] = field(default=None, ignore_default=True)
    """Optional target budget for gated value norm. If set, loss is relu(mean_v_norm - budget)."""

    l2_reg: Param[bool] = field(default=False, ignore_default=True)
    """Whether to square the regularization loss. Provides smoother gradients especially when combined with budget."""

    temp_start: Param[float] = field(default=1.0, ignore_default=True)
    """Starting temperature for utility predictor sigmoid (default 1.0)"""

    temp_end: Param[Optional[float]] = field(default=None, ignore_default=True)
    """Ending temperature for linear annealing (e.g. 0.1). If None, temperature remains fixed at temp_start."""

    temp_anneal_steps: Param[Optional[int]] = field(default=None, ignore_default=True)
    """Number of steps over which to anneal temperature. If None, anneals over total training steps (max_epoch * steps_per_epoch)."""

    temp_schedule: Param[str] = field(default="linear", ignore_default=True)
    """Temperature annealing schedule: 'linear' (default), 'cosine', or 'exp'."""

    sparsity_threshold: Meta[float] = field(default=0.5)
    """Threshold below which a token utility score is considered suppressed / sparse"""

    histogram_interval: Meta[int] = field(default=0)
    """Interval in steps for writing utility distribution histograms to TensorBoard (0 to disable)"""

    version: Constant[str] = "1.0.0"

    def __call__(
        self,
        info: TrainerContext,
        model: nn.Module,
        utilities: torch.Tensor,
        doc_hidden: torch.Tensor,
        doc_mask: Optional[torch.Tensor] = None,
    ):
        if utilities is None or doc_hidden is None:
            return

        target_model = model
        if hasattr(target_model, "hf_model"):
            target_model = target_model.hf_model

        wv_list = (
            target_model.get_wv_matrices()
            if hasattr(target_model, "get_wv_matrices")
            else []
        )
        if not wv_list:
            logger.warning(
                "GatedValueRegularizer: No W_V matrices found in target model."
            )
            return

        # Use W_V of the first top interaction layer
        W_V = wv_list[0]
        top_layer0_attn = target_model.top_layers[0].cross_attn
        hidden_size = top_layer0_attn.config.hidden_size
        bias_V = (
            top_layer0_attn.Wqkv.bias[2 * hidden_size : 3 * hidden_size]
            if top_layer0_attn.Wqkv.bias is not None
            else None
        )

        # Compute value projection V(h) = h @ W_V^T + bias_V
        value_states = F.linear(doc_hidden, W_V, bias_V)  # [B, L, D] or [1, Total_D, D]
        # Compute gated value representations: u * V(h)
        gated_value_states = utilities * value_states  # broadcast u over D

        # Compute per-token L2 norm normalized by sqrt(D)
        per_token_v_norm = torch.norm(gated_value_states, p=2, dim=-1) / (
            hidden_size**0.5
        )

        if (
            doc_mask is not None
            and utilities.ndim == 3
            and utilities.shape[0] == doc_mask.shape[0]
            and utilities.shape[1] == doc_mask.shape[1]
        ):
            # Padded 3D SDPA path
            mask = doc_mask.bool()
            valid_v_norms = per_token_v_norm.masked_select(mask)
            valid_utilities = utilities.masked_select(mask.unsqueeze(-1))
            valid_doc_h = (
                doc_hidden.masked_select(mask.unsqueeze(-1)).view(-1, hidden_size)
                if doc_hidden is not None
                else None
            )
            if valid_v_norms.numel() > 0:
                mean_v_norm = valid_v_norms.mean()
                mean_utility = valid_utilities.mean()
                sparsity = (valid_utilities < self.sparsity_threshold).float().mean()
            else:
                mean_v_norm = per_token_v_norm.mean()
                mean_utility = utilities.mean()
                sparsity = (utilities < self.sparsity_threshold).float().mean()
        else:
            # Unpadded 1D FA2 path
            mean_v_norm = per_token_v_norm.mean()
            mean_utility = utilities.mean()
            sparsity = (utilities < self.sparsity_threshold).float().mean()
            valid_v_norms = per_token_v_norm.view(-1)
            valid_utilities = utilities.view(-1)
            valid_doc_h = (
                doc_hidden.view(-1, hidden_size) if doc_hidden is not None else None
            )

        if self.budget is not None:
            diff = F.relu(mean_v_norm - self.budget)
        else:
            diff = mean_v_norm

        reg_loss = diff**2 if self.l2_reg else diff

        if self.lambda_reg > 0.0:
            info.add_loss(Loss("gated_value_reg", reg_loss, self.lambda_reg))

        nrecords = doc_mask.shape[0] if doc_mask is not None else 1
        update_utility_temperature(
            target_model,
            info,
            self.temp_start,
            self.temp_end,
            self.temp_anneal_steps,
            schedule=self.temp_schedule,
            nrecords=nrecords,
        )

        if getattr(info, "metrics", None) is not None:
            if self.lambda_reg > 0.0:
                info.metrics.add(
                    ScalarMetric(
                        "gated_value_reg",
                        float((self.lambda_reg * reg_loss).item()),
                        nrecords,
                    )
                )
            info.metrics.add(
                ScalarMetric("value_norm/mean", float(mean_v_norm.item()), nrecords)
            )
            info.metrics.add(
                ScalarMetric("utility/mean", float(mean_utility.item()), nrecords)
            )
            info.metrics.add(
                ScalarMetric("utility/sparsity", float(sparsity.item()), nrecords)
            )
            if self.budget is not None:
                info.metrics.add(
                    ScalarMetric("value_norm/budget", float(self.budget), nrecords)
                )
                info.metrics.add(
                    ScalarMetric("value_norm/over_budget", float(diff.item()), nrecords)
                )

            # Monitor Model Matrix Norms (W_V, W_O, Classifier Head)
            norm_metrics = compute_model_norm_metrics(target_model)
            for k, v in norm_metrics.items():
                info.metrics.add(ScalarMetric(k, float(v.item()), nrecords))

            # Monitor Token-Level Diagnostics (Kept vs Suppressed)
            split_metrics = compute_token_split_metrics(
                valid_utilities,
                sparsity_threshold=self.sparsity_threshold,
                valid_doc_hidden=valid_doc_h,
            )
            for k, v in split_metrics.items():
                info.metrics.add(ScalarMetric(k, float(v.item()), nrecords))

        # Log histograms
        metrics_logger = getattr(info, "metrics_logger", None)
        if (
            self.histogram_interval > 0
            and metrics_logger is not None
            and (info.state.step % self.histogram_interval == 0)
            and valid_v_norms.numel() > 0
        ):
            metrics_logger.log_histogram(
                "train/value_norm/distribution",
                valid_v_norms.detach().float().cpu().numpy(),
                step=info.state.step,
            )
            metrics_logger.log_histogram(
                "train/utility/distribution",
                valid_utilities.detach().float().cpu().numpy(),
                step=info.state.step,
            )
