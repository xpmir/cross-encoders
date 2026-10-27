"""
Scheduling utilities for parameter annealing and temperature schedules in MICE V2.
"""

import math
from typing import Optional

import torch.nn as nn
from xpm_torch.metrics import ScalarMetric
from xpm_torch.trainers import TrainerContext


def compute_linear_schedule(
    start_val: float,
    end_val: Optional[float],
    step: int,
    total_steps: int,
    min_val: float = 1e-4,
) -> float:
    """Linearly interpolate from start_val to end_val over total_steps.
    If end_val is None, returns start_val.
    """
    if end_val is None:
        return start_val
    if total_steps <= 0:
        return end_val
    progress = min(1.0, max(0.0, step / total_steps))
    val = start_val - (start_val - end_val) * progress
    return max(val, min_val)


def compute_cosine_schedule(
    start_val: float,
    end_val: Optional[float],
    step: int,
    total_steps: int,
    min_val: float = 1e-4,
) -> float:
    """Cosine interpolate from start_val to end_val over total_steps.
    If end_val is None, returns start_val.
    """
    if end_val is None:
        return start_val
    if total_steps <= 0:
        return end_val
    progress = min(1.0, max(0.0, step / total_steps))
    val = end_val + 0.5 * (start_val - end_val) * (1.0 + math.cos(math.pi * progress))
    return max(val, min_val)


def compute_exponential_schedule(
    start_val: float,
    end_val: Optional[float],
    step: int,
    total_steps: int,
    min_val: float = 1e-4,
) -> float:
    """Exponentially interpolate from start_val to end_val over total_steps.
    If end_val is None, returns start_val.
    """
    if end_val is None:
        return start_val
    if total_steps <= 0:
        return end_val
    progress = min(1.0, max(0.0, step / total_steps))
    s = max(start_val, min_val)
    e = max(end_val, min_val)
    val = s * ((e / s) ** progress)
    return max(val, min_val)


def compute_temperature_schedule(
    start_val: float,
    end_val: Optional[float],
    step: int,
    total_steps: int,
    schedule: str = "linear",
    min_val: float = 1e-4,
) -> float:
    """Computes scheduled temperature using the specified schedule ('linear', 'cosine', or 'exp')."""
    if schedule == "linear":
        return compute_linear_schedule(start_val, end_val, step, total_steps, min_val)
    elif schedule == "cosine":
        return compute_cosine_schedule(start_val, end_val, step, total_steps, min_val)
    elif schedule in ("exp", "exponential"):
        return compute_exponential_schedule(
            start_val, end_val, step, total_steps, min_val
        )
    else:
        raise ValueError(
            f"Unknown temperature schedule '{schedule}'. Supported: 'linear', 'cosine', 'exp'."
        )


def update_utility_temperature(
    model: Optional[nn.Module],
    info: TrainerContext,
    temp_start: float,
    temp_end: Optional[float],
    temp_anneal_steps: Optional[int] = None,
    schedule: str = "linear",
    nrecords: int = 1,
):
    """Updates model.utility_predictor.temperature if temp_end is set, and logs utility/temperature metric."""
    target_model = model
    if hasattr(target_model, "hf_model"):
        target_model = target_model.hf_model

    if target_model is None or getattr(target_model, "utility_predictor", None) is None:
        return

    if temp_end is not None:
        total_steps = (
            temp_anneal_steps
            if temp_anneal_steps is not None
            else (info.max_epoch * info.steps_per_epoch)
        )
        cur_temp = compute_temperature_schedule(
            temp_start, temp_end, info.state.step, total_steps, schedule=schedule
        )
        target_model.utility_predictor.temperature.fill_(cur_temp)

    if getattr(info, "metrics", None) is not None:
        info.metrics.add(
            ScalarMetric(
                "utility/temperature",
                float(target_model.utility_predictor.temperature.item()),
                nrecords,
            )
        )
