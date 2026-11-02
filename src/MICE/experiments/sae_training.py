"""Experimaestro Experiment definition for SAE pretraining on pretrained MICE models.

Usage:
    experimaestro run src/MICE/experiments/sae_training.py
"""

import logging
from experimaestro import Config, Param, configuration, experiment, field
from experimaestro.launcherfinder import find_launcher

from MICE.sae.config import SAERecipeConfig
from MICE.sae.tasks import PrepareSAETokens, TrainSAE
from training_utils import resolve_trained_model_loader
from xp_utils import setup_logging

logger = logging.getLogger("mice.sae.experiment")
setup_logging(level=logging.INFO)


@configuration()
class SAETrainingConfig(Config):
    """Configuration for running the SAE training pipeline via Experimaestro."""

    recipe: Param[SAERecipeConfig] = field(default_factory=SAERecipeConfig.C)
    """SAE recipe specifying model source, dataset, token cap, and optimization parameters."""

    requirements: Param[str] = field(default="gpu")
    """Experimaestro launcher requirements (e.g. 'gpu', 'cuda', 'gpu_p5')."""

    encode_batch_size: Param[int] = field(default=32, ignore_default=True)
    """Batch size for document token extraction through the pretrained MICE bottom layers."""


@experiment()
def run(helper, cfg: SAETrainingConfig):
    launcher = find_launcher(cfg.requirements)
    logger.info(
        f"[SAETraining] Resolving pretrained MICE model: {cfg.recipe.model_source}"
    )
    model_loader = resolve_trained_model_loader(cfg.recipe.model_source)

    recipe_with_loader = cfg.recipe.clone(model_loader=model_loader)

    # 1. Document token extraction and caching task
    tokens_task = PrepareSAETokens.C(
        recipe=recipe_with_loader,
        encode_batch_size=cfg.encode_batch_size,
    ).submit(launcher=launcher)

    # 2. Sparse Autoencoder pretraining task
    train_task = TrainSAE.C(
        token_cache=tokens_task,
        recipe=cfg.recipe,
    ).submit(launcher=launcher)

    logger.info(
        f"[SAETraining] Submitted SAE training DAG: {tokens_task} -> {train_task}"
    )
    return train_task
