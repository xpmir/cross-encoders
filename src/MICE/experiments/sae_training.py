"""Experimaestro Experiment definition for SAE pretraining on pretrained MICE models.

Usage:
    experimaestro run src/MICE/experiments/sae_training.py
    experimaestro run experiments/mice_v2/debug/_debug_sae_training.yaml
"""

import logging
from typing import List, Optional

import attr
from experimaestro import RunMode
from experimaestro.core.objects.config import copyconfig
from experimaestro.experiments import ConfigurationBase, configuration
from experimaestro.launcherfinder import find_launcher
from xpm_torch.configuration import FabricConfiguration
from xpm_torch.experiments.configuration import Fabric
from xpm_torch.experiments.helpers import LearningExperimentHelper, learning_experiment
from xpm_torch.module import ModuleLoader

from MICE.modeling.mice_v2.modernbert_xpm import SaeConfig
from MICE.sae.config import SAERecipeConfig
from MICE.sae.tasks import PrepareSAETokens, TrainSAE
from training_utils import resolve_trained_model_loader
from xp_utils import setup_logging

logger = logging.getLogger("mice.sae.experiment")
setup_logging(level=logging.INFO)


@configuration()
class SaeSpecification:
    """Specification for Sparse Autoencoder hyperparameters in experiment YAMLs."""

    features: int = 32768
    """Number of dictionary features (M)."""

    k: int = 32
    """Top-k active latents per token."""

    backend: str = "native"
    """Implementation backend ('native' or 'custom')."""


@configuration()
class SAERecipeSpecification:
    """Specification for token caching and SAE pretraining in experiment YAMLs."""

    model_source: str = "train_micev2_ettin150m_l12+4_v3"
    """Experiment ID, local checkpoint directory, or Hugging Face Hub repo of the pretrained MICE model."""

    dataset_source: str = "cross_encoder.ettin_reranker_v1_data"
    """Datamaestro collection identifier for document text streaming."""

    ettin_subsets: Optional[List[str]] = None
    """Optional list of subset names (e.g. ['msmarco_passages']) to restrict extraction."""

    max_cached_tokens: int = 10_000_000
    """Strict upper bound on cached tokens (~15 GB for d=768 in FP16, ~10 GB for d=512)."""

    max_doc_length: int = 512
    """Maximum sequence length when tokenizing documents."""

    # AuxK dead latent recovery (LightOn defaults)
    aux_k: int = 1024
    """Number of dead latents to activate for residual error reconstruction."""

    aux_coef: float = 0.0625
    """Weight coefficient for auxiliary reconstruction loss."""

    dead_steps: int = 2500
    """Number of steps without firing before a latent is declared dead."""

    balance_weight: float = 0.0
    """Weight coefficient for latent activation balance loss (default: 0.0)."""

    balance_temperature: float = 1.0
    """Softmax temperature for latent activation balance loss."""

    # Optimization
    batch_size: int = 4096
    """Global token batch size."""

    lr: float = 3e-4
    """Peak learning rate for AdamW optimizer."""

    weight_decay: float = 0.0
    """AdamW weight decay."""

    adam_beta1: float = 0.9
    """AdamW beta1."""

    adam_beta2: float = 0.999
    """AdamW beta2."""

    adam_epsilon: float = 1e-8
    """AdamW numerical stability epsilon."""

    epochs: int = 3
    """Number of training passes over the cached tokens."""

    warmup_ratio: float = 0.05
    """Fraction of total training steps dedicated to linear warmup."""

    schedule_token_fraction: float = 0.995
    """Fraction of cached tokens used to compute the cosine decay schedule."""

    seed: int = 42
    """Random seed for weight initialization and document batch shuffling."""

    sae: SaeSpecification = attr.Factory(SaeSpecification)
    """Sparse Autoencoder architecture configuration (number of latents, top-k, backend)."""

    def to_task_config(
        self,
        model_source: str,
        model_loader: Optional[ModuleLoader] = None,
    ) -> SAERecipeConfig:
        return SAERecipeConfig.C(
            sae=SaeConfig.C(
                features=self.sae.features,
                k=self.sae.k,
                backend=self.sae.backend,
            ),
            model_source=model_source,
            model_loader=model_loader,
            dataset_source=self.dataset_source,
            ettin_subsets=self.ettin_subsets,
            max_cached_tokens=self.max_cached_tokens,
            max_doc_length=self.max_doc_length,
            aux_k=self.aux_k,
            aux_coef=self.aux_coef,
            dead_steps=self.dead_steps,
            balance_weight=self.balance_weight,
            balance_temperature=self.balance_temperature,
            batch_size=self.batch_size,
            lr=self.lr,
            weight_decay=self.weight_decay,
            adam_beta1=self.adam_beta1,
            adam_beta2=self.adam_beta2,
            adam_epsilon=self.adam_epsilon,
            epochs=self.epochs,
            warmup_ratio=self.warmup_ratio,
            schedule_token_fraction=self.schedule_token_fraction,
            seed=self.seed,
        )


@configuration()
class SAETrainingConfig(ConfigurationBase):
    """Configuration for running the SAE training pipeline via Experimaestro."""

    recipe: SAERecipeSpecification | SAERecipeConfig = attr.Factory(
        SAERecipeSpecification
    )
    """SAE recipe specifying model source, dataset, token cap, and optimization parameters."""

    from_experiment: Optional[str] = None
    """Optional top-level shortcut alias for recipe.model_source."""

    requirements: str = "gpu"
    """Experimaestro launcher requirements (e.g. 'gpu', 'cuda', 'gpu_p5')."""

    encode_batch_size: int = 32
    """Batch size for document token extraction through the pretrained MICE bottom layers."""

    fabric: Fabric = attr.Factory(Fabric)
    """Configuration for Fabric device management (precision, accelerator, devices)."""

    precision: Optional[str] = None
    """Optional top-level precision setting (e.g. 'bf16-mixed')."""

    def get_task_recipe(
        self,
        model_source: str,
        model_loader: Optional[ModuleLoader] = None,
    ) -> SAERecipeConfig:
        if isinstance(self.recipe, SAERecipeConfig):
            return copyconfig(
                self.recipe,
                model_source=model_source,
                model_loader=model_loader,
            )
        return self.recipe.to_task_config(
            model_source=model_source,
            model_loader=model_loader,
        )


@learning_experiment()
def run(helper: LearningExperimentHelper, cfg: SAETrainingConfig):
    launcher = find_launcher(cfg.requirements)
    model_source = cfg.from_experiment or (
        cfg.recipe.model_source
        if isinstance(cfg.recipe, (SAERecipeSpecification, SAERecipeConfig))
        else "train_micev2_ettin150m_l12+4_v3"
    )
    logger.info(f"[SAETraining] Resolving pretrained MICE model: {model_source}")
    model_loader = resolve_trained_model_loader(model_source)

    recipe_with_loader = cfg.get_task_recipe(
        model_source=model_source,
        model_loader=model_loader,
    )

    fabric_config = (
        cfg.fabric.get_config()
        if hasattr(cfg, "fabric") and cfg.fabric is not None
        else (
            FabricConfiguration.C(precision=cfg.precision)
            if getattr(cfg, "precision", None)
            else FabricConfiguration.C()
        )
    )
    if getattr(cfg, "precision", None) and (
        fabric_config.precision is None or fabric_config.precision == "auto"
    ):
        fabric_config.precision = cfg.precision

    # Pre-cache dataset offline on login node before job submission
    if (
        isinstance(recipe_with_loader.dataset_source, str)
        and recipe_with_loader.ettin_subsets
    ):
        from datamaestro import prepare_dataset

        for sub in recipe_with_loader.ettin_subsets:
            logger.info(
                f"[SAETraining] Pre-caching dataset offline on login node: {recipe_with_loader.dataset_source}[name={sub},streaming=false]"
            )
            prepare_dataset(
                f"{recipe_with_loader.dataset_source}[name={sub},streaming=false]",
                download=True,
            )

    # 1. Document token extraction and caching task
    tokens_task = PrepareSAETokens.C(
        recipe=recipe_with_loader,
        encode_batch_size=cfg.encode_batch_size,
        fabric_config=fabric_config,
    ).submit(launcher=launcher)

    # 2. Sparse Autoencoder pretraining task
    train_task = (
        TrainSAE.C(
            token_cache=tokens_task,
            recipe=recipe_with_loader,
            fabric_config=fabric_config,
        )
        .tag("model", model_source)
        .tag(
            "sae",
            f"k{recipe_with_loader.sae.k}_f{recipe_with_loader.sae.features}",
        )
        .submit(launcher=launcher)
    )

    if helper.xp.run_mode == RunMode.NORMAL:
        helper.tensorboard_service.add(train_task, train_task.logpath)
    else:
        logger.debug("Skipping TensorBoard service registration in dry-run mode")

    logger.info(
        f"[SAETraining] Submitted SAE training DAG: {tokens_task} -> {train_task}"
    )
    return train_task
