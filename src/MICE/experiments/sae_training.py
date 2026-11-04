"""Experimaestro Experiment definition for Sparse Autoencoder (SAE) pretraining on MICE models.

What this experiment does:
--------------------------
1. Resolves a pretrained MICE cross-encoder model (e.g., `train_micev2_ettin150m_l12+4_v3` or HF hub).
2. Extracts and caches contextualized document representations from the model's bottom contextualization
   layers ($0 \\dots N_{\\text{ctx}}-1$) via `PrepareSAETokens`, streaming texts across Datamaestro datasets
   (such as `cross_encoder.ettin_reranker_v1_data` subsets) with balanced round-robin interleaving.
3. Pretrains a Top-k Sparse Autoencoder (SAE) dictionary ($M=32{,}768$, Top-$k$) via `TrainSAE` on the cached
   tokens, reconstructing representations while penalizing reconstruction residual error on inactive latents
   (AuxK dead-latent recovery) and applying gradient manifold projections onto unit-norm decoder atoms.
4. Supports Experimaestro `grid_search` (e.g., over `recipe.sae.k`): `PrepareSAETokens` executes once
   before the training loop and is shared across all grid variants, each uniquely tagged and logged to TensorBoard.
5. The trained SAE weights can then be grafted directly into MICE's document bottleneck
   (`SparseTopKSAEDocumentBottleneck`) for downstream retrieval and cross-encoder evaluation.

Credits:
--------
The SAE architecture, pretraining hyperparameters (batch_size=4096, features=32768, aux_k=1024,
aux_coef=0.0625, dead_steps=2500, lr=3e-4), AuxK dead latent recovery, decoder atom initialization,
and gradient manifold projection are credited to and adapted from LightOn's SlideOn-SAE:
https://github.com/lightonai/slideon-mslideon

Usage:
------
    experimaestro run experiments/mice_v2/train_sae_ettin150m_l12+4_subsets.yaml
    experimaestro run experiments/mice_v2/debug/_debug_sae_training_ettin150m.yaml
    experimaestro run --show experiments/mice_v2/train_sae_ettin150m_l12+4_subsets.yaml
"""

import logging
from typing import List, Optional

import attr
from experimaestro import RunMode
from experimaestro.core.objects.config import copyconfig
from experimaestro.experiments import ConfigurationBase, configuration
from experimaestro.experiments.grid import GridSearch, generate_grid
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

    features: GridSearch[int] = 32768
    """Number of dictionary features (M)."""

    k: GridSearch[int] = 32
    """Top-k active latents per token."""

    backend: GridSearch[str] = "native"
    """Implementation backend ('native' or 'custom')."""


@configuration()
class SAERecipeSpecification:
    """Specification for token caching and SAE pretraining in experiment YAMLs.

    Hyperparameters and training recipes are credited to LightOn SlideOn-SAE
    (https://github.com/lightonai/slideon-mslideon).
    """

    model_source: GridSearch[str] = "train_micev2_ettin150m_l12+4_v3"
    """Experiment ID, local checkpoint directory, or Hugging Face Hub repo of the pretrained MICE model."""

    dataset_source: GridSearch[str] = "cross_encoder.ettin_reranker_v1_data"
    """Datamaestro collection identifier for document text streaming."""

    ettin_subsets: GridSearch[Optional[List[str]]] = None
    """Optional list of subset names (e.g. ['msmarco_passages']) to restrict extraction."""

    max_cached_tokens: GridSearch[int] = 10_000_000
    """Strict upper bound on cached tokens (~15 GB for d=768 in FP16, ~10 GB for d=512)."""

    max_doc_length: GridSearch[int] = 512
    """Maximum sequence length when tokenizing documents."""

    # AuxK dead latent recovery (LightOn defaults)
    aux_k: GridSearch[int] = 1024
    """Number of dead latents to activate for residual error reconstruction."""

    aux_coef: GridSearch[float] = 0.0625
    """Weight coefficient for auxiliary reconstruction loss."""

    dead_steps: GridSearch[int] = 2500
    """Number of steps without firing before a latent is declared dead."""

    balance_weight: GridSearch[float] = 0.0
    """Weight coefficient for latent activation balance loss (default: 0.0)."""

    balance_temperature: GridSearch[float] = 1.0
    """Softmax temperature for latent activation balance loss."""

    # Optimization
    batch_size: GridSearch[int] = 4096
    """Global token batch size."""

    lr: GridSearch[float] = 3e-4
    """Peak learning rate for AdamW optimizer."""

    weight_decay: GridSearch[float] = 0.0
    """AdamW weight decay."""

    adam_beta1: GridSearch[float] = 0.9
    """AdamW beta1."""

    adam_beta2: GridSearch[float] = 0.999
    """AdamW beta2."""

    adam_epsilon: GridSearch[float] = 1e-8
    """AdamW numerical stability epsilon."""

    epochs: GridSearch[int] = 3
    """Number of training passes over the cached tokens."""

    warmup_ratio: GridSearch[float] = 0.05
    """Fraction of total training steps dedicated to linear warmup."""

    schedule_token_fraction: GridSearch[float] = 0.995
    """Fraction of cached tokens used to compute the cosine decay schedule."""

    seed: GridSearch[int] = 42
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

    from_experiment: GridSearch[Optional[str]] = None
    """Optional top-level shortcut alias for recipe.model_source."""

    requirements: str = "gpu"
    """Experimaestro launcher requirements (e.g. 'gpu', 'cuda', 'gpu_p5')."""

    encode_batch_size: GridSearch[int] = 32
    """Batch size for document token extraction through the pretrained MICE bottom layers."""

    fabric: Fabric = attr.Factory(Fabric)
    """Configuration for Fabric device management (precision, accelerator, devices)."""

    precision: GridSearch[Optional[str]] = None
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


def run_one_config(
    helper: LearningExperimentHelper,
    cfg: SAETrainingConfig,
    grid_search_id: str,
    cfg_tags: dict,
    tokens_task: PrepareSAETokens,
    model_loader: Optional[ModuleLoader],
    launcher,
) -> TrainSAE:
    """Submit a single TrainSAE task configured with given hyperparameters and tags."""
    model_source = cfg.from_experiment or (
        cfg.recipe.model_source
        if isinstance(cfg.recipe, (SAERecipeSpecification, SAERecipeConfig))
        else "train_micev2_ettin150m_l12+4_v3"
    )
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

    # Sparse Autoencoder pretraining task
    train_task = TrainSAE.C(
        token_cache=tokens_task,
        recipe=recipe_with_loader,
        fabric_config=fabric_config,
    ).tag("model", model_source)

    for k, v in cfg_tags.items():
        train_task = train_task.tag(k, str(v))

    if "k" not in cfg_tags and "sae" not in cfg_tags:
        train_task = train_task.tag("k", str(recipe_with_loader.sae.k))
    if "features" not in cfg_tags and "sae" not in cfg_tags:
        train_task = train_task.tag("features", str(recipe_with_loader.sae.features))

    train_task = train_task.submit(launcher=launcher)

    if helper.xp.run_mode == RunMode.NORMAL:
        helper.tensorboard_service.add(train_task, train_task.logpath)
    else:
        logger.debug("Skipping TensorBoard service registration in dry-run mode")

    logger.info(
        f"[SAETraining] Submitted SAE training task: {train_task} (tags: {cfg_tags})"
    )
    return train_task


@learning_experiment()
def run(helper: LearningExperimentHelper, cfg: SAETrainingConfig):
    launcher = find_launcher(cfg.requirements)

    all_configs, all_tags = generate_grid(cfg)
    if not all_configs:
        raise ValueError(
            f"generate_grid returned 0 configurations for {getattr(cfg, 'id', 'sae_training')}. "
            "Please check your grid_search configuration or parameter definitions."
        )

    # Simplify tags keys (e.g., 'recipe.sae.k' -> 'k')
    new_all_tags = []
    for cfg_tags in all_tags:
        simple_tags = {}
        for k, v in cfg_tags.items():
            simple_key = k.split(".")[-1]
            if simple_key in simple_tags:
                simple_tags[k] = v
            else:
                simple_tags[simple_key] = v
        new_all_tags.append(simple_tags)
    all_tags = new_all_tags

    base_config = all_configs[0]
    model_source = base_config.from_experiment or (
        base_config.recipe.model_source
        if isinstance(base_config.recipe, (SAERecipeSpecification, SAERecipeConfig))
        else "train_micev2_ettin150m_l12+4_v3"
    )
    logger.info(f"[SAETraining] Resolving pretrained MICE model: {model_source}")
    model_loader = resolve_trained_model_loader(model_source)

    base_recipe = base_config.get_task_recipe(
        model_source=model_source,
        model_loader=model_loader,
    )

    base_fabric_config = (
        base_config.fabric.get_config()
        if hasattr(base_config, "fabric") and base_config.fabric is not None
        else (
            FabricConfiguration.C(precision=base_config.precision)
            if getattr(base_config, "precision", None)
            else FabricConfiguration.C()
        )
    )
    if getattr(base_config, "precision", None) and (
        base_fabric_config.precision is None or base_fabric_config.precision == "auto"
    ):
        base_fabric_config.precision = base_config.precision

    # Pre-cache dataset offline on login node before job submission
    if isinstance(base_recipe.dataset_source, str):
        from datamaestro import prepare_dataset

        subsets_to_cache = base_recipe.ettin_subsets
        if not subsets_to_cache:
            try:
                from datamaestro.definitions import AbstractDataset

                declared = AbstractDataset.find(base_recipe.dataset_source)
                variants = getattr(declared, "variants", None)
                if variants and hasattr(variants, "axes"):
                    name_axis = variants.axes.get("name")
                    if name_axis and getattr(name_axis, "domain", None):
                        subsets_to_cache = list(name_axis.domain)
            except Exception as e:
                logger.debug(f"[SAETraining] Could not auto-resolve subsets: {e}")

        if subsets_to_cache:
            for sub in subsets_to_cache:
                try:
                    logger.info(
                        f"[SAETraining] Pre-caching dataset offline on login node: {base_recipe.dataset_source}[name={sub},streaming=false]"
                    )
                    prepare_dataset(
                        f"{base_recipe.dataset_source}[name={sub},streaming=false]",
                        download=True,
                    )
                except Exception as e:
                    logger.warning(
                        f"[SAETraining] Could not pre-cache subset '{sub}' on login node: {e}"
                    )
        else:
            try:
                prepare_dataset(
                    f"{base_recipe.dataset_source}[streaming=false]",
                    download=True,
                )
            except Exception as e:
                logger.warning(
                    f"[SAETraining] Could not pre-cache dataset '{base_recipe.dataset_source}' on login node: {e}"
                )

    # 1. Document token extraction and caching task (run once before the loop)
    tokens_task = PrepareSAETokens.C(
        recipe=base_recipe,
        encode_batch_size=base_config.encode_batch_size,
        fabric_config=base_fabric_config,
    ).submit(launcher=launcher)

    # 2. Sparse Autoencoder pretraining tasks loop
    train_tasks = []
    for sub_cfg, cfg_tags in zip(all_configs, all_tags):
        tagspath = "_".join(f"{k}={v}" for k, v in cfg_tags.items()) if cfg_tags else ""
        train_task = run_one_config(
            helper=helper,
            cfg=sub_cfg,
            grid_search_id=tagspath,
            cfg_tags=cfg_tags,
            tokens_task=tokens_task,
            model_loader=model_loader,
            launcher=launcher,
        )
        train_tasks.append(train_task)

    logger.info(
        f"[SAETraining] Submitted {len(train_tasks)} SAE training task(s) across grid."
    )
    return train_tasks if len(train_tasks) > 1 else train_tasks[0]
