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
6. Evaluates the final trained MICE + SAE representation reconstruction quality across a spectrum of Top-k
   latents ($k \\in [8, 16, 32, 64, 128]$) side-by-side with SlideOn-SAE (22 ModernBERT layers) on the same figures,
   saving comparison plots and summary tables (`results.json`, `results.md`) directly into `helper.xp.resultspath`.

Metrics Logged During Pretraining (`TrainSAE`):
----------------------------------------------
Periodically logged to TensorBoard (helper.tensorboard_service) and saved in `metrics.jsonl`:
- `loss/total`: Combined loss L = L_MSE + alpha_aux * L_aux + alpha_balance * L_balance
- `loss/mse`: Reconstruction Mean Squared Error ||x - x_hat||^2
- `loss/aux`: AuxK loss on residual error (x - x_hat) using dead latents (> dead_steps inactive)
- `loss/balance`: Activation entropy regularization preventing latent collapse
- `sae/fvu`: Fraction of Variance Unexplained Var(x - x_hat) / Var(x) (0 = perfect, 1 = predicting mean)
- `sae/dead_latents_pct`: Percentage of dictionary features inactive for > dead_steps
- `sae/sparsity/l0`: Mean number of features with strictly positive activation per token (L_0 <= k)
- `sae/sparsity/k90`, `k95`: Number of latents required to cover 90% and 95% of total activated mass
- `sae/sparsity/effective_dims`: Effective dimensionality exp(entropy) of normalized activations
- `sae/rate_distortion/fvu_k{c}`: Progressive reconstruction FVU using only top c in {1, 2, 4, 8, 16, 32, 64} latents
- `optim/lr`: Current learning rate under linear warmup + cosine decay schedule
- `tokens_seen`: Cumulative token representations processed

Held-out Test Set Validation Metrics (Logged every `val_steps` under `val/`):
- `val/mse`: Reconstruction Mean Squared Error (1/N * sum ||x - x_hat||^2) on held-out test tokens
- `val/loss_mse`: Coordinate-level MSE (comparable to loss/mse) on held-out test tokens
- `val/cos_sim`: Mean Cosine Similarity between original and reconstructed tokens on test set
- `val/effective_dims`: Effective dimensionality exp(entropy) of normalized activations on test set
- `val/fvu`: Fraction of Variance Unexplained on held-out test set (R^2 = 1 - FVU)
- `val/l0`: Mean number of active latents per token on test set
- `val/k90`, `k95`: Number of latents required to cover 90% and 95% of activated mass on test set
- `val/dead_latents_pct`: Percentage of dictionary features inactive on the held-out test set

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
from pathlib import Path
from typing import List, Optional

import attr
from experimaestro import RunMode
from experimaestro.experiments import ConfigurationBase, configuration
from experimaestro.experiments.grid import GridSearch, generate_grid
from experimaestro.launcherfinder import find_launcher
from configuration import LoadFromExperiment
from xpm_torch.configuration import FabricConfiguration
from xpm_torch.experiments.configuration import Fabric
from xpm_torch.experiments.helpers import LearningExperimentHelper, learning_experiment
from xpm_torch.module import ModuleLoader
from xp_utils import add_tensorboard_run

from MICE.modeling.mice_v2.modernbert_xpm import SaeConfig as ModernBertSaeConfig
from MICE.sae.config import SaeConfig, SAERecipeConfig, SAERecipeTaskConfig
from MICE.sae.data import precache_dataset
from MICE.sae.evaluation import (
    EvaluateSAEReconstruction,
    aggregate_grid_evaluation_results,
)
from MICE.sae.tasks import (
    PrepareSAETokens,
    TrainSAE,
)
from training_utils import resolve_trained_model_loader
from xp_utils import setup_logging, build_tagspath

logger = logging.getLogger("mice.sae.experiment")
setup_logging(level=logging.INFO)


# Backward compatibility aliases
SaeSpecification = SaeConfig
SAERecipeSpecification = SAERecipeConfig

__all__ = [
    "SAETrainingConfig",
    "SaeConfig",
    "SAERecipeConfig",
    "train_mice_sae",
    "run_one_config",
    "run",
]


@configuration()
class SAEEvalSpecification:
    """Specification for post-training SAE reconstruction evaluation in experiment YAMLs."""

    enabled: GridSearch[bool] = True
    """Whether to evaluate the final MICE + SAE model after training."""

    dataset: GridSearch[str] = "lightonai/arguana-decontaminated"
    """Evaluation dataset source (HF repo ID, local parquet/jsonl, or Datamaestro collection)."""

    slideon_path: GridSearch[Optional[str]] = "lightonai/SlideOn-SAE"
    """Reference SlideOn-SAE model to evaluate side-by-side on the same figure."""

    n_samples: GridSearch[int] = 100
    """Number of document samples to evaluate (default: 100)."""

    batch_size: GridSearch[int] = 16
    """Batch size for document inference during evaluation."""

    max_length: GridSearch[int] = 256
    """Max sequence length for document tokenization."""

    token_chunk_size: GridSearch[int] = 256
    """Token chunk size for SAE projection/reconstruction to cap peak memory."""

    k_values: List[int] = attr.Factory(lambda: [2, 4, 8, 16, 32, 64, 128])
    """Target Top-k active features to test."""

    requirements: Optional[str] = None
    """Optional launcher requirements for evaluation (if None, inherits training requirements)."""


@configuration()
class SAERequirementsSpecification:
    """Resource launcher requirements for the different stages of the SAE pipeline."""

    preprocessing: GridSearch[str] = (
        "duration=2h & cpu(cores=8, mem=24G) & cuda(mem=30G) * 1"
    )
    """Launcher requirements for token extraction (PrepareSAETokens)."""

    learning: GridSearch[str] = (
        "duration=4h & cpu(cores=8, mem=24G) & cuda(mem=30G) * 1"
    )
    """Launcher requirements for SAE pretraining (TrainSAE)."""

    learner: GridSearch[Optional[str]] = None
    """Optional alias for learning."""

    eval: GridSearch[str] = "duration=1h & cpu(cores=4, mem=16G) & cuda(mem=20G) * 1"
    """Launcher requirements for reconstruction evaluation (EvaluateSAEReconstruction)."""

    evaluation: GridSearch[Optional[str]] = None
    """Optional alias for eval."""


@configuration()
class SAETrainingConfig(ConfigurationBase):
    """Configuration for running the SAE training pipeline via Experimaestro."""

    recipe: SAERecipeConfig = attr.Factory(SAERecipeConfig)
    """SAE recipe specifying dataset, token cap, and optimization parameters."""

    evaluation: SAEEvalSpecification = attr.Factory(SAEEvalSpecification)
    """Configuration for evaluating the final MICE + SAE model reconstruction quality."""

    load_from_experiment: Optional[LoadFromExperiment] = None
    """Configuration for loading from a pre-trained experiment, including optional override_model_params."""

    from_experiment: GridSearch[Optional[str]] = None
    """Deprecated alias for load_from_experiment."""

    requirements: SAERequirementsSpecification = attr.Factory(
        SAERequirementsSpecification
    )
    """Experimaestro launcher requirements for preprocessing, learning, and eval stages."""

    encode_batch_size: GridSearch[int] = 32
    """Batch size for document token extraction through the pretrained MICE bottom layers."""

    fabric: Fabric = attr.Factory(Fabric)
    """Configuration for Fabric device management (precision, accelerator, devices)."""

    precision: GridSearch[Optional[str]] = None
    """Optional top-level precision setting (e.g. 'bf16-mixed')."""

    def get_load_from_experiment_id(self) -> str:
        """Extract the model ID or path from load_from_experiment or from_experiment."""
        if self.load_from_experiment is not None:
            if isinstance(self.load_from_experiment, LoadFromExperiment):
                if self.load_from_experiment.id:
                    return self.load_from_experiment.id
            elif isinstance(self.load_from_experiment, str):
                return self.load_from_experiment
        if self.from_experiment is not None:
            return self.from_experiment
        return "train_micev2_ettin150m_l12+4_v3"

    def get_preprocessing_requirements(self) -> str:
        val = getattr(self.requirements, "preprocessing", "gpu")
        return str(val.value if hasattr(val, "value") else val)

    def get_learning_requirements(self) -> str:
        val = getattr(self.requirements, "learner", None) or getattr(
            self.requirements, "learning", "gpu"
        )
        return str(val.value if hasattr(val, "value") else val)

    def get_eval_requirements(self) -> str:
        if hasattr(self, "evaluation") and getattr(
            self.evaluation, "requirements", None
        ):
            return self.evaluation.requirements
        val = getattr(self.requirements, "evaluation", None) or getattr(
            self.requirements, "eval", "gpu"
        )
        return str(val.value if hasattr(val, "value") else val)

    def get_task_recipe(
        self,
        load_from_experiment: str,
        model_loader: Optional[ModuleLoader] = None,
    ) -> SAERecipeTaskConfig:
        return self.recipe.to_task_config(
            load_from_experiment=load_from_experiment,
            model_loader=model_loader,
        )


def train_mice_sae(
    helper: LearningExperimentHelper,
    recipe: SAERecipeConfig,
    tokens_task: PrepareSAETokens,
    load_from_experiment: str,
    model_loader: Optional[ModuleLoader] = None,
    sae_model_config: Optional[ModernBertSaeConfig] = None,
    fabric_config: Optional[FabricConfiguration] = None,
    launcher=None,
    cfg_tags: Optional[dict] = None,
) -> TrainSAE:
    """Submit a single TrainSAE task configured with given hyperparameters and tags.

    Registers the task to TensorBoard if running in normal mode.
    """
    task_recipe = recipe.to_task_config(
        load_from_experiment=load_from_experiment,
        model_loader=model_loader,
        sae_config=sae_model_config,
    )

    train_task = TrainSAE.C(
        token_cache=tokens_task,
        recipe=task_recipe,
        fabric_config=fabric_config or FabricConfiguration.C(),
    ).tag("model", load_from_experiment)

    if cfg_tags:
        for k, v in cfg_tags.items():
            train_task = train_task.tag(k, str(v))
        if "k" not in cfg_tags and "sae" not in cfg_tags:
            train_task = train_task.tag("k", str(task_recipe.sae.k))
        if "features" not in cfg_tags and "sae" not in cfg_tags:
            train_task = train_task.tag("features", str(task_recipe.sae.features))
    else:
        train_task = train_task.tag("k", str(task_recipe.sae.k)).tag(
            "features", str(task_recipe.sae.features)
        )

    train_task = train_task.submit(launcher=launcher)

    if helper.xp.run_mode == RunMode.NORMAL:
        add_tensorboard_run(helper, train_task, train_task.logpath)
    else:
        logger.debug("Skipping TensorBoard service registration in dry-run mode")

    logger.info(f"[SAETraining] Submitted SAE training task: (tags: {cfg_tags})")
    return train_task


def run_one_config(
    helper: LearningExperimentHelper,
    cfg: SAETrainingConfig,
    grid_search_id: str,
    cfg_tags: dict,
    tokens_task: PrepareSAETokens,
    model_loader: Optional[ModuleLoader],
    launcher,
) -> TrainSAE:
    """Backwards compatibility wrapper calling train_mice_sae."""
    load_from_exp = cfg.get_load_from_experiment_id()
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

    sae_model_config = None
    if cfg.recipe.sae is not None:
        sae_model_config = cfg.recipe.sae.build_sae_config()

    return train_mice_sae(
        helper=helper,
        recipe=cfg.recipe,
        tokens_task=tokens_task,
        load_from_experiment=load_from_exp,
        model_loader=model_loader,
        sae_model_config=sae_model_config,
        fabric_config=fabric_config,
        launcher=launcher,
        cfg_tags=cfg_tags,
    )


@learning_experiment()
def run(helper: LearningExperimentHelper, cfg: SAETrainingConfig):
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
    load_from_exp = base_config.get_load_from_experiment_id()
    logger.info(f"[SAETraining] Resolving pretrained MICE model: {load_from_exp}")
    model_loader = resolve_trained_model_loader(load_from_exp)

    base_recipe = base_config.get_task_recipe(
        load_from_experiment=load_from_exp,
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
    precache_dataset(base_recipe.dataset_source, base_recipe.ettin_subsets)

    # Pre-cache evaluation dataset and SlideOn reference on login node
    if base_config.evaluation.enabled:
        eval_ds = base_config.evaluation.dataset
        if isinstance(eval_ds, str):
            if eval_ds.startswith("cross_encoder.") or eval_ds.startswith("irds."):
                precache_dataset(eval_ds)
            elif not Path(eval_ds).expanduser().exists():
                try:
                    from huggingface_hub import hf_hub_download

                    for fn in [
                        "corpus.parquet",
                        "data/corpus.parquet",
                        "corpus/corpus.parquet",
                    ]:
                        try:
                            hf_hub_download(
                                repo_id=eval_ds, filename=fn, repo_type="dataset"
                            )
                            break
                        except Exception:
                            continue
                except Exception as e:
                    logger.warning(
                        f"[SAETraining] Could not pre-download evaluation dataset '{eval_ds}': {e}"
                    )

        slideon_ref = base_config.evaluation.slideon_path
        if slideon_ref and not Path(slideon_ref).expanduser().exists():
            try:
                from huggingface_hub import snapshot_download

                snapshot_download(repo_id=slideon_ref)
            except Exception as e:
                logger.warning(
                    f"[SAETraining] Could not pre-download SlideOn reference '{slideon_ref}': {e}"
                )

    # Resolve results path if in normal run mode
    results_path = None
    if helper.xp.run_mode == RunMode.NORMAL:
        try:
            results_path = helper.xp.resultspath
            results_path.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            logger.warning(f"[SAETraining] Could not access helper.xp.resultspath: {e}")

    # 1. Document token extraction and caching task (run once before the loop)
    prep_launcher = find_launcher(base_config.get_preprocessing_requirements())
    tokens_task = PrepareSAETokens.from_recipe(
        recipe=base_config.recipe,
        load_from_experiment=load_from_exp,
        model_loader=model_loader,
        encode_batch_size=base_config.encode_batch_size,
        fabric_config=base_fabric_config,
    ).submit(launcher=prep_launcher)

    # 2. Sparse Autoencoder pretraining and reconstruction evaluation tasks loop
    train_tasks = []
    eval_tasks = []
    eval_tasks_with_tags = []
    for sub_cfg, cfg_tags in zip(all_configs, all_tags):
        tagspath = build_tagspath(cfg_tags)
        learning_launcher = find_launcher(sub_cfg.get_learning_requirements())
        train_task = run_one_config(
            helper=helper,
            cfg=sub_cfg,
            grid_search_id=tagspath,
            cfg_tags=cfg_tags,
            tokens_task=tokens_task,
            model_loader=model_loader,
            launcher=learning_launcher,
        )
        train_tasks.append(train_task)

        if sub_cfg.evaluation.enabled:
            eval_launcher = find_launcher(sub_cfg.get_eval_requirements())
            eval_results_dir = (
                (results_path / tagspath)
                if (results_path and tagspath)
                else results_path
            )

            recipe_with_loader = sub_cfg.get_task_recipe(
                load_from_experiment=load_from_exp,
                model_loader=model_loader,
            )

            eval_task = EvaluateSAEReconstruction.C(
                train_task=train_task,
                recipe=recipe_with_loader,
                dataset=sub_cfg.evaluation.dataset,
                slideon_path=sub_cfg.evaluation.slideon_path,
                n_samples=sub_cfg.evaluation.n_samples,
                k_values=sub_cfg.evaluation.k_values,
                batch_size=sub_cfg.evaluation.batch_size,
                max_length=sub_cfg.evaluation.max_length,
                token_chunk_size=sub_cfg.evaluation.token_chunk_size,
                fabric_config=train_task.fabric_config,
                results_dir=eval_results_dir,
            ).tag("model", load_from_exp)

            for k, v in cfg_tags.items():
                eval_task = eval_task.tag(k, str(v))
            if "k" not in cfg_tags and "sae" not in cfg_tags:
                eval_task = eval_task.tag("k", str(recipe_with_loader.sae.k))
            if "features" not in cfg_tags and "sae" not in cfg_tags:
                eval_task = eval_task.tag(
                    "features", str(recipe_with_loader.sae.features)
                )

            eval_task = eval_task.submit(launcher=eval_launcher)
            eval_tasks.append(eval_task)
            eval_tasks_with_tags.append((eval_task, cfg_tags))

            if helper.xp.run_mode == RunMode.NORMAL:
                add_tensorboard_run(helper, eval_task, eval_task.logpath)

            logger.info(
                f"[SAETraining] Submitted SAE evaluation task: (tags: {cfg_tags})"
            )

    logger.info(
        f"[SAETraining] Submitted {len(train_tasks)} SAE training task(s) and "
        f"{len(eval_tasks)} evaluation task(s) across grid."
    )

    # 3. Aggregate evaluation results in the main process when running in NORMAL mode
    if eval_tasks and helper.xp.run_mode == RunMode.NORMAL:
        logger.info(
            "[SAETraining] Waiting for training and evaluation tasks to finish..."
        )
        helper.xp.wait()
        if results_path:
            df = aggregate_grid_evaluation_results(
                eval_tasks_with_tags=eval_tasks_with_tags,
                results_dir=results_path,
            )
            if df is not None and not df.empty:
                print(
                    f"\n[SAETraining] Grid Evaluation Summary:\n{df.to_string(index=False)}\n"
                )

    if eval_tasks:
        return eval_tasks if len(eval_tasks) > 1 else eval_tasks[0]

    return train_tasks if len(train_tasks) > 1 else train_tasks[0]
