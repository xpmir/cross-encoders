"""Configuration definitions for Sparse Autoencoder (SAE) training on pretrained MICE models."""

from typing import List, Optional
import attr
from experimaestro import Config, Param, field
from experimaestro.experiments import configuration
from experimaestro.experiments.grid import GridSearch
from xpm_torch.module import ModuleLoader
from MICE.modeling.mice_v2.modernbert_xpm import SaeConfig as ModernBertSaeConfig


def default_hierarchical_cutoffs(k: int, binary: bool = False) -> List[int]:
    """Return default power-of-two cutoffs.

    For binary SAEs (which operate at smaller k e.g. 2..16), powers of 2 start at 2.
    For standard SAEs, powers of 2 start at 4 up to k.
    """
    candidates = [2, 4, 8, 16, 32, 64, 128] if binary else [4, 8, 16, 32, 64, 128]
    return sorted(set([c for c in candidates if c <= k] + [k]))


class SAERecipeTaskConfig(Config):
    """Task-level Experimaestro Config with Param attributes for TrainSAE / PrepareSAETokens.

    Hyperparameters and pretraining recipe are credited to and adapted from LightOn's
    SlideOn-SAE (https://github.com/lightonai/slideon-mslideon).
    Extracts document representations directly from a pretrained MICE cross-encoder's
    bottom contextualization layers.
    """

    # Embedded SaeConfig (features=32768, k=32, backend="native")
    sae: Param[ModernBertSaeConfig] = field(
        default_factory=lambda: ModernBertSaeConfig.C(features=32768, k=32),
        ignore_default=True,
    )
    """Sparse Autoencoder architecture configuration (number of latents, top-k, backend)."""

    # Pretrained MICE model specification
    load_from_experiment: Param[str] = field(
        default="train_micev2_ettin150m_l12+4_v3",
        ignore_default=True,
    )
    """Experiment ID, local checkpoint directory, or Hugging Face Hub repo of the pretrained MICE model."""

    model_loader: Param[Optional[ModuleLoader]] = field(
        default=None, ignore_default=True
    )
    """Optional explicit Experimaestro ModuleLoader dependency for DAG chaining."""

    # Dataset and token extraction cap
    dataset_source: Param[str] = field(
        default="cross_encoder.ettin_reranker_v1_data", ignore_default=True
    )
    """Datamaestro collection identifier for document text streaming."""

    ettin_subsets: Param[Optional[list[str]]] = field(default=None, ignore_default=True)
    """Optional list of subset names (e.g. ['msmarco_passages']) to restrict extraction."""

    max_cached_tokens: Param[int] = field(default=10_000_000, ignore_default=True)
    """Strict upper bound on cached tokens (~15 GB for d=768 in FP16, ~10 GB for d=512)."""

    max_doc_length: Param[int] = field(default=512, ignore_default=True)
    """Maximum sequence length when tokenizing documents."""

    # AuxK dead latent recovery (LightOn defaults)
    aux_k: Param[int] = field(default=1024, ignore_default=True)
    """Number of dead latents to activate for residual error reconstruction."""

    aux_coef: Param[float] = field(default=0.0625, ignore_default=True)
    """Weight coefficient for auxiliary reconstruction loss."""

    dead_steps: Param[int] = field(default=2500, ignore_default=True)
    """Number of steps without firing before a latent is declared dead."""

    balance_weight: Param[float] = field(default=0.0, ignore_default=True)
    """Weight coefficient for latent activation balance loss (default: 0.0)."""

    balance_temperature: Param[float] = field(default=1.0, ignore_default=True)
    """Softmax temperature for latent activation balance loss."""

    # Optimization
    batch_size: Param[int] = field(default=4096, ignore_default=True)
    """Global token batch size."""

    buffer_tokens: Param[int] = field(default=1_000_000, ignore_default=True)
    """Number of tokens held in RAM buffer for chunk shuffling."""

    lr: Param[float] = field(default=3e-4, ignore_default=True)
    """Peak learning rate for AdamW optimizer."""

    weight_decay: Param[float] = field(default=0.0, ignore_default=True)
    """AdamW weight decay."""

    adam_beta1: Param[float] = field(default=0.9, ignore_default=True)
    """AdamW beta1."""

    adam_beta2: Param[float] = field(default=0.999, ignore_default=True)
    """AdamW beta2."""

    adam_epsilon: Param[float] = field(default=1e-8, ignore_default=True)
    """AdamW numerical stability epsilon."""

    epochs: Param[int] = field(default=20, ignore_default=True)
    """Number of training passes over the cached tokens."""

    warmup_ratio: Param[float] = field(default=0.05, ignore_default=True)
    """Fraction of total training steps dedicated to linear warmup."""

    schedule_token_fraction: Param[float] = field(default=0.995, ignore_default=True)
    """Fraction of cached tokens used to compute the cosine decay schedule."""

    seed: Param[int] = field(default=42, ignore_default=True)
    """Random seed for weight initialization and document batch shuffling."""

    # Validation on held-out test tokens
    val_tokens: Param[int] = field(default=50_000, ignore_default=True)
    """Number of tokens held out from the cached tokens for validation during training."""

    val_ratio: Param[Optional[float]] = field(default=None, ignore_default=True)
    """Optional fraction of total cached tokens to hold out for validation (overrides val_tokens)."""

    val_steps: Param[int] = field(default=500, ignore_default=True)
    """Step interval for running validation on held-out tokens (0 to disable)."""

    val_batch_size: Param[int] = field(default=4096, ignore_default=True)
    """Batch size for validation inference."""

    val_strategy: Param[str] = field(default="tail", ignore_default=True)
    """Splitting strategy for validation tokens ('tail' for document-level holdout or 'random')."""

    # Binary SAE and progressive annealing options
    k_schedule: Param[Optional[str]] = field(default=None, ignore_default=True)
    """Optional k-annealing schedule during training (e.g., '0.0:16,0.1:8,0.2:4')."""

    scale_coef: Param[float] = field(default=1e-3, ignore_default=True)
    """Weight coefficient for decoder atom mean squared norm regularizer."""

    tau_init: Param[float] = field(default=10.0, ignore_default=True)
    """Initial encoder temperature scale for binary SAE."""

    tau_max: Param[float] = field(default=20.0, ignore_default=True)
    """Maximum upper clamp on encoder temperature scale to avoid sigmoid saturation."""

    clamp_b_enc: Param[float] = field(default=2.0, ignore_default=True)
    """Maximum absolute bound for encoder bias clamp [-clamp_b_enc, clamp_b_enc]."""

    detached_norm_ste: Param[bool] = field(default=False, ignore_default=True)
    """Whether to use detached reconstruction norm in the binary gate STE path."""

    # Hierarchical (Matryoshka) reconstruction loss
    hierarchical: Param[bool] = field(default=False, ignore_default=True)
    """Whether to compute hierarchical reconstruction loss over nested top-k prefixes."""

    hierarchical_cutoffs: Param[Optional[List[int]]] = field(
        default=None, ignore_default=True
    )
    """Prefix cutoffs for hierarchical loss (defaults to powers of 2 from 4 up to k when hierarchical=True)."""

    hierarchical_mode: Param[str] = field(default="mean", ignore_default=True)
    """Aggregation mode for hierarchical prefix MSE losses ('mean' or 'sum')."""

    hierarchical_weights: Param[Optional[List[float]]] = field(
        default=None, ignore_default=True
    )
    """Optional explicit weights aligned with hierarchical_cutoffs (overrides hierarchical_mode)."""


@configuration()
class SAERecipeConfig:
    """Configuration for token caching and SAE pretraining in experiment YAMLs.

    Hyperparameters and pretraining recipe are credited to and adapted from LightOn's
    SlideOn-SAE (https://github.com/lightonai/slideon-mslideon).
    """

    model_loader: Optional[ModuleLoader] = None

    dataset_source: GridSearch[str] = "cross_encoder.ettin_reranker_v1_data"
    ettin_subsets: GridSearch[Optional[List[str]]] = None
    max_cached_tokens: GridSearch[int] = 10_000_000
    max_doc_length: GridSearch[int] = 512

    # AuxK dead latent recovery (LightOn defaults)
    aux_k: GridSearch[int] = 1024
    aux_coef: GridSearch[float] = 0.0625
    dead_steps: GridSearch[int] = 2500
    balance_weight: GridSearch[float] = 0.0
    balance_temperature: GridSearch[float] = 1.0

    # Optimization
    batch_size: GridSearch[int] = 4096
    buffer_tokens: GridSearch[int] = 1_000_000
    lr: GridSearch[float] = 3e-4
    weight_decay: GridSearch[float] = 0.0
    adam_beta1: GridSearch[float] = 0.9
    adam_beta2: GridSearch[float] = 0.999
    adam_epsilon: GridSearch[float] = 1e-8
    epochs: GridSearch[int] = 20
    warmup_ratio: GridSearch[float] = 0.05
    schedule_token_fraction: GridSearch[float] = 0.995
    seed: GridSearch[int] = 42

    # Validation on held-out test tokens
    val_tokens: GridSearch[int] = 50_000
    val_ratio: GridSearch[Optional[float]] = None
    val_steps: GridSearch[int] = 500
    val_batch_size: GridSearch[int] = 4096
    val_strategy: GridSearch[str] = "tail"

    # Binary SAE and progressive annealing options
    k_schedule: GridSearch[Optional[str]] = None
    scale_coef: GridSearch[float] = 1e-3
    tau_init: GridSearch[float] = 10.0
    tau_max: GridSearch[float] = 20.0
    clamp_b_enc: GridSearch[float] = 2.0
    detached_norm_ste: GridSearch[bool] = False

    # Hierarchical (Matryoshka) reconstruction loss
    hierarchical: GridSearch[bool] = False
    hierarchical_cutoffs: GridSearch[Optional[List[int]]] = None
    hierarchical_mode: GridSearch[str] = "mean"
    hierarchical_weights: GridSearch[Optional[List[float]]] = None

    sae: Optional["SaeConfig"] = None
    """Optional embedded SaeConfig (used when defined inside recipe in standalone SAE experiments)."""

    def to_task_config(
        self,
        load_from_experiment: str,
        model_loader: Optional[ModuleLoader] = None,
        sae_config: Optional[ModernBertSaeConfig] = None,
    ) -> SAERecipeTaskConfig:
        """Convert to task-level SAERecipeTaskConfig for Experimaestro tasks."""
        final_sae = sae_config
        if final_sae is None and self.sae is not None:
            final_sae = self.sae.build_sae_config()

        resolved_sae = final_sae or ModernBertSaeConfig.C(features=32768, k=32)
        resolved_cutoffs = self.hierarchical_cutoffs
        if self.hierarchical and resolved_cutoffs is None:
            k_val = resolved_sae.k if resolved_sae.k is not None else 32
            is_bin = getattr(resolved_sae, "binary", False)
            resolved_cutoffs = default_hierarchical_cutoffs(k_val, binary=is_bin)

        return SAERecipeTaskConfig.C(
            sae=resolved_sae,
            load_from_experiment=load_from_experiment,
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
            buffer_tokens=self.buffer_tokens,
            lr=self.lr,
            weight_decay=self.weight_decay,
            adam_beta1=self.adam_beta1,
            adam_beta2=self.adam_beta2,
            adam_epsilon=self.adam_epsilon,
            epochs=self.epochs,
            warmup_ratio=self.warmup_ratio,
            schedule_token_fraction=self.schedule_token_fraction,
            seed=self.seed,
            val_tokens=self.val_tokens,
            val_ratio=self.val_ratio,
            val_steps=self.val_steps,
            val_batch_size=self.val_batch_size,
            val_strategy=self.val_strategy,
            k_schedule=self.k_schedule,
            scale_coef=self.scale_coef,
            tau_init=self.tau_init,
            tau_max=self.tau_max,
            clamp_b_enc=self.clamp_b_enc,
            detached_norm_ste=self.detached_norm_ste,
            hierarchical=self.hierarchical,
            hierarchical_cutoffs=resolved_cutoffs,
            hierarchical_mode=self.hierarchical_mode,
            hierarchical_weights=self.hierarchical_weights,
        )

    @classmethod
    def C(cls, **kwargs) -> SAERecipeTaskConfig:
        """Convenience factory returning a task-level SAERecipeTaskConfig."""
        return SAERecipeTaskConfig.C(**kwargs)


@configuration()
class SaeConfig:
    """Unified configuration for document Sparse Autoencoder (SAE) bottleneck."""

    features: GridSearch[int] = 32768
    """Number of dictionary features (M)."""

    k: GridSearch[int] = 32
    """Top-k active features per document token."""

    backend: GridSearch[str] = "native"
    """Decoder backend: 'native' (EmbeddingBag) or 'sparsify' (Triton)."""

    train: GridSearch[bool] = True
    """Whether to train the SAE before fine-tuning or evaluation."""

    normalize_reconstruction: GridSearch[bool] = False
    """Whether to L2-normalize document representations after SAE reconstruction."""

    binary: GridSearch[bool] = False
    """Whether to use discrete binary activations (g_i = 1.0) in SAE bottleneck."""

    recipe: SAERecipeConfig = attr.Factory(SAERecipeConfig)
    """Hyperparameters for SAE pretraining (LightOn SlideOn defaults)."""

    requirements: Optional[str] = None
    """Optional launcher requirements for TrainSAE (defaults to learner requirements)."""

    def build_sae_config(self) -> ModernBertSaeConfig:
        """Build model-level SaeConfig for ModernBertMiceScorer."""
        return ModernBertSaeConfig.C(
            features=self.features,
            k=self.k,
            backend=self.backend,
            normalize_reconstruction=self.normalize_reconstruction,
            binary=self.binary,
        )


# Resolve forward references in SAERecipeConfig now that SaeConfig is fully defined
attr.resolve_types(SAERecipeConfig, globalns=globals(), localns=locals())
