"""Configuration definitions for Sparse Autoencoder (SAE) training on pretrained MICE models."""

from typing import Optional
from experimaestro import Config, Param, field
from xpm_torch.module import ModuleLoader
from MICE.modeling.mice_v2.modernbert_xpm import SaeConfig


class SAERecipeConfig(Config):
    """Configuration for token caching and SAE pretraining on top of a pretrained MICE model.

    Adheres to the LightOn SlideOn-SAE pretraining recipe while extracting document
    representations directly from a pretrained MICE cross-encoder's bottom contextualization layers.
    """

    # Embedded SaeConfig (features=32768, k=32, backend="native")
    sae: Param[SaeConfig] = field(
        default_factory=lambda: SaeConfig.C(features=32768, k=32),
        ignore_default=True,
    )
    """Sparse Autoencoder architecture configuration (number of latents, top-k, backend)."""

    # Pretrained MICE model specification
    model_source: Param[str] = field(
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

    epochs: Param[int] = field(default=3, ignore_default=True)
    """Number of training passes over the cached tokens."""

    warmup_ratio: Param[float] = field(default=0.05, ignore_default=True)
    """Fraction of total training steps dedicated to linear warmup."""

    schedule_token_fraction: Param[float] = field(default=0.995, ignore_default=True)
    """Fraction of cached tokens used to compute the cosine decay schedule."""

    bf16: Param[bool] = field(default=True, ignore_default=True)
    """Whether to train using bfloat16 mixed precision on CUDA."""

    seed: Param[int] = field(default=42, ignore_default=True)
    """Random seed for weight initialization and document batch shuffling."""
