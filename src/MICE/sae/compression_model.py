"""Analytical & empirical bit-cost engine for SAE feature compression tradeoffs.

Loads verified `sae-codes` benchmark anchors and model quality points from YAML
(`configs/sae_compression_benchmarks.yaml`) and computes exact bit-budget
breakdowns across modeling variants (Unordered BAE, Rank-Weighted BAE, RQ-BAE,
Adaptive L0 BAE, Continuous SAE) and compression schemes (Fixed, Raw+Golomb,
Step 1 Freq+pi2, Step 2 Per-Word+gamma).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

logger = logging.getLogger(__name__)

CodecScheme = Literal[
    "fixed_uint16",
    "raw_golomb",
    "step1_freq_pi2",
    "step2_per_word_gamma",
]

ALL_SCHEMES: tuple[CodecScheme, ...] = (
    "fixed_uint16",
    "raw_golomb",
    "step1_freq_pi2",
    "step2_per_word_gamma",
)

VariantType = Literal[
    "unordered_bae",
    "rank_weighted_bae",
    "rq_bae",
    "adaptive_l0_bae",
    "continuous_sae",
]

ALL_VARIANTS: tuple[VariantType, ...] = (
    "unordered_bae",
    "rank_weighted_bae",
    "rq_bae",
    "adaptive_l0_bae",
    "continuous_sae",
)

TokenIdMode = Literal[
    "standalone",          # Charge token ID only when required by decoder (Step 2)
    "always_store",        # Charge token ID for all schemes (PDF comparison mode)
    "decoder_has_text",    # 0 bits for token ID everywhere (text already available)
]


@dataclass(frozen=True)
class ReferenceCodec:
    """Empirical `sae-codes` anchor bitrates at `ref_k` on Quora."""

    ref_k: int
    vocab_features: int
    fixed_feature_bits: float
    raw_golomb_feature_bits: float
    step1_freq_pi2_feature_bits: float
    step2_per_word_gamma_feature_bits: float
    token_id_fixed_bits: float
    token_id_pi2_bits: float

    def __post_init__(self) -> None:
        if self.ref_k < 1:
            raise ValueError(f"ref_k must be >= 1, got {self.ref_k}")
        if self.vocab_features <= self.ref_k:
            raise ValueError(
                f"vocab_features ({self.vocab_features}) must exceed ref_k ({self.ref_k})"
            )


@dataclass(frozen=True)
class DatasetAnchor:
    """Cross-dataset BEIR `sae-codes` anchor (k=8, features + token ID + tables)."""

    name: str
    tokens: int
    start_bits: float
    final_bits: float

    def __post_init__(self) -> None:
        if self.tokens <= 0:
            raise ValueError(f"Dataset {self.name}: tokens must be > 0, got {self.tokens}")
        if self.final_bits <= 0 or self.start_bits <= 0:
            raise ValueError(
                f"Dataset {self.name}: bit costs must be > 0 "
                f"(start={self.start_bits}, final={self.final_bits})"
            )

    @property
    def gain(self) -> float:
        return self.start_bits / self.final_bits


@dataclass(frozen=True)
class ModelEntry:
    """A measured or projected SAE model point for Pareto analysis."""

    id: str
    name: str
    variant: VariantType
    k: float
    status: Literal["measured", "projected"]
    ndcg10: float
    base_ndcg10: float | None = None
    delta_ndcg10: float = 0.0
    n_stages: int = 1
    mag_bits: int = 0
    length_header_bits: float = 0.0
    use_rank_weights: bool = False
    pruning_sparsity: float | None = None
    measured_feature_bits: dict[CodecScheme, float] = field(default_factory=dict)
    notes: str = ""

    def __post_init__(self) -> None:
        if self.variant not in ALL_VARIANTS:
            raise ValueError(f"Model {self.id}: unknown variant '{self.variant}'")
        if self.k < 1.0:
            raise ValueError(f"Model {self.id}: k must be >= 1, got {self.k}")
        if self.variant == "rq_bae":
            k_int = int(round(self.k))
            if not math.isclose(self.k, k_int) or self.n_stages < 1 or k_int % self.n_stages != 0:
                raise ValueError(
                    f"Model {self.id}: n_stages ({self.n_stages}) must be >= 1 "
                    f"and divide integer k ({self.k})"
                )
        if self.variant == "continuous_sae" and self.mag_bits <= 0:
            raise ValueError(
                f"Model {self.id}: continuous_sae requires mag_bits > 0, got {self.mag_bits}"
            )
        if self.length_header_bits < 0:
            raise ValueError(
                f"Model {self.id}: length_header_bits must be >= 0, got {self.length_header_bits}"
            )
        if self.pruning_sparsity is not None and not (0.0 <= self.pruning_sparsity < 1.0):
            raise ValueError(
                f"Model {self.id}: pruning_sparsity must be in [0, 1) or None, "
                f"got {self.pruning_sparsity}"
            )
        for scheme in self.measured_feature_bits:
            if scheme not in ALL_SCHEMES:
                raise ValueError(
                    f"Model {self.id}: unknown scheme '{scheme}' in measured_feature_bits"
                )


@dataclass(frozen=True)
class UncompressedBaseline:
    name: str
    ndcg10: float
    bits_per_kept_token: float


@dataclass(frozen=True)
class PlaidReferenceEntry:
    """A PLAID multi-vector reference model (e.g., LateOn 4-bit) for storage comparison."""

    id: str
    name: str
    dim: int
    n_bits: int
    ndcg10: float
    pruning_sparsity: float | None = 0.0
    max_doc_len: int | None = None
    compress_only: bool = False
    centroid_dtype_bits: int = 16
    status: Literal["measured", "projected"] = "measured"
    notes: str = ""

    def __post_init__(self) -> None:
        if self.dim < 1:
            raise ValueError(f"PLAID ref {self.id}: dim must be >= 1, got {self.dim}")
        if self.n_bits < 1:
            raise ValueError(f"PLAID ref {self.id}: n_bits must be >= 1, got {self.n_bits}")
        if self.centroid_dtype_bits < 8:
            raise ValueError(
                f"PLAID ref {self.id}: centroid_dtype_bits must be >= 8, "
                f"got {self.centroid_dtype_bits}"
            )
        if self.pruning_sparsity is not None and not (0.0 <= self.pruning_sparsity < 1.0):
            raise ValueError(
                f"PLAID ref {self.id}: pruning_sparsity must be in [0, 1) or None, "
                f"got {self.pruning_sparsity}"
            )
        if self.max_doc_len is not None and self.max_doc_len < 1:
            raise ValueError(
                f"PLAID ref {self.id}: max_doc_len must be >= 1 or None, got {self.max_doc_len}"
            )
        if self.status not in ("measured", "projected"):
            raise ValueError(
                f"PLAID ref {self.id}: status must be 'measured' or 'projected', got {self.status}"
            )


@dataclass(frozen=True)
class BenchmarkConfig:
    """Complete parsed YAML configuration for SAE compression tradeoff analysis."""

    pruning_sparsity: float
    avg_doc_len: int
    perm_entropy_factor: float
    default_dataset: str
    raw_text_bytes_per_orig_token: float
    compressed_text_bytes_per_orig_token: float
    uncompressed_baseline: UncompressedBaseline
    reference_codec: ReferenceCodec
    beir_datasets: tuple[DatasetAnchor, ...]
    models: tuple[ModelEntry, ...]
    plaid_references: tuple[PlaidReferenceEntry, ...] = ()

    def __post_init__(self) -> None:
        if not (0.0 <= self.pruning_sparsity < 1.0):
            raise ValueError(
                f"pruning_sparsity must be in [0, 1), got {self.pruning_sparsity}"
            )
        if self.avg_doc_len <= 0:
            raise ValueError(f"avg_doc_len must be > 0, got {self.avg_doc_len}")
        if not (0.0 <= self.perm_entropy_factor <= 1.0):
            raise ValueError(
                f"perm_entropy_factor must be in [0, 1], got {self.perm_entropy_factor}"
            )
        if self.raw_text_bytes_per_orig_token <= 0 or self.compressed_text_bytes_per_orig_token <= 0:
            raise ValueError("raw/compressed text bytes per original token must be > 0")
        dataset_names = {d.name for d in self.beir_datasets}
        if self.default_dataset not in dataset_names:
            raise ValueError(
                f"default_dataset '{self.default_dataset}' not found in beir_datasets: "
                f"{sorted(dataset_names)}"
            )

    def raw_text_bits_per_kept_token(self, pruning_sparsity: float | None = None) -> float:
        """Equivalent bits per kept token for storing raw UTF-8 text of all original tokens."""
        sp = self.pruning_sparsity if pruning_sparsity is None else pruning_sparsity
        return (self.raw_text_bytes_per_orig_token * 8.0) / (1.0 - sp)

    def compressed_text_bits_per_kept_token(self, pruning_sparsity: float | None = None) -> float:
        """Equivalent bits per kept token for storing zstd/gzip-compressed document text."""
        sp = self.pruning_sparsity if pruning_sparsity is None else pruning_sparsity
        return (self.compressed_text_bytes_per_orig_token * 8.0) / (1.0 - sp)

    def get_dataset(self, name: str) -> DatasetAnchor:
        for d in self.beir_datasets:
            if d.name == name:
                return d
        raise ValueError(f"Unknown dataset '{name}'. Available: {[d.name for d in self.beir_datasets]}")


@dataclass(frozen=True)
class BitCostBreakdown:
    """Decomposed bit cost per kept token for one (model, scheme, dataset) point."""

    model_id: str
    scheme: CodecScheme
    dataset: str
    feature_id_bits: float
    ordering_bits: float
    length_header_bits: float
    magnitude_bits: float
    token_id_bits: float
    table_amortization_bits: float
    source: Literal["measured", "modeled"]
    pruning_sparsity: float | None = None

    @property
    def total_bits_per_kept_token(self) -> float:
        return (
            self.feature_id_bits
            + self.ordering_bits
            + self.length_header_bits
            + self.magnitude_bits
            + self.token_id_bits
            + self.table_amortization_bits
        )

    def equiv_bits_per_kept_token(self, global_pruning_sparsity: float) -> float:
        """Equivalent bits per kept token at `global_pruning_sparsity` when model pruning differs."""
        if not (0.0 <= global_pruning_sparsity < 1.0):
            raise ValueError(
                f"global_pruning_sparsity must be in [0, 1), got {global_pruning_sparsity}"
            )
        eff_sp = global_pruning_sparsity if self.pruning_sparsity is None else self.pruning_sparsity
        return self.total_bits_per_kept_token * (1.0 - eff_sp) / (1.0 - global_pruning_sparsity)

    def bytes_per_orig_token(self, pruning_sparsity: float) -> float:
        if not (0.0 <= pruning_sparsity < 1.0):
            raise ValueError(f"pruning_sparsity must be in [0, 1), got {pruning_sparsity}")
        return (1.0 - pruning_sparsity) * self.total_bits_per_kept_token / 8.0

    def gb_per_1m_docs(self, pruning_sparsity: float, avg_doc_len: int) -> float:
        if avg_doc_len <= 0:
            raise ValueError(f"avg_doc_len must be > 0, got {avg_doc_len}")
        total_bytes = self.bytes_per_orig_token(pruning_sparsity) * avg_doc_len * 1_000_000
        return total_bytes / (1024**3)


@dataclass(frozen=True)
class PlaidBitCostBreakdown:
    """Decomposed theoretical PLAID bit cost per indexed token and normalized storage units."""

    model_id: str
    dataset: str
    dim: int
    n_bits: int
    num_centroids: int
    residual_bits: float
    centroid_id_bits: float
    codebook_bits: float
    ivf_bits: float
    pruning_sparsity: float
    avg_doc_len: int
    effective_doc_len: int

    @property
    def total_bits_per_indexed_token(self) -> float:
        return (
            self.residual_bits
            + self.centroid_id_bits
            + self.codebook_bits
            + self.ivf_bits
        )

    @property
    def bytes_per_doc(self) -> float:
        return (
            (1.0 - self.pruning_sparsity)
            * self.total_bits_per_indexed_token
            * self.effective_doc_len
            / 8.0
        )

    @property
    def bytes_per_orig_token(self) -> float:
        return self.bytes_per_doc / self.avg_doc_len

    @property
    def gb_per_1m_docs(self) -> float:
        return (self.bytes_per_doc * 1_000_000) / (1024**3)

    def equiv_bits_per_kept_token(self, global_pruning_sparsity: float) -> float:
        """Equivalent bits per kept MICE token so PLAID is comparable on the bits/kept-tok axis."""
        if not (0.0 <= global_pruning_sparsity < 1.0):
            raise ValueError(
                f"global_pruning_sparsity must be in [0, 1), got {global_pruning_sparsity}"
            )
        return (self.bytes_per_orig_token * 8.0) / (1.0 - global_pruning_sparsity)


def compute_plaid_num_centroids(total_indexed_tokens: int) -> int:
    """ColBERTv2 / Fast-PLAID K-means partition count: 2^floor(log2(16 * sqrt(N_tok)))."""
    if total_indexed_tokens < 1:
        raise ValueError(f"total_indexed_tokens must be >= 1, got {total_indexed_tokens}")
    raw_partitions = int(2 ** math.floor(math.log2(16.0 * math.sqrt(total_indexed_tokens))))
    return max(1, min(raw_partitions, total_indexed_tokens))


def compute_plaid_bit_cost(
    ref: PlaidReferenceEntry,
    config: BenchmarkConfig,
    dataset_name: str | None = None,
    pruning_sparsity: float | None = None,
    avg_doc_len: int | None = None,
) -> PlaidBitCostBreakdown:
    """Compute theoretical PLAID storage cost per indexed token and normalized corpus units."""
    ds_name = dataset_name or config.default_dataset
    dataset = config.get_dataset(ds_name)
    global_sp = config.pruning_sparsity if pruning_sparsity is None else pruning_sparsity
    if not (0.0 <= global_sp < 1.0):
        raise ValueError(f"pruning_sparsity must be in [0, 1), got {global_sp}")

    eff_sp = global_sp if ref.pruning_sparsity is None else ref.pruning_sparsity
    doc_len = config.avg_doc_len if avg_doc_len is None else avg_doc_len
    if doc_len <= 0:
        raise ValueError(f"avg_doc_len must be > 0, got {doc_len}")
    eff_doc_len = min(doc_len, ref.max_doc_len) if ref.max_doc_len is not None else doc_len

    # Scale dataset token count (recorded at config.pruning_sparsity) to this PLAID model's sparsity.
    indexed_tokens = max(
        1,
        round(dataset.tokens * (1.0 - eff_sp) / (1.0 - config.pruning_sparsity)),
    )
    num_centroids = compute_plaid_num_centroids(indexed_tokens)

    residual_bits = float(ref.dim * ref.n_bits)
    centroid_id_bits = math.log2(num_centroids) if num_centroids > 1 else 0.0
    bucket_meta_bits = (2 * (2**ref.n_bits) - 1) * 16
    codebook_bits = (
        num_centroids * ref.dim * ref.centroid_dtype_bits + bucket_meta_bits
    ) / indexed_tokens

    if ref.compress_only:
        ivf_bits = 0.0
    else:
        indexed_toks_per_doc = max(1.0, (1.0 - eff_sp) * eff_doc_len)
        num_docs = max(1.0, indexed_tokens / indexed_toks_per_doc)
        gap_bits_per_posting = max(
            1.0,
            math.log2(max(1.0, (num_centroids * num_docs) / indexed_tokens)) + 2.0,
        )
        doclens_bits = 32.0 / indexed_toks_per_doc
        ivf_lengths_bits = (32.0 * num_centroids) / indexed_tokens
        ivf_bits = gap_bits_per_posting + doclens_bits + ivf_lengths_bits

    return PlaidBitCostBreakdown(
        model_id=ref.id,
        dataset=ds_name,
        dim=ref.dim,
        n_bits=ref.n_bits,
        num_centroids=num_centroids,
        residual_bits=residual_bits,
        centroid_id_bits=centroid_id_bits,
        codebook_bits=codebook_bits,
        ivf_bits=ivf_bits,
        pruning_sparsity=eff_sp,
        avg_doc_len=doc_len,
        effective_doc_len=eff_doc_len,
    )


def log2_comb(n: float, k: float) -> float:
    """Exact log2(C(n, k)) using lgamma (supports fractional avg_k)."""
    if k < 0 or k > n:
        raise ValueError(f"Invalid binomial parameters n={n}, k={k}")
    return (math.lgamma(n + 1.0) - math.lgamma(k + 1.0) - math.lgamma(n - k + 1.0)) / math.log(2.0)


def log2_factorial(k: float) -> float:
    """Exact log2(k!) using lgamma."""
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    return math.lgamma(k + 1.0) / math.log(2.0)


def compute_ordering_bits(
    variant: VariantType,
    k: float,
    n_stages: int = 1,
    perm_entropy_factor: float = 1.0,
    use_rank_weights: bool = False,
) -> float:
    """Extra bits/token required when atom order cannot be discarded by sorting.

    - `unordered_bae`, `continuous_sae`: 0.0 (full set sorting)
    - `rank_weighted_bae`: perm_entropy_factor * log2(k!)
    - `rq_bae`: perm_entropy_factor * log2(k! / ((k/S)!)^S)
      (reduces to 0.0 when S=1 and log2(k!) when S=k)
    - `adaptive_l0_bae`:
      - `use_rank_weights=True`: perm_entropy_factor * log2(k!)
      - `use_rank_weights=False, n_stages > 1`: perm_entropy_factor * (log2(k!) - S * log2((k/S)!))
      - `use_rank_weights=False, n_stages == 1`: 0.0
    """
    if not (0.0 <= perm_entropy_factor <= 1.0):
        raise ValueError(f"perm_entropy_factor must be in [0, 1], got {perm_entropy_factor}")
    if variant in ("unordered_bae", "continuous_sae"):
        return 0.0
    if variant == "rank_weighted_bae":
        return perm_entropy_factor * log2_factorial(k)
    if variant == "rq_bae":
        k_int = int(round(k))
        if not math.isclose(k, k_int) or n_stages < 1 or k_int % n_stages != 0:
            raise ValueError(f"n_stages ({n_stages}) must be >= 1 and divide integer k ({k})")
        per_stage = k_int // n_stages
        raw_bits = log2_factorial(k_int) - n_stages * log2_factorial(per_stage)
        return perm_entropy_factor * raw_bits
    if variant == "adaptive_l0_bae":
        if use_rank_weights:
            return perm_entropy_factor * log2_factorial(k)
        if n_stages > 1:
            per_stage = k / n_stages
            raw_bits = log2_factorial(k) - n_stages * log2_factorial(per_stage)
            return perm_entropy_factor * max(0.0, raw_bits)
        return 0.0
    raise ValueError(f"Unknown variant: {variant}")


def estimate_feature_id_bits(
    model: ModelEntry,
    scheme: CodecScheme,
    ref: ReferenceCodec,
) -> tuple[float, Literal["measured", "modeled"]]:
    """Compute unordered feature-ID bits/token for `model` under `scheme`."""
    if scheme in model.measured_feature_bits:
        return float(model.measured_feature_bits[scheme]), "measured"

    k = model.k
    m = ref.vocab_features
    if scheme == "fixed_uint16":
        bits_per_id = math.ceil(math.log2(m))
        return float(k * bits_per_id), "measured" if k == ref.ref_k else "modeled"

    if scheme == "raw_golomb":
        # Scale by exact combinatorial set entropy ratio log2(C(M, k)) / log2(C(M, ref_k))
        scale = log2_comb(m, k) / log2_comb(m, ref.ref_k)
        return ref.raw_golomb_feature_bits * scale, "measured" if k == ref.ref_k else "modeled"

    if scheme == "step1_freq_pi2":
        scale = k / ref.ref_k
        if k != ref.ref_k:
            logger.debug(
                "Extrapolating step1_freq_pi2 linearly for %s (k=%d from ref_k=%d)",
                model.id,
                k,
                ref.ref_k,
            )
        return ref.step1_freq_pi2_feature_bits * scale, "measured" if k == ref.ref_k else "modeled"

    if scheme == "step2_per_word_gamma":
        scale = k / ref.ref_k
        if k != ref.ref_k:
            logger.debug(
                "Extrapolating step2_per_word_gamma linearly for %s (k=%d from ref_k=%d)",
                model.id,
                k,
                ref.ref_k,
            )
        return (
            ref.step2_per_word_gamma_feature_bits * scale,
            "measured" if k == ref.ref_k else "modeled",
        )

    raise ValueError(f"Unknown codec scheme: {scheme}")


def compute_token_id_bits(
    scheme: CodecScheme,
    ref: ReferenceCodec,
    token_id_mode: TokenIdMode,
) -> float:
    """Compute token-ID bit cost under the chosen serving mode.

    - `standalone`: only Step 2 requires token IDs (+10.8b); Fixed/Golomb/Step 1 pay 0.
    - `always_store`: PDF comparison mode (+16.0b for fixed, +10.8b for coded schemes).
    - `decoder_has_text`: 0.0 bits for all schemes (document text already available).
    """
    if token_id_mode == "decoder_has_text":
        return 0.0
    if token_id_mode == "standalone":
        return ref.token_id_pi2_bits if scheme == "step2_per_word_gamma" else 0.0
    if token_id_mode == "always_store":
        return ref.token_id_fixed_bits if scheme == "fixed_uint16" else ref.token_id_pi2_bits
    raise ValueError(f"Unknown token_id_mode: {token_id_mode}")


def compute_dataset_table_overhead(
    scheme: CodecScheme,
    dataset: DatasetAnchor,
    quora_anchor: DatasetAnchor,
) -> float:
    """Additional Step-2 per-word table & domain overhead relative to Quora anchor.

    Only applies to `step2_per_word_gamma` (which builds per-word ranking tables).
    """
    if scheme != "step2_per_word_gamma":
        return 0.0
    return dataset.final_bits - quora_anchor.final_bits


def compute_bit_cost(
    model: ModelEntry,
    scheme: CodecScheme,
    config: BenchmarkConfig,
    dataset_name: str | None = None,
    token_id_mode: TokenIdMode = "standalone",
    perm_entropy_factor: float | None = None,
) -> BitCostBreakdown:
    """Compute full decomposed bit cost per kept token."""
    ds_name = dataset_name or config.default_dataset
    dataset = config.get_dataset(ds_name)
    quora_anchor = config.get_dataset("Quora")
    alpha_perm = (
        config.perm_entropy_factor if perm_entropy_factor is None else perm_entropy_factor
    )

    feature_id_bits, source = estimate_feature_id_bits(model, scheme, config.reference_codec)
    # Fixed uint16 preserves order for free (slots are positional), so ordering_bits == 0.
    if scheme == "fixed_uint16":
        ordering_bits = 0.0
    else:
        ordering_bits = compute_ordering_bits(
            variant=model.variant,
            k=model.k,
            n_stages=model.n_stages,
            perm_entropy_factor=alpha_perm,
            use_rank_weights=model.use_rank_weights,
        )
        if ordering_bits > 0.0:
            source = "modeled"

    length_header_bits = (
        model.length_header_bits if model.variant == "adaptive_l0_bae" else 0.0
    )
    if length_header_bits > 0.0:
        source = "modeled"

    magnitude_bits = (
        float(model.k * model.mag_bits) if model.variant == "continuous_sae" else 0.0
    )
    token_id_bits = compute_token_id_bits(scheme, config.reference_codec, token_id_mode)
    table_amortization_bits = compute_dataset_table_overhead(scheme, dataset, quora_anchor)

    return BitCostBreakdown(
        model_id=model.id,
        scheme=scheme,
        dataset=ds_name,
        feature_id_bits=feature_id_bits,
        ordering_bits=ordering_bits,
        length_header_bits=length_header_bits,
        magnitude_bits=magnitude_bits,
        token_id_bits=token_id_bits,
        table_amortization_bits=table_amortization_bits,
        source=source,
        pruning_sparsity=model.pruning_sparsity,
    )


def compute_pareto_frontier(points: list[tuple[float, float]]) -> list[int]:
    """Return indices of Pareto-optimal points (minimize x=bits, maximize y=ndcg10)."""
    indexed = sorted(enumerate(points), key=lambda item: (item[1][0], -item[1][1]))
    frontier_indices: list[int] = []
    best_y = -math.inf
    for idx, (_x, y) in indexed:
        if y > best_y:
            frontier_indices.append(idx)
            best_y = y
    return frontier_indices


def load_benchmark_config(path: str | Path) -> BenchmarkConfig:
    """Load and strictly validate a YAML benchmark config file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Benchmark config not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"Expected top-level YAML mapping in {cfg_path}")

    for required_key in ("defaults", "reference_codec", "beir_datasets", "models"):
        if required_key not in raw:
            raise ValueError(f"Missing required top-level key '{required_key}' in {cfg_path}")

    defaults = raw["defaults"]
    ub_raw = defaults["uncompressed_baseline"]
    uncompressed_baseline = UncompressedBaseline(
        name=str(ub_raw["name"]),
        ndcg10=float(ub_raw["ndcg10"]),
        bits_per_kept_token=float(ub_raw["bits_per_kept_token"]),
    )

    rc_raw = raw["reference_codec"]
    reference_codec = ReferenceCodec(
        ref_k=int(rc_raw["ref_k"]),
        vocab_features=int(rc_raw["vocab_features"]),
        fixed_feature_bits=float(rc_raw["fixed_feature_bits"]),
        raw_golomb_feature_bits=float(rc_raw["raw_golomb_feature_bits"]),
        step1_freq_pi2_feature_bits=float(rc_raw["step1_freq_pi2_feature_bits"]),
        step2_per_word_gamma_feature_bits=float(rc_raw["step2_per_word_gamma_feature_bits"]),
        token_id_fixed_bits=float(rc_raw["token_id_fixed_bits"]),
        token_id_pi2_bits=float(rc_raw["token_id_pi2_bits"]),
    )

    datasets = tuple(
        DatasetAnchor(
            name=str(d["name"]),
            tokens=int(d["tokens"]),
            start_bits=float(d["start_bits"]),
            final_bits=float(d["final_bits"]),
        )
        for d in raw["beir_datasets"]
    )

    models: list[ModelEntry] = []
    for m in raw["models"]:
        status = m["status"]
        if status not in ("measured", "projected"):
            raise ValueError(f"Model {m['id']}: status must be 'measured' or 'projected'")
        if "ndcg10" in m:
            ndcg10 = float(m["ndcg10"])
            base_ndcg10 = float(m["base_ndcg10"]) if "base_ndcg10" in m else ndcg10
            delta_ndcg10 = float(m.get("delta_ndcg10", 0.0))
        elif "base_ndcg10" in m:
            base_ndcg10 = float(m["base_ndcg10"])
            delta_ndcg10 = float(m.get("delta_ndcg10", 0.0))
            ndcg10 = base_ndcg10 + delta_ndcg10
        else:
            raise ValueError(f"Model {m['id']}: must specify 'ndcg10' or 'base_ndcg10'")

        measured_bits_raw = m.get("measured_feature_bits", {}) or {}
        measured_feature_bits: dict[CodecScheme, float] = {
            k: float(v) for k, v in measured_bits_raw.items()
        }
        sp_raw = m.get("pruning_sparsity", None)
        models.append(
            ModelEntry(
                id=str(m["id"]),
                name=str(m["name"]),
                variant=m["variant"],
                k=float(m["k"]),
                status=status,
                ndcg10=ndcg10,
                base_ndcg10=base_ndcg10,
                delta_ndcg10=delta_ndcg10,
                n_stages=int(m.get("n_stages", 1)),
                mag_bits=int(m.get("mag_bits", 0)),
                length_header_bits=float(m.get("length_header_bits", 0.0)),
                use_rank_weights=bool(m.get("use_rank_weights", False)),
                pruning_sparsity=None if sp_raw is None else float(sp_raw),
                measured_feature_bits=measured_feature_bits,
                notes=str(m.get("notes", "")),
            )
        )

    plaid_references: list[PlaidReferenceEntry] = []
    for p in raw.get("plaid_references", []) or []:
        sp_raw = p.get("pruning_sparsity", 0.0)
        max_len_raw = p.get("max_doc_len", None)
        plaid_references.append(
            PlaidReferenceEntry(
                id=str(p["id"]),
                name=str(p["name"]),
                dim=int(p["dim"]),
                n_bits=int(p["n_bits"]),
                ndcg10=float(p["ndcg10"]),
                pruning_sparsity=None if sp_raw is None else float(sp_raw),
                max_doc_len=None if max_len_raw is None else int(max_len_raw),
                compress_only=bool(p.get("compress_only", False)),
                centroid_dtype_bits=int(p.get("centroid_dtype_bits", 16)),
                status=p.get("status", "measured"),
                notes=str(p.get("notes", "")),
            )
        )

    return BenchmarkConfig(
        pruning_sparsity=float(defaults["pruning_sparsity"]),
        avg_doc_len=int(defaults["avg_doc_len"]),
        perm_entropy_factor=float(defaults["perm_entropy_factor"]),
        default_dataset=str(defaults["default_dataset"]),
        raw_text_bytes_per_orig_token=float(defaults["raw_text_bytes_per_orig_token"]),
        compressed_text_bytes_per_orig_token=float(defaults["compressed_text_bytes_per_orig_token"]),
        uncompressed_baseline=uncompressed_baseline,
        reference_codec=reference_codec,
        beir_datasets=datasets,
        models=tuple(models),
        plaid_references=tuple(plaid_references),
    )
