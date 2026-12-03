"""Token extraction from pretrained MICE models and memory-mapped batch streaming."""

from contextlib import nullcontext
import json
import logging
from pathlib import Path
import random
from typing import Any, Iterator, List, Optional, Union

import numpy as np
import torch

from MICE.modeling.mice import QueryDocInput
from xpmir.text.tokenizers import TokenizerOptions
from xpm_torch import ModuleLoader
from training_utils import resolve_trained_model_loader

logger = logging.getLogger("mice.sae.data")


class MICEPretrainedTokenExtractor:
    """Extracts contextualized document representations from a pretrained MICE model.

    Calls `model.encode_documents()` directly to ensure that:
    1. Representations emerge from bottom contextualization layers (0 .. N_ctx - 1).
    2. Model normalization settings (`bottom_final_norm`, `doc_norm_mode` / L2) are applied.
    3. Pruned tokens (if hard concrete / utility gating is enabled) are filtered out,
       yielding only surviving tokens.
    """

    def __init__(
        self,
        load_from_experiment: Union[str, Any],
        max_doc_length: int = 512,
        model_loader: Optional[ModuleLoader] = None,
        device: Optional[torch.device] = None,
        fabric: Optional[Any] = None,
    ):
        if hasattr(load_from_experiment, "load_from_experiment"):
            # Backwards compatibility if recipe object was passed
            recipe = load_from_experiment
            load_from_exp = recipe.load_from_experiment
            model_loader = model_loader or getattr(recipe, "model_loader", None)
            max_doc_length = getattr(recipe, "max_doc_length", max_doc_length)
        else:
            load_from_exp = str(load_from_experiment)

        self.load_from_experiment = load_from_exp
        self.max_doc_length = max_doc_length
        self.model_loader = model_loader

        if model_loader is not None:
            loader = model_loader
        else:
            loader = resolve_trained_model_loader(load_from_exp)

        loader_inst = loader.instance() if hasattr(loader, "instance") else loader
        if hasattr(loader_inst, "execute"):
            loader_inst.execute()
        scorer = loader_inst.model
        if hasattr(scorer, "instance"):
            scorer = scorer.instance()
        if not getattr(scorer, "_initialized", False):
            scorer.initialize()
        model_dir = Path(getattr(loader_inst, "path", load_from_exp))
        if (
            hasattr(scorer, "load_model")
            and model_dir.is_dir()
            and not getattr(scorer, "_loaded", False)
        ):
            scorer.load_model(model_dir)

        self.scorer = scorer

        if fabric is not None:
            self.fabric = fabric
            self.device = fabric.device
            scorer.setup_with_fabric(fabric)
            self.model = scorer.hf_model.eval()
        else:
            self.fabric = None
            self.device = (
                device
                if device is not None
                else torch.device("cuda" if torch.cuda.is_available() else "cpu")
            )
            self.model = scorer.hf_model.to(self.device).eval()

        self.tokenizer = scorer.tokenizer

        # Dynamic hidden dimension from the model config
        self.d_model = self.model.config.hidden_size
        logger.info(
            f"[MICEPretrainedTokenExtractor] Initialized with model '{load_from_exp}', "
            f"d_model={self.d_model}, n_ctx={self.model.config.n_contextualization_layers}"
        )

    @torch.inference_mode()
    def encode_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Encodes a batch of document texts into lists of surviving token embeddings.

        Args:
            texts: List of document text strings.

        Returns:
            List of 2D numpy arrays of shape (num_surviving_tokens, d_model) in float16.
        """
        if not texts:
            return []

        max_doc_len = getattr(
            self,
            "max_doc_length",
            getattr(getattr(self, "recipe", None), "max_doc_length", 512),
        )
        options = TokenizerOptions(max_length=max_doc_len)
        tokenized = self.tokenizer.tokenize(
            texts,
            options=options,
            input_nature=QueryDocInput.DOCUMENT,
        )
        input_ids = tokenized.ids.to(self.device)
        attention_mask = (
            tokenized.mask.to(self.device) if tokenized.mask is not None else None
        )

        # Call the model's native document contextualization & pruning pipeline
        autocast_ctx = (
            self.fabric.autocast()
            if getattr(self, "fabric", None) is not None
            else nullcontext()
        )
        with autocast_ctx:
            d_hidden, doc_mask = self.model.encode_documents(
                input_ids, doc_mask=attention_mask
            )

        if doc_mask is None:
            mask = (
                attention_mask.bool()
                if attention_mask is not None
                else torch.ones(
                    d_hidden.shape[:2], dtype=torch.bool, device=self.device
                )
            )
        else:
            mask = doc_mask.bool()

        results = []
        for hidden_row, mask_row in zip(d_hidden, mask):
            tokens = hidden_row[mask_row].to(torch.float16).cpu().numpy()
            if tokens.shape[0] > 0:
                results.append(tokens)

        return results


class TokenCache:
    """Memory-mapped reader for flat token representations stored on disk."""

    def __init__(self, root: Path | str, d_model: int, total_tokens: int):
        self.root = Path(root)
        self.d_model = d_model
        self.total_tokens = total_tokens
        self.bin_path = self.root / "tokens.bin"

        if not self.bin_path.exists():
            raise FileNotFoundError(f"Tokens binary not found at {self.bin_path}")

        expected_bytes = total_tokens * d_model * 2  # float16 = 2 bytes
        actual_bytes = self.bin_path.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"Token cache size mismatch: expected {expected_bytes} bytes "
                f"({total_tokens} * {d_model} * 2), got {actual_bytes} bytes."
            )

        self.mmap = np.memmap(
            self.bin_path,
            dtype=np.float16,
            mode="r",
            shape=(total_tokens, d_model),
        )

    @classmethod
    def load(cls, root: Path | str) -> "TokenCache":
        root = Path(root)
        manifest_path = root / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found at {manifest_path}")

        with manifest_path.open("r") as f:
            manifest = json.load(f)

        d_model = manifest["d_model"]
        total_tokens = manifest["total_tokens"]
        return cls(root, d_model=d_model, total_tokens=total_tokens)

    def sample_tokens(
        self,
        num_samples: int,
        rng: Optional[random.Random] = None,
        max_index: Optional[int] = None,
    ) -> torch.Tensor:
        """Randomly samples token representations for atom initialization.

        Args:
            num_samples: Number of tokens to sample.
            rng: Random generator instance.
            max_index: Optional upper bound on token index (e.g. to sample only from training tokens).
        """
        rng = rng or random.Random(42)
        upper = max_index if max_index is not None else self.total_tokens
        if upper <= 0:
            raise ValueError(f"max_index must be > 0, got {upper}")
        k = min(num_samples, upper)
        indices = sorted(rng.sample(range(upper), k))
        sampled = np.array(self.mmap[indices], copy=True)
        perm = rng.sample(range(k), k)
        return torch.from_numpy(sampled[perm]).float()

    def get_validation_tokens(
        self,
        val_tokens: int,
        strategy: str = "tail",
        seed: int = 42,
    ) -> torch.Tensor:
        """Extracts held-out validation tokens from the cache into CPU RAM.

        Args:
            val_tokens: Number of tokens to hold out.
            strategy: 'tail' for contiguous document-level holdout from the end,
                      or 'random' for pseudo-randomly sampled tokens.
            seed: Random seed if strategy='random'.

        Returns:
            CPU float16 Tensor of shape (val_tokens, d_model).
        """
        if val_tokens <= 0:
            return torch.empty((0, self.d_model), dtype=torch.float16)
        if val_tokens >= self.total_tokens:
            raise ValueError(
                f"Requested val_tokens ({val_tokens:,}) must be strictly less than "
                f"total_tokens in cache ({self.total_tokens:,})."
            )

        if strategy == "tail":
            start_idx = self.total_tokens - val_tokens
            tokens = np.array(self.mmap[start_idx : self.total_tokens], copy=True)
            return torch.from_numpy(tokens)
        elif strategy == "random":
            rng = random.Random(seed)
            indices = sorted(rng.sample(range(self.total_tokens), val_tokens))
            tokens = np.array(self.mmap[indices], copy=True)
            return torch.from_numpy(tokens)
        else:
            raise ValueError(
                f"Unknown validation split strategy '{strategy}'. Supported: 'tail', 'random'."
            )


class TokenBatches:
    """Streaming batcher that serves token batches with RAM-bounded chunk shuffling.

    Matches LightOn's exact batching logic:
    - Chunks of `buffer_tokens` (default: 4,000,000 tokens) are read into RAM and shuffled.
    - Avoids holding the entire multi-gigabyte dataset in memory.
    """

    def __init__(
        self,
        token_cache: TokenCache,
        batch_size: int,
        device: torch.device,
        buffer_tokens: int = 1_000_000,
        seed: int = 42,
        max_tokens: Optional[int] = None,
    ):
        self.cache = token_cache
        self.batch_size = batch_size
        self.device = device
        self.buffer_tokens = buffer_tokens
        self.seed = seed

        total = token_cache.total_tokens
        if max_tokens is not None:
            if max_tokens <= 0 or max_tokens > total:
                raise ValueError(
                    f"max_tokens must be in [1, {total}], got {max_tokens}"
                )
            self.total_tokens = max_tokens
        else:
            self.total_tokens = total

        self.d_model = token_cache.d_model
        self.rng = np.random.default_rng(seed)

        self.buffer = None
        self.permutation = None
        self.buffer_cursor = 0
        self.dataset_cursor = 0
        self.epoch = 0

    def _load_buffer(self) -> None:
        """Loads and permutes the next chunk of tokens into RAM."""
        chunk_start = self.dataset_cursor
        chunk_end = min(chunk_start + self.buffer_tokens, self.total_tokens)

        if chunk_start >= self.total_tokens:
            self.dataset_cursor = 0
            self.epoch += 1
            chunk_start = 0
            chunk_end = min(self.buffer_tokens, self.total_tokens)

        # Release previous buffer before allocating new chunk to avoid RAM spikes
        self.buffer = None

        # Read contiguous memmap chunk into RAM
        chunk = np.array(self.cache.mmap[chunk_start:chunk_end], copy=True)
        self.dataset_cursor = chunk_end

        # In-place shuffle along axis 0 to eliminate duplicate RAM copies
        self.rng.shuffle(chunk, axis=0)
        self.buffer = torch.from_numpy(chunk)
        self.buffer_cursor = 0

    def __iter__(self) -> Iterator[torch.Tensor]:
        return self

    def __next__(self) -> torch.Tensor:
        if self.buffer is None or self.buffer_cursor + self.batch_size > len(
            self.buffer
        ):
            self._load_buffer()

        start = self.buffer_cursor
        end = start + self.batch_size
        self.buffer_cursor = end

        batch = self.buffer[start:end].to(self.device).float()
        return batch


def _clean_corrupted_hf_cache(
    dataset_source: str, subsets: Optional[List[str]] = None
) -> None:
    """Removes empty/corrupted HF cache subdirectories missing dataset_info.json.

    In offline mode (HF_HUB_OFFLINE=1), HuggingFace datasets' `_find_hash_in_cache`
    globs `cache_dir/<dataset>/<config>/*/*` and unconditionally attempts to read
    `dataset_info.json`. If an aborted or uncompleted previous download left an empty
    hash directory (e.g. from HEAD 85a8a10b...), `_find_hash_in_cache` crashes with
    FileNotFoundError even when a valid revision (e.g. 7f07e868...) is present.
    """
    try:
        import shutil
        from datasets.config import HF_DATASETS_CACHE

        repo_names = [dataset_source]
        if dataset_source == "cross_encoder.ettin_reranker_v1_data":
            repo_names.append("cross-encoder/ettin-reranker-v1-data")
        elif "/" in dataset_source:
            repo_names.append(dataset_source.replace("/", "."))

        for repo in repo_names:
            repo_dir = Path(HF_DATASETS_CACHE) / repo.replace("/", "___")
            if not repo_dir.exists():
                repo_dir = Path(HF_DATASETS_CACHE) / repo.replace("/", "---")
            if not repo_dir.exists():
                continue

            target_subsets = subsets or [
                d.name for d in repo_dir.iterdir() if d.is_dir()
            ]
            for sub in target_subsets:
                sub_dir = repo_dir / sub
                if not sub_dir.is_dir():
                    continue
                for version_dir in sub_dir.glob("*/*"):
                    if (
                        version_dir.is_dir()
                        and not (version_dir / "dataset_info.json").exists()
                    ):
                        logger.warning(
                            f"[stream_document_texts] Pruning corrupted HF cache directory missing dataset_info.json: {version_dir}"
                        )
                        shutil.rmtree(version_dir, ignore_errors=True)
    except Exception as e:
        logger.debug(
            f"[stream_document_texts] Failed checking corrupted cache directories: {e}"
        )


def resolve_dataset_subsets(
    dataset_source: str,
    subsets: Optional[List[str]] = None,
) -> Optional[List[str]]:
    """Resolves all available subset names for a Datamaestro dataset if not explicitly specified.

    If subsets is provided, returns it as-is. If subsets is None, queries the dataset's 'name'
    variant axis in Datamaestro. Returns None if the dataset is not partitioned by 'name'.
    """
    if subsets is not None:
        return subsets
    try:
        from datamaestro.definitions import AbstractDataset

        declared = AbstractDataset.find(dataset_source)
        variants = getattr(declared, "variants", None)
        if variants and hasattr(variants, "axes"):
            name_axis = variants.axes.get("name")
            if name_axis and getattr(name_axis, "domain", None):
                return list(name_axis.domain)
    except Exception as e:
        logger.debug(f"Could not auto-resolve subsets for '{dataset_source}': {e}")
    return None


def precache_dataset(
    dataset_source: Union[str, Any],
    subsets: Optional[List[str]] = None,
) -> None:
    """Pre-caches Datamaestro / HuggingFace dataset shards offline on login node before job submission.

    Handles both variant-partitioned datasets (e.g. cross_encoder.ettin_reranker_v1_data across 39 subsets)
    and single-source datasets.
    """
    if not isinstance(dataset_source, str):
        return

    from datamaestro import prepare_dataset

    resolved_subsets = resolve_dataset_subsets(dataset_source, subsets)
    if resolved_subsets:
        for sub in resolved_subsets:
            try:
                logger.debug(
                    f"[precache_dataset] Pre-caching dataset on login node: {dataset_source}[name={sub},streaming=false]"
                )
                prepare_dataset(
                    f"{dataset_source}[name={sub},streaming=false]",
                    download=True,
                )
            except Exception as e:
                logger.warning(
                    f"[precache_dataset] Could not pre-cache subset '{sub}' on login node: {e}"
                )
    else:
        try:
            logger.debug(
                f"[precache_dataset] Pre-caching dataset on login node: {dataset_source}[streaming=false]"
            )
            prepare_dataset(
                f"{dataset_source}[streaming=false]",
                download=True,
            )
        except Exception as e:
            logger.warning(
                f"[precache_dataset] Could not pre-cache dataset '{dataset_source}' on login node: {e}"
            )


def stream_document_texts(
    dataset_source: Union[str, Any, List[Any]],
    subsets: Optional[List[str]] = None,
    limit: Optional[int] = None,
    download: bool = False,
) -> Iterator[str]:
    """Streams document texts offline from local Datamaestro collections or dataset configs."""
    from datamaestro import prepare_dataset

    # If dataset is already an instantiated object or list of dataset configs / samples:
    if not isinstance(dataset_source, str):
        count = 0

        def _iter_source(src):
            if isinstance(src, (list, tuple)):
                for elem in src:
                    extracted = _extract_doc_text(elem)
                    if extracted is not None:
                        yield extracted
                    else:
                        yield from _iter_source(elem)
            else:
                for elem in src:
                    extracted = _extract_doc_text(elem)
                    if extracted is not None:
                        yield extracted
                    else:
                        yield from _iter_source(elem)

        for text in _iter_source(dataset_source):
            yield text
            count += 1
            if limit and count >= limit:
                return
        return

    logger.info(
        f"[stream_document_texts] Preparing collection '{dataset_source}' (download={download})"
    )

    # Auto-resolve subsets if None and dataset declares a mandatory name axis
    if not subsets:
        subsets = resolve_dataset_subsets(dataset_source)
        if subsets:
            logger.info(
                f"[stream_document_texts] Auto-resolved {len(subsets)} subsets for '{dataset_source}'"
            )

    # Prune corrupted cache directories missing dataset_info.json before loading
    _clean_corrupted_hf_cache(dataset_source, subsets)

    try:
        count = 0
        if subsets:
            iterators = []
            for sub in subsets:
                try:
                    # Use streaming=false to read from the local HuggingFace cache on disk
                    ds = prepare_dataset(
                        f"{dataset_source}[name={sub},streaming=false]",
                        download=download,
                    )
                    iterators.append((sub, iter(ds)))
                except Exception as e:
                    logger.warning(
                        f"[stream_document_texts] Could not open subset '{sub}': {e}"
                    )

            if not iterators:
                raise RuntimeError(
                    f"No subsets could be opened for dataset '{dataset_source}'"
                )

            # Round-robin interleaving to ensure balanced representation across all subsets
            active_iterators = list(iterators)
            while active_iterators:
                next_active = []
                for sub_name, it in active_iterators:
                    try:
                        item = next(it)
                        text = _extract_doc_text(item)
                        if text:
                            yield text
                            count += 1
                            if limit and count >= limit:
                                return
                        next_active.append((sub_name, it))
                    except StopIteration:
                        continue
                active_iterators = next_active
        else:
            ds = prepare_dataset(
                f"{dataset_source}[streaming=false]",
                download=download,
            )
            for item in ds:
                text = _extract_doc_text(item)
                if text:
                    yield text
                    count += 1
                    if limit and count >= limit:
                        return
    except Exception as e:
        logger.error(
            f"[stream_document_texts] Failed streaming from dataset '{dataset_source}': {e}"
        )
        raise


def _extract_doc_text(item: Any) -> Optional[str]:
    """Extracts document text string from various Datamaestro item schemas."""
    if isinstance(item, str):
        return item

    obj = item

    # Handle object or dict with 'document'
    if isinstance(obj, dict) and "document" in obj:
        obj = obj["document"]
    elif hasattr(obj, "document"):
        obj = obj.document

    # Handles ScoredDocument(document=...) or nested dict
    if isinstance(obj, dict) and "document" in obj:
        obj = obj["document"]
    elif hasattr(obj, "document"):
        obj = obj.document

    if isinstance(obj, dict):
        if "text_item" in obj:
            obj = obj["text_item"]
        elif "text" in obj:
            obj = obj["text"]

    if hasattr(obj, "text"):
        return obj.text

    if hasattr(item, "positive"):
        pos = item.positive
        return pos.text if hasattr(pos, "text") else str(pos)

    if isinstance(obj, str):
        return obj

    return None
