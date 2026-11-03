"""Token extraction from pretrained MICE models and memory-mapped batch streaming."""

import json
import logging
from pathlib import Path
import random
from typing import Any, Iterator, List, Optional

import numpy as np
import torch

from MICE.sae.config import SAERecipeConfig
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

    def __init__(self, recipe: SAERecipeConfig, device: torch.device):
        self.recipe = recipe
        self.device = device

        if recipe.model_loader is not None:
            scorer = recipe.model_loader.model
        else:
            loader = resolve_trained_model_loader(recipe.model_source)
            scorer = loader.model

        scorer.initialize()
        self.scorer = scorer
        self.model = scorer.hf_model.to(device).eval()
        self.tokenizer = scorer.tokenizer

        # Dynamic hidden dimension from the model config
        self.d_model = self.model.config.hidden_size
        logger.info(
            f"[MICEPretrainedTokenExtractor] Initialized with model '{recipe.model_source}', "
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

        features = self.tokenizer.tokenize_docs(texts)
        input_ids = features["input_ids"].to(self.device)
        attention_mask = features.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        # Call the model's native document contextualization & pruning pipeline
        d_hidden, doc_mask = self.model.encode_documents(
            input_ids, doc_mask=attention_mask
        )

        if doc_mask is None:
            mask = torch.ones(d_hidden.shape[:2], dtype=torch.bool, device=self.device)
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
        self, num_samples: int, rng: Optional[random.Random] = None
    ) -> torch.Tensor:
        """Randomly samples token representations for atom initialization."""
        rng = rng or random.Random(42)
        k = min(num_samples, self.total_tokens)
        indices = rng.sample(range(self.total_tokens), k)
        sampled = self.mmap[indices]
        return torch.from_numpy(sampled).float()


class TokenBatches:
    """Streaming batcher that serves token batches with RAM-bounded chunk shuffling.

    Matches LightOn's exact batching logic:
    - Global token batch size is divided across distributed ranks.
    - Chunks of `buffer_tokens` (default: 4,000,000 tokens) are shuffled in RAM.
    - Avoids holding the entire multi-gigabyte dataset in memory.
    """

    def __init__(
        self,
        token_cache: TokenCache,
        batch_size: int,
        device: torch.device,
        rank: int = 0,
        world_size: int = 1,
        buffer_tokens: int = 4_000_000,
        seed: int = 42,
    ):
        if batch_size % world_size != 0:
            raise ValueError(
                f"batch_size ({batch_size}) must be divisible by world_size ({world_size})"
            )

        self.cache = token_cache
        self.rank_batch_size = batch_size // world_size
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.buffer_tokens = buffer_tokens
        self.seed = seed

        self.total_tokens = token_cache.total_tokens
        self.d_model = token_cache.d_model
        self.rng = np.random.default_rng(seed + rank)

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

        # Slice memmap chunk
        chunk = self.cache.mmap[chunk_start:chunk_end]
        self.dataset_cursor = chunk_end

        # Permute within chunk
        num_chunk_tokens = len(chunk)
        perm = self.rng.permutation(num_chunk_tokens)
        self.buffer = torch.from_numpy(chunk[perm])
        self.buffer_cursor = 0

    def __iter__(self) -> Iterator[torch.Tensor]:
        return self

    def __next__(self) -> torch.Tensor:
        if self.buffer is None or self.buffer_cursor + self.rank_batch_size > len(
            self.buffer
        ):
            self._load_buffer()

        start = self.buffer_cursor
        end = start + self.rank_batch_size
        self.buffer_cursor = end

        batch = self.buffer[start:end].to(self.device).float()
        return batch


def stream_document_texts(
    dataset_source: str,
    subsets: Optional[List[str]] = None,
    limit: Optional[int] = None,
) -> Iterator[str]:
    """Streams document texts from Datamaestro collections or fallback texts."""
    from datamaestro import prepare_dataset

    logger.info(f"[stream_document_texts] Preparing collection '{dataset_source}'")

    # Auto-resolve subsets if None and dataset declares a mandatory name axis
    if not subsets:
        try:
            from datamaestro.definitions import AbstractDataset

            declared = AbstractDataset.find(dataset_source)
            variants = getattr(declared, "variants", None)
            if variants and hasattr(variants, "axes"):
                name_axis = variants.axes.get("name")
                if name_axis and getattr(name_axis, "domain", None):
                    subsets = list(name_axis.domain)
                    logger.info(
                        f"[stream_document_texts] Auto-resolved {len(subsets)} subsets for '{dataset_source}'"
                    )
        except Exception as e:
            logger.debug(f"[stream_document_texts] Could not auto-resolve subsets: {e}")

    try:
        count = 0
        if subsets:
            for sub in subsets:
                ds = prepare_dataset(f"{dataset_source}[name={sub},streaming=true]")
                for item in ds:
                    text = _extract_doc_text(item)
                    if text:
                        yield text
                        count += 1
                        if limit and count >= limit:
                            return
        else:
            ds = prepare_dataset(f"{dataset_source}[streaming=true]")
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
