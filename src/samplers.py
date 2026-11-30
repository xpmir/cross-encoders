from functools import lru_cache
import logging
import math
from pathlib import Path
import random
from typing import Iterator, Optional, Union

import numpy as np
from experimaestro import Param, field
from datamaestro import prepare_dataset
from datamaestro_ir.data import Documents, Adhoc
from datamaestro_ir.data.base import ScoredDocument, SimpleTextItem, TextRecord
from datamaestro_ir.data.distillation import ListwiseDistillationSample
from datamaestro_ir.data.lighton import EmbeddingsFineTuningSamples

from xpm_torch.base import Sampler
from xpm_torch.datasets import InfiniteDataset, ShardedIterableDataset
from xpm_torch.trainers import TrainerContext
from xpmir.datasets.adapters import MemoryTopicStore
from xpmir.letor.distillation.samplers import (
    DistillationNegativesSampler,
    ListwiseDistillationSamplesTSVWithAnnotations,
)
from xpmir.letor.samplers.adapters import SamplerAdapter
from xpmir.letor.processors import StoreHydrator

logger = logging.getLogger(__name__)


@lru_cache
def prepare_collection(
    prepare_str: str, download: Optional[bool] = None
) -> Union[Documents, Adhoc]:
    """Prepare a dataset and caches the result"""
    return prepare_dataset(prepare_str, download=download)


@lru_cache
def msmarco_rankdistillm_sampled_colbert50(passages_per_query: int) -> SamplerAdapter:
    """Build a DistillationNegativesSampler
    - sampling negatives from the RankZephyr reranked ColBERTv2 top 50
    - using MS MARCO qrels."""
    unannotated = prepare_dataset(
        "com.github.webis-de.rank-distillm.rankzephyr.colbert10000.sampled50.annotated"
    )

    # Load qrels separately
    qrels = prepare_dataset("com.microsoft.msmarco.passage.train.qrels")

    # Create the annotated dataset on the fly
    train_ranks_distil = ListwiseDistillationSamplesTSVWithAnnotations.C(
        id="",
        qrels=qrels,
        top_k=unannotated.top_k,
        with_docid=unannotated.with_docid,
        with_queryid=unannotated.with_queryid,
        path=unannotated.path,
    )

    # Access to topic text
    train_topics = prepare_dataset("com.microsoft.msmarco.passage.train.queries")

    # Generate a sampler from the samples, hydrating with stores
    raw_sampler = DistillationNegativesSampler.C(
        samples=train_ranks_distil, passages_per_query=passages_per_query
    )
    hydrator = StoreHydrator.C(
        documentstore=prepare_collection("com.microsoft.msmarco.passage.documents"),
        querystore=MemoryTopicStore.C(topics=train_topics),
    )

    return SamplerAdapter.C(sampler=raw_sampler, processors=[hydrator])


class PreShuffledLateOnDataset(ShardedIterableDataset[ListwiseDistillationSample]):
    """Yields ListwiseDistillationSample items from a pre-shuffled LightOn fine-tuning Arrow dataset.

    At each step, samples ``negatives_per_query`` hard negatives without replacement
    from the ``total_negatives`` available hard negatives per query using a deterministic
    RNG seeded by ``(seed, global_sample_offset)`` so multi-GPU/worker sharding and
    elastic resumption are 100% deterministic.
    """

    def __init__(
        self,
        hf_data,
        negatives_per_query: int = 7,
        total_negatives: int = 10,
        seed: int = 0,
        global_batch_size: int = 1,
        context: Optional[TrainerContext] = None,
        use_teacher_scores: bool = False,
    ):
        if not (1 <= negatives_per_query <= total_negatives):
            raise ValueError(
                f"[PreShuffledLateOnDataset] negatives_per_query must be in [1, {total_negatives}], "
                f"got {negatives_per_query}."
            )
        self.hf_data = hf_data
        self.negatives_per_query = negatives_per_query
        self.total_negatives = total_negatives
        self.seed = seed
        self.use_teacher_scores = use_teacher_scores
        super().__init__(
            source=hf_data,
            sample_builder=None,
            global_batch_size=global_batch_size,
        )
        if context is not None and context.state is not None:
            self.set_resume_step(context.state.steps)

    def _build_sample(
        self, row: dict, global_sample_offset: int
    ) -> ListwiseDistillationSample:
        if self.negatives_per_query == self.total_negatives:
            neg_indices = list(range(self.total_negatives))
        else:
            rng = random.Random(self.seed * 1_000_003 + global_sample_offset)
            neg_indices = rng.sample(
                range(self.total_negatives), self.negatives_per_query
            )

        if self.use_teacher_scores:
            if "teacher_scores" not in row:
                raise KeyError(
                    "[PreShuffledLateOnDataset] use_teacher_scores=True requires a "
                    "'teacher_scores' column in the dataset row."
                )
            raw_scores = row["teacher_scores"]
            required_len = 1 + max(neg_indices)
            if raw_scores is None or len(raw_scores) <= required_len - 1:
                raise ValueError(
                    f"[PreShuffledLateOnDataset] 'teacher_scores' has invalid length "
                    f"{None if raw_scores is None else len(raw_scores)}, expected > {required_len - 1}."
                )
            pos_score = float(raw_scores[0])
            neg_scores = [float(raw_scores[1 + neg_idx]) for neg_idx in neg_indices]
            if not math.isfinite(pos_score) or not all(
                math.isfinite(s) for s in neg_scores
            ):
                raise ValueError(
                    f"[PreShuffledLateOnDataset] Non-finite teacher score detected at "
                    f"offset={global_sample_offset}: pos={pos_score}, negs={neg_scores}."
                )
        else:
            pos_score = 1.0
            neg_scores = [0.0] * len(neg_indices)

        documents = [
            ScoredDocument(
                TextRecord(text_item=SimpleTextItem(row["positive"])), pos_score
            )
        ]
        for neg_idx, neg_score in zip(neg_indices, neg_scores):
            documents.append(
                ScoredDocument(
                    TextRecord(text_item=SimpleTextItem(row[f"negative_{neg_idx}"])),
                    neg_score,
                )
            )
        return ListwiseDistillationSample(
            query=TextRecord(text_item=SimpleTextItem(row["query"])),
            documents=documents,
        )

    def iter_shard(
        self, shard_id: int, num_shards: int
    ) -> Iterator[ListwiseDistillationSample]:
        src = self.source
        data_len = len(src)
        if data_len == 0:
            raise ValueError(
                f"[{type(self).__name__}] Cannot shard an empty dataset (len=0)."
            )

        rank, world_size, worker_id, num_workers = self.decompose_shard(
            shard_id, num_shards
        )
        local_batch_size = max(1, self.global_batch_size // world_size)
        self.log_worker_init(shard_id, num_shards, data_len)

        step = self.start_step + worker_id
        while True:
            self._current_step = step
            step_offset = step * self.global_batch_size + rank * local_batch_size
            for i in range(local_batch_size):
                global_sample_offset = step_offset + i
                sample_idx = global_sample_offset % data_len
                row = src[sample_idx]
                yield self._build_sample(row, global_sample_offset)
            step += num_workers


class LateOnFineTuningSampler(Sampler):
    """Sampler for LightOn Stage-2 fine-tuning (`lightonai/embeddings-fine-tuning-filtered-en`)."""

    dataset: Param[EmbeddingsFineTuningSamples]
    """Pre-shuffled LightOn fine-tuning dataset."""

    negatives_per_query: Param[int] = field(default=7, ignore_default=True)
    """Number of hard negatives sampled per query at each step (out of ``dataset.num_negatives``)."""

    seed: Param[int] = field(default=0, ignore_default=True)
    """Seed for deterministic per-step negative sampling."""

    use_teacher_scores: Param[bool] = field(default=False, ignore_default=True)
    """If True, attach teacher scores from row['teacher_scores'] instead of binary 1.0/0.0 labels."""

    def __validate__(self):
        if not (1 <= self.negatives_per_query <= self.dataset.num_negatives):
            raise ValueError(
                f"[LateOnFineTuningSampler] negatives_per_query must be in [1, {self.dataset.num_negatives}], "
                f"got {self.negatives_per_query}."
            )

    def initialize(self, random: np.random.RandomState):
        super().initialize(random)

    def as_dataset(
        self,
        global_batch_size: Optional[int] = None,
        context: Optional[TrainerContext] = None,
    ) -> ShardedIterableDataset:
        from datasets import load_from_disk

        local_path = self.dataset.local_path
        if local_path is not None and (Path(local_path) / "dataset_info.json").exists():
            hf_dataset = load_from_disk(str(local_path))
        else:
            hf_dataset = self.dataset.data

        return InfiniteDataset(
            PreShuffledLateOnDataset(
                hf_dataset,
                negatives_per_query=self.negatives_per_query,
                total_negatives=self.dataset.num_negatives,
                seed=self.seed,
                global_batch_size=global_batch_size or 1,
                context=context,
                use_teacher_scores=self.use_teacher_scores,
            )
        )
