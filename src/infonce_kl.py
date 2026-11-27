"""Combined InfoNCE + KL divergence distillation losses and batchwise distillation trainer.

Implements the additive objective inspired by SPARSEUP-v2:
    L = L_InfoNCE + kl_weight * L_KL

Supports all three `infoNCE_LateOn` training modes:
  - Mode A (pure listwise): `DistillationListwiseTrainer` + `ListwiseInfoNCEKLLoss`
  - Mode B (listwise + sampled in-batch negatives): `DistillationListwiseTrainer` + `ListwiseInfoNCEKLLoss`
    (InfoNCE over all 1+K+M docs, KL strictly over the 1+K teacher-scored docs)
  - Mode C (Cartesian in-batch negatives): `DistillationBatchwiseTrainer` + `BatchwiseInfoNCEKLLoss`
    (InfoNCE over full (B, B*(1+K)) matrix, KL strictly over each query's 1+K teacher-scored docs)
"""

from __future__ import annotations

import logging
import sys
from typing import List, Optional
from typing_extensions import ReadOnly, TypedDict

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from experimaestro import Config, Param, field, initializer
from datamaestro_ir.data.distillation import ListwiseDistillationSample
from xpm_torch.losses import Loss, ModuleOutputType
from xpm_torch.trainers import LossTrainer, TrainerContext
from xpmir.letor.distillation.listwise import DistillationListwiseLoss
from xpmir.letor.records import ProductItems
from xpmir.letor.trainers.utils import wrap_collate_with_tokenizer
from xpmir.rankers import AbstractModuleScorer
from xpmir.text import TokenizedTexts

logger = logging.getLogger(__name__)


def _compute_kl_div(
    student_scores: Tensor,
    teacher_scores: Tensor,
    student_temperature: float,
    teacher_temperature: float,
) -> Tensor:
    """Compute KL(softmax(teacher / tau_T) || softmax(student / tau_S)) averaged over batch."""
    log_p_student = F.log_softmax(student_scores / student_temperature, dim=-1)
    log_p_teacher = F.log_softmax(
        teacher_scores.to(dtype=student_scores.dtype) / teacher_temperature, dim=-1
    )
    return F.kl_div(
        log_p_student, log_p_teacher, reduction="batchmean", log_target=True
    )


class ListwiseInfoNCEKLLoss(DistillationListwiseLoss):
    """Additive InfoNCE + KL divergence loss for listwise training (with optional sampled in-batch negatives).

    Assumes column 0 of each query's document list is the ground-truth positive and
    columns ``0 .. num_kl_docs - 1`` have genuine teacher scores (positive + mined hard
    negatives). Any trailing columns ``num_kl_docs ..`` (sampled in-batch negatives)
    participate in InfoNCE only and are excluded from the KL divergence term.
    """

    NAME = "infonce-kl"

    temperature: Param[float] = field(default=1.0, ignore_default=True)
    """Temperature scaling factor τ for InfoNCE logits."""

    kl_weight: Param[float]
    """Weight λ_KL for the additive KL divergence distillation term (must be > 0)."""

    kl_student_temperature: Param[float] = field(default=1.0, ignore_default=True)
    """Temperature τ_S applied to student logits in the KL divergence term."""

    kl_teacher_temperature: Param[float] = field(default=1.0, ignore_default=True)
    """Temperature τ_T applied to teacher logits in the KL divergence term."""

    num_kl_docs: Param[Optional[int]] = field(default=None, ignore_default=True)
    """Number of leading documents per query with valid teacher scores (1 + negatives_per_query).
    If None, uses all columns in the listwise batch."""

    def __validate__(self):
        if self.temperature <= 0:
            raise ValueError(
                f"ListwiseInfoNCEKLLoss temperature must be > 0, got {self.temperature}"
            )
        if self.kl_weight <= 0:
            raise ValueError(
                f"ListwiseInfoNCEKLLoss kl_weight must be > 0, got {self.kl_weight}"
            )
        if self.kl_student_temperature <= 0:
            raise ValueError(
                f"ListwiseInfoNCEKLLoss kl_student_temperature must be > 0, got {self.kl_student_temperature}"
            )
        if self.kl_teacher_temperature <= 0:
            raise ValueError(
                f"ListwiseInfoNCEKLLoss kl_teacher_temperature must be > 0, got {self.kl_teacher_temperature}"
            )
        if self.num_kl_docs is not None and self.num_kl_docs < 2:
            raise ValueError(
                f"ListwiseInfoNCEKLLoss num_kl_docs must be >= 2 when set, got {self.num_kl_docs}"
            )

    def initialize(self, ranker: AbstractModuleScorer):
        super().initialize(ranker)
        if ranker.outputType != ModuleOutputType.REAL:
            raise NotImplementedError(
                f"ListwiseInfoNCEKLLoss requires ModuleOutputType.REAL logits, "
                f"got {ranker.outputType}."
            )

    def _compute_terms(
        self, student_scores: Tensor, teacher_scores: Tensor
    ) -> tuple[Tensor, Tensor]:
        if student_scores.ndim != 2:
            raise ValueError(
                f"ListwiseInfoNCEKLLoss expected 2D student_scores (B, D), got shape {tuple(student_scores.shape)}."
            )
        if student_scores.shape != teacher_scores.shape:
            raise ValueError(
                f"ListwiseInfoNCEKLLoss shape mismatch: student_scores={tuple(student_scores.shape)} "
                f"vs teacher_scores={tuple(teacher_scores.shape)}."
            )

        batch_size, total_docs = student_scores.shape
        k_docs = total_docs if self.num_kl_docs is None else self.num_kl_docs
        if not (2 <= k_docs <= total_docs):
            raise ValueError(
                f"ListwiseInfoNCEKLLoss num_kl_docs={k_docs} out of valid range [2, {total_docs}]."
            )

        targets = torch.zeros(
            batch_size, dtype=torch.long, device=student_scores.device
        )
        infonce_loss = F.cross_entropy(student_scores / self.temperature, targets)
        kl_loss = _compute_kl_div(
            student_scores[:, :k_docs],
            teacher_scores[:, :k_docs],
            self.kl_student_temperature,
            self.kl_teacher_temperature,
        )
        return infonce_loss, kl_loss

    def process(
        self, student_scores: Tensor, teacher_scores: Tensor, info: TrainerContext
    ):
        infonce_loss, kl_loss = self._compute_terms(student_scores, teacher_scores)
        info.add_loss(Loss("listwise-infonce", infonce_loss, self.weight))
        info.add_loss(Loss("listwise-kl", kl_loss, self.kl_weight))

    def compute(
        self, student_scores: Tensor, teacher_scores: Tensor, context: TrainerContext
    ) -> Tensor:
        infonce_loss, kl_loss = self._compute_terms(student_scores, teacher_scores)
        return self.weight * infonce_loss + self.kl_weight * kl_loss


class DistillationBatchwiseInputs(TypedDict):
    records: ReadOnly[ProductItems]
    tokenized_records: ReadOnly[Optional[TokenizedTexts]]
    teacher_scores: ReadOnly[Tensor]


def distillation_batchwise_collate(
    records: List[ListwiseDistillationSample],
) -> DistillationBatchwiseInputs:
    """Collate ListwiseDistillationSample records into a Cartesian ProductItems batch + (B, 1+K) teacher_scores.

    Document column layout in the resulting (B, B * (1 + K)) score matrix:
      - Columns ``0 .. B - 1``: positives ``[pos_0, pos_1, ..., pos_{B-1}]`` (query ``i``'s positive is at ``(i, i)``).
      - Columns ``B .. B + B*K - 1``: mined hard negatives grouped by query
        (query ``i``'s ``K`` hard negatives are at columns ``B + i*K .. B + (i+1)*K - 1``).
    """
    if not records:
        raise ValueError("distillation_batchwise_collate received an empty records list.")

    first = records[0]
    if not isinstance(first, ListwiseDistillationSample):
        raise TypeError(
            f"distillation_batchwise_collate requires ListwiseDistillationSample, "
            f"got {type(first).__name__}."
        )

    batch_size = len(records)
    docs_per_query = len(first.documents)
    if docs_per_query < 2:
        raise ValueError(
            f"ListwiseDistillationSample must contain at least 2 documents "
            f"(1 positive + >=1 negative), got {docs_per_query}."
        )

    num_negatives = docs_per_query - 1
    batch = ProductItems()
    positives = []
    negatives = []
    teacher_scores = torch.empty(batch_size, docs_per_query, dtype=torch.float32)

    for ix, record in enumerate(records):
        if len(record.documents) != docs_per_query:
            raise ValueError(
                f"Inconsistent document count in distillation_batchwise_collate: "
                f"expected {docs_per_query}, got {len(record.documents)}."
            )
        batch.add_topics(record.query)
        positives.append(record.documents[0].document)
        for neg_doc in record.documents[1:]:
            negatives.append(neg_doc.document)
        teacher_scores[ix] = torch.tensor(
            [doc.score for doc in record.documents], dtype=torch.float32
        )

    relevances = torch.cat(
        (
            torch.eye(batch_size),
            torch.zeros(batch_size, batch_size * num_negatives),
        ),
        dim=1,
    )
    batch.add_documents(*positives)
    batch.add_documents(*negatives)
    batch.set_relevances(relevances)
    return DistillationBatchwiseInputs(
        records=batch, tokenized_records=None, teacher_scores=teacher_scores
    )


class BatchwiseInfoNCEKLLoss(Config):
    """Additive InfoNCE + KL divergence loss for Cartesian in-batch negatives (Mode C).

    Computes InfoNCE over the full ``(B, B * (1 + K))`` Cartesian matrix and KL divergence
    strictly over each query's ``1 + K`` teacher-scored documents (its positive on the
    diagonal and its ``K`` mined hard negatives).
    """

    NAME = "infonce-kl"

    weight: Param[float] = field(default=1.0, ignore_default=True)
    """Weight of the InfoNCE loss term."""

    temperature: Param[float] = field(default=1.0, ignore_default=True)
    """Temperature scaling factor τ for InfoNCE logits."""

    kl_weight: Param[float]
    """Weight λ_KL for the additive KL divergence distillation term (must be > 0)."""

    kl_student_temperature: Param[float] = field(default=1.0, ignore_default=True)
    """Temperature τ_S applied to student logits in the KL divergence term."""

    kl_teacher_temperature: Param[float] = field(default=1.0, ignore_default=True)
    """Temperature τ_T applied to teacher logits in the KL divergence term."""

    def __validate__(self):
        if self.temperature <= 0:
            raise ValueError(
                f"BatchwiseInfoNCEKLLoss temperature must be > 0, got {self.temperature}"
            )
        if self.kl_weight <= 0:
            raise ValueError(
                f"BatchwiseInfoNCEKLLoss kl_weight must be > 0, got {self.kl_weight}"
            )
        if self.kl_student_temperature <= 0:
            raise ValueError(
                f"BatchwiseInfoNCEKLLoss kl_student_temperature must be > 0, got {self.kl_student_temperature}"
            )
        if self.kl_teacher_temperature <= 0:
            raise ValueError(
                f"BatchwiseInfoNCEKLLoss kl_teacher_temperature must be > 0, got {self.kl_teacher_temperature}"
            )

    def initialize(self, context: TrainerContext):
        if context.state.model.outputType != ModuleOutputType.REAL:
            raise NotImplementedError(
                f"BatchwiseInfoNCEKLLoss requires ModuleOutputType.REAL logits, "
                f"got {context.state.model.outputType}."
            )

    def _compute_terms(
        self, scores: Tensor, teacher_scores: Tensor
    ) -> tuple[Tensor, Tensor]:
        if scores.ndim != 2 or teacher_scores.ndim != 2:
            raise ValueError(
                f"BatchwiseInfoNCEKLLoss expected 2D tensors, got scores={tuple(scores.shape)}, "
                f"teacher_scores={tuple(teacher_scores.shape)}."
            )
        batch_size, total_docs = scores.shape
        docs_per_query = teacher_scores.shape[1]
        if teacher_scores.shape[0] != batch_size:
            raise ValueError(
                f"BatchwiseInfoNCEKLLoss batch size mismatch: scores B={batch_size} "
                f"vs teacher_scores B={teacher_scores.shape[0]}."
            )
        if docs_per_query < 2 or total_docs != batch_size * docs_per_query:
            raise ValueError(
                f"BatchwiseInfoNCEKLLoss expected scores shape ({batch_size}, {batch_size * docs_per_query}) "
                f"for docs_per_query={docs_per_query}, got {tuple(scores.shape)}."
            )

        num_negatives = docs_per_query - 1
        row_idx = torch.arange(batch_size, dtype=torch.long, device=scores.device)

        # 1. InfoNCE over full Cartesian matrix (positive for query i is column i)
        infonce_loss = F.cross_entropy(scores / self.temperature, row_idx)

        # 2. Extract (B, 1 + K) student scores for each query's own positive + K hard negatives
        pos_scores = scores[row_idx, row_idx].unsqueeze(1)
        neg_col_idx = (
            batch_size
            + row_idx.unsqueeze(1) * num_negatives
            + torch.arange(num_negatives, device=scores.device).unsqueeze(0)
        )
        neg_scores = scores.gather(1, neg_col_idx)
        kl_student_scores = torch.cat([pos_scores, neg_scores], dim=1)

        kl_loss = _compute_kl_div(
            kl_student_scores,
            teacher_scores,
            self.kl_student_temperature,
            self.kl_teacher_temperature,
        )
        return infonce_loss, kl_loss

    def process(
        self,
        scores: Tensor,
        relevances: Tensor,
        teacher_scores: Tensor,
        context: TrainerContext,
    ):
        infonce_loss, kl_loss = self._compute_terms(scores, teacher_scores)
        context.add_loss(Loss("batch-infonce", infonce_loss, self.weight))
        context.add_loss(Loss("batch-kl", kl_loss, self.kl_weight))

    def compute(
        self,
        scores: Tensor,
        relevances: Tensor,
        teacher_scores: Tensor,
        context: TrainerContext,
    ) -> Tensor:
        infonce_loss, kl_loss = self._compute_terms(scores, teacher_scores)
        return self.weight * infonce_loss + self.kl_weight * kl_loss


class DistillationBatchwiseTrainer(LossTrainer):
    """Batchwise trainer that passes Cartesian scores + per-query teacher scores to BatchwiseInfoNCEKLLoss."""

    lossfn: Param[BatchwiseInfoNCEKLLoss]
    """Batchwise distillation loss function."""

    @initializer
    def initialize(
        self,
        random: np.random.RandomState,
        context: TrainerContext,
    ):
        super().initialize(random, context)
        self.lossfn.initialize(context)
        self.sampler.initialize(random)

        dataset = self.sampler.as_dataset()
        collate_fn = wrap_collate_with_tokenizer(
            self.model, distillation_batchwise_collate, log=logger
        )
        self._create_dataloader(dataset, collate_fn=collate_fn)

    def train_batch(self, inputs: DistillationBatchwiseInputs):
        batch = inputs["records"]
        tokenized_records = inputs.get("tokenized_records")
        teacher_scores = inputs["teacher_scores"]

        if tokenized_records is not None:
            rel_scores = self.model(tokenized=tokenized_records)
        else:
            rel_scores = self.model(batch)

        if torch.isnan(rel_scores).any() or torch.isinf(rel_scores).any():
            self.logger.error(
                "nan or inf relevance score detected. Aborting (batchwise distillation)."
            )
            sys.exit(1)

        batch_scores = rel_scores.reshape(*batch.relevances.shape)
        self.lossfn.process(
            batch_scores,
            batch.relevances.to(batch_scores.device),
            teacher_scores.to(batch_scores.device),
            self.context,
        )
