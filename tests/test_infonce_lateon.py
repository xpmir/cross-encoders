"""Unit tests for the infoNCE_LateOn training recipe, dataset, sampler, and batchwise collation."""

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import datasets
import pytest
import torch
import torch.nn.functional as F

from configuration import CE_FineTuning, Losses, ScorerType
from datamaestro import prepare_dataset
from datamaestro_ir.data.base import ScoredDocument, SimpleTextItem, TextRecord
from datamaestro_ir.data.distillation import ListwiseDistillationSample
from datamaestro_ir.data.lighton import EmbeddingsFineTuningSamples
from samplers import LateOnFineTuningSampler, PreShuffledLateOnDataset
from training_utils import build_lateon_fine_tuning_data, build_trainer
from xpm_torch.losses import ModuleOutputType
from xpm_torch.losses.batchwise import SoftmaxCrossEntropy
from xpmir.letor.distillation.listwise import (
    DistillationListwiseTrainer,
    ListwiseSoftmaxCrossEntropy,
    distillation_listwise_collate,
)
from xpmir.letor.records import PairwiseItem, ProductItems
from xpmir.letor.trainers.batchwise import BatchwiseTrainer, batchwise_collate


def _make_dummy_context(output_type=ModuleOutputType.REAL):
    model = SimpleNamespace(outputType=output_type)
    state = SimpleNamespace(model=model, steps=0)
    return SimpleNamespace(state=state)


def test_softmax_cross_entropy_temperature_and_hash():
    """Verify SoftmaxCrossEntropy temperature scaling and default hash invariance."""
    default_cfg = SoftmaxCrossEntropy.C()
    explicit_one_cfg = SoftmaxCrossEntropy.C(temperature=1.0)
    scaled_cfg = SoftmaxCrossEntropy.C(temperature=0.02)

    assert default_cfg.__xpm__.identifier == explicit_one_cfg.__xpm__.identifier
    assert default_cfg.__xpm__.identifier != scaled_cfg.__xpm__.identifier

    with pytest.raises(ValueError, match="temperature must be > 0"):
        SoftmaxCrossEntropy.C(temperature=0.0).instance()

    loss_inst = scaled_cfg.instance()
    ctx = _make_dummy_context(ModuleOutputType.REAL)
    loss_inst.initialize(ctx)

    torch.manual_seed(0)
    scores = torch.randn(4, 32, requires_grad=True)
    relevances = torch.cat([torch.eye(4), torch.zeros(4, 28)], dim=1)
    targets = torch.arange(4)

    computed = loss_inst.compute(scores, relevances, ctx)
    expected = F.cross_entropy(scores / 0.02, targets)
    assert torch.allclose(computed, expected, atol=1e-6)


def test_listwise_softmax_cross_entropy_temperature_and_hash():
    """Verify ListwiseSoftmaxCrossEntropy temperature scaling and default hash invariance."""
    default_cfg = ListwiseSoftmaxCrossEntropy.C()
    explicit_one_cfg = ListwiseSoftmaxCrossEntropy.C(temperature=1.0)
    scaled_cfg = ListwiseSoftmaxCrossEntropy.C(temperature=0.02)

    assert default_cfg.__xpm__.identifier == explicit_one_cfg.__xpm__.identifier
    assert default_cfg.__xpm__.identifier != scaled_cfg.__xpm__.identifier

    with pytest.raises(ValueError, match="temperature must be > 0"):
        ListwiseSoftmaxCrossEntropy.C(temperature=-1.0).instance()

    loss_inst = scaled_cfg.instance()
    ranker = SimpleNamespace(outputType=ModuleOutputType.REAL)
    loss_inst.initialize(ranker)

    torch.manual_seed(1)
    scores = torch.randn(4, 8, requires_grad=True)
    teacher_scores = torch.zeros(4, 8)
    teacher_scores[:, 0] = 1.0
    targets = torch.zeros(4, dtype=torch.long)

    computed = loss_inst.compute(scores, teacher_scores, None)
    expected = F.cross_entropy(scores / 0.02, targets)
    assert torch.allclose(computed, expected, atol=1e-6)


def test_batchwise_collate_multi_negative_and_pairwise():
    """Verify batchwise_collate handles both PairwiseItem and multi-negative ListwiseDistillationSample."""
    # 1. Multi-negative ListwiseDistillationSample (B=4, 1 pos + 7 neg = 8 docs/query)
    batch_size = 4
    num_neg = 7
    samples = []
    for q_idx in range(batch_size):
        docs = [
            ScoredDocument(TextRecord(text_item=SimpleTextItem(f"pos_{q_idx}")), 1.0)
        ]
        for n_idx in range(num_neg):
            docs.append(
                ScoredDocument(
                    TextRecord(text_item=SimpleTextItem(f"neg_{q_idx}_{n_idx}")), 0.0
                )
            )
        samples.append(
            ListwiseDistillationSample(
                query=TextRecord(text_item=SimpleTextItem(f"query_{q_idx}")),
                documents=docs,
            )
        )

    collated = batchwise_collate(samples)
    records = collated["records"]
    assert isinstance(records, ProductItems)
    assert len(records.unique_topics) == batch_size
    assert len(records.unique_documents) == batch_size * (1 + num_neg)
    assert records.relevances.shape == (batch_size, batch_size * (1 + num_neg))
    assert torch.equal(records.relevances[:, :batch_size], torch.eye(batch_size))
    assert torch.equal(
        records.relevances[:, batch_size:],
        torch.zeros(batch_size, batch_size * num_neg),
    )
    # First B documents are the positives in order
    for q_idx in range(batch_size):
        assert records.unique_documents[q_idx]["text_item"].text == f"pos_{q_idx}"

    # 2. PairwiseItem compatibility (B=3, 1 pos + 1 neg)
    pairwise_samples = [
        PairwiseItem(
            TextRecord(text_item=SimpleTextItem(f"q_{i}")),
            TextRecord(text_item=SimpleTextItem(f"p_{i}")),
            TextRecord(text_item=SimpleTextItem(f"n_{i}")),
        )
        for i in range(3)
    ]
    pw_collated = batchwise_collate(pairwise_samples)["records"]
    assert pw_collated.relevances.shape == (3, 6)
    assert torch.equal(pw_collated.relevances[:, :3], torch.eye(3))
    assert torch.equal(pw_collated.relevances[:, 3:], torch.zeros(3, 3))


def test_embeddings_fine_tuning_dataset_registration_and_join():
    """Verify datamaestro registration and table-joining logic for EmbeddingsFineTuningSamples."""
    ds_cfg = prepare_dataset(
        "ai.lighton.embeddings_fine_tuning[name=fiqa_en,streaming=false]",
        download=False,
    )
    assert isinstance(ds_cfg, EmbeddingsFineTuningSamples)
    assert ds_cfg.repo_id == "lightonai/embeddings-fine-tuning-filtered-en"
    assert ds_cfg.name == "fiqa_en"
    assert ds_cfg.num_negatives == 10

    # Verify prepare_dataset(..., download=True) triggers hf_download_and_prepare for all 3 tables
    with patch(
        "datamaestro_ir.data.lighton.hf_download_and_prepare"
    ) as mock_dl:
        ds_dl = prepare_dataset(
            "ai.lighton.embeddings_fine_tuning[name=fiqa_en,streaming=false]",
            download=True,
        )
        assert isinstance(ds_dl, EmbeddingsFineTuningSamples)
        assert mock_dl.call_count == 3
        called_tables = [c.args[1] for c in mock_dl.call_args_list]
        assert called_tables == ["queries", "documents", "scores"]
        assert all(
            c.kwargs.get("split") == "fiqa_en" for c in mock_dl.call_args_list
        )

    # Verify is_prepared() checks all 3 tables
    with patch(
        "datamaestro_ir.data.lighton.hf_is_prepared",
        side_effect=lambda src, table, split=None: table != "scores",
    ):
        assert ds_cfg.is_prepared() is False
    with patch(
        "datamaestro_ir.data.lighton.hf_is_prepared",
        return_value=True,
    ):
        assert ds_cfg.is_prepared() is True

    # Mock _load_table to test joining queries, documents, and scores tables
    queries_table = datasets.Dataset.from_dict(
        {"query_id": [10, 20], "query": ["What is ETF?", "How to value bonds?"]}
    )
    documents_table = datasets.Dataset.from_dict(
        {
            "document_id": list(range(100, 115)),
            "document": [f"Passage text {i}" for i in range(100, 115)],
        }
    )
    scores_table = datasets.Dataset.from_dict(
        {
            "query_id": [10, 20],
            "document_ids": [list(range(100, 111)), list(range(101, 112))],
            "scores": [[0.9 - 0.05 * i for i in range(11)] for _ in range(2)],
            "rerank_scores": [[10.0 - i for i in range(11)] for _ in range(2)],
        }
    )

    inst = ds_cfg.instance()
    with patch.object(
        EmbeddingsFineTuningSamples,
        "_load_table",
        side_effect=lambda t: {
            "queries": queries_table,
            "documents": documents_table,
            "scores": scores_table,
        }[t],
    ):
        joined = inst.data
        assert len(joined) == 2
        row0 = joined[0]
        assert row0["query"] == "What is ETF?"
        assert row0["positive"] == "Passage text 100"
        assert row0["negative_0"] == "Passage text 101"
        assert row0["negative_9"] == "Passage text 110"
        assert len(row0["teacher_scores"]) == 11


def test_preshuffled_lateon_dataset_and_sampler(tmp_path):
    """Verify PreShuffledLateOnDataset negative sampling, sharding, and LateOnFineTuningSampler."""
    num_rows = 20
    data_dict = {
        "query": [f"query_{i}" for i in range(num_rows)],
        "positive": [f"pos_{i}" for i in range(num_rows)],
        "teacher_scores": [[1.0] + [0.0] * 10 for _ in range(num_rows)],
    }
    for neg_idx in range(10):
        data_dict[f"negative_{neg_idx}"] = [
            f"neg_{i}_{neg_idx}" for i in range(num_rows)
        ]

    hf_ds = datasets.Dataset.from_dict(data_dict)
    saved_dir = tmp_path / "shuffled_lateon"
    hf_ds.save_to_disk(str(saved_dir))

    ds_cfg = EmbeddingsFineTuningSamples.C(
        id="",
        repo_id="lightonai/embeddings-fine-tuning-filtered-en",
        name="fiqa_en",
        local_path=saved_dir,
        streaming=False,
    )
    sampler_cfg = LateOnFineTuningSampler.C(
        dataset=ds_cfg,
        negatives_per_query=7,
        seed=42,
    )
    sampler = sampler_cfg.instance()
    sharded_ds = sampler.as_dataset(global_batch_size=4)

    it0 = sharded_ds.iter_shard(shard_id=0, num_shards=2)
    it1 = sharded_ds.iter_shard(shard_id=1, num_shards=2)

    s0 = next(it0)
    s1 = next(it1)
    assert isinstance(s0, ListwiseDistillationSample)
    assert len(s0.documents) == 8  # 1 pos + 7 sampled negatives
    assert s0.query["text_item"].text == "query_0"
    assert s0.documents[0].document["text_item"].text == "pos_0"
    assert s0.documents[0].score == 1.0
    assert all(d.score == 0.0 for d in s0.documents[1:])
    # Ensure sampled negatives are distinct
    neg_texts = [d.document["text_item"].text for d in s0.documents[1:]]
    assert len(set(neg_texts)) == 7

    assert s1.query["text_item"].text == "query_2"
    assert s1.documents[0].document["text_item"].text == "pos_2"


def test_build_trainer_infonce_lateon(tmp_path):
    """Verify build_trainer constructs BatchwiseTrainer (in-batch=True) or DistillationListwiseTrainer (in-batch=False)."""
    dummy_ds = EmbeddingsFineTuningSamples.C(
        id="",
        repo_id="lightonai/embeddings-fine-tuning-filtered-en",
        name="fiqa_en",
        local_path=tmp_path,
        streaming=False,
    )
    build_lateon_fine_tuning_data.cache_clear()

    with patch("training_utils.build_lateon_fine_tuning_data", return_value=dummy_ds):
        cfg = CE_FineTuning()
        cfg.learner.loss = Losses.infoNCE_LateOn.value
        cfg.learner.optimization.batch_size = 128
        cfg.normalize_docs_per_batch = False
        cfg.negatives_per_query = 7
        cfg.infonce_temperature = 0.02
        cfg.in_batch_negatives = True
        cfg.scorer_type = ScorerType.stMultiVectorEncoder.value

        trainer_cfg = build_trainer(cfg)
        assert isinstance(trainer_cfg, BatchwiseTrainer)
        assert trainer_cfg.batch_size == 128
        assert isinstance(trainer_cfg.lossfn, SoftmaxCrossEntropy)
        assert trainer_cfg.lossfn.temperature == pytest.approx(0.02)
        assert isinstance(trainer_cfg.sampler, LateOnFineTuningSampler)
        assert trainer_cfg.sampler.negatives_per_query == 7

        # Test with in_batch_negatives=False and normalize_docs_per_batch=True
        cfg.in_batch_negatives = False
        cfg.normalize_docs_per_batch = True
        trainer_listwise = build_trainer(cfg)
        assert isinstance(trainer_listwise, DistillationListwiseTrainer)
        assert trainer_listwise.batch_size == 128 // 8
        assert isinstance(trainer_listwise.lossfn, ListwiseSoftmaxCrossEntropy)
        assert trainer_listwise.lossfn.temperature == pytest.approx(0.02)

        # Test with in_batch_negatives=True and normalize_docs_per_batch=True (sampled_inbatch_negs is None)
        # Budget = 128 pairs, passages_per_query = 8 -> queries = isqrt(128 // 8) = 4
        # Total pairs scored = 4 * (4 * 8) = 128 pairs
        cfg.in_batch_negatives = True
        cfg.sampled_inbatch_negs = None
        cfg.normalize_docs_per_batch = True
        trainer_in_batch_norm = build_trainer(cfg)
        assert isinstance(trainer_in_batch_norm, BatchwiseTrainer)
        assert trainer_in_batch_norm.batch_size == math.isqrt(128 // 8)  # 4
        assert trainer_in_batch_norm.batch_size * (trainer_in_batch_norm.batch_size * 8) == 128

        # Test with in_batch_negatives=True overridden by sampled_inbatch_negs == 0
        cfg.in_batch_negatives = True
        cfg.sampled_inbatch_negs = 0
        cfg.normalize_docs_per_batch = True
        trainer_override_zero = build_trainer(cfg)
        assert isinstance(trainer_override_zero, DistillationListwiseTrainer)
        assert cfg.in_batch_negatives is False
        assert trainer_override_zero.batch_size == 128 // 8
        assert isinstance(trainer_override_zero.lossfn, ListwiseSoftmaxCrossEntropy)

        # Test with in_batch_negatives=True overridden by sampled_inbatch_negs > 0
        # Budget = 128 pairs, passages_per_query = 1 + 7 + 8 = 16 -> queries = 128 // 16 = 8
        # Total pairs scored = 8 * 16 = 128 pairs
        cfg.in_batch_negatives = True
        cfg.sampled_inbatch_negs = 8
        cfg.normalize_docs_per_batch = True
        trainer_sampled = build_trainer(cfg)
        assert isinstance(trainer_sampled, DistillationListwiseTrainer)
        assert cfg.in_batch_negatives is False
        assert trainer_sampled.batch_size == 128 // 16  # 8
        assert trainer_sampled.sampled_inbatch_negs == 8
        assert isinstance(trainer_sampled.lossfn, ListwiseSoftmaxCrossEntropy)

        # Test validation for negative sampled_inbatch_negs
        cfg.sampled_inbatch_negs = -1
        with pytest.raises(ValueError, match="sampled_inbatch_negs must be >= 0 or None"):
            build_trainer(cfg)


from xpm_torch.base import Sampler


class _DummyPairwiseSampler(Sampler[PairwiseItem]):
    pass


def test_build_trainer_infonce_normalization():
    """Verify Losses.infoNCE normalizes batch_size to keep total scored pairs == optimization.batch_size."""
    with patch("training_utils.msmarco_v1_docpairs_efficient_sampler") as mock_sampler:
        mock_sampler.return_value = _DummyPairwiseSampler.C()
        cfg = CE_FineTuning()
        cfg.learner.loss = Losses.infoNCE.value
        cfg.learner.optimization.batch_size = 128

        # normalize_docs_per_batch = True:
        # passages_per_query = 2 -> queries = isqrt(128 // 2) = 8
        # Total pairs scored = 8 * (8 * 2) = 128 pairs
        cfg.normalize_docs_per_batch = True
        trainer_norm = build_trainer(cfg)
        assert isinstance(trainer_norm, BatchwiseTrainer)
        assert trainer_norm.batch_size == math.isqrt(128 // 2)  # 8
        assert trainer_norm.batch_size * (trainer_norm.batch_size * 2) == 128

        # normalize_docs_per_batch = False:
        cfg.normalize_docs_per_batch = False
        trainer_unnorm = build_trainer(cfg)
        assert trainer_unnorm.batch_size == 128


def test_fabric_apply_to_collection_product_and_base_items():
    """Verify Lightning Fabric's apply_to_collection & move_data_to_device work on ProductItems and BaseItems."""
    from collections.abc import Sequence
    from lightning_utilities.core.apply_func import apply_to_collection
    from lightning.fabric.utilities.apply_func import move_data_to_device
    from xpmir.letor.records import (
        ListwiseItem,
        ListwiseItems,
        PairwiseItems,
        PointwiseItem,
        PointwiseItems,
    )

    def _rec(text: str):
        return TextRecord(text_item=SimpleTextItem(text))

    samples = [
        ListwiseDistillationSample(
            query=_rec("Query 0"),
            documents=[
                ScoredDocument(_rec("Pos 0"), 1.0),
                ScoredDocument(_rec("Neg 0.1"), 0.0),
            ],
        ),
        ListwiseDistillationSample(
            query=_rec("Query 1"),
            documents=[
                ScoredDocument(_rec("Pos 1"), 1.0),
                ScoredDocument(_rec("Neg 1.1"), 0.0),
            ],
        ),
    ]
    batch_inputs = batchwise_collate(samples)
    product_items = batch_inputs["records"]

    # 1. BaseItems should NOT be treated as a collections.abc.Sequence
    assert not isinstance(product_items, Sequence)

    # 2. Fabric AMP convert_input uses apply_to_collection(..., dtype=torch.Tensor)
    dummy_tensor = torch.ones(2, 4, dtype=torch.float32)
    args, kwargs = apply_to_collection(
        ((product_items,), {"tokenized": {"ids": dummy_tensor}}),
        dtype=torch.Tensor,
        function=lambda t: t.to(torch.bfloat16),
    )
    assert args[0] is product_items
    assert kwargs["tokenized"]["ids"].dtype == torch.bfloat16

    # 3. _FabricDataLoader uses move_data_to_device
    moved = move_data_to_device(batch_inputs, torch.device("cpu"))
    assert moved["records"] is product_items
    assert moved["records"].relevances.shape == (2, 4)

    # 4. ProductItems(list(product_items)) reconstruction preserves topics, documents, and relevances
    reconstructed = ProductItems(list(product_items))
    assert len(reconstructed.unique_topics) == 2
    assert len(list(reconstructed.unique_documents)) == 4
    assert torch.allclose(reconstructed.relevances, product_items.relevances)

    # 5. PointwiseItems, PairwiseItems, ListwiseItems also pass through apply_to_collection untouched
    pw = PointwiseItems([PointwiseItem(_rec("Q0"), _rec("D0"), 1.0)])
    pair = PairwiseItems([PairwiseItem(_rec("Q0"), _rec("P0"), _rec("N0"))])
    lw = ListwiseItems([ListwiseItem(_rec("Q0"), [_rec("D0")])])
    for container in (pw, pair, lw):
        assert not isinstance(container, Sequence)
        out = apply_to_collection(container, dtype=torch.Tensor, function=lambda t: t)
        assert out is container


def test_distillation_listwise_collate_sampled_inbatch_negs():
    """Verify distillation_listwise_collate samples in-batch negatives from the full pool of other queries' documents."""
    batch_size = 4
    num_hard_neg = 3
    samples = []
    for q_idx in range(batch_size):
        docs = [
            ScoredDocument(TextRecord(text_item=SimpleTextItem(f"pos_{q_idx}")), 1.0)
        ]
        for n_idx in range(num_hard_neg):
            docs.append(
                ScoredDocument(
                    TextRecord(text_item=SimpleTextItem(f"neg_{q_idx}_{n_idx}")), 0.0
                )
            )
        samples.append(
            ListwiseDistillationSample(
                query=TextRecord(text_item=SimpleTextItem(f"query_{q_idx}")),
                documents=docs,
            )
        )

    # 1. Zero in-batch negatives: exact standard listwise behavior
    zero_collated = distillation_listwise_collate(samples, sampled_inbatch_negs=0)
    assert zero_collated["teacher_scores"].shape == (batch_size, 1 + num_hard_neg)
    assert len(list(zero_collated["records"])) == batch_size * (1 + num_hard_neg)

    # 2. Sample M=2 in-batch negatives from other queries' documents (pool size per query = 3 * 4 = 12)
    sampled_m = 2
    collated = distillation_listwise_collate(samples, sampled_inbatch_negs=sampled_m)
    teacher_scores = collated["teacher_scores"]
    records = list(collated["records"])

    expected_docs_per_query = 1 + num_hard_neg + sampled_m  # 1 + 3 + 2 = 6
    assert teacher_scores.shape == (batch_size, expected_docs_per_query)
    assert len(records) == batch_size * expected_docs_per_query

    for q_idx in range(batch_size):
        # First column is 1.0 (positive), rest are 0.0
        assert teacher_scores[q_idx, 0].item() == 1.0
        assert torch.all(teacher_scores[q_idx, 1:] == 0.0)

        # Slice records for this query
        q_records = records[q_idx * expected_docs_per_query : (q_idx + 1) * expected_docs_per_query]
        assert q_records[0].query["text_item"].text == f"query_{q_idx}"
        assert q_records[0].document["text_item"].text == f"pos_{q_idx}"
        assert q_records[0].relevance == 1.0

        # Next num_hard_neg records are mined hard negatives
        for n_idx in range(num_hard_neg):
            assert q_records[1 + n_idx].document["text_item"].text == f"neg_{q_idx}_{n_idx}"
            assert q_records[1 + n_idx].relevance == 0.0

        # Last sampled_m records are in-batch negatives sampled from other queries
        for m_idx in range(sampled_m):
            inbatch_doc_text = q_records[1 + num_hard_neg + m_idx].document["text_item"].text
            assert q_records[1 + num_hard_neg + m_idx].relevance == 0.0
            # Ensure it did NOT come from this query's own positive or own hard negatives
            assert inbatch_doc_text != f"pos_{q_idx}"
            assert inbatch_doc_text not in {f"neg_{q_idx}_{k}" for k in range(num_hard_neg)}


def test_distillation_listwise_collate_validation():
    """Verify validation checks on distillation_listwise_collate."""
    with pytest.raises(ValueError, match="empty samples list"):
        distillation_listwise_collate([])

    single_sample = [
        ListwiseDistillationSample(
            query=TextRecord(text_item=SimpleTextItem("q0")),
            documents=[
                ScoredDocument(TextRecord(text_item=SimpleTextItem("p0")), 1.0),
                ScoredDocument(TextRecord(text_item=SimpleTextItem("n0")), 0.0),
            ],
        )
    ]
    with pytest.raises(ValueError, match="Expected batch_size >= 2"):
        distillation_listwise_collate(single_sample, sampled_inbatch_negs=1)

    # 2 samples with 2 docs each -> pool from other query is 1 * 2 = 2 docs
    samples_pair = [
        ListwiseDistillationSample(
            query=TextRecord(text_item=SimpleTextItem(f"q{i}")),
            documents=[
                ScoredDocument(TextRecord(text_item=SimpleTextItem(f"p{i}")), 1.0),
                ScoredDocument(TextRecord(text_item=SimpleTextItem(f"n{i}")), 0.0),
            ],
        )
        for i in range(2)
    ]
    with pytest.raises(ValueError, match="cannot exceed available documents"):
        distillation_listwise_collate(samples_pair, sampled_inbatch_negs=3)


def test_distillation_listwise_trainer_hash_invariance():
    """Verify Experimaestro hash invariance when sampled_inbatch_negs uses default 0."""
    sampler = _DummyPairwiseSampler.C()
    loss = ListwiseSoftmaxCrossEntropy.C()
    t_default = DistillationListwiseTrainer.C(lossfn=loss, sampler=sampler)
    t_zero = DistillationListwiseTrainer.C(lossfn=loss, sampler=sampler, sampled_inbatch_negs=0)
    t_sampled = DistillationListwiseTrainer.C(lossfn=loss, sampler=sampler, sampled_inbatch_negs=4)

    assert t_default.__xpm__.identifier == t_zero.__xpm__.identifier
    assert t_default.__xpm__.identifier != t_sampled.__xpm__.identifier
