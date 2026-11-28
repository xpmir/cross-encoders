"""Unit tests for typed per-recipe configs (`recipes.py`) and InfoNCE+KL distillation (`infonce_kl.py`)."""

from types import SimpleNamespace
from unittest.mock import patch

import datasets
import pytest
import torch
import torch.nn.functional as F
from pydantic import ValidationError

from configuration import CE_FineTuning, Losses, ScorerType
from datamaestro_ir.data.base import ScoredDocument, SimpleTextItem, TextRecord
from datamaestro_ir.data.distillation import ListwiseDistillationSample
from datamaestro_ir.data.lighton import EmbeddingsFineTuningSamples
from experimaestro.experiments.cli import validate_attrs
from experimaestro.experiments.grid import generate_grid
from infonce_kl import (
    BatchwiseInfoNCEKLLoss,
    DistillationBatchwiseTrainer,
    ListwiseInfoNCEKLLoss,
    distillation_batchwise_collate,
)
from recipes import (
    BaseRecipe,
    InfoNCELateOnRecipe,
    MixedbreadMSERecipe,
    MixedbreadPearsonRecipe,
    RECIPE_REGISTRY,
    resolve_recipe,
    resolve_recipe_name,
)
from samplers import LateOnFineTuningSampler, PreShuffledLateOnDataset
from training_utils import build_lateon_fine_tuning_data, build_trainer
from xpm_torch.losses import ModuleOutputType
from xpm_torch.losses.batchwise import SoftmaxCrossEntropy
from xpmir.letor.distillation.listwise import (
    DistillationListwiseTrainer,
    ListwiseSoftmaxCrossEntropy,
)
from xpmir.letor.trainers.batchwise import BatchwiseTrainer


class _RecordingContext:
    """Minimal TrainerContext stub that records Loss objects passed to add_loss."""

    def __init__(self, output_type=ModuleOutputType.REAL):
        self.state = SimpleNamespace(model=SimpleNamespace(outputType=output_type), steps=0)
        self.losses = []

    def add_loss(self, loss):
        self.losses.append(loss)


# ---------------------------------------------------------------------------
# 1. Per-recipe schema validation, dynamic factory, and generate_grid
# ---------------------------------------------------------------------------


def test_all_losses_registered_in_recipe_registry():
    """Every Losses enum value must be registered in RECIPE_REGISTRY."""
    expected = {e.value for e in Losses}
    assert set(RECIPE_REGISTRY.keys()) == expected


def test_validate_attrs_and_factory_strict_schema():
    """Valid per-recipe dicts instantiate exact subclasses; invalid params raise ValidationError."""
    cfg = validate_attrs(
        CE_FineTuning,
        {
            "recipe": {
                "name": "infoNCE_LateOn",
                "kl_weight": 0.5,
                "temperature": 1.0,
                "sampled_inbatch_negs": 7,
            }
        },
    )
    assert isinstance(cfg.recipe, InfoNCELateOnRecipe)
    assert resolve_recipe_name(cfg) == "infoNCE_LateOn"

    # Invalid parameter for MSE_mixedbread_large (kl_weight is forbidden)
    with pytest.raises(ValidationError):
        validate_attrs(
            CE_FineTuning,
            {"recipe": {"name": "MSE_mixedbread_large", "kl_weight": 0.5}},
        )

    # Invalid parameter for infoNCE_LateOn (pearson_eps is forbidden)
    with pytest.raises(ValidationError):
        validate_attrs(
            CE_FineTuning,
            {"recipe": {"name": "infoNCE_LateOn", "pearson_eps": 1e-5}},
        )

    # Dynamic factory rejects unknown recipe names and extra params
    with pytest.raises(ValueError, match="Unknown recipe name"):
        BaseRecipe.from_dict({"name": "nonexistent_recipe"})

    with pytest.raises(ValidationError):
        BaseRecipe.from_dict({"name": "MSE_mixedbread_large", "kl_weight": 0.2})

    rec = BaseRecipe.from_dict({"name": "pearson_mixedbread_large", "pearson_eps": 1e-5})
    assert isinstance(rec, MixedbreadPearsonRecipe)


def test_generate_grid_nested_recipe_and_cross_recipe_config_dicts():
    """generate_grid works for both nested recipe.kl_weight sweeps and cross-recipe config_dicts."""
    # 1. Single recipe with nested grid sweep
    cfg_nested = validate_attrs(
        CE_FineTuning,
        {
            "recipe": {
                "name": "infoNCE_LateOn",
                "sampled_inbatch_negs": 7,
                "temperature": 1.0,
            },
            "grid_search": {"recipe.kl_weight": [0.0, 0.5, 1.0]},
        },
    )
    specs, tags = generate_grid(cfg_nested)
    assert len(specs) == 3
    assert [s.recipe.kl_weight for s in specs] == [0.0, 0.5, 1.0]
    assert [t["recipe.kl_weight"] for t in tags] == [0.0, 0.5, 1.0]
    assert all(isinstance(s.recipe, InfoNCELateOnRecipe) for s in specs)

    # 2. Switching recipes via config_dicts (factory resolves dicts to typed subclasses)
    cfg_switch = validate_attrs(
        CE_FineTuning,
        {
            "grid_search": {
                "config_dicts": [
                    {"recipe": {"name": "MSE_mixedbread_large"}},
                    {
                        "recipe": {
                            "name": "infoNCE_LateOn",
                            "kl_weight": 0.5,
                            "sampled_inbatch_negs": 7,
                        }
                    },
                ]
            }
        },
    )
    specs_sw, _ = generate_grid(cfg_switch)
    assert len(specs_sw) == 2
    r0 = resolve_recipe(specs_sw[0])
    r1 = resolve_recipe(specs_sw[1])
    assert isinstance(r0, MixedbreadMSERecipe)
    assert isinstance(r1, InfoNCELateOnRecipe)
    assert r1.kl_weight == pytest.approx(0.5)
    assert r1.sampled_inbatch_negs == 7


def test_resolve_recipe_rejects_legacy_conflicts(caplog):
    """Mixing cfg.recipe with non-default legacy top-level fields raises ValueError; inherited learner.loss warns."""
    cfg = CE_FineTuning()
    cfg.recipe = InfoNCELateOnRecipe(kl_weight=0.5)
    cfg.infonce_temperature = 0.05  # non-default legacy field
    with pytest.raises(ValueError, match="Conflicting recipe configuration"):
        resolve_recipe(cfg)

    # Inherited learner.loss (e.g. from _common.yaml) is overridden cleanly with a warning
    cfg2 = CE_FineTuning()
    cfg2.recipe = InfoNCELateOnRecipe(kl_weight=0.5)
    cfg2.learner.loss = Losses.MSE_mixedbread_large.value
    resolved = resolve_recipe(cfg2)
    assert isinstance(resolved, InfoNCELateOnRecipe)
    assert "overrides inherited/legacy" in caplog.text


def test_infonce_lateon_recipe_range_validation():
    """InfoNCELateOnRecipe.validate() rejects invalid scalar values."""
    with pytest.raises(ValueError, match="kl_weight must be >= 0"):
        InfoNCELateOnRecipe(kl_weight=-0.1).validate()
    with pytest.raises(ValueError, match="kl_student_temperature must be > 0"):
        InfoNCELateOnRecipe(kl_student_temperature=0.0).validate()
    with pytest.raises(ValueError, match="kl_teacher_temperature must be > 0"):
        InfoNCELateOnRecipe(kl_teacher_temperature=-1.0).validate()
    with pytest.raises(ValueError, match="negatives_per_query"):
        InfoNCELateOnRecipe(negatives_per_query=11).validate()


# ---------------------------------------------------------------------------
# 2. Sampler teacher scores & fail-loud checks
# ---------------------------------------------------------------------------


def test_preshuffled_lateon_dataset_teacher_scores(tmp_path):
    """PreShuffledLateOnDataset attaches exact teacher scores when use_teacher_scores=True."""
    num_rows = 4
    data_dict = {
        "query": [f"q_{i}" for i in range(num_rows)],
        "positive": [f"pos_{i}" for i in range(num_rows)],
        "teacher_scores": [
            [10.0 + i] + [float(j) - 5.0 for j in range(10)] for i in range(num_rows)
        ],
    }
    for neg_idx in range(10):
        data_dict[f"negative_{neg_idx}"] = [f"neg_{i}_{neg_idx}" for i in range(num_rows)]

    hf_ds = datasets.Dataset.from_dict(data_dict)
    saved_dir = tmp_path / "shuffled_lateon_teacher"
    hf_ds.save_to_disk(str(saved_dir))

    ds_cfg = EmbeddingsFineTuningSamples.C(
        id="",
        repo_id="lightonai/embeddings-fine-tuning-filtered-en",
        name="fiqa_en",
        local_path=saved_dir,
        streaming=False,
    )

    # Hash invariance check: default vs explicit False are identical; True differs
    s_default = LateOnFineTuningSampler.C(dataset=ds_cfg, negatives_per_query=7, seed=42)
    s_false = LateOnFineTuningSampler.C(
        dataset=ds_cfg, negatives_per_query=7, seed=42, use_teacher_scores=False
    )
    s_true = LateOnFineTuningSampler.C(
        dataset=ds_cfg, negatives_per_query=7, seed=42, use_teacher_scores=True
    )
    assert s_default.__xpm__.identifier == s_false.__xpm__.identifier
    assert s_default.__xpm__.identifier != s_true.__xpm__.identifier

    # Verify extracted scores match sampled negative indices
    it = s_true.instance().as_dataset(global_batch_size=2).iter_shard(0, 1)
    sample = next(it)
    assert sample.documents[0].score == pytest.approx(10.0)
    for doc in sample.documents[1:]:
        neg_idx = int(doc.document["text_item"].text.split("_")[-1])
        assert doc.score == pytest.approx(float(neg_idx) - 5.0)

    # Fail loudly on missing teacher_scores column
    bad_ds = datasets.Dataset.from_dict(
        {k: v for k, v in data_dict.items() if k != "teacher_scores"}
    )
    ds_no_scores = PreShuffledLateOnDataset(
        bad_ds, negatives_per_query=3, total_negatives=10, use_teacher_scores=True
    )
    with pytest.raises(KeyError, match="teacher_scores"):
        next(ds_no_scores.iter_shard(0, 1))

    # Fail loudly on NaN teacher score
    nan_dict = dict(data_dict)
    nan_dict["teacher_scores"] = [[float("nan")] + [0.0] * 10 for _ in range(num_rows)]
    ds_nan = PreShuffledLateOnDataset(
        datasets.Dataset.from_dict(nan_dict),
        negatives_per_query=3,
        total_negatives=10,
        use_teacher_scores=True,
    )
    with pytest.raises(ValueError, match="Non-finite teacher score"):
        next(ds_nan.iter_shard(0, 1))


# ---------------------------------------------------------------------------
# 3. ListwiseInfoNCEKLLoss (Modes A & B): exact values, logging, grad isolation
# ---------------------------------------------------------------------------


def test_listwise_infonce_kl_loss_values_and_gradient_isolation():
    """Verify InfoNCE over all 1+K+M cols, KL strictly over 1+K cols, and zero KL grad on in-batch negs."""
    B, K_docs, M_inbatch = 4, 8, 5
    tau_nce = 0.5
    tau_s = 1.0
    tau_t = 2.0
    kl_w = 0.7

    loss_cfg = ListwiseInfoNCEKLLoss.C(
        temperature=tau_nce,
        kl_weight=kl_w,
        kl_student_temperature=tau_s,
        kl_teacher_temperature=tau_t,
        num_kl_docs=K_docs,
    )
    loss_inst = loss_cfg.instance()
    loss_inst.initialize(SimpleNamespace(outputType=ModuleOutputType.REAL))

    torch.manual_seed(42)
    student_scores = torch.randn(B, K_docs + M_inbatch, requires_grad=True)
    teacher_scores = torch.randn(B, K_docs + M_inbatch)
    # Put bogus values in the sampled in-batch negative columns to verify KL ignores them
    teacher_scores[:, K_docs:] = 0.0

    ctx = _RecordingContext()
    loss_inst.process(student_scores, teacher_scores, ctx)

    assert len(ctx.losses) == 2
    assert ctx.losses[0].name == "listwise-infonce"
    assert ctx.losses[0].weight == pytest.approx(1.0)
    assert ctx.losses[1].name == "listwise-kl"
    assert ctx.losses[1].weight == pytest.approx(kl_w)

    expected_nce = F.cross_entropy(
        student_scores / tau_nce, torch.zeros(B, dtype=torch.long)
    )
    expected_kl = F.kl_div(
        F.log_softmax(student_scores[:, :K_docs] / tau_s, dim=-1),
        F.softmax(teacher_scores[:, :K_docs] / tau_t, dim=-1),
        reduction="batchmean",
    )
    assert torch.allclose(ctx.losses[0].value, expected_nce, atol=1e-6)
    assert torch.allclose(ctx.losses[1].value, expected_kl, atol=1e-6)

    # Check gradient isolation: KL loss must have ZERO gradient on columns [K_docs:]
    kl_grads = torch.autograd.grad(ctx.losses[1].value, student_scores, retain_graph=True)[0]
    assert torch.all(kl_grads[:, K_docs:] == 0.0)
    assert kl_grads[:, :K_docs].abs().sum() > 0.0

    # Check InfoNCE has non-zero gradients on sampled in-batch negative columns [K_docs:]
    nce_grads = torch.autograd.grad(ctx.losses[0].value, student_scores)[0]
    assert nce_grads[:, K_docs:].abs().sum() > 0.0


# ---------------------------------------------------------------------------
# 4. BatchwiseInfoNCEKLLoss + distillation_batchwise_collate (Mode C)
# ---------------------------------------------------------------------------


def test_batchwise_infonce_kl_collate_and_loss():
    """Verify Cartesian collate + exact diagonal/hard-neg extraction in BatchwiseInfoNCEKLLoss."""
    B, K = 3, 4
    docs_per_query = 1 + K
    samples = []
    torch.manual_seed(7)
    raw_teacher = torch.randn(B, docs_per_query)

    for q_idx in range(B):
        docs = [
            ScoredDocument(
                TextRecord(text_item=SimpleTextItem(f"pos_{q_idx}")),
                float(raw_teacher[q_idx, 0]),
            )
        ]
        for n_idx in range(K):
            docs.append(
                ScoredDocument(
                    TextRecord(text_item=SimpleTextItem(f"neg_{q_idx}_{n_idx}")),
                    float(raw_teacher[q_idx, 1 + n_idx]),
                )
            )
        samples.append(
            ListwiseDistillationSample(
                query=TextRecord(text_item=SimpleTextItem(f"q_{q_idx}")),
                documents=docs,
            )
        )

    collated = distillation_batchwise_collate(samples)
    batch = collated["records"]
    teacher_scores = collated["teacher_scores"]
    assert batch.relevances.shape == (B, B * docs_per_query)
    assert teacher_scores.shape == (B, docs_per_query)
    assert torch.allclose(teacher_scores, raw_teacher, atol=1e-6)

    loss_inst = BatchwiseInfoNCEKLLoss.C(
        temperature=0.5,
        kl_weight=0.4,
        kl_student_temperature=1.0,
        kl_teacher_temperature=1.5,
    ).instance()
    ctx = _RecordingContext()
    loss_inst.initialize(ctx)

    scores = torch.randn(B, B * docs_per_query, requires_grad=True)
    loss_inst.process(scores, batch.relevances, teacher_scores, ctx)

    assert len(ctx.losses) == 2
    assert ctx.losses[0].name == "batch-infonce"
    assert ctx.losses[0].weight == pytest.approx(1.0)
    assert ctx.losses[1].name == "batch-kl"
    assert ctx.losses[1].weight == pytest.approx(0.4)

    expected_nce = F.cross_entropy(scores / 0.5, torch.arange(B))
    # Manual per-query extraction of positive (i, i) and hard negatives (B + i*K .. B + (i+1)*K - 1)
    manual_kl_student = torch.stack(
        [
            torch.cat([scores[i, i : i + 1], scores[i, B + i * K : B + (i + 1) * K]])
            for i in range(B)
        ],
        dim=0,
    )
    expected_kl = F.kl_div(
        F.log_softmax(manual_kl_student / 1.0, dim=-1),
        F.softmax(teacher_scores / 1.5, dim=-1),
        reduction="batchmean",
    )
    assert torch.allclose(ctx.losses[0].value, expected_nce, atol=1e-6)
    assert torch.allclose(ctx.losses[1].value, expected_kl, atol=1e-6)

    # Verify gradients flow through both InfoNCE and KL
    total = ctx.losses[0].weight * ctx.losses[0].value + ctx.losses[1].weight * ctx.losses[1].value
    total.backward()
    assert scores.grad is not None and scores.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# 5. build_trainer integration across all 3 InfoNCE+KL modes
# ---------------------------------------------------------------------------


def test_build_trainer_infonce_kl_all_three_modes(tmp_path):
    """Verify build_trainer routes kl_weight > 0 to InfoNCE+KL trainers across Modes A, B, and C."""
    dummy_ds = EmbeddingsFineTuningSamples.C(
        id="dummy",
        repo_id="lightonai/embeddings-fine-tuning-filtered-en",
        name="fiqa_en",
        local_path=tmp_path,
        streaming=False,
    )
    build_lateon_fine_tuning_data.cache_clear()

    with patch("training_utils.build_lateon_fine_tuning_data", return_value=dummy_ds):
        # Mode A: pure listwise with KL
        cfg_a = CE_FineTuning()
        cfg_a.learner.optimization.batch_size = 128
        cfg_a.recipe = InfoNCELateOnRecipe(
            in_batch_negatives=False,
            negatives_per_query=7,
            temperature=1.0,
            kl_weight=0.5,
        )
        t_a = build_trainer(cfg_a)
        assert isinstance(t_a, DistillationListwiseTrainer)
        assert isinstance(t_a.lossfn, ListwiseInfoNCEKLLoss)
        assert t_a.lossfn.kl_weight == pytest.approx(0.5)
        assert t_a.lossfn.num_kl_docs == 8
        assert t_a.sampler.use_teacher_scores is True

        # Mode B: sampled in-batch negatives with KL
        cfg_b = CE_FineTuning()
        cfg_b.learner.optimization.batch_size = 128
        cfg_b.recipe = InfoNCELateOnRecipe(
            sampled_inbatch_negs=7,
            negatives_per_query=7,
            temperature=1.0,
            kl_weight=0.5,
        )
        t_b = build_trainer(cfg_b)
        assert isinstance(t_b, DistillationListwiseTrainer)
        assert t_b.sampled_inbatch_negs == 7
        assert isinstance(t_b.lossfn, ListwiseInfoNCEKLLoss)
        assert t_b.lossfn.num_kl_docs == 8
        assert t_b.sampler.use_teacher_scores is True

        # Mode C: Cartesian in-batch negatives with KL
        cfg_c = CE_FineTuning()
        cfg_c.learner.optimization.batch_size = 128
        cfg_c.recipe = InfoNCELateOnRecipe(
            in_batch_negatives=True,
            sampled_inbatch_negs=None,
            negatives_per_query=7,
            temperature=1.0,
            kl_weight=0.5,
        )
        t_c = build_trainer(cfg_c)
        assert isinstance(t_c, DistillationBatchwiseTrainer)
        assert isinstance(t_c.lossfn, BatchwiseInfoNCEKLLoss)
        assert t_c.lossfn.kl_weight == pytest.approx(0.5)
        assert t_c.sampler.use_teacher_scores is True

        # kl_weight == 0.0 falls back to legacy losses for exact hash parity
        cfg_zero = CE_FineTuning()
        cfg_zero.learner.optimization.batch_size = 128
        cfg_zero.recipe = InfoNCELateOnRecipe(
            in_batch_negatives=True,
            sampled_inbatch_negs=None,
            negatives_per_query=7,
            temperature=0.02,
            kl_weight=0.0,
        )
        t_zero = build_trainer(cfg_zero)
        assert isinstance(t_zero, BatchwiseTrainer)
        assert isinstance(t_zero.lossfn, SoftmaxCrossEntropy)
        assert t_zero.sampler.use_teacher_scores is False

        cfg_zero_lw = CE_FineTuning()
        cfg_zero_lw.learner.optimization.batch_size = 128
        cfg_zero_lw.recipe = InfoNCELateOnRecipe(
            in_batch_negatives=False,
            negatives_per_query=7,
            temperature=0.02,
            kl_weight=0.0,
        )
        t_zero_lw = build_trainer(cfg_zero_lw)
        assert isinstance(t_zero_lw, DistillationListwiseTrainer)
        assert isinstance(t_zero_lw.lossfn, ListwiseSoftmaxCrossEntropy)
        assert t_zero_lw.sampler.use_teacher_scores is False


class TestTagNormalization:
    """Verify compact dict-tag normalization and length-capped tagspath in xp_utils."""

    def test_simplify_grid_tags_compacts_recipe_and_places_last(self):
        from xp_utils import build_tagspath, simplify_grid_tags

        all_tags = [
            {
                "recipe": {"name": "MSE_mixedbread_large"},
                "learner.optimization.lr": 5e-5,
                "learner.optimization.max_epochs": 5000,
                "utility_pred": True,
            },
            {
                "recipe": {
                    "name": "infoNCE_LateOn",
                    "negatives_per_query": 7,
                    "temperature": 1.0,
                    "sampled_inbatch_negs": 7,
                    "kl_weight": 1.0,
                    "kl_student_temperature": 1.0,
                    "kl_teacher_temperature": 1.0,
                },
                "learner.optimization.lr": 5e-6,
                "learner.optimization.max_epochs": 3000,
                "utility_pred": False,
            },
            {
                "recipe": {
                    "name": "infoNCE_LateOn",
                    "negatives_per_query": 7,
                    "temperature": 1.0,
                    "sampled_inbatch_negs": 0,
                    "kl_weight": 5.0,
                    "kl_student_temperature": 1.0,
                    "kl_teacher_temperature": 1.0,
                },
                "learner.optimization.lr": 5e-6,
                "learner.optimization.max_epochs": 3000,
                "utility_pred": False,
            },
        ]

        simplified = simplify_grid_tags(all_tags)
        assert list(simplified[0].keys())[-1] == "recipe"
        assert list(simplified[1].keys())[-1] == "recipe"
        assert simplified[0]["recipe"] == "MSE_mixedbread_large"
        # Constant sub-keys (negatives_per_query, temperatures) are omitted; only varying sub-keys remain
        assert simplified[1]["recipe"] == "infoNCE_LateOn-sampled_inbatch_negs=7-kl_weight=1.0"
        assert simplified[2]["recipe"] == "infoNCE_LateOn-sampled_inbatch_negs=0-kl_weight=5.0"

        for tags in simplified:
            tp = build_tagspath(tags)
            assert "{" not in tp and "'" not in tp and " " not in tp
            assert len(tp.encode("utf-8")) <= 200
            assert tp.endswith(f"recipe={tags['recipe']}")

    def test_build_tagspath_truncates_with_deterministic_hash(self):
        from xp_utils import build_tagspath

        huge_tags = {f"param_{i}": f"very_long_value_{i}_" * 3 for i in range(10)}
        tp1 = build_tagspath(huge_tags, max_len=120)
        tp2 = build_tagspath(huge_tags, max_len=120)
        assert tp1 == tp2
        assert len(tp1.encode("utf-8")) <= 120
        assert len(tp1.rsplit("_", 1)[-1]) == 8

        # Different values produce different hash suffixes even after truncation
        huge_tags_b = dict(huge_tags, param_9="different_tail")
        assert build_tagspath(huge_tags_b, max_len=120) != tp1

    def test_build_tagspath_scalar_backwards_compatible(self):
        from xp_utils import build_tagspath

        tags = {"lr": "5e-06", "kl_weight": "1.0", "base": "cross-encoder/ettin-reranker-150m-v1"}
        assert build_tagspath(tags) == "lr=5e-06_kl_weight=1.0_base=cross-encoder-ettin-reranker-150m-v1"

