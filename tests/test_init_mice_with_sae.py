"""Tests for InitMiceWithSAE grafting, binary SAE forward parity, freezing, and R5 cache reuse."""

import json
import logging
from pathlib import Path
from typing import Optional

import pytest
import safetensors.torch
import torch
import torch.nn.functional as F
import yaml
from experimaestro.experiments.grid import generate_grid
from experimaestro.utils.config import validate_attrs
from xpm_torch.configuration import FabricConfiguration

from MICE.experiments.micev2_training import MiceV2_FineTuning
from MICE.experiments.sae_training import SAETrainingConfig
from MICE.modeling.mice import MICEQueryDocTokenizer
from MICE.modeling.mice_v2.modernbert_hf import (
    BaseSAEDocumentBottleneck,
    BinaryTopKSAEDocumentBottleneck,
    ModernBertMiceConfig,
    ModernBertMiceForSequenceClassification,
    SparseTopKSAEDocumentBottleneck,
)
from MICE.modeling.mice_v2.modernbert_xpm import (
    InitMiceWithSAE,
    ModernBertMiceScorer,
    SaeConfig as ModernBertSaeConfig,
)
from MICE.sae.model import BinaryTopKSAE, TopKSAE
from MICE.sae.tasks import PrepareSAETokens, SAETokenCache, TrainSAE


def _save_base_mice_checkpoint(
    save_dir: Path,
    *,
    hidden_size: int = 32,
    utility_pred: bool = True,
) -> ModernBertMiceForSequenceClassification:
    """Create and save a lightweight MICE V2 checkpoint with bottleneck=None."""
    cfg = ModernBertMiceConfig(
        vocab_size=128,
        pad_token_id=0,
        cls_token_id=1,
        sep_token_id=2,
        hidden_size=hidden_size,
        num_hidden_layers=4,
        n_contextualization_layers=2,
        n_interaction_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        normalize_doc_embeds=True,
        top_layers_doc_ln=True,
        bottom_final_norm=False,
        utility_pred=utility_pred,
        use_hard_concrete=utility_pred,
        doc_sae_features=None,
        doc_sae_k=None,
    )
    model = ModernBertMiceForSequenceClassification(cfg)
    assert model.bottleneck is None
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir, safe_serialization=True)
    return model


def _make_uninitialized_scorer(
    sae_config: Optional[ModernBertSaeConfig] = None,
    *,
    utility_pred: bool = True,
) -> ModernBertMiceScorer:
    """Build an uninitialized ModernBertMiceScorer instance without HF Hub calls."""
    scorer_cfg = ModernBertMiceScorer.C(
        hf_id="dummy-local-mice",
        tokenizer=MICEQueryDocTokenizer.C(model_id="dummy-local-mice", max_length=128),
        n_contextualization_layers=2,
        n_interaction_layers=2,
        normalize_doc_embeds=True,
        top_layers_doc_ln=True,
        bottom_final_norm=False,
        utility_pred=utility_pred,
        use_hard_concrete=utility_pred,
        sae_config=sae_config,
    )
    scorer = scorer_cfg.instance()
    # Mark tokenizer initialized so load_model does not fetch from HF Hub
    scorer.tokenizer._initialized = True
    return scorer


def _run_init_task(
    scorer: ModernBertMiceScorer,
    mice_dir: Path,
    sae_source: Path,
    *,
    freeze_bottom_layers: bool = True,
    freeze_sae: bool = True,
    freeze_sae_enc: bool | None = None,
    freeze_top_layers: bool = False,
    freeze_utility: bool = True,
) -> None:
    task = InitMiceWithSAE.__new__(InitMiceWithSAE)
    task.scorer = scorer
    task.mice_source = mice_dir
    task.sae_source = sae_source
    task.freeze_bottom_layers = freeze_bottom_layers
    task.freeze_sae = freeze_sae
    task.freeze_sae_enc = freeze_sae_enc
    task.freeze_top_layers = freeze_top_layers
    task.freeze_utility = freeze_utility
    task.execute()


def test_sparse_topk_sae_bottleneck_binary_omits_biases():
    """Binary bottleneck must omit both encoder b_pre and decoder b_dec."""
    bin_bot = BinaryTopKSAEDocumentBottleneck(
        in_features=32,
        num_features=64,
        k=4,
        out_features=32,
    )
    assert isinstance(bin_bot, BaseSAEDocumentBottleneck)
    assert bin_bot.binary is True
    assert bin_bot.normalize_reconstruction is True
    assert bin_bot.compress.b_pre is None
    assert bin_bot.decompress.b_dec is None

    cont_bot = SparseTopKSAEDocumentBottleneck(
        in_features=32,
        num_features=64,
        k=4,
        out_features=32,
        use_pre_bias=True,
    )
    assert isinstance(cont_bot, BaseSAEDocumentBottleneck)
    assert cont_bot.binary is False
    assert cont_bot.compress.b_pre is not None
    assert cont_bot.decompress.b_dec is not None


def test_init_mice_with_sae_grafts_onto_no_bottleneck_checkpoint(tmp_path):
    """Verify InitMiceWithSAE loads weights before binding model and attaches bottleneck when missing."""
    torch.manual_seed(0)
    D, M, K = 32, 64, 4

    mice_dir = tmp_path / "base_mice"
    base_model = _save_base_mice_checkpoint(mice_dir, hidden_size=D, utility_pred=True)

    sae = BinaryTopKSAE(d_model=D, features=M, k=K, tau_init=3.0, tau_max=5.0)
    with torch.no_grad():
        # Deliberately scale W_enc rows away from unit norm
        sae.W_enc.mul_(torch.linspace(0.3, 4.0, M).unsqueeze(-1))
        sae.b_enc.copy_(torch.randn(M) * 0.2)
        sae.W_dec.mul_(torch.linspace(0.5, 2.5, M).unsqueeze(-1))

    sae_dir = tmp_path / "binary_sae" / "final"
    sae_dir.mkdir(parents=True)
    sae.save_bottleneck_state(sae_dir / "sae.safetensors")
    (sae_dir / "config.json").write_text(
        json.dumps({"features": M, "k": K, "d_model": D, "binary": True})
    )

    # Case 1: Uninitialized scorer with explicit binary sae_config
    scorer1 = _make_uninitialized_scorer(
        sae_config=ModernBertSaeConfig.C(features=M, k=K, binary=True)
    )
    _run_init_task(scorer1, mice_dir, sae_dir)
    m1 = scorer1.hf_model
    assert isinstance(m1.bottleneck, BinaryTopKSAEDocumentBottleneck)
    assert m1.bottleneck.binary is True
    assert m1.bottleneck.compress.b_pre is None
    assert m1.bottleneck.decompress.b_dec is None
    assert m1.config.doc_sae_binary is True
    assert m1.config.doc_sae_features == M
    assert m1.config.doc_sae_k == K
    assert m1.config.bottleneck_type == "sae"
    # Base MICE backbone weights must match the saved checkpoint
    assert torch.allclose(
        m1.model.embeddings.tok_embeddings.weight,
        base_model.model.embeddings.tok_embeddings.weight,
    )
    row_norms = m1.bottleneck.compress.W_enc.weight.norm(dim=-1)
    assert torch.allclose(row_norms, torch.ones_like(row_norms), atol=1e-6)

    # Case 2: Uninitialized scorer with sae_config=None -> load_model leaves bottleneck=None,
    # and InitMiceWithSAE dynamically attaches the binary bottleneck from checkpoint + config.json
    scorer2 = _make_uninitialized_scorer(sae_config=None)
    _run_init_task(scorer2, mice_dir, sae_dir)
    m2 = scorer2.hf_model
    assert isinstance(m2.bottleneck, BinaryTopKSAEDocumentBottleneck)
    assert m2.bottleneck.binary is True
    assert m2.bottleneck.compress.b_pre is None
    assert m2.bottleneck.decompress.b_dec is None
    assert m2.config.doc_sae_binary is True
    assert m2.config.doc_sae_features == M
    assert m2.config.doc_sae_k == K
    assert m2.config.bottleneck_type == "sae"

    # Case 3: Scorer configured with binary=False, but checkpoint has log_tau -> rebuilds in binary mode
    scorer3 = _make_uninitialized_scorer(
        sae_config=ModernBertSaeConfig.C(features=M, k=K, binary=False)
    )
    _run_init_task(scorer3, mice_dir, sae_dir / "sae.safetensors")
    m3 = scorer3.hf_model
    assert isinstance(m3.bottleneck, BinaryTopKSAEDocumentBottleneck)
    assert m3.bottleneck.binary is True
    assert m3.bottleneck.compress.b_pre is None
    assert m3.bottleneck.decompress.b_dec is None
    assert m3.config.doc_sae_binary is True


@pytest.mark.parametrize("key_format", ["head_prefixed", "unprefixed_raw"])
def test_binary_sae_forward_parity(tmp_path, key_format):
    """Numerical forward parity (atol=1e-5) between BinaryTopKSAE and grafted MICE bottleneck."""
    torch.manual_seed(42)
    D, M, K = 32, 128, 4

    mice_dir = tmp_path / "base_mice"
    _save_base_mice_checkpoint(mice_dir, hidden_size=D, utility_pred=False)

    sae = BinaryTopKSAE(d_model=D, features=M, k=K, tau_init=3.5, tau_max=5.0)
    with torch.no_grad():
        # Non-unit-norm W_enc rows, non-zero bias, unconstrained multi-scale W_dec norms
        sae.W_enc.copy_(
            torch.randn(M, D) * torch.linspace(0.2, 5.0, M).unsqueeze(-1)
        )
        sae.b_enc.copy_(torch.randn(M) * 0.15)
        sae.W_dec.copy_(
            F.normalize(torch.randn(M, D), dim=-1)
            * torch.linspace(0.4, 3.0, M).unsqueeze(-1)
        )
        sae.log_tau.fill_(1.2)
    sae.eval()

    sae_file = tmp_path / f"sae_{key_format}.safetensors"
    if key_format == "head_prefixed":
        sae.save_bottleneck_state(sae_file)
    else:
        # Raw un-normalized W_enc (M, D) + unprefixed keys + spurious b_dec that must be ignored
        safetensors.torch.save_file(
            {
                "W_enc": sae.W_enc.detach().cpu().contiguous(),
                "b_enc": sae.b_enc.detach().cpu().contiguous(),
                "log_tau": sae.log_tau.detach().cpu().contiguous(),
                "W_dec": sae.W_dec.detach().cpu().contiguous(),
                "b_dec": torch.full((D,), 99.0),
            },
            str(sae_file),
        )

    scorer = _make_uninitialized_scorer(
        sae_config=ModernBertSaeConfig.C(features=M, k=K, binary=True),
        utility_pred=False,
    )
    _run_init_task(scorer, mice_dir, sae_file, freeze_utility=False)
    bottleneck = scorer.hf_model.bottleneck
    bottleneck.eval()

    # Verify W_enc rows were unit-normalized and W_dec kept learned multi-scale norms
    enc_norms = bottleneck.compress.W_enc.weight.norm(dim=-1)
    assert torch.allclose(enc_norms, torch.ones_like(enc_norms), atol=1e-6)
    assert torch.allclose(bottleneck.decompress.codebook.weight, sae.W_dec, atol=1e-6)

    # Check forward parity on 2D and 3D inputs
    x_2d = F.normalize(torch.randn(32, D), p=2, dim=-1)
    with torch.no_grad():
        _, recon_ref, _, indices_ref, _, _, _ = sae(x_2d)
        top_indices, top_mags = bottleneck.encode(x_2d)
        recon_grafted = bottleneck.decode((top_indices, top_mags))

    assert torch.equal(top_indices, indices_ref)
    assert torch.allclose(recon_grafted, recon_ref, atol=1e-5)

    # Also verify 3D sequence input (B, L, D)
    x_3d = x_2d.view(4, 8, D)
    with torch.no_grad():
        recon_3d = bottleneck.decode(bottleneck.encode(x_3d))
    assert torch.allclose(recon_3d, recon_ref.view(4, 8, D), atol=1e-5)


def test_continuous_sae_forward_parity(tmp_path):
    """Ensure continuous TopKSAE grafting preserves b_pre/b_dec and forward parity."""
    torch.manual_seed(7)
    D, M, K = 32, 64, 8

    mice_dir = tmp_path / "base_mice"
    _save_base_mice_checkpoint(mice_dir, hidden_size=D, utility_pred=False)

    sae = TopKSAE(d_model=D, features=M, k=K)
    with torch.no_grad():
        sae.b_enc.copy_(torch.randn(M) * 0.1)
        sae.b_dec.copy_(torch.randn(D) * 0.25)
    sae.eval()

    sae_file = tmp_path / "cont_sae.safetensors"
    sae.save_bottleneck_state(sae_file)

    scorer = _make_uninitialized_scorer(
        sae_config=ModernBertSaeConfig.C(features=M, k=K, binary=False),
        utility_pred=False,
    )
    _run_init_task(scorer, mice_dir, sae_file, freeze_utility=False)
    bottleneck = scorer.hf_model.bottleneck
    bottleneck.eval()

    assert bottleneck.binary is False
    assert bottleneck.compress.b_pre is not None
    assert bottleneck.decompress.b_dec is not None
    assert torch.allclose(bottleneck.compress.b_pre, sae.b_dec)
    assert torch.allclose(bottleneck.decompress.b_dec, sae.b_dec)

    x = torch.randn(16, D)
    with torch.no_grad():
        _, recon_ref, _, _, _, _, _ = sae(x)
        recon_grafted = bottleneck.decode(bottleneck.encode(x))
    assert torch.allclose(recon_grafted, recon_ref, atol=1e-5)


def test_init_mice_with_sae_freezing_contract_and_gradients(tmp_path, caplog):
    """Verify freeze_bottom=True, freeze_sae=True, freeze_utility=True, freeze_top=False."""
    torch.manual_seed(11)
    D, M, K = 32, 64, 4

    mice_dir = tmp_path / "base_mice"
    _save_base_mice_checkpoint(mice_dir, hidden_size=D, utility_pred=True)

    sae = BinaryTopKSAE(d_model=D, features=M, k=K)
    sae_file = tmp_path / "sae.safetensors"
    sae.save_bottleneck_state(sae_file)

    scorer = _make_uninitialized_scorer(
        sae_config=ModernBertSaeConfig.C(features=M, k=K, binary=True),
        utility_pred=True,
    )
    with caplog.at_level(logging.INFO):
        _run_init_task(
            scorer,
            mice_dir,
            sae_file,
            freeze_bottom_layers=True,
            freeze_sae=True,
            freeze_utility=True,
            freeze_top_layers=False,
        )

    model = scorer.hf_model
    assert any(
        "trainable=" in rec.message and "frozen=" in rec.message
        for rec in caplog.records
    )

    # Bottom layers, bottleneck, and utility predictor must be frozen
    assert all(not p.requires_grad for p in model.model.parameters())
    assert all(not p.requires_grad for p in model.bottleneck.parameters())
    assert all(not p.requires_grad for p in model.utility_predictor.parameters())

    # Top interaction layers and output head must remain trainable
    assert all(p.requires_grad for p in model.top_layers.parameters())
    assert all(p.requires_grad for p in model.output_modules.parameters())

    # End-to-end forward + backward pass updates only top layers + head
    model.train()
    query_ids = torch.randint(1, 100, (2, 6))
    query_mask = torch.ones((2, 6), dtype=torch.long)
    doc_ids = torch.randint(1, 100, (2, 10))
    doc_mask = torch.ones((2, 10), dtype=torch.long)
    labels = torch.tensor([[1.0], [0.0]])

    out = model(
        query_ids=query_ids,
        query_mask=query_mask,
        doc_ids=doc_ids,
        doc_mask=doc_mask,
        labels=labels,
    )
    out.loss.backward()

    assert all(p.grad is None for p in model.model.parameters())
    assert all(p.grad is None for p in model.bottleneck.parameters())
    assert all(p.grad is None for p in model.utility_predictor.parameters())
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.top_layers.parameters()
    )
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.output_modules.parameters()
    )


def test_init_mice_with_sae_binary_unfrozen_decoder_only(tmp_path, caplog):
    """When freeze_sae=False on a binary SAE, W_enc stays frozen while W_dec trains."""
    torch.manual_seed(19)
    D, M, K = 32, 64, 4

    mice_dir = tmp_path / "base_mice"
    _save_base_mice_checkpoint(mice_dir, hidden_size=D, utility_pred=True)

    sae = BinaryTopKSAE(d_model=D, features=M, k=K)
    sae_file = tmp_path / "sae.safetensors"
    sae.save_bottleneck_state(sae_file)

    scorer = _make_uninitialized_scorer(
        sae_config=ModernBertSaeConfig.C(features=M, k=K, binary=True),
        utility_pred=True,
    )
    with caplog.at_level(logging.WARNING):
        _run_init_task(
            scorer,
            mice_dir,
            sae_file,
            freeze_bottom_layers=True,
            freeze_sae=False,
            freeze_utility=True,
            freeze_top_layers=False,
        )

    model = scorer.hf_model
    assert any("bottleneck.compress" in rec.message for rec in caplog.records)

    # Bottom layers, utility predictor, and SAE encoder must be frozen
    assert all(not p.requires_grad for p in model.model.parameters())
    assert all(not p.requires_grad for p in model.utility_predictor.parameters())
    assert all(not p.requires_grad for p in model.bottleneck.compress.parameters())

    # SAE decoder (W_dec), top interaction layers, and output head must be trainable
    assert all(p.requires_grad for p in model.bottleneck.decompress.parameters())
    assert all(p.requires_grad for p in model.top_layers.parameters())
    assert all(p.requires_grad for p in model.output_modules.parameters())

    # Verify backward pass populates gradients on W_dec and top layers, but not W_enc
    model.train()
    query_ids = torch.randint(1, 100, (2, 6))
    query_mask = torch.ones((2, 6), dtype=torch.long)
    doc_ids = torch.randint(1, 100, (2, 10))
    doc_mask = torch.ones((2, 10), dtype=torch.long)
    labels = torch.tensor([[1.0], [0.0]])

    out = model(
        query_ids=query_ids,
        query_mask=query_mask,
        doc_ids=doc_ids,
        doc_mask=doc_mask,
        labels=labels,
    )
    out.loss.backward()

    assert all(p.grad is None for p in model.model.parameters())
    assert all(p.grad is None for p in model.utility_predictor.parameters())
    assert all(p.grad is None for p in model.bottleneck.compress.parameters())
    assert model.bottleneck.decompress.codebook.weight.grad is not None
    assert model.bottleneck.decompress.codebook.weight.grad.abs().sum() > 0
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.top_layers.parameters()
    )


def _load_yaml_with_parents(yaml_path: Path) -> dict:
    """Recursively merge Experimaestro parent YAML files."""
    with yaml_path.open() as f:
        data = yaml.safe_load(f) or {}
    parent_ref = data.pop("parent", None)
    if not parent_ref:
        return data
    parent_data = _load_yaml_with_parents((yaml_path.parent / parent_ref).resolve())

    def deep_merge(base: dict, override: dict) -> dict:
        merged = dict(base)
        for k, v in override.items():
            if isinstance(v, dict) and isinstance(merged.get(k), dict):
                merged[k] = deep_merge(merged[k], v)
            else:
                merged[k] = v
        return merged

    return deep_merge(parent_data, data)


def test_binary_sae_yaml_matches_r5_train_sae_identifiers():
    """Prove micev2_ettin_150m_binary_sae.yaml reuses cached R5 PrepareSAETokens & TrainSAE jobs."""
    repo_root = Path(__file__).parent.parent
    adapt_yaml = (
        repo_root / "experiments" / "mice_v2" / "micev2_ettin_150m_binary_sae.yaml"
    )
    r5_yaml = (
        repo_root
        / "experiments"
        / "mice_v2"
        / "debug"
        / "_debug_binary_sae_ettin150m_k4.yaml"
    )
    assert adapt_yaml.is_file()
    assert r5_yaml.is_file()

    # Parse R5 standalone SAE experiment
    with r5_yaml.open() as f:
        r5_raw = validate_attrs(SAETrainingConfig, yaml.safe_load(f))
    r5_configs, _ = generate_grid(r5_raw)
    r5_by_key = {
        (c.recipe.sae.k, c.recipe.lr, c.recipe.k_schedule): c for c in r5_configs
    }

    # Parse MICE V2 adaptation experiment
    adapt_dict = _load_yaml_with_parents(adapt_yaml)
    adapt_raw = validate_attrs(MiceV2_FineTuning, adapt_dict)
    adapt_configs, _ = generate_grid(adapt_raw)
    assert len(adapt_configs) == 5

    # Verify PrepareSAETokens identifier parity
    r5_base = r5_configs[0]
    adapt_base = adapt_configs[0]
    r5_tokens = PrepareSAETokens.from_recipe(
        recipe=r5_base.recipe,
        load_from_experiment=r5_base.get_load_from_experiment_id(),
        model_loader=None,
        encode_batch_size=r5_base.encode_batch_size,
        fabric_config=FabricConfiguration.C(precision="bf16-mixed"),
    )
    adapt_tokens = PrepareSAETokens.from_recipe(
        recipe=adapt_base.sae.recipe,
        load_from_experiment=adapt_base.load_from_experiment.id,
        model_loader=None,
        encode_batch_size=32,
        fabric_config=FabricConfiguration.C(precision="bf16-mixed"),
    )
    assert (
        adapt_tokens.__identifier__().all.hex()
        == r5_tokens.__identifier__().all.hex()
    )

    dummy_cache = SAETokenCache.C(
        path=Path("/tmp/cache"), d_model=768, total_tokens=10_000_000
    )

    # Verify TrainSAE identifier parity for R5-6 (k=4, frozen & unfrozen) and R5-5 (k=2),
    # plus valid k=8 config (progressive anneal "0.0:16, 0.25:8")
    seen_grid = set()
    r5_matched = 0
    for adapt_cfg in adapt_configs:
        assert adapt_cfg.freeze_bottom_layers is True
        assert adapt_cfg.freeze_utility is True
        assert adapt_cfg.freeze_top_layers is False
        assert adapt_cfg.sae.binary is True
        assert adapt_cfg.sae.normalize_reconstruction is False

        seen_grid.add((adapt_cfg.sae.k, adapt_cfg.freeze_sae))
        key = (adapt_cfg.sae.k, adapt_cfg.sae.recipe.lr, adapt_cfg.sae.recipe.k_schedule)
        adapt_recipe = adapt_cfg.sae.recipe.to_task_config(
            load_from_experiment=adapt_cfg.load_from_experiment.id,
            model_loader=None,
            sae_config=adapt_cfg.sae.build_sae_config(),
        )
        adapt_train = TrainSAE.C(
            token_cache=dummy_cache,
            recipe=adapt_recipe,
            fabric_config=FabricConfiguration.C(precision="bf16-mixed"),
        )

        if key in r5_by_key:
            r5_cfg = r5_by_key[key]
            r5_recipe = r5_cfg.recipe.to_task_config(
                load_from_experiment=r5_cfg.get_load_from_experiment_id(),
                model_loader=None,
                sae_config=r5_cfg.recipe.sae.build_sae_config(),
            )
            r5_train = TrainSAE.C(
                token_cache=dummy_cache,
                recipe=r5_recipe,
                fabric_config=FabricConfiguration.C(precision="bf16-mixed"),
            )
            assert (
                adapt_train.__identifier__().all.hex()
                == r5_train.__identifier__().all.hex()
            ), f"TrainSAE identifier mismatch for {key}"
            r5_matched += 1
        else:
            # New k=8 config not in R5
            assert key == (8, 1.5e-3, "0.0:16, 0.25:8")
            assert adapt_train.__identifier__().all.hex()

    assert r5_matched == 3  # R5-6 (frozen), R5-6 (unfrozen), R5-5 (frozen)
    assert seen_grid == {(4, True), (4, False), (2, True), (8, True), (8, False)}
