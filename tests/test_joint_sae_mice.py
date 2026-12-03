"""Unit tests for warm-started joint Binary Top-k SAE + MICE V2 training."""

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from MICE.modeling.mice_v2.modernbert_hf import (
    BaseSAEDocumentBottleneck,
    BinaryTopKSAEDocumentBottleneck,
    BinaryTopKSAEEncoder,
    ModernBertMiceConfig,
    ModernBertMiceForSequenceClassification,
    SparseTopKSAEDocumentBottleneck,
)
from MICE.modeling.mice_v2.modernbert_xpm import (
    InitMiceWithSAE,
    ModernBertMiceScorer,
    SaeConfig as ModernBertSaeConfig,
)
from MICE.modeling.mice_v2.sae_xpm import (
    BinarySAERegularizer,
    BinarySAEStepHook,
)
from MICE.sae.model import (
    BinaryTopKSAE,
    clamp_binary_sae_params_,
    compute_binary_sae_auxk_loss,
    compute_binary_sae_scale_loss,
    update_steps_since_fired_,
)
from xpm_torch.optim import (
    AdamW,
    DuplicateParameterFilter,
    ParameterOptimizer,
    RegexParameterFilter,
)


class _DummyTrainerContext:
    """Minimal TrainerContext stub capturing registered losses and metrics."""

    def __init__(self, model=None):
        self.model = model
        self.losses = []
        self.metrics = []

    def add_loss(self, loss):
        self.losses.append(loss)

    def add_metric(self, metric):
        self.metrics.append(metric)


def _make_tiny_mice(
    hidden_size: int = 32,
    features: int = 64,
    k: int = 4,
    binary: bool = True,
    utility_pred: bool = False,
) -> ModernBertMiceForSequenceClassification:
    cfg = ModernBertMiceConfig(
        vocab_size=128,
        pad_token_id=0,
        cls_token_id=1,
        sep_token_id=2,
        hidden_size=hidden_size,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        n_contextualization_layers=1,
        n_interaction_layers=1,
        normalize_doc_embeds=True,
        doc_norm_mode="l2",
        doc_sae_features=features,
        doc_sae_k=k,
        doc_sae_binary=binary,
        utility_pred=utility_pred,
        use_hard_concrete=utility_pred,
        hard_pruning=False,
        _attn_implementation="sdpa",
    )
    return ModernBertMiceForSequenceClassification(cfg)


def test_binary_bottleneck_forward_backward_parity_with_binary_topk_sae():
    """BinaryTopKSAEDocumentBottleneck must match BinaryTopKSAE in both forward and STE gradients."""
    torch.manual_seed(7)
    D, M, K = 32, 64, 4

    sae = BinaryTopKSAE(
        d_model=D,
        features=M,
        k=K,
        aux_k=0,
        scale_coef=0.0,
        tau_init=3.0,
        tau_max=5.0,
        detached_norm_ste=False,
    )
    sae.b_enc.data.uniform_(-0.2, 0.2)
    sae.log_tau.data.fill_(math.log(3.5))

    bot = BinaryTopKSAEDocumentBottleneck(
        in_features=D,
        num_features=M,
        k=K,
        out_features=D,
        tau_init=3.0,
        tau_max=5.0,
    )
    with torch.no_grad():
        bot.compress.W_enc.weight.copy_(sae.W_enc)
        bot.compress.W_enc.bias.copy_(sae.b_enc)
        bot.compress.log_tau.copy_(sae.log_tau)
        bot.decompress.codebook.weight.copy_(sae.W_dec)

    sae.train()
    bot.train()

    x1 = torch.randn(12, D, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    _, recon_sae, _, idx_sae, _, _, _ = sae(x1)
    idx_bot, g_bot = bot.encode(x2)
    recon_bot = bot.decode((idx_bot, g_bot))

    assert torch.equal(idx_sae, idx_bot)
    assert torch.allclose(recon_sae, recon_bot, atol=1e-6)

    # Backprop an identical downstream scalar objective
    target = torch.randn_like(recon_sae)
    (recon_sae * target).sum().backward()
    (recon_bot * target).sum().backward()

    assert torch.allclose(sae.W_dec.grad, bot.decompress.codebook.weight.grad, atol=1e-5)
    assert torch.allclose(sae.W_enc.grad, bot.compress.W_enc.weight.grad, atol=1e-5)
    assert torch.allclose(sae.b_enc.grad, bot.compress.W_enc.bias.grad, atol=1e-5)
    assert torch.allclose(sae.log_tau.grad, bot.compress.log_tau.grad, atol=1e-5)
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5)


def test_binary_bottleneck_train_eval_and_export_parity():
    """BinaryTopKSAEDocumentBottleneck maintains exact train/eval parity even with drifted W_enc norms."""
    torch.manual_seed(11)
    D, M, K = 32, 64, 4
    bot = BinaryTopKSAEDocumentBottleneck(
        in_features=D, num_features=M, k=K, out_features=D
    )
    # Heavily perturb W_enc row norms away from 1.0 as happens after AdamW steps
    with torch.no_grad():
        bot.compress.W_enc.weight.mul_(torch.linspace(0.5, 10.0, M).unsqueeze(-1))
        bot.compress.W_enc.bias.uniform_(-0.2, 0.2)

    x = torch.randn(16, D)
    bot.train()
    idx_train, g_train = bot.encode(x)
    out_train = bot.decode((idx_train, g_train))
    assert torch.allclose(g_train, torch.ones_like(g_train), atol=1e-7)

    # Even BEFORE calling normalize_encoder_weights_(), eval() must match train()
    bot.eval()
    idx_eval_unnorm, g_eval_unnorm = bot.encode(x)
    out_eval_unnorm = bot.decode((idx_eval_unnorm, g_eval_unnorm))
    assert torch.equal(idx_train, idx_eval_unnorm)
    assert torch.allclose(out_train, out_eval_unnorm, atol=1e-6)

    # Row-normalize W_enc before export and confirm parity is preserved
    bot.normalize_encoder_weights_()
    row_norms = bot.compress.W_enc.weight.norm(p=2, dim=-1)
    assert torch.allclose(row_norms, torch.ones_like(row_norms), atol=1e-6)

    idx_eval, g_eval = bot.encode(x)
    out_eval = bot.decode((idx_eval, g_eval))

    assert torch.equal(idx_train, idx_eval)
    assert torch.allclose(out_train, out_eval, atol=1e-6)


def test_steps_since_fired_buffer_is_non_persistent():
    """steps_since_fired must not appear in state_dict so legacy checkpoints load with strict=True."""
    bot = BinaryTopKSAEDocumentBottleneck(in_features=16, num_features=32, k=4, out_features=16)
    sd = bot.state_dict()
    assert "steps_since_fired" not in sd
    bot2 = BinaryTopKSAEDocumentBottleneck(in_features=16, num_features=32, k=4, out_features=16)
    bot2.load_state_dict(sd, strict=True)


def test_end_to_end_mice_ste_gradients_flow_to_encoder_decoder_and_bottom_layers():
    """With binary STE active, IR scalar loss flows to W_dec, W_enc, b_enc, log_tau, and bottom layers."""
    torch.manual_seed(42)
    model = _make_tiny_mice(hidden_size=32, features=64, k=4, binary=True)
    assert isinstance(model.bottleneck, BinaryTopKSAEDocumentBottleneck)
    assert isinstance(model.bottleneck, BaseSAEDocumentBottleneck)
    assert isinstance(model.bottleneck.compress, BinaryTopKSAEEncoder)

    model.train()
    q_ids = torch.randint(1, 100, (2, 6))
    q_mask = torch.ones_like(q_ids)
    d_ids = torch.randint(1, 100, (2, 10))
    d_mask = torch.ones_like(d_ids)

    out = model(query_ids=q_ids, query_mask=q_mask, doc_ids=d_ids, doc_mask=d_mask)
    loss = out.logits.square().mean()
    loss.backward()

    assert model.bottleneck.decompress.codebook.weight.grad is not None
    assert model.bottleneck.decompress.codebook.weight.grad.abs().sum() > 0
    assert model.bottleneck.compress.W_enc.weight.grad is not None
    assert model.bottleneck.compress.W_enc.weight.grad.abs().sum() > 0
    assert model.bottleneck.compress.W_enc.bias.grad is not None
    assert model.bottleneck.compress.W_enc.bias.grad.abs().sum() > 0
    assert model.bottleneck.compress.log_tau.grad is not None
    assert torch.isfinite(model.bottleneck.compress.log_tau.grad)
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.model.layers.parameters()
    )


def test_binary_sae_regularizer_active_token_masking_auxk_and_step_hook():
    """Verify active-token filtering, microbatch firing accumulation, AuxK detach, and step clamps."""
    torch.manual_seed(13)
    model = _make_tiny_mice(hidden_size=32, features=64, k=4, binary=True)
    model.train()

    step_hook = BinarySAEStepHook.C(clamp_b_enc=0.25, tau_max=5.0, dead_steps=5).instance()
    reg_hook = BinarySAERegularizer.C(
        aux_coef=0.05,
        aux_k=8,
        dead_steps=5,
        scale_coef=1e-4,
        sparsity_threshold=0.5,
    ).instance()

    ctx = _DummyTrainerContext(model=model)
    step_hook.before(ctx)
    assert model._collect_sae_aux is True
    assert model._sae_dead_steps == 5

    # Mark half the dictionary as dead so AuxK activates
    model.bottleneck.steps_since_fired[:32] = 10

    q_ids = torch.randint(1, 100, (2, 5))
    q_mask = torch.ones_like(q_ids)
    d_ids = torch.randint(1, 100, (2, 8))
    d_mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0]])
    # Synthetic soft utilities where only first 2 tokens per doc are active
    utilities = torch.zeros(2, 8, 1)
    utilities[:, :2, 0] = 0.9

    # Microbatch 1
    out1 = model(query_ids=q_ids, query_mask=q_mask, doc_ids=d_ids, doc_mask=d_mask)
    assert out1.sae_aux is not None
    reg_hook(ctx, out1.sae_aux, doc_mask=d_mask, utilities=utilities, hf_model=model)

    loss_names = [l.name for l in ctx.losses]
    assert "sae_aux" in loss_names
    assert "sae_scale" in loss_names

    # Verify AuxK + scale_loss do NOT backprop into bottom layers (x_in is detached)
    aux_total = sum(l.value * l.weight for l in ctx.losses)
    aux_total.backward()
    assert all(
        p.grad is None or p.grad.abs().sum() == 0
        for p in model.model.layers.parameters()
    )
    assert model.bottleneck.compress.W_enc.weight.grad is not None
    assert model.bottleneck.compress.W_enc.weight.grad.abs().sum() > 0

    # Simulate microbatch 2 accumulating more fired latents before step_hook.after()
    fired_after_mb1 = model.bottleneck._step_fired_mask.clone()
    out2 = model(query_ids=q_ids, query_mask=q_mask, doc_ids=d_ids, doc_mask=d_mask)
    reg_hook(ctx, out2.sae_aux, doc_mask=d_mask, utilities=utilities, hf_model=model)
    fired_after_mb2 = model.bottleneck._step_fired_mask.clone()
    assert (fired_after_mb2 | fired_after_mb1).equal(fired_after_mb2)

    # Push b_enc, log_tau, and W_enc row norms out of bounds, then run step_hook.after()
    with torch.no_grad():
        model.bottleneck.compress.W_enc.bias.fill_(1.5)
        model.bottleneck.compress.log_tau.fill_(math.log(20.0))
        model.bottleneck.compress.W_enc.weight.mul_(3.5)

    step_hook.after(ctx)
    assert model.bottleneck._step_fired_mask is None
    assert model.bottleneck.compress.W_enc.bias.abs().max().item() <= 0.25 + 1e-6
    assert model.bottleneck.compress.log_tau.item() <= math.log(5.0) + 1e-6
    w_enc_norms = model.bottleneck.compress.W_enc.weight.norm(p=2, dim=-1)
    assert torch.allclose(w_enc_norms, torch.ones_like(w_enc_norms), atol=1e-6)
    metric_names = {m.key for m in ctx.metrics}
    assert "sae/w_enc_norm_mean" in metric_names
    assert "sae/w_enc_norm_max" in metric_names
    # Fired latents were reset to 0; unfired latents incremented by 1
    assert (model.bottleneck.steps_since_fired[fired_after_mb2] == 0).all()
    assert (model.bottleneck.steps_since_fired[~fired_after_mb2] >= 1).all()


def test_differential_sae_parameter_optimizer_partition():
    """RegexParameterFilter(includes=[r'bottleneck']) partitions bottleneck vs backbone cleanly."""
    model = _make_tiny_mice(hidden_size=32, features=64, k=4, binary=True)
    dup = DuplicateParameterFilter()

    sae_opt_cfg = ParameterOptimizer.C(
        optimizer=AdamW.C(lr=3e-4, weight_decay=0.0),
        filter=RegexParameterFilter.C(includes=[r"bottleneck"]),
    ).instance()
    base_opt_cfg = ParameterOptimizer.C(
        optimizer=AdamW.C(lr=1.5e-5, weight_decay=0.01),
    ).instance()

    opt_sae = sae_opt_cfg.create_optimizer(model, dup, log=False)
    opt_base = base_opt_cfg.create_optimizer(model, dup, log=False)

    sae_params = {id(p) for g in opt_sae.param_groups for p in g["params"]}
    base_params = {id(p) for g in opt_base.param_groups for p in g["params"]}
    all_params = {id(p) for p in model.parameters()}

    expected_sae = {id(p) for p in model.bottleneck.parameters()}
    assert sae_params == expected_sae
    assert sae_params.isdisjoint(base_params)
    assert (sae_params | base_params) == all_params
    assert opt_sae.param_groups[0]["lr"] == pytest.approx(3e-4)
    assert opt_sae.param_groups[0]["weight_decay"] == pytest.approx(0.0)
    assert opt_base.param_groups[0]["lr"] == pytest.approx(1.5e-5)


def test_init_mice_with_sae_loads_log_tau_and_respects_freeze_sae_enc(tmp_path: Path):
    """InitMiceWithSAE loads head.log_tau and unfreezes encoder when freeze_sae_enc=False."""
    torch.manual_seed(5)
    D, M, K = 32, 64, 4

    base_cfg = ModernBertMiceConfig(
        vocab_size=128,
        pad_token_id=0,
        cls_token_id=1,
        sep_token_id=2,
        hidden_size=D,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        n_contextualization_layers=1,
        n_interaction_layers=1,
        normalize_doc_embeds=True,
        doc_norm_mode="l2",
        _attn_implementation="sdpa",
    )
    mice_dir = tmp_path / "base_mice"
    ModernBertMiceForSequenceClassification(base_cfg).save_pretrained(mice_dir)

    sae = BinaryTopKSAE(d_model=D, features=M, k=K, tau_init=3.0, tau_max=5.0)
    with torch.no_grad():
        sae.log_tau.fill_(math.log(4.2))
    sae_file = tmp_path / "sae.safetensors"
    sae.save_bottleneck_state(sae_file)

    from MICE.modeling.mice import MICEQueryDocTokenizer

    scorer = ModernBertMiceScorer.C(
        hf_id=str(mice_dir),
        tokenizer=MICEQueryDocTokenizer.C(model_id=str(mice_dir), max_length=128),
        n_contextualization_layers=1,
        n_interaction_layers=1,
        normalize_doc_embeds=True,
        doc_norm_mode="l2",
        sae_config=ModernBertSaeConfig.C(features=M, k=K, binary=True),
    ).instance()
    scorer.tokenizer._initialized = True

    task = InitMiceWithSAE.__new__(InitMiceWithSAE)
    task.scorer = scorer
    task.mice_source = mice_dir
    task.sae_source = sae_file
    task.freeze_bottom_layers = False
    task.freeze_sae = False
    task.freeze_sae_enc = False
    task.freeze_top_layers = False
    task.freeze_utility = True
    task.execute()

    m = scorer.hf_model
    assert isinstance(m.bottleneck, BinaryTopKSAEDocumentBottleneck)
    assert m.bottleneck.compress.log_tau.item() == pytest.approx(math.log(4.2), abs=1e-5)
    assert all(p.requires_grad for p in m.bottleneck.compress.parameters())
    assert all(p.requires_grad for p in m.bottleneck.decompress.parameters())
    assert all(p.requires_grad for p in m.model.layers.parameters())
