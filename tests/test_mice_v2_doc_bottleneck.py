"""
Tests for ModernBERT MICE V2 document compress-decompress bottleneck.
Run with: `uv run pytest tests/test_mice_v2_doc_bottleneck.py -v`
"""

import tempfile
from pathlib import Path
import pytest
import torch
import torch.nn as nn
from datamaestro_ir.data.base import IDTextRecord
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from sentence_transformers import CrossEncoder

from MICE.modeling.mice import MICETokenizedTexts, QueryDocInput
from MICE.modeling.mice_v2.modernbert_hf import (
    ModernBertMiceConfig,
    ModernBertMiceForSequenceClassification,
    BaseDocumentBottleneck,
    DenseDocumentBottleneck,
    SparseTopKSAEDocumentBottleneck,
)
from MICE.modeling.mice_v2.modernbert_xpm import (
    mice_v2_scorer,
    ModernBertMiceScorer,
    SaeConfig,
    InitMICEV2FromCheckpoint,
    InitMiceFromSlideOn,
    is_slideon_checkpoint,
)
from xpmir.letor.records import PointwiseItems
from xpm_torch.module import SimpleModuleLoader


def _small_config(**kwargs):
    defaults = dict(
        n_contextualization_layers=2,
        num_hidden_layers=4,
        hidden_size=32,
        num_attention_heads=4,
        intermediate_size=64,
        normalize_doc_embeds=True,
    )
    defaults.update(kwargs)
    return ModernBertMiceConfig(**defaults)


def test_doc_bottleneck_default_is_noop():
    """When doc_bottleneck_dim is None, doc_compress and doc_decompress are None."""
    config = _small_config(doc_bottleneck_dim=None)
    model = ModernBertMiceForSequenceClassification(config)
    assert model.doc_compress is None
    assert model.doc_decompress is None


def test_doc_bottleneck_shapes():
    """Verify shapes and bias=False for doc_compress and doc_decompress."""
    config = _small_config(hidden_size=32, doc_bottleneck_dim=16)
    model = ModernBertMiceForSequenceClassification(config)

    assert model.doc_compress is not None
    assert model.doc_decompress is not None
    assert model.doc_compress.weight.shape == (16, 32)
    assert model.doc_decompress.weight.shape == (32, 16)
    assert model.doc_compress.bias is None
    assert model.doc_decompress.bias is None


def test_doc_bottleneck_warning_when_not_normalized(caplog):
    """Loud warning when doc_bottleneck_dim is set but normalize_doc_embeds is False."""
    import logging

    with caplog.at_level(logging.WARNING):
        _small_config(doc_bottleneck_dim=16, normalize_doc_embeds=False)

    assert any("⚠️ [MICE V2 CONFIG WARNING]" in record.message for record in caplog.records)


def test_doc_bottleneck_document_encoder():
    """Test MiceV2DocumentEncoder dimension property and embedding shape with bottleneck."""
    scorer_cfg, init_tasks = mice_v2_scorer(
        hf_id="jhu-clsp/ettin-encoder-17m",
        n_contextualization_layers=2,
        doc_bottleneck_dim=64,
        normalize_doc_embeds=True,
    )
    scorer = scorer_cfg.instance()
    for task in init_tasks:
        task.instance().execute()
    scorer.initialize()
    scorer.eval()

    doc_encoder = scorer_cfg.get_document_encoder().instance()
    doc_encoder.model = scorer
    doc_encoder.eval()

    assert doc_encoder.dimension == 64, f"Expected dimension 64, got {doc_encoder.dimension}"

    docs = [
        IDTextRecord(id="doc1", text="Paris is the capital of France."),
        IDTextRecord(id="doc2", text="Berlin is the capital of Germany."),
    ]

    with torch.no_grad():
        token_embs = doc_encoder.document_token_embeddings(docs)

    assert len(token_embs) == 2
    assert token_embs[0].ndim == 2
    assert token_embs[0].shape[-1] == 64, f"Expected hidden dim 64, got {token_embs[0].shape[-1]}"
    assert token_embs[1].shape[-1] == 64


def test_doc_bottleneck_forward_parity():
    """Verify bit-exact / close score parity between end-to-end forward and pre-encoded doc_hidden_states forward."""
    scorer_cfg, init_tasks = mice_v2_scorer(
        hf_id="jhu-clsp/ettin-encoder-17m",
        n_contextualization_layers=2,
        doc_bottleneck_dim=64,
        normalize_doc_embeds=True,
    )
    scorer = scorer_cfg.instance()
    for task in init_tasks:
        task.instance().execute()
    scorer.initialize()
    scorer.eval()

    queries = ["What is the capital of France?", "Where is Berlin?"]
    documents = [
        "Paris is the capital and most populous city of France.",
        "Berlin is the capital of Germany.",
    ]
    input_records = PointwiseItems.from_texts(topics=queries, documents=documents)

    # 1. Standard forward pass (computes bottom layers -> compress -> decompress -> top layers)
    with torch.no_grad():
        standard_scores = scorer(input_records)

    # 2. Forward pass with pre-encoded doc_hidden_states (cached 64-dim vectors -> decompress -> top layers)
    doc_records = [IDTextRecord(id=f"doc_{i}", text=text) for i, text in enumerate(documents)]
    doc_encoder = scorer_cfg.get_document_encoder().instance()
    doc_encoder.model = scorer
    doc_encoder.eval()

    with torch.no_grad():
        doc_hidden_states = doc_encoder.document_token_embeddings(doc_records)
        tokenized_q = scorer.batch_tokenize(input_records, input_nature=QueryDocInput.QUERY)
        plaid_scores = scorer(
            tokenized=MICETokenizedTexts(tokenized_q=tokenized_q, tokenized_docs=None),
            doc_hidden_states=doc_hidden_states,
        )

    assert torch.allclose(standard_scores, plaid_scores, atol=1e-4), (
        f"Score mismatch between standard forward ({standard_scores}) and PLAID bottleneck forward ({plaid_scores})"
    )


def test_doc_bottleneck_combined_with_compress_dim():
    """Test compatibility when both compress_dim=2.0 and doc_bottleneck_dim=16 are active."""
    config = _small_config(hidden_size=32, compress_dim=2.0, doc_bottleneck_dim=16)
    model = ModernBertMiceForSequenceClassification(config)

    assert model.adapter is not None
    assert model.adapter.weight.shape == (16, 32)
    assert model.doc_compress.weight.shape == (16, 32)
    assert model.doc_decompress.weight.shape == (16, 16)  # top hidden size is 32/2 = 16

    query_ids = torch.randint(0, 100, (2, 6))
    query_mask = torch.ones((2, 6), dtype=torch.long)
    doc_ids = torch.randint(0, 100, (2, 10))
    doc_mask = torch.ones((2, 10), dtype=torch.long)

    model.eval()
    with torch.no_grad():
        out = model(query_ids=query_ids, query_mask=query_mask, doc_ids=doc_ids, doc_mask=doc_mask)

    assert out.logits.shape == (2, 1)
    assert not torch.isnan(out.logits).any()


def test_doc_bottleneck_backward_gradients():
    """Verify non-zero gradients flow through doc_compress and doc_decompress during training."""
    config = _small_config(hidden_size=32, doc_bottleneck_dim=16)
    model = ModernBertMiceForSequenceClassification(config)
    model.train()

    query_ids = torch.randint(0, 100, (2, 6))
    query_mask = torch.ones((2, 6), dtype=torch.long)
    doc_ids = torch.randint(0, 100, (2, 10))
    doc_mask = torch.ones((2, 10), dtype=torch.long)
    labels = torch.tensor([[1.0], [0.0]])

    out = model(
        query_ids=query_ids,
        query_mask=query_mask,
        doc_ids=doc_ids,
        doc_mask=doc_mask,
        labels=labels,
    )
    loss = out.loss
    loss.backward()

    assert model.doc_compress.weight.grad is not None
    assert model.doc_compress.weight.grad.abs().sum() > 0, "doc_compress must receive gradients"
    assert model.doc_decompress.weight.grad is not None
    assert model.doc_decompress.weight.grad.abs().sum() > 0, "doc_decompress must receive gradients"


def test_doc_bottleneck_persistence(tmp_path):
    """Verify saving to disk and reloading with AutoModel and CrossEncoder preserves bottleneck."""
    scorer_cfg, init_tasks = mice_v2_scorer(
        hf_id="jhu-clsp/ettin-encoder-17m",
        n_contextualization_layers=2,
        doc_bottleneck_dim=32,
        normalize_doc_embeds=True,
    )
    scorer = scorer_cfg.instance()
    for task in init_tasks:
        task.instance().execute()
    scorer.initialize()
    scorer.eval()

    save_dir = tmp_path / "saved_mice_bot"
    scorer.save_model(save_dir)

    # 1. Reload via AutoModelForSequenceClassification
    reloaded_hf = AutoModelForSequenceClassification.from_pretrained(save_dir, trust_remote_code=True)
    assert reloaded_hf.config.doc_bottleneck_dim == 32
    assert reloaded_hf.doc_compress is not None
    assert reloaded_hf.doc_compress.weight.shape[0] == 32
    assert reloaded_hf.doc_decompress.weight.shape[1] == 32

    # 2. Reload via CrossEncoder
    reloaded_ce = CrossEncoder(str(save_dir), trust_remote_code=True)
    scores = reloaded_ce.predict([("What is Paris?", "Paris is the capital of France.")])
    assert len(scores) == 1
    assert not torch.isnan(torch.tensor(scores)).any()



def test_init_from_checkpoint_retrain_bottleneck(tmp_path):
    """Test loading a pretrained MICE v2 model without bottleneck and training the compression bottleneck on top."""
    # 1. Train/save a base MICE model without bottleneck
    base_scorer_cfg, base_init_tasks = mice_v2_scorer(
        hf_id="jhu-clsp/ettin-encoder-17m",
        n_contextualization_layers=2,
        doc_bottleneck_dim=None,  # Base model has no bottleneck
        normalize_doc_embeds=True,
    )
    base_scorer = base_scorer_cfg.instance()
    for task in base_init_tasks:
        task.instance().execute()
    base_scorer.initialize()

    base_save_dir = tmp_path / "base_mice_no_bot"
    base_scorer.save_model(base_save_dir)
    assert (base_save_dir / "model.safetensors").exists()

    # 2. Instantiate a target model with doc_bottleneck_dim=32 and load base weights via InitMICEV2FromCheckpoint
    target_scorer_cfg, target_init_tasks = mice_v2_scorer(
        hf_id="jhu-clsp/ettin-encoder-17m",
        n_contextualization_layers=2,
        doc_bottleneck_dim=32,  # Introduce 32-dim bottleneck
        normalize_doc_embeds=True,
    )
    for task in target_init_tasks:
        task.instance().execute()

    # Configure InitMICEV2FromCheckpoint with freeze_bottom_layers=True and freeze_top_layers=True
    init_task = InitMICEV2FromCheckpoint.C(
        scorer=target_scorer_cfg,
        checkpoint_loader=SimpleModuleLoader.C(value=target_scorer_cfg, path=base_save_dir),
        freeze_bottom_layers=True,
        freeze_top_layers=True,
    ).instance()
    init_task.execute()

    target_scorer = init_task.scorer

    hf_model = target_scorer.hf_model
    assert hf_model.doc_compress is not None
    assert hf_model.doc_decompress is not None
    assert hf_model.doc_compress.weight.shape[0] == 32
    assert hf_model.doc_decompress.weight.shape[1] == 32

    # Verify freeze states: bottom and top layers frozen, bottleneck trainable
    for p in hf_model.model.parameters():
        assert not p.requires_grad, "Bottom layers must be frozen"
    for p in hf_model.top_layers.parameters():
        assert not p.requires_grad, "Top layers must be frozen"
    for p in hf_model.output_modules.parameters():
        assert not p.requires_grad, "Head must be frozen"

    assert hf_model.doc_compress.weight.requires_grad, "doc_compress must be trainable"
    assert hf_model.doc_decompress.weight.requires_grad, "doc_decompress must be trainable"

    # 3. Verify forward and backward pass works and updates ONLY bottleneck
    target_scorer.train()
    queries = ["What is the capital of France?"]
    documents = ["Paris is the capital of France."]
    input_records = PointwiseItems.from_texts(topics=queries, documents=documents)

    scores = target_scorer(input_records)
    loss = scores.sum()
    loss.backward()

    assert hf_model.doc_compress.weight.grad is not None
    assert hf_model.doc_compress.weight.grad.abs().sum() > 0
    assert hf_model.doc_decompress.weight.grad is not None
    assert hf_model.doc_decompress.weight.grad.abs().sum() > 0


def test_doc_bottleneck_mutual_exclusion_and_inference():
    """Verify mutual exclusion between doc_bottleneck_dim and doc_sae_features, and type inference."""
    # 1. Both specified -> AssertionError
    with pytest.raises(AssertionError, match="mutually exclusive"):
        _small_config(doc_bottleneck_dim=16, doc_sae_features=64)

    # 2. Only doc_bottleneck_dim -> dense
    cfg_dense = _small_config(doc_bottleneck_dim=16)
    assert cfg_dense.bottleneck_type == "dense"
    model_dense = ModernBertMiceForSequenceClassification(cfg_dense)
    assert isinstance(model_dense.bottleneck, DenseDocumentBottleneck)

    # 3. Only doc_sae_features -> sae
    cfg_sae = _small_config(doc_sae_features=64, doc_sae_k=8)
    assert cfg_sae.bottleneck_type == "sae"
    model_sae = ModernBertMiceForSequenceClassification(cfg_sae)
    assert isinstance(model_sae.bottleneck, SparseTopKSAEDocumentBottleneck)

    # 4. Neither specified -> None
    cfg_none = _small_config()
    assert cfg_none.bottleneck_type is None
    model_none = ModernBertMiceForSequenceClassification(cfg_none)
    assert model_none.bottleneck is None


def test_bottleneck_common_interface():
    """Test BaseDocumentBottleneck encode, decode, pack, unpack, and storage_dim for dense and sae."""
    B, L, D = 2, 4, 32

    # --- Test Dense Bottleneck ---
    dense_bot = DenseDocumentBottleneck(in_features=D, bottleneck_dim=16, out_features=D)
    assert dense_bot.storage_dim == 16
    assert dense_bot.encoder is dense_bot.compress
    assert dense_bot.decoder is dense_bot.decompress

    x_dense = torch.randn(B, L, D)
    encoded_dense = dense_bot.encode(x_dense)
    assert encoded_dense.shape == (B, L, 16)

    decoded_dense = dense_bot.decode(encoded_dense)
    assert decoded_dense.shape == (B, L, D)

    packed_dense = dense_bot.pack(encoded_dense)
    assert torch.equal(packed_dense, encoded_dense)
    unpacked_dense = dense_bot.unpack(packed_dense)
    assert torch.equal(unpacked_dense, encoded_dense)

    # --- Test Sparse SAE Bottleneck ---
    sae_bot = SparseTopKSAEDocumentBottleneck(in_features=D, num_features=64, k=8, out_features=D)
    assert sae_bot.storage_dim == 16  # 2 * k
    assert sae_bot.encoder is sae_bot.compress
    assert sae_bot.decoder is sae_bot.decompress

    x_sae = torch.randn(B, L, D)
    topk_indices, topk_acts = sae_bot.encode(x_sae)
    assert topk_indices.shape == (B, L, 8)
    assert topk_acts.shape == (B, L, 8)

    decoded_sae = sae_bot.decode((topk_indices, topk_acts))
    assert decoded_sae.shape == (B, L, D)

    # Test pack and unpack parity
    packed_sae = sae_bot.pack((topk_indices, topk_acts))
    assert packed_sae.shape == (B, L, 16)  # 2 * k

    unpacked_indices, unpacked_acts = sae_bot.unpack(packed_sae)
    assert torch.equal(unpacked_indices, topk_indices)
    assert torch.allclose(unpacked_acts, topk_acts, atol=1e-6)

    # Decoded from unpacked should be identical to decoded from original
    decoded_from_unpacked = sae_bot.decode(sae_bot.unpack(packed_sae))
    assert torch.allclose(decoded_sae, decoded_from_unpacked, atol=1e-6)

    # Test normalize_reconstruction flag in SparseTopKSAEDocumentBottleneck
    sae_bot_norm = SparseTopKSAEDocumentBottleneck(
        in_features=D,
        num_features=64,
        k=8,
        out_features=D,
        normalize_reconstruction=True,
    )
    decoded_norm = sae_bot_norm.decode((topk_indices, topk_acts))
    norms = decoded_norm.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_sparse_sae_bottleneck_l2_normalization_and_end_to_end(tmp_path):
    """Verify that normalize_reconstruction projects outputs onto unit sphere, gradients propagate, and HF serialization works."""
    from MICE.modeling.mice_v2.modernbert_hf import (
        ModernBertMiceConfig,
        ModernBertMiceForSequenceClassification,
        SparseTopKSAEDocumentBottleneck,
    )

    B, L, D, M, K = 2, 8, 32, 64, 4
    x = torch.randn(B, L, D)

    # 1. Bottleneck decode normalization & gradient flow
    bot = SparseTopKSAEDocumentBottleneck(
        in_features=D,
        num_features=M,
        k=K,
        out_features=D,
        normalize_reconstruction=True,
    )
    idx, acts = bot.encode(x)
    acts.retain_grad()
    decoded = bot.decode((idx, acts))
    assert decoded.shape == (B, L, D)

    norms = decoded.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    loss = decoded.sum()
    loss.backward()
    assert acts.grad is not None
    assert torch.isfinite(acts.grad).all()

    # 2. ModernBertMiceConfig & end-to-end forward
    cfg = ModernBertMiceConfig(
        hidden_size=D,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        n_contextualization_layers=1,
        doc_sae_features=M,
        doc_sae_k=K,
        doc_sae_normalize_reconstruction=True,
    )
    assert cfg.doc_sae_normalize_reconstruction is True

    model = ModernBertMiceForSequenceClassification(cfg)
    assert model.bottleneck.normalize_reconstruction is True

    doc_ids = torch.randint(0, 100, (B, L))
    query_ids = torch.randint(0, 100, (B, 4))
    out = model(query_ids=query_ids, doc_ids=doc_ids)
    assert out.logits.shape == (B, 1)

    # 3. Checkpoint save & reload serialization
    model_dir = tmp_path / "mice_sae_norm_model"
    model.save_pretrained(model_dir)

    reloaded = ModernBertMiceForSequenceClassification.from_pretrained(model_dir)
    assert reloaded.config.doc_sae_normalize_reconstruction is True
    assert reloaded.bottleneck.normalize_reconstruction is True


def test_doc_bottleneck_slideon_detection():
    """Verify is_slideon_checkpoint detects HF repo ID and local safetensors with SAE keys."""
    assert is_slideon_checkpoint("lightonai/SlideOn-SAE")
    assert not is_slideon_checkpoint("answerdotai/ModernBERT-base")
    assert not is_slideon_checkpoint(None)


def test_doc_bottleneck_slideon_weight_loading(tmp_path):
    """Test loading SlideOn weights into ModernBertMiceScorer via InitMiceFromSlideOn."""
    from safetensors.torch import save_file

    D, M, K = 256, 64, 8  # ettin-encoder-17m hidden_size is 256

    # 1. Build a dummy SlideOn checkpoint
    slideon_dir = tmp_path / "dummy_slideon"
    slideon_dir.mkdir()

    # Create dummy SlideOn weights
    w_enc = torch.randn(D, M)  # (d, M) in SlideOn convention
    w_dec = torch.randn(M, D)  # (M, d)
    b_dec = torch.randn(D)     # (d,)

    tensors = {
        "head.W_enc": w_enc,
        "head.W_dec": w_dec,
        "head.b_dec": b_dec,
    }
    save_file(tensors, str(slideon_dir / "model.safetensors"))

    assert is_slideon_checkpoint(slideon_dir)

    # 2. Build target model with doc_sae_features=M, doc_sae_k=K
    scorer_cfg, _ = mice_v2_scorer(
        hf_id="jhu-clsp/ettin-encoder-17m",
        n_contextualization_layers=2,
        sae_config=SaeConfig.C(features=M, k=K),
        doc_norm_mode="l2",
    )

    init_task = InitMiceFromSlideOn.C(
        scorer=scorer_cfg,
        slideon_source=str(slideon_dir),
        freeze_bottom_layers=True,
        freeze_top_layers=True,
        freeze_sae=True,
    ).instance()
    init_task.execute()

    target_scorer = init_task.scorer
    hf_model = target_scorer.hf_model

    # Verify W_enc was transposed correctly from (D, M) to (M, D)
    assert hf_model.bottleneck.encoder.W_enc.weight.shape == (M, D)
    assert torch.allclose(hf_model.bottleneck.encoder.W_enc.weight, w_enc.t())

    # Verify W_dec loaded directly into EmbeddingBag codebook
    assert hf_model.bottleneck.decoder.codebook.weight.shape == (M, D)
    assert torch.allclose(hf_model.bottleneck.decoder.codebook.weight, w_dec)

    # Verify b_dec shared between b_pre and b_dec
    assert torch.allclose(hf_model.bottleneck.encoder.b_pre, b_dec)
    assert torch.allclose(hf_model.bottleneck.decoder.b_dec, b_dec)

    # Verify freeze_sae froze bottleneck parameters
    for param in hf_model.bottleneck.parameters():
        assert not param.requires_grad


def test_doc_bottleneck_sae_forward_parity():
    """Verify forward pass score parity between standard and cached PLAID path with SAE bottleneck."""
    M, K = 64, 8
    scorer_cfg, init_tasks = mice_v2_scorer(
        hf_id="jhu-clsp/ettin-encoder-17m",
        n_contextualization_layers=2,
        sae_config=SaeConfig.C(features=M, k=K),
        doc_norm_mode="l2",
    )
    scorer = scorer_cfg.instance()
    for task in init_tasks:
        task.instance().execute()
    scorer.initialize()
    scorer.eval()

    queries = ["What is the capital of France?", "Where is Berlin?"]
    documents = [
        "Paris is the capital and most populous city of France.",
        "Berlin is the capital of Germany.",
    ]
    input_records = PointwiseItems.from_texts(topics=queries, documents=documents)

    # 1. Standard forward pass
    with torch.no_grad():
        standard_scores = scorer(input_records)

    # 2. Forward pass with pre-encoded doc_hidden_states (packed SAE tokens -> unpack -> decode -> top layers)
    doc_records = [IDTextRecord(id=f"doc_{i}", text=text) for i, text in enumerate(documents)]
    doc_encoder = scorer_cfg.get_document_encoder().instance()
    doc_encoder.model = scorer
    doc_encoder.eval()

    with torch.no_grad():
        doc_hidden_states = doc_encoder.document_token_embeddings(doc_records)
        tokenized_q = scorer.batch_tokenize(input_records, input_nature=QueryDocInput.QUERY)
        plaid_scores = scorer(
            tokenized=MICETokenizedTexts(tokenized_q=tokenized_q, tokenized_docs=None),
            doc_hidden_states=doc_hidden_states,
        )

    assert torch.allclose(standard_scores, plaid_scores, atol=1e-4), (
        f"Score mismatch between standard forward ({standard_scores}) and PLAID SAE forward ({plaid_scores})"
    )


def test_doc_bottleneck_sae_backward_gradients():
    """Verify non-zero gradients flow through SAE encoder and decoder during training."""
    config = _small_config(hidden_size=32, doc_sae_features=64, doc_sae_k=8, doc_sae_aux_loss_weight=0.1)
    model = ModernBertMiceForSequenceClassification(config)
    model.train()

    query_ids = torch.randint(0, 100, (2, 6))
    query_mask = torch.ones((2, 6), dtype=torch.long)
    doc_ids = torch.randint(0, 100, (2, 10))
    doc_mask = torch.ones((2, 10), dtype=torch.long)
    labels = torch.tensor([[1.0], [0.0]])

    out = model(
        query_ids=query_ids,
        query_mask=query_mask,
        doc_ids=doc_ids,
        doc_mask=doc_mask,
        labels=labels,
    )
    loss = out.loss
    loss.backward()

    assert model.bottleneck.encoder.W_enc.weight.grad is not None
    assert model.bottleneck.encoder.W_enc.weight.grad.abs().sum() > 0, "SAE W_enc must receive gradients"
    assert model.bottleneck.decoder.codebook.weight.grad is not None
    assert model.bottleneck.decoder.codebook.weight.grad.abs().sum() > 0, "SAE codebook must receive gradients"


def test_doc_bottleneck_sae_persistence(tmp_path):
    """Verify saving to disk and reloading an SAE-bottleneck model preserves config and weights."""
    scorer_cfg, init_tasks = mice_v2_scorer(
        hf_id="jhu-clsp/ettin-encoder-17m",
        n_contextualization_layers=2,
        sae_config=SaeConfig.C(features=64, k=8),
        doc_norm_mode="l2",
    )
    scorer = scorer_cfg.instance()
    for task in init_tasks:
        task.instance().execute()
    scorer.initialize()
    scorer.eval()

    save_dir = tmp_path / "saved_mice_sae"
    scorer.save_model(save_dir)

    # 1. Reload via AutoModelForSequenceClassification
    reloaded_hf = AutoModelForSequenceClassification.from_pretrained(save_dir, trust_remote_code=True)
    assert reloaded_hf.config.bottleneck_type == "sae"
    assert reloaded_hf.config.doc_sae_features == 64
    assert reloaded_hf.config.doc_sae_k == 8
    assert reloaded_hf.bottleneck is not None
    assert isinstance(reloaded_hf.bottleneck, SparseTopKSAEDocumentBottleneck)
    assert reloaded_hf.bottleneck.encoder.W_enc.weight.shape == (64, reloaded_hf.config.hidden_size)
    assert reloaded_hf.bottleneck.decoder.codebook.weight.shape == (64, reloaded_hf.config.hidden_size)

    # 2. Reload via CrossEncoder
    reloaded_ce = CrossEncoder(str(save_dir), trust_remote_code=True)
    scores = reloaded_ce.predict([("What is Paris?", "Paris is the capital of France.")])
    assert len(scores) == 1
    assert not torch.isnan(torch.tensor(scores)).any()


def test_dense_bottleneck_l2_normalization():
    """Verify that DenseDocumentBottleneck.encode enforces unit L2 norm on output vectors,
    and that downstream LayerNorm preserves scale invariance.
    """
    in_dim = 64
    bot_dim = 16
    bottleneck = DenseDocumentBottleneck(in_features=in_dim, bottleneck_dim=bot_dim, out_features=in_dim)
    bottleneck.eval()

    h = torch.randn(2, 5, in_dim)
    compressed = bottleneck.encode(h)
    assert compressed.shape == (2, 5, bot_dim)

    # 1. Output vectors must have unit L2 norm
    norms = torch.norm(compressed, p=2, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6), f"Norms are not 1.0: {norms}"

    # 2. LayerNorm invariance check
    unnorm_compressed = bottleneck.compress(h)
    decomp_norm = bottleneck.decompress(compressed)
    decomp_unnorm = bottleneck.decompress(unnorm_compressed)

    ln = nn.LayerNorm(in_dim, elementwise_affine=False, eps=1e-5)
    ln_norm = ln(decomp_norm)
    ln_unnorm = ln(decomp_unnorm)

    diff = (ln_norm - ln_unnorm).abs().max().item()
    assert diff < 1e-5, f"LayerNorm invariance failed: max diff = {diff}"

    # 3. Model-level check: encode_documents produces unit-norm embeddings
    config = _small_config(hidden_size=32, doc_bottleneck_dim=16, normalize_doc_embeds=True)
    model = ModernBertMiceForSequenceClassification(config)
    model.eval()

    doc_ids = torch.randint(0, 100, (2, 8))
    doc_mask = torch.ones((2, 8), dtype=torch.long)
    d_hidden, _ = model.encode_documents(doc_ids, doc_mask=doc_mask)

    model_norms = torch.norm(d_hidden, p=2, dim=-1)
    assert torch.allclose(model_norms, torch.ones_like(model_norms), atol=1e-6), f"Model encode_documents norms != 1.0: {model_norms}"
