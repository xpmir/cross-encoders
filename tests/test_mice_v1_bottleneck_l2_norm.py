"""
Tests verifying that MICE v1 standalone model enforces unit L2 norm on doc_compress outputs.
"""

import torch
from transformers import ModernBertConfig
from MICE.modeling.mice_v2.modernbert_hf_v1 import (
    ModernBertMiceConfig,
    ModernBertMiceForSequenceClassification,
)


def test_mice_v1_doc_compress_l2_norm():
    config = ModernBertMiceConfig(
        n_contextualization_layers=2,
        n_interaction_layers=2,
        num_hidden_layers=4,
        hidden_size=32,
        num_attention_heads=4,
        intermediate_size=64,
        doc_bottleneck_dim=16,
        normalize_doc_embeds=True,
    )
    model = ModernBertMiceForSequenceClassification(config)
    model.eval()

    doc_ids = torch.randint(0, 100, (2, 8))
    doc_mask = torch.ones((2, 8), dtype=torch.long)
    d_hidden, _ = model.encode_documents(doc_ids, doc_mask=doc_mask)

    assert d_hidden.shape == (2, 8, 16)
    norms = torch.norm(d_hidden, p=2, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6), f"Norms are not 1.0: {norms}"
