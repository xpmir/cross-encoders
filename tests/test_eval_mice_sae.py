"""Tests for MICE SAE reconstruction evaluation pipeline."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import torch

from MICE.sae.model import TopKSAE
from scripts.eval_mice_sae_reconstruction import (
    evaluate_reconstruction_mice_sae,
    load_documents,
    load_mice_model_with_sae,
    resolve_sae_weights_file,
)


@pytest.fixture
def dummy_sae_checkpoint(tmp_path: Path):
    d_model = 768
    features = 512
    k = 8
    sae = TopKSAE(d_model=d_model, features=features, k=k)
    weights_path = tmp_path / "sae.safetensors"
    sae.save_bottleneck_state(weights_path)

    # Save params.json to simulate Experimaestro task workdir
    with open(tmp_path / "params.json", "w") as f:
        json.dump(
            {
                "recipe": {
                    "model_source": "cross-encoder/ettin-reranker-150m-v1",
                    "sae": {"features": features, "k": k},
                }
            },
            f,
        )

    return weights_path


@pytest.fixture
def dummy_corpus_file(tmp_path: Path):
    corpus_path = tmp_path / "test_corpus.jsonl"
    texts = [
        "First document on information retrieval and neural ranking.",
        "Second passage regarding sparse autoencoders and dictionary learning.",
    ]
    with open(corpus_path, "w") as f:
        for t in texts:
            f.write(json.dumps({"text": t}) + "\n")
    return corpus_path


def test_resolve_sae_weights_file(dummy_sae_checkpoint: Path):
    sae_file, metadata = resolve_sae_weights_file(str(dummy_sae_checkpoint.parent))
    assert sae_file.is_file()
    assert metadata["features"] == 512
    assert metadata["d_model"] == 768
    assert metadata["sae_k"] == 8


def test_eval_mice_sae_pipeline(dummy_sae_checkpoint: Path, dummy_corpus_file: Path):
    device = torch.device("cpu")
    sae_file, metadata = resolve_sae_weights_file(str(dummy_sae_checkpoint))

    model, tokenizer = load_mice_model_with_sae(
        mice_source="cross-encoder/ettin-reranker-150m-v1",
        sae_file=sae_file,
        sae_metadata=metadata,
        n_ctx=12,
        n_inter=4,
        device=device,
    )

    documents = load_documents(str(dummy_corpus_file), n_samples=2)
    assert len(documents) == 2

    encoded = tokenizer(
        documents,
        padding=True,
        truncation=True,
        max_length=32,
        return_tensors="pt",
    )
    batches = [encoded]

    results = evaluate_reconstruction_mice_sae(
        model,
        batches,
        k_values=[4, 8],
        device=device,
        token_chunk_size=128,
    )

    assert 4 in results and 8 in results
    for k in [4, 8]:
        res = results[k]
        assert "mse" in res
        assert "cos_sim" in res
        assert "fvu" in res
        assert "r2" in res
        assert "k90" in res
        assert "k95" in res
        assert "active_features" in res
        assert res["mse"] >= 0.0
        assert res["total_tokens"] > 0


def test_eval_mice_sae_from_experiment_autodetect(
    dummy_sae_checkpoint: Path, dummy_corpus_file: Path
):
    from scripts.eval_mice_sae_reconstruction import parse_args
    import sys

    # Simulate CLI with only --sae_path
    sae_file, metadata = resolve_sae_weights_file(str(dummy_sae_checkpoint))
    assert metadata["model_source"] == "cross-encoder/ettin-reranker-150m-v1"

    # Verify model loading works using auto-detected model_source
    model, tokenizer = load_mice_model_with_sae(
        mice_source=metadata["model_source"],
        sae_file=sae_file,
        sae_metadata=metadata,
        n_ctx=12,
        n_inter=4,
        device=torch.device("cpu"),
    )
    assert model.bottleneck is not None
