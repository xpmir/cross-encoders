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
                    "load_from_experiment": "cross-encoder/ettin-reranker-150m-v1",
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
        assert "activation_distribution" in res
        dist = res["activation_distribution"]
        assert "max_magnitude" in dist and dist["max_magnitude"] >= 0.0
        assert "gini_coefficient" in dist and 0.0 <= dist["gini_coefficient"] <= 1.0
        assert "rank_decay" in dist and len(dist["rank_decay"]) == k
        assert "sorted_curve_sampled" in dist and len(dist["sorted_curve_sampled"]) > 0
        assert res["mse"] >= 0.0
        assert res["total_tokens"] > 0


def test_eval_mice_sae_from_experiment_autodetect(
    dummy_sae_checkpoint: Path, dummy_corpus_file: Path
):
    from scripts.eval_mice_sae_reconstruction import parse_args
    import sys

    # Simulate CLI with only --sae_path
    sae_file, metadata = resolve_sae_weights_file(str(dummy_sae_checkpoint))
    detected = metadata.get("load_from_experiment", metadata.get("model_source"))
    assert detected == "cross-encoder/ettin-reranker-150m-v1"

    # Verify model loading works using auto-detected load_from_experiment
    model, tokenizer = load_mice_model_with_sae(
        mice_source=detected,
        sae_file=sae_file,
        sae_metadata=metadata,
        n_ctx=12,
        n_inter=4,
        device=torch.device("cpu"),
    )
    assert model.bottleneck is not None


def test_evaluate_sae_reconstruction_task_execution(
    dummy_sae_checkpoint: Path, dummy_corpus_file: Path, tmp_path: Path
):
    """Verify that EvaluateSAEReconstruction task runs, generates plots, and populates results_dir."""
    from experimaestro import PathGenerator
    from xpm_torch.configuration import FabricConfiguration
    from MICE.modeling.mice_v2.modernbert_xpm import SaeConfig
    from MICE.sae.config import SAERecipeTaskConfig
    from MICE.sae.evaluation import EvaluateSAEReconstruction
    from MICE.sae.tasks import TrainSAE, SAETokenCache

    # Create dummy TrainSAE task
    recipe = SAERecipeTaskConfig.C(
        load_from_experiment="cross-encoder/ettin-reranker-150m-v1",
        sae=SaeConfig.C(features=512, k=8),
    )
    dummy_train_task = TrainSAE.__new__(TrainSAE)
    dummy_train_task.recipe = recipe
    dummy_train_task.weights_path = dummy_sae_checkpoint
    dummy_train_task.output_dir = dummy_sae_checkpoint.parent

    out_dir = tmp_path / "eval_task_output"
    results_dir = tmp_path / "xp_results"
    logpath = tmp_path / "eval_runs"

    eval_task = EvaluateSAEReconstruction.__new__(EvaluateSAEReconstruction)
    eval_task.train_task = dummy_train_task
    eval_task.recipe = recipe
    eval_task.dataset = str(dummy_corpus_file)
    eval_task.slideon_path = None
    eval_task.n_samples = 2
    eval_task.k_values = [4, 8]
    eval_task.batch_size = 2
    eval_task.max_length = 32
    eval_task.token_chunk_size = 64
    eval_task.fabric_config = FabricConfiguration.C(accelerator="cpu")
    eval_task.output_dir = out_dir
    eval_task.results_dir = results_dir
    eval_task.logpath = logpath

    eval_task.execute()

    # 1. Output directory contains results and plots
    assert (out_dir / "results.json").is_file()
    assert (out_dir / "results.md").is_file()
    assert (out_dir / "reconstruction_mse_vs_k.png").is_file()
    assert (out_dir / "cosine_similarity_vs_k.png").is_file()
    assert (out_dir / "combined_reconstruction_comparison.png").is_file()
    assert (out_dir / "activation_magnitude_distribution.png").is_file()

    # 2. Results were copied to results_dir (xp.resultspath)
    assert (results_dir / "results.json").is_file()
    assert (results_dir / "results.md").is_file()
    assert (results_dir / "reconstruction_mse_vs_k.png").is_file()
    assert (results_dir / "cosine_similarity_vs_k.png").is_file()
    assert (results_dir / "combined_reconstruction_comparison.png").is_file()
    assert (results_dir / "activation_magnitude_distribution.png").is_file()

    # 3. Verify markdown content
    md_content = (out_dir / "results.md").read_text()
    assert "Feature Activation Magnitude Distribution" in md_content

    # 3. TensorBoard event files exist
    assert any(logpath.glob("events.out.tfevents.*"))


def test_aggregate_grid_evaluation_results(tmp_path: Path):
    """Verify that aggregate_grid_evaluation_results merges multi-variant results in the main process using tag columns."""
    from MICE.sae.evaluation import (
        EvaluateSAEReconstruction,
        aggregate_grid_evaluation_results,
    )

    # Create two mock completed EvaluateSAEReconstruction tasks with results.json
    task1_dir = tmp_path / "task1"
    task1_dir.mkdir()
    mock_dist = {
        "max_magnitude": 1.25,
        "median_active_magnitude": 0.45,
        "gini_coefficient": 0.82,
        "top1_pct_mass": 25.0,
        "top5_pct_mass": 55.0,
        "top10_pct_mass": 72.0,
        "active_features_count": 350,
        "dead_features_count": 162,
        "rank_decay": [1.2, 0.9, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1],
        "sorted_curve_sampled": [
            {"rank": 1, "magnitude": 1.25},
            {"rank": 10, "magnitude": 0.5},
            {"rank": 100, "magnitude": 0.1},
        ],
    }
    res1 = [
        {
            "k": 8,
            "mse": 0.05,
            "cos_sim": 0.95,
            "fvu": 0.05,
            "slideon_mse": 0.06,
            "slideon_cos_sim": 0.94,
            "activation_distribution": mock_dist,
        },
        {
            "k": 16,
            "mse": 0.03,
            "cos_sim": 0.97,
            "fvu": 0.03,
            "slideon_mse": 0.04,
            "slideon_cos_sim": 0.96,
            "activation_distribution": mock_dist,
        },
    ]
    with open(task1_dir / "results.json", "w") as f:
        json.dump(res1, f)

    task2_dir = tmp_path / "task2"
    task2_dir.mkdir()
    res2 = [
        {
            "k": 8,
            "mse": 0.04,
            "cos_sim": 0.96,
            "fvu": 0.04,
            "slideon_mse": 0.06,
            "slideon_cos_sim": 0.94,
            "activation_distribution": mock_dist,
        },
        {
            "k": 16,
            "mse": 0.02,
            "cos_sim": 0.98,
            "fvu": 0.02,
            "slideon_mse": 0.04,
            "slideon_cos_sim": 0.96,
            "activation_distribution": mock_dist,
        },
    ]
    with open(task2_dir / "results.json", "w") as f:
        json.dump(res2, f)

    t1 = EvaluateSAEReconstruction.__new__(EvaluateSAEReconstruction)
    t1.output_dir = task1_dir

    t2 = EvaluateSAEReconstruction.__new__(EvaluateSAEReconstruction)
    t2.output_dir = task2_dir

    results_dir = tmp_path / "xp_results"

    eval_tasks_with_tags = [
        (t1, {"k": 8, "features": 4096}),
        (t2, {"k": 16, "features": 4096}),
    ]

    df = aggregate_grid_evaluation_results(
        eval_tasks_with_tags=eval_tasks_with_tags,
        results_dir=results_dir,
    )

    assert df is not None
    assert not df.empty
    assert "k" in df.columns
    assert "features" in df.columns
    assert "model" in df.columns
    assert len(df) == 3  # SlideOn + 2 MICE variants

    # Check files in results_dir
    assert (results_dir / "grid_reconstruction_mse_vs_k.png").is_file()
    assert (results_dir / "grid_cosine_similarity_vs_k.png").is_file()
    assert (results_dir / "grid_activation_magnitude_distribution.png").is_file()
    assert (results_dir / "grid_results.md").is_file()
    assert (results_dir / "grid_results.json").is_file()
    assert (results_dir / "grid_results.csv").is_file()

    md_content = (results_dir / "grid_results.md").read_text()
    assert (
        "| model | features | k |" in md_content
        or "| model | k | features |" in md_content
    )
    assert "SlideOn (22L)" in md_content
    assert "Feature Activation Concentration & Utilization" in md_content
    assert "25.0%" in md_content
    assert "55.0%" in md_content
    assert "72.0%" in md_content
    assert "350 / 512" in md_content


def test_eval_mice_binary_sae_pipeline(tmp_path: Path, dummy_corpus_file: Path):
    """Verify load_mice_model_with_sae attaches BinaryTopKSAEDocumentBottleneck and grafts log_tau."""
    from MICE.modeling.mice_v2.modernbert_hf import BinaryTopKSAEDocumentBottleneck
    from MICE.sae.model import BinaryTopKSAE

    d_model = 768
    features = 512
    k = 4
    sae = BinaryTopKSAE(d_model=d_model, features=features, k=k, tau_init=7.5)
    weights_path = tmp_path / "binary_sae.safetensors"
    sae.save_bottleneck_state(weights_path)
    expected_log_tau = float(sae.log_tau.item())

    device = torch.device("cpu")

    # 1. Explicit binary=True in metadata
    sae_file, metadata = resolve_sae_weights_file(str(weights_path))
    metadata["binary"] = True
    metadata["features"] = features
    metadata["d_model"] = d_model
    metadata["sae_k"] = k

    model, tokenizer = load_mice_model_with_sae(
        mice_source="cross-encoder/ettin-reranker-150m-v1",
        sae_file=sae_file,
        sae_metadata=metadata,
        n_ctx=12,
        n_inter=4,
        device=device,
    )
    assert isinstance(model.bottleneck, BinaryTopKSAEDocumentBottleneck)
    assert model.bottleneck.binary is True
    assert model.config.doc_sae_binary is True
    assert model.config.doc_sae_normalize_reconstruction is True
    assert torch.isclose(
        model.bottleneck.compress.log_tau, torch.tensor(expected_log_tau)
    )

    # 2. Auto-detection from log_tau when binary is omitted from metadata
    metadata_no_flag = {"features": features, "d_model": d_model, "sae_k": k}
    model_auto, _ = load_mice_model_with_sae(
        mice_source="cross-encoder/ettin-reranker-150m-v1",
        sae_file=sae_file,
        sae_metadata=metadata_no_flag,
        n_ctx=12,
        n_inter=4,
        device=device,
    )
    assert isinstance(model_auto.bottleneck, BinaryTopKSAEDocumentBottleneck)
    assert model_auto.bottleneck.binary is True
    assert torch.isclose(
        model_auto.bottleneck.compress.log_tau, torch.tensor(expected_log_tau)
    )

    # 3. End-to-end reconstruction evaluation
    documents = load_documents(str(dummy_corpus_file), n_samples=2)
    encoded = tokenizer(
        documents,
        padding=True,
        truncation=True,
        max_length=32,
        return_tensors="pt",
    )
    results = evaluate_reconstruction_mice_sae(
        model,
        [encoded],
        k_values=[k],
        device=device,
        token_chunk_size=128,
    )
    assert k in results
    assert results[k]["total_tokens"] > 0
    assert results[k]["mse"] >= 0.0
