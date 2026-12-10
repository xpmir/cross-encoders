"""Unit tests for SAE compression bit-cost model and HTML tradeoff dashboard."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import pytest

from MICE.sae.compression_model import (
    ModelEntry,
    compute_bit_cost,
    compute_ordering_bits,
    compute_pareto_frontier,
    load_benchmark_config,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_YAML = REPO_ROOT / "configs" / "sae_compression_benchmarks.yaml"


def test_load_default_yaml_reproduces_pdf_anchors() -> None:
    cfg = load_benchmark_config(DEFAULT_YAML)
    assert len(cfg.beir_datasets) == 8
    assert cfg.default_dataset == "Quora"

    bae_k8 = next(m for m in cfg.models if m.id == "bae_k8")

    # PDF comparison mode ("always_store" token IDs): 136.0, 116.8, 79.6, 38.8
    assert compute_bit_cost(bae_k8, "fixed_uint16", cfg, token_id_mode="always_store").total_bits_per_kept_token == pytest.approx(136.0)
    assert compute_bit_cost(bae_k8, "raw_golomb", cfg, token_id_mode="always_store").total_bits_per_kept_token == pytest.approx(116.8)
    assert compute_bit_cost(bae_k8, "step1_freq_pi2", cfg, token_id_mode="always_store").total_bits_per_kept_token == pytest.approx(79.6)
    assert compute_bit_cost(bae_k8, "step2_per_word_gamma", cfg, token_id_mode="always_store").total_bits_per_kept_token == pytest.approx(38.8)

    # Decoder-has-text mode (0b token ID): features-only 28.0 on Quora Step 2
    assert compute_bit_cost(bae_k8, "step2_per_word_gamma", cfg, token_id_mode="decoder_has_text").total_bits_per_kept_token == pytest.approx(28.0)

    # Standalone mode: Step 2 pays +10.8b token ID (38.8), Step 1 pays 0b (68.8)
    assert compute_bit_cost(bae_k8, "step2_per_word_gamma", cfg, token_id_mode="standalone").total_bits_per_kept_token == pytest.approx(38.8)
    assert compute_bit_cost(bae_k8, "step1_freq_pi2", cfg, token_id_mode="standalone").total_bits_per_kept_token == pytest.approx(68.8)


def test_beir_dataset_table_amortization() -> None:
    cfg = load_benchmark_config(DEFAULT_YAML)
    bae_k8 = next(m for m in cfg.models if m.id == "bae_k8")

    # On SciFact (60k tokens), Step 2 total is 92.1 b/tok -> worse than Step 1 (68.8 b/tok)
    scifact_step2 = compute_bit_cost(
        bae_k8, "step2_per_word_gamma", cfg, dataset_name="SciFact", token_id_mode="standalone"
    )
    scifact_step1 = compute_bit_cost(
        bae_k8, "step1_freq_pi2", cfg, dataset_name="SciFact", token_id_mode="standalone"
    )
    assert scifact_step2.total_bits_per_kept_token == pytest.approx(92.1)
    assert scifact_step1.total_bits_per_kept_token == pytest.approx(68.8)
    assert scifact_step1.total_bits_per_kept_token < scifact_step2.total_bits_per_kept_token


def test_ordering_bits_identities() -> None:
    k = 8
    # Unordered BAE == RQ-BAE(S=1) == 0.0
    assert compute_ordering_bits("unordered_bae", k) == 0.0
    assert compute_ordering_bits("rq_bae", k, n_stages=1) == pytest.approx(0.0)

    # Rank-Weighted BAE == RQ-BAE(S=k) == log2(k!)
    expected_full = math.log2(math.factorial(k))
    assert compute_ordering_bits("rank_weighted_bae", k) == pytest.approx(expected_full)
    assert compute_ordering_bits("rq_bae", k, n_stages=k) == pytest.approx(expected_full)

    # RQ-BAE(k=8, S=2) == log2(C(8, 4)) == log2(70) ~= 6.129
    assert compute_ordering_bits("rq_bae", k, n_stages=2) == pytest.approx(math.log2(70))

    # Fixed uint16 gives ordering for free (0 ordering bits even for rank_weighted_bae)
    cfg = load_benchmark_config(DEFAULT_YAML)
    rw_k8 = next(m for m in cfg.models if m.id == "rank_weighted_k8")
    assert compute_bit_cost(rw_k8, "fixed_uint16", cfg).ordering_bits == 0.0
    assert compute_bit_cost(rw_k8, "step2_per_word_gamma", cfg).ordering_bits == pytest.approx(expected_full)


def test_validation_raises_on_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        ModelEntry(id="bad_k", name="bad", variant="unordered_bae", k=0, status="measured", ndcg10=0.5)
    with pytest.raises(ValueError):
        ModelEntry(id="bad_stages", name="bad", variant="rq_bae", k=8, n_stages=3, status="projected", ndcg10=0.5)
    with pytest.raises(ValueError):
        ModelEntry(id="bad_mag", name="bad", variant="continuous_sae", k=8, mag_bits=0, status="projected", ndcg10=0.5)
    with pytest.raises(ValueError):
        compute_ordering_bits("rank_weighted_bae", 8, perm_entropy_factor=1.5)


def test_raw_text_and_fractional_avg_k() -> None:
    cfg = load_benchmark_config(DEFAULT_YAML)
    assert cfg.pruning_sparsity == pytest.approx(0.6746)
    # 4.5 B/orig tok * 8 / (1 - 0.6746) ~= 110.63 bits/kept tok
    assert cfg.raw_text_bits_per_kept_token() == pytest.approx((4.5 * 8.0) / (1.0 - 0.6746))
    assert cfg.compressed_text_bits_per_kept_token() == pytest.approx((1.5 * 8.0) / (1.0 - 0.6746))

    l0_run = next(m for m in cfg.models if m.id == "adaptive_l0_l040")
    assert l0_run.k == pytest.approx(6.11)
    bd = compute_bit_cost(l0_run, "step2_per_word_gamma", cfg, token_id_mode="standalone")
    assert bd.length_header_bits == pytest.approx(3.0)
    assert bd.total_bits_per_kept_token > 0


def test_pareto_frontier() -> None:
    # (bits, ndcg10)
    pts = [(20.0, 0.56), (40.0, 0.58), (45.0, 0.57), (60.0, 0.59)]
    frontier = compute_pareto_frontier(pts)
    assert frontier == [0, 1, 3]


def test_cli_generates_self_contained_html(tmp_path: Path) -> None:
    out_html = tmp_path / "tradeoff.html"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "sae_compression_tradeoff.py"),
        "--config",
        str(DEFAULT_YAML),
        "--output",
        str(out_html),
        "--cdn",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"CLI failed: {res.stderr}"
    assert out_html.exists()
    content = out_html.read_text(encoding="utf-8")
    assert "SAE Feature Compression" in content
    assert "step2_per_word_gamma" in content
    assert "Plotly.react" in content


def test_adaptive_l0_ordering_bits() -> None:
    cfg = load_benchmark_config(DEFAULT_YAML)
    rw_t = next(m for m in cfg.models if m.id == "rq_l0_s2_k64_rw_t")
    rw_f = next(m for m in cfg.models if m.id == "rq_l0_s2_k64_rw_f")
    unord = next(m for m in cfg.models if m.id == "adaptive_l0_l040")

    bd_rw_t = compute_bit_cost(rw_t, "step2_per_word_gamma", cfg, token_id_mode="standalone")
    bd_rw_f = compute_bit_cost(rw_f, "step2_per_word_gamma", cfg, token_id_mode="standalone")
    bd_unord = compute_bit_cost(unord, "step2_per_word_gamma", cfg, token_id_mode="standalone")

    assert bd_unord.ordering_bits == pytest.approx(0.0)
    # rw=True pays log2(k!) (~5.38b at k=4.36); rw=False S=2 pays log2(k! / ((k/2)!)^2) (~2.89b at k=4.31)
    assert bd_rw_t.ordering_bits == pytest.approx(math.lgamma(rw_t.k + 1.0) / math.log(2.0))
    assert bd_rw_f.ordering_bits == pytest.approx(
        (math.lgamma(rw_f.k + 1.0) - 2.0 * math.lgamma(rw_f.k / 2.0 + 1.0)) / math.log(2.0)
    )
    assert bd_rw_t.ordering_bits > bd_rw_f.ordering_bits > 0.0
    # Fixed uint16 preserves order for free
    bd_fixed = compute_bit_cost(rw_t, "fixed_uint16", cfg, token_id_mode="standalone")
    assert bd_fixed.ordering_bits == pytest.approx(0.0)
