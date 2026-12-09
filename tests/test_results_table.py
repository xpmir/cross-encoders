"""Tests for src/results_table.py and lazy format.py imports."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from results_table import (
    TableConfig,
    build_results_table,
    load_table_config,
    parse_xp_specs,
    render_latex,
    render_markdown,
    update_wiki_results_section,
)


def _sample_mean_df() -> pd.DataFrame:
    rows = [
        # First-stage baseline shared across xp_a and xp_b
        {
            "experiment_id": "xp_a",
            "experiments_list": "xp_a, xp_b",
            "config_key": "first_stage::naver/splade-v3-distilbert",
            "eval_key": "ev_fs",
            "scorer_class": "FirstStageBaseline",
            "hf_id": "naver/splade-v3-distilbert",
            "lambda_reg": None,
            "sparsity": None,
            "dataset": "fiqa_decontaminated",
            "is_aggregate": False,
            "nDCG@10": 0.3878,
            "RR@10": 0.4559,
        },
        {
            "experiment_id": "xp_a",
            "experiments_list": "xp_a, xp_b",
            "config_key": "first_stage::naver/splade-v3-distilbert",
            "eval_key": "ev_fs",
            "scorer_class": "FirstStageBaseline",
            "hf_id": "naver/splade-v3-distilbert",
            "lambda_reg": None,
            "sparsity": None,
            "dataset": "BEIR13 Decontaminated",
            "is_aggregate": True,
            "nDCG@10": 0.5159,
            "RR@10": 0.5699,
        },
        # Single model in xp_a (also evaluated on non-default dataset 'fiqa' which should be filtered out)
        {
            "experiment_id": "xp_a",
            "experiments_list": "xp_a",
            "config_key": "cfg_a1",
            "eval_key": "ev_1",
            "scorer_class": "STMultiVectorEncoder",
            "hf_id": "jhu-clsp/ettin-encoder-150m",
            "lambda_reg": None,
            "sparsity": None,
            "dataset": "fiqa_decontaminated",
            "is_aggregate": False,
            "nDCG@10": 0.4512,
            "RR@10": 0.5100,
        },
        {
            "experiment_id": "xp_a",
            "experiments_list": "xp_a",
            "config_key": "cfg_a1",
            "eval_key": "ev_1",
            "scorer_class": "STMultiVectorEncoder",
            "hf_id": "jhu-clsp/ettin-encoder-150m",
            "lambda_reg": None,
            "sparsity": None,
            "dataset": "fiqa",
            "is_aggregate": False,
            "nDCG@10": 0.4400,
            "RR@10": 0.5000,
        },
        {
            "experiment_id": "xp_a",
            "experiments_list": "xp_a",
            "config_key": "cfg_a1",
            "eval_key": "ev_1",
            "scorer_class": "STMultiVectorEncoder",
            "hf_id": "jhu-clsp/ettin-encoder-150m",
            "lambda_reg": None,
            "sparsity": None,
            "dataset": "BEIR13 Decontaminated",
            "is_aggregate": True,
            "nDCG@10": 0.5500,
            "RR@10": 0.6000,
        },
        # Two models in xp_b differing by lambda_reg, matched via experiments_list for xp_b_alias
        {
            "experiment_id": "xp_b",
            "experiments_list": "xp_b, xp_b_alias",
            "config_key": "cfg_b1",
            "eval_key": "ev_1",
            "scorer_class": "ModernBertMiceScorer",
            "hf_id": "jhu-clsp/ettin-encoder-68m",
            "lambda_reg": 0.001,
            "sparsity": 0.25,
            "dataset": "fiqa_decontaminated",
            "is_aggregate": False,
            "nDCG@10": 0.4800,
            "RR@10": 0.5300,
        },
        {
            "experiment_id": "xp_b",
            "experiments_list": "xp_b, xp_b_alias",
            "config_key": "cfg_b1",
            "eval_key": "ev_1",
            "scorer_class": "ModernBertMiceScorer",
            "hf_id": "jhu-clsp/ettin-encoder-68m",
            "lambda_reg": 0.001,
            "sparsity": 0.25,
            "dataset": "lotte_writing",
            "is_aggregate": False,
            "nDCG@10": 0.6123,
            "RR@10": 0.7000,
        },
        {
            "experiment_id": "xp_b",
            "experiments_list": "xp_b, xp_b_alias",
            "config_key": "cfg_b2",
            "eval_key": "ev_1",
            "scorer_class": "ModernBertMiceScorer",
            "hf_id": "jhu-clsp/ettin-encoder-68m",
            "lambda_reg": 0.005,
            "sparsity": 0.42,
            "dataset": "fiqa_decontaminated",
            "is_aggregate": False,
            "nDCG@10": 0.4700,
            "RR@10": 0.5200,
        },
        {
            "experiment_id": "xp_b",
            "experiments_list": "xp_b, xp_b_alias",
            "config_key": "cfg_b2",
            "eval_key": "ev_1",
            "scorer_class": "ModernBertMiceScorer",
            "hf_id": "jhu-clsp/ettin-encoder-68m",
            "lambda_reg": 0.005,
            "sparsity": 0.42,
            "dataset": "BEIR13 Decontaminated",
            "is_aggregate": True,
            "nDCG@10": 0.5600,
            "RR@10": 0.6100,
        },
    ]
    return pd.DataFrame(rows)


def test_format_lazy_import_does_not_load_torch() -> None:
    import format as fmt

    assert "fiqa_decontaminated" in fmt.DATASET_TO_ABB
    assert fmt.DATASET_TO_ABB["fiqa_decontaminated"] == "Fi*"


def test_parse_xp_specs_and_load_config(tmp_path: Path) -> None:
    specs = parse_xp_specs(["xp_a=ColBERT 150M", "xp_b"])
    assert specs == {"xp_a": "ColBERT 150M", "xp_b": None}

    cfg_path = tmp_path / "table.json"
    cfg_path.write_text(
        json.dumps(
            {
                "experiments": {"xp_a": "ColBERT 150M", "xp_b": "MICE 68M"},
                "datasets": ["beir13_decontaminated", "lotte_search"],
                "bold_best": True,
            }
        ),
        encoding="utf-8",
    )
    cfg = load_table_config(cfg_path)
    assert cfg.experiments == {"xp_a": "ColBERT 150M", "xp_b": "MICE 68M"}
    assert cfg.datasets == ["beir13_decontaminated", "lotte_search"]
    assert cfg.bold_best is True


def test_build_results_table_includes_first_stage_and_diff_cols() -> None:
    df_mean = _sample_mean_df()
    cfg = TableConfig(
        experiments={"xp_a": "ColBERT 150M", "xp_b_alias": "MICE 68M"},
        bold_best=True,
    )
    display_df, _ = build_results_table(cfg, df_mean=df_mean)

    assert len(display_df) == 4
    assert list(display_df["Model"]) == [
        "1st Stage (splade-v3-distilbert)",
        "ColBERT 150M",
        "MICE 68M",
        "MICE 68M",
    ]
    assert "lambda_reg" in display_df.columns
    assert list(display_df["lambda_reg"]) == ["-", "-", "0.001", "0.005"]

    assert "Fi" not in display_df.columns
    assert list(display_df.columns) == [
        "Model",
        "lambda_reg",
        "Sparsity",
        "Fi*",
        "Writ.",
        "BEIR13 Decontaminated",
    ]

    assert display_df.loc[2, "Fi*"] == "**48.0**"
    assert display_df.loc[3, "BEIR13 Decontaminated"] == "**56.0**"

    md = render_markdown(display_df)
    assert "| Model" in md
    latex = render_latex(display_df)
    assert "\\begin{table*}" in latex


def test_exclude_first_stage_and_missing_xp_raises() -> None:
    df_mean = _sample_mean_df()
    cfg = TableConfig(experiments={"xp_a": "ColBERT"}, exclude_first_stage=True)
    display_df, _ = build_results_table(cfg, df_mean=df_mean)
    assert len(display_df) == 1
    assert display_df.loc[0, "Model"] == "ColBERT"

    with pytest.raises(ValueError, match="nonexistent_xp"):
        build_results_table(TableConfig(experiments={"nonexistent_xp": None}), df_mean=df_mean)


def test_update_wiki_results_section(tmp_path: Path) -> None:
    wiki_file = tmp_path / "Results_table.md"
    wiki_file.write_text(
        "---\nupdated: 2026-12-08\n---\n\n# Final Results\nIntro\n\n"
        "### Final Results \n\nOLD TABLE\n\n## Next Section\nKeep me\n",
        encoding="utf-8",
    )
    update_wiki_results_section(wiki_file, "| Model | Fi* |\n| :--- | :--- |\n| A | 50.0 |", metric="nDCG@10")
    updated = wiki_file.read_text(encoding="utf-8")
    assert "OLD TABLE" not in updated
    assert "| A | 50.0 |" in updated
    assert "## Next Section\nKeep me" in updated
    assert "updated: 2026-12-08" not in updated

    bad_file = tmp_path / "bad.md"
    bad_file.write_text("# No results heading here\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Results"):
        update_wiki_results_section(bad_file, "| A |")
