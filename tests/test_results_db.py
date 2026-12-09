"""Unit tests for host-side results aggregation, Parquet exports, and analysis helpers."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from results_db import (
    DB_FILENAME,
    PARQUET_MEAN,
    PARQUET_RAW,
    PARQUET_WIDE,
    build_workspace_db,
    diff_configs,
    discover_latest_runs,
    isolate_param,
    load_results,
    register_perspective_tables,
    varying_params,
)


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for rec in records:
            fp.write(json.dumps(rec) + "\n")


def _make_synthetic_experiment(
    xp_root: Path,
    xp_id: str,
    run_id: str,
    *,
    started_at: str,
    configs: list[dict[str, Any]],
    include_first_stage_baseline: bool = True,
    make_current_symlink: bool = True,
) -> Path:
    """Create a realistic synthetic Experimaestro run with raw_results.csv, jobs.jsonl, objects.jsonl."""
    run_dir = xp_root / xp_id / run_id
    results_dir = run_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    if make_current_symlink:
        cur = xp_root / xp_id / "current"
        if cur.is_symlink() or cur.exists():
            cur.unlink()
        cur.symlink_to(run_id)

    (run_dir / "status.json").write_text(
        json.dumps(
            {
                "experiment_id": xp_id,
                "run_id": run_id,
                "status": "done",
                "started_at": started_at,
                "ended_at": started_at,
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "environment.json").write_text(
        json.dumps(
            {
                "projects": [
                    {
                        "commit": "abcdef1234567890",
                        "commit_short": "abcdef1",
                        "branch": "victor",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    objs: list[dict[str, Any]] = []
    jobs: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    oid = 100

    def next_oid() -> int:
        nonlocal oid
        oid += 1
        return oid

    # Stub parent learner to verify extractor never grabs stub Learner objects
    stub_parent_oid = next_oid()
    objs.append(
        {
            "id": stub_parent_oid,
            "module": "xpm_torch.learner",
            "type": "Learner",
            "identifier": "0" * 64,
            "stub": True,
            "fields": {},
        }
    )

    datasets = ["arguana_decontaminated", "scifact_decontaminated"]

    # Optional first-stage-only baseline
    if include_first_stage_baseline:
        sparse_ret_oid = next_oid()
        objs.append(
            {
                "id": sparse_ret_oid,
                "module": "xpmir.index.sparse",
                "type": "SparseRetriever",
                "identifier": "1" * 64,
                "fields": {},
            }
        )
        for ds in datasets:
            ev_oid = next_oid()
            ev_ident = f"fs_{ds}".ljust(64, "a")[:64]
            objs.append(
                {
                    "id": ev_oid,
                    "module": "xpmir.evaluation",
                    "type": "Evaluate",
                    "identifier": ev_ident,
                    "fields": {"retriever": {"type": "python", "value": sparse_ret_oid}},
                }
            )
            jobs.append(
                {
                    "job_id": ev_ident,
                    "task_id": "xpmir.evaluation.evaluate",
                    "tags": {
                        "first_stage": "naver/splade-v3-distilbert",
                        "dataset": ds,
                    },
                }
            )
            csv_rows.append(
                {
                    "base": "",
                    "checkpoint": "",
                    "dataset": ds,
                    "first_stage": "naver/splade-v3-distilbert",
                    "from_experiment": "",
                    "lambda_reg": "",
                    "seed": "",
                    "utility_bias": "",
                    "RR@10": 0.25,
                    "Success@5": 0.50,
                    "nDCG@10": 0.35,
                    "nDCG@20": 0.38,
                    "sparsity": "",
                }
            )
        # Aggregate row for first-stage baseline
        csv_rows.append(
            {
                "base": "",
                "checkpoint": "",
                "dataset": "BEIR13 Decontaminated",
                "first_stage": "naver/splade-v3-distilbert",
                "from_experiment": "",
                "lambda_reg": "",
                "seed": "",
                "utility_bias": "",
                "RR@10": 0.25,
                "Success@5": 0.50,
                "nDCG@10": 0.35,
                "nDCG@20": 0.38,
                "sparsity": "",
            }
        )

    for cfg in configs:
        learner_ident = cfg["learner_id"]
        lr = cfg.get("lr", 5e-5)
        wd = cfg.get("weight_decay", 0.01)
        lambda_reg = cfg.get("lambda_reg", 0.1)
        utility_bias = cfg.get("utility_bias", 0.0)
        use_hc = cfg.get("use_hard_concrete", True)
        seed = cfg.get("seed", 42)
        ndcg_base = cfg.get("ndcg_10", 0.55)
        sparsity_val = cfg.get("sparsity", 0.70)
        plaid_nbits = cfg.get("plaid_nbits", None)
        sae_cfg = cfg.get("sae_config", None)
        extra_scorer_field = cfg.get("custom_alpha", 1.0)

        tok_oid = next_oid()
        objs.append(
            {
                "id": tok_oid,
                "module": "MICE.modeling.mice",
                "type": "MICEQueryDocTokenizer",
                "identifier": f"tok_{learner_ident[:8]}".ljust(64, "b")[:64],
                "fields": {
                    "model_id": "cross-encoder/ettin-reranker-150m-v1",
                    "max_length": 1024,
                    "max_query_length": 1024,
                    "max_doc_length": 1024,
                },
            }
        )

        sae_ref = None
        if sae_cfg is not None:
            sae_oid = next_oid()
            objs.append(
                {
                    "id": sae_oid,
                    "module": "MICE.modeling.mice_v2.modernbert_xpm",
                    "type": "SaeConfig",
                    "identifier": f"sae_{learner_ident[:8]}".ljust(64, "c")[:64],
                    "fields": sae_cfg,
                }
            )
            sae_ref = {"type": "python", "value": sae_oid}

        scorer_oid = next_oid()
        objs.append(
            {
                "id": scorer_oid,
                "module": "MICE.modeling.mice_v2.modernbert_xpm",
                "type": "ModernBertMiceScorer",
                "identifier": f"sc_{learner_ident[:10]}".ljust(64, "d")[:64],
                "fields": {
                    "hf_id": "cross-encoder/ettin-reranker-150m-v1",
                    "tokenizer": {"type": "python", "value": tok_oid},
                    "n_contextualization_layers": 12,
                    "n_interaction_layers": 4,
                    "utility_pred": True,
                    "hard_pruning": True,
                    "hard_prune_threshold": 0.0,
                    "utility_bias": utility_bias,
                    "use_hard_concrete": use_hc,
                    "gate_target": "h",
                    "doc_norm_mode": "mean_l2",
                    "sae_config": sae_ref,
                    "custom_alpha": extra_scorer_field,
                    "constant_flag": "always_same",
                },
            }
        )

        # Two ParameterOptimizers: bias/norm (wd=0.0) + main (wd=wd)
        opt_bn_oid = next_oid()
        objs.append(
            {
                "id": opt_bn_oid,
                "module": "xpm_torch.optim",
                "type": "AdamW",
                "fields": {"lr": lr, "weight_decay": 0.0},
            }
        )
        opt_main_oid = next_oid()
        objs.append(
            {
                "id": opt_main_oid,
                "module": "xpm_torch.optim",
                "type": "AdamW",
                "fields": {"lr": lr, "weight_decay": wd},
            }
        )
        sched_oid = next_oid()
        objs.append(
            {
                "id": sched_oid,
                "module": "xpm_torch.schedulers",
                "type": "LinearWithWarmup",
                "fields": {"num_warmup_steps": 20000},
            }
        )
        flt_bn_oid = next_oid()
        objs.append(
            {
                "id": flt_bn_oid,
                "module": "xpm_torch.optim",
                "type": "RegexParameterFilter",
                "fields": {"includes": [r"\.bias$", "(?i)norm"]},
            }
        )
        flt_main_oid = next_oid()
        objs.append(
            {
                "id": flt_main_oid,
                "module": "xpm_torch.optim",
                "type": "ParameterFilter",
                "fields": {},
            }
        )
        po_bn_oid = next_oid()
        objs.append(
            {
                "id": po_bn_oid,
                "module": "xpm_torch.optim",
                "type": "ParameterOptimizer",
                "fields": {
                    "optimizer": {"type": "python", "value": opt_bn_oid},
                    "scheduler": {"type": "python", "value": sched_oid},
                    "filter": {"type": "python", "value": flt_bn_oid},
                },
            }
        )
        po_main_oid = next_oid()
        objs.append(
            {
                "id": po_main_oid,
                "module": "xpm_torch.optim",
                "type": "ParameterOptimizer",
                "fields": {
                    "optimizer": {"type": "python", "value": opt_main_oid},
                    "scheduler": {"type": "python", "value": sched_oid},
                    "filter": {"type": "python", "value": flt_main_oid},
                },
            }
        )

        reg_oid = next_oid()
        objs.append(
            {
                "id": reg_oid,
                "module": "MICE.modeling.mice_v2.modernbert_xpm",
                "type": "UtilityRegularizer",
                "fields": {
                    "lambda_reg": lambda_reg,
                    "l2_reg": False,
                    "temp_start": 1.0,
                    "temp_end": 0.1,
                    "temp_schedule": "exp",
                    "sparsity_threshold": 0.5,
                },
            }
        )
        loss_oid = next_oid()
        objs.append(
            {
                "id": loss_oid,
                "module": "pointwise_distillation",
                "type": "PointwiseMSELoss",
                "fields": {"weight": 1.0},
            }
        )
        trainer_oid = next_oid()
        objs.append(
            {
                "id": trainer_oid,
                "module": "pointwise_distillation",
                "type": "PointwiseDistillationTrainer",
                "fields": {
                    "batch_size": 192,
                    "lossfn": {"type": "python", "value": loss_oid},
                    "hooks": [{"type": "python", "value": reg_oid}],
                },
            }
        )

        clip_oid = next_oid()
        objs.append(
            {
                "id": clip_oid,
                "module": "xpm_torch.optim",
                "type": "GradientClippingHook",
                "fields": {"max_norm": 1.0},
            }
        )
        freeze_oid = next_oid()
        objs.append(
            {
                "id": freeze_oid,
                "module": "training_utils",
                "type": "FreezeParameterHook",
                "fields": {"pattern": "embeddings.*"},
            }
        )

        parent_loader_oid = next_oid()
        objs.append(
            {
                "id": parent_loader_oid,
                "module": "xpm_torch.module",
                "type": "SimpleModuleLoader",
                "task": stub_parent_oid,
                "fields": {},
            }
        )
        init_oid = next_oid()
        objs.append(
            {
                "id": init_oid,
                "module": "MICE.modeling.mice_v2.modernbert_xpm",
                "type": "InitMICEV2FromCheckpoint",
                "fields": {
                    "checkpoint_loader": {"type": "python", "value": parent_loader_oid},
                    "freeze_bottom_layers": False,
                    "freeze_top_layers": False,
                    "freeze_utility": False,
                },
            }
        )

        learner_oid = next_oid()
        objs.append(
            {
                "id": learner_oid,
                "module": "xpm_torch.learner",
                "type": "Learner",
                "identifier": learner_ident,
                "init-tasks": [init_oid],
                "fields": {
                    "model": {"type": "python", "value": scorer_oid},
                    "trainer": {"type": "python", "value": trainer_oid},
                    "max_epochs": 5000,
                    "steps_per_epoch": 100,
                    "optimizers": [
                        {"type": "python", "value": po_bn_oid},
                        {"type": "python", "value": po_main_oid},
                    ],
                    "hooks": [
                        {"type": "python", "value": clip_oid},
                        {"type": "python", "value": freeze_oid},
                    ],
                },
            }
        )

        loader_oid = next_oid()
        objs.append(
            {
                "id": loader_oid,
                "module": "xpm_torch.module",
                "type": "SimpleModuleLoader",
                "task": learner_oid,
                "fields": {},
            }
        )

        if plaid_nbits is not None:
            idx_oid = next_oid()
            objs.append(
                {
                    "id": idx_oid,
                    "module": "xpmir.index.plaid",
                    "type": "PlaidIndex",
                    "fields": {"nbits": plaid_nbits},
                }
            )
            ret_oid = next_oid()
            objs.append(
                {
                    "id": ret_oid,
                    "module": "MICE.plaid_mice",
                    "type": "MicePlaidRetrieverv2",
                    "fields": {
                        "scorer": {"type": "python", "value": scorer_oid},
                        "index": {"type": "python", "value": idx_oid},
                        "k": 100,
                    },
                }
            )
        else:
            ret_oid = next_oid()
            objs.append(
                {
                    "id": ret_oid,
                    "module": "xpmir.rankers.scorer",
                    "type": "TwoStageRetriever",
                    "fields": {
                        "scorer": {"type": "python", "value": scorer_oid},
                        "top_k": 100,
                    },
                }
            )

        for idx_ds, ds in enumerate(datasets):
            ev_oid = next_oid()
            ev_ident = f"ev_{learner_ident[:8]}_{plaid_nbits}_{idx_ds}".ljust(64, "e")[:64]
            objs.append(
                {
                    "id": ev_oid,
                    "module": "xpmir.evaluation",
                    "type": "Evaluate",
                    "identifier": ev_ident,
                    "init-tasks": [loader_oid],
                    "fields": {"retriever": {"type": "python", "value": ret_oid}},
                }
            )
            tags = {
                "first_stage": "naver/splade-v3-distilbert",
                "dataset": ds,
                "lambda_reg": str(lambda_reg),
                "utility_bias": str(utility_bias),
                "base": "cross-encoder/ettin-reranker-150m-v1",
                "from_experiment": "train_micev2_ettin150m_l12+4_v3",
                "seed": seed,
                "checkpoint": "last",
            }
            if plaid_nbits is not None:
                tags["n_bits"] = str(plaid_nbits)
            jobs.append(
                {
                    "job_id": ev_ident,
                    "task_id": "xpmir.evaluation.evaluate",
                    "tags": tags,
                }
            )
            csv_rows.append(
                {
                    "base": "cross-encoder/ettin-reranker-150m-v1",
                    "checkpoint": "last",
                    "dataset": ds,
                    "first_stage": "naver/splade-v3-distilbert",
                    "from_experiment": "train_micev2_ettin150m_l12+4_v3",
                    "lambda_reg": str(lambda_reg),
                    "seed": str(seed),
                    "utility_bias": str(utility_bias),
                    **({"n_bits": str(plaid_nbits)} if plaid_nbits is not None else {}),
                    "RR@10": ndcg_base - 0.05,
                    "Success@5": ndcg_base + 0.15,
                    "nDCG@10": ndcg_base,
                    "nDCG@20": ndcg_base + 0.02,
                    "sparsity": sparsity_val,
                }
            )

        # Aggregate BEIR13 Decontaminated row (no matching dataset in jobs.jsonl)
        csv_rows.append(
            {
                "base": "cross-encoder/ettin-reranker-150m-v1",
                "checkpoint": "last",
                "dataset": "BEIR13 Decontaminated",
                "first_stage": "naver/splade-v3-distilbert",
                "from_experiment": "train_micev2_ettin150m_l12+4_v3",
                "lambda_reg": str(lambda_reg),
                "seed": str(seed),
                "utility_bias": str(utility_bias),
                **({"n_bits": str(plaid_nbits)} if plaid_nbits is not None else {}),
                "RR@10": ndcg_base - 0.05,
                "Success@5": ndcg_base + 0.15,
                "nDCG@10": ndcg_base,
                "nDCG@20": ndcg_base + 0.02,
                "sparsity": sparsity_val,
            }
        )

    _write_jsonl(run_dir / "objects.jsonl", objs)
    _write_jsonl(run_dir / "jobs.jsonl", jobs)
    pd.DataFrame(csv_rows).to_csv(results_dir / "raw_results.csv", index=False)
    return run_dir


def test_build_dedup_auto_promote_and_helpers(tmp_path: Path, caplog):
    ws = tmp_path / "micev2"
    exp_root = ws / "experiments"

    shared_learner_id = "a" * 64
    lr_alt_learner_id = "b" * 64
    sae_learner_id = "c" * 64

    # Experiment 1a (v1): fixed untagged lr=1.5e-5 (mimics ablation_micev2_130m_l0reg)
    _make_synthetic_experiment(
        exp_root,
        "ablation_l0_v1",
        "20261030_080000",
        started_at="2026-10-30T08:00:00",
        configs=[
            {
                "learner_id": lr_alt_learner_id,
                "lr": 1.5e-5,
                "weight_decay": 0.01,
                "lambda_reg": 0.1,
                "utility_bias": 0.0,
                "seed": 111,
                "ndcg_10": 0.52,
                "sparsity": 0.65,
                "custom_alpha": 1.0,
            },
        ],
    )

    # Experiment 1b (v2): fixed untagged lr=5e-5 + SAE config with extra binary field
    _make_synthetic_experiment(
        exp_root,
        "ablation_l0_v2",
        "20261031_083335",
        started_at="2026-10-31T08:33:35",
        configs=[
            {
                "learner_id": shared_learner_id,
                "lr": 5e-5,
                "weight_decay": 0.01,
                "lambda_reg": 0.1,
                "utility_bias": 0.0,
                "seed": 111,
                "ndcg_10": 0.56,
                "sparsity": 0.72,
                "custom_alpha": 1.0,
            },
            {
                "learner_id": sae_learner_id,
                "lr": 5e-5,
                "weight_decay": 0.01,
                "lambda_reg": 0.2,
                "utility_bias": -1.0,
                "seed": 111,
                "ndcg_10": 0.54,
                "sparsity": 0.80,
                "custom_alpha": 2.5,
                "sae_config": {
                    "features": 32768,
                    "k": 16,
                    "backend": "native",
                    "use_pre_bias": True,
                    "aux_loss_weight": 0.0,
                    "normalize_codebook": True,
                    "normalize_reconstruction": False,
                    "binary": True,
                },
            },
        ],
    )

    # Experiment 2: re-evaluates shared_learner_id (duplicate TwoStage) + new PLAID nbits=2 eval
    _make_synthetic_experiment(
        exp_root,
        "eval_shared_and_plaid",
        "20261102_100000",
        started_at="2026-11-02T10:00:00",
        configs=[
            {
                "learner_id": shared_learner_id,
                "lr": 5e-5,
                "weight_decay": 0.01,
                "lambda_reg": 0.1,
                "utility_bias": 0.0,
                "seed": 111,
                "ndcg_10": 0.56,
                "sparsity": 0.72,
                "custom_alpha": 1.0,
            },
            {
                "learner_id": shared_learner_id,
                "lr": 5e-5,
                "weight_decay": 0.01,
                "lambda_reg": 0.1,
                "utility_bias": 0.0,
                "seed": 111,
                "ndcg_10": 0.55,
                "sparsity": 0.72,
                "plaid_nbits": 2,
                "custom_alpha": 1.0,
            },
        ],
    )

    # Experiment 3: legacy results.csv only (no raw_results.csv) -> must be skipped silently/INFO
    legacy_dir = exp_root / "legacy_results_only" / "20260901_100000" / "results"
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "results.csv").write_text("dataset,nDCG@10\nmean,0.5\n")

    # Experiment 4: has raw_results.csv but missing objects.jsonl -> must log WARNING and skip
    missing_obj_dir = exp_root / "missing_objects_xp" / "20261001_100000"
    (missing_obj_dir / "results").mkdir(parents=True)
    (missing_obj_dir / "results" / "raw_results.csv").write_text("dataset,nDCG@10\nmean,0.5\n")
    (missing_obj_dir / "jobs.jsonl").write_text("")

    with caplog.at_level(logging.WARNING):
        summary = build_workspace_db(ws)

    assert summary["experiments_ingested"] == 3
    assert any("missing_objects_xp" in rec.message for rec in caplog.records)

    out_dir = ws / "results_db"
    assert (out_dir / DB_FILENAME).is_file()
    assert (out_dir / PARQUET_RAW).is_file()
    assert (out_dir / PARQUET_MEAN).is_file()
    assert (out_dir / PARQUET_WIDE).is_file()

    # Idempotency check: second rebuild produces identical counts
    summary2 = build_workspace_db(ws)
    assert summary2 == summary

    # Load and inspect raw vs mean vs wide
    df_raw = load_results(out_dir, table="raw")
    df_mean = load_results(out_dir, table="mean", dataset="BEIR13 Decontaminated")
    df_wide = load_results(out_dir, table="wide")

    # Deduplication: shared_learner_id (TwoStage) appears once in mean/wide with BOTH experiments listed
    shared_two_stage = df_mean[
        (df_mean["config_key"] == shared_learner_id)
        & (df_mean["retriever_class"] == "TwoStageRetriever")
    ]
    assert len(shared_two_stage) == 1
    row = shared_two_stage.iloc[0]
    assert row["experiment_id"] == "ablation_l0_v2"
    assert row["first_seen_at"] == "2026-10-31T08:33:35"
    assert row["experiments_list"] == "ablation_l0_v2, eval_shared_and_plaid"
    assert row["n_experiments"] == 2
    # Untagged params recovered accurately!
    assert row["lr"] == pytest.approx(5e-5)
    assert row["weight_decay"] == pytest.approx(0.01)
    assert row["max_epochs"] == 5000
    assert row["batch_size"] == 192
    assert row["n_contextualization_layers"] == 12
    assert row["n_interaction_layers"] == 4
    assert bool(row["use_hard_concrete"]) is True
    assert row["temp_start"] == pytest.approx(1.0)
    assert row["temp_end"] == pytest.approx(0.1)
    assert row["temp_schedule"] == "exp"
    assert row["frozen_patterns"] == "embeddings.*"
    assert row["init_type"] == "InitMICEV2FromCheckpoint"
    assert row["init_from_learner_id"] == "0" * 64
    assert row["git_commit"] == "abcdef1"

    # Distinct eval_setting (PLAID nbits=2) stays a separate row for shared_learner_id
    shared_plaid = df_mean[
        (df_mean["config_key"] == shared_learner_id)
        & (df_mean["retriever_class"] == "MicePlaidRetrieverv2")
    ]
    assert len(shared_plaid) == 1
    assert shared_plaid.iloc[0]["plaid_nbits"] == 2

    # First-stage baseline deduplicated to 1 row on BEIR13 Decontaminated
    fs_rows = df_mean[df_mean["scorer_class"] == "FirstStageBaseline"]
    assert len(fs_rows) == 1
    assert fs_rows.iloc[0]["experiments_list"] == "ablation_l0_v1, ablation_l0_v2, eval_shared_and_plaid"

    # Auto-promotion: varying `scorer.custom_alpha` and `sae.binary` promoted;
    # constant `constant_flag` and redundant init/trainer duplicates NOT promoted
    assert "scorer__custom_alpha" in df_mean.columns
    assert "sae__binary" in df_mean.columns
    assert "scorer__constant_flag" not in df_mean.columns
    assert "trainer__batch_size" not in df_mean.columns
    assert not any(c.startswith("init__") and "__scorer__" in c for c in df_mean.columns)

    # Wide table has pivoted BEIR13_Decontaminated__nDCG@10 and BEIR13_Decontaminated__sparsity
    assert "BEIR13_Decontaminated__nDCG@10" in df_wide.columns
    assert "BEIR13_Decontaminated__sparsity" in df_wide.columns
    assert len(df_wide) == len(df_mean)  # 5 unique (config_key, eval_key) entries

    # Raw table is NOT deduplicated (both experiments keep their own shared_learner_id rows)
    raw_beir_shared = df_raw[
        (df_raw["dataset"] == "BEIR13 Decontaminated")
        & (df_raw["config_key"] == shared_learner_id)
        & (df_raw["retriever_class"] == "TwoStageRetriever")
    ]
    assert set(raw_beir_shared["experiment_id"]) == {"ablation_l0_v2", "eval_shared_and_plaid"}

    # Ceteris paribus isolation: only lr differs between shared_learner_id and lr_alt_learner_id
    iso = isolate_param(df_mean, "lr", dataset="BEIR13 Decontaminated", metric="nDCG@10")
    assert len(iso) == 2
    assert set(iso["lr"].tolist()) == {1.5e-5, 5e-5}
    assert iso["nDCG@10_delta"].max() == pytest.approx(0.04)

    # varying_params detects lr, lambda_reg, utility_bias, sae_features, etc.
    vp_scorers = varying_params(df_mean[df_mean["scorer_class"] != "FirstStageBaseline"])
    assert "n_contextualization_layers" not in vp_scorers
    assert "lr" in vp_scorers
    assert "lambda_reg" in vp_scorers

    # diff_configs compares by prefix and finds only lr differing between shared and lr_alt
    diffs = diff_configs(out_dir / DB_FILENAME, shared_learner_id[:10], lr_alt_learner_id[:10])
    assert list(diffs["param"]) == ["lr"]


def test_register_perspective_tables_and_per_xp_views(tmp_path: Path):
    ws = tmp_path / "micev2"
    exp_root = ws / "experiments"
    _make_synthetic_experiment(
        exp_root,
        "xp_alpha",
        "20261101_090000",
        started_at="2026-11-01T09:00:00",
        configs=[{"learner_id": "1" * 64, "lr": 5e-5, "ndcg_10": 0.55}],
    )
    _make_synthetic_experiment(
        exp_root,
        "xp_beta",
        "20261102_090000",
        started_at="2026-11-02T09:00:00",
        configs=[{"learner_id": "2" * 64, "lr": 2e-5, "ndcg_10": 0.58}],
    )
    build_workspace_db(ws)

    tables_root = tmp_path / "local_tables"
    # Pre-seed a user-saved Perspective view to ensure registration never deletes views/
    views_dir = tables_root / "views"
    views_dir.mkdir(parents=True)
    saved_view = views_dir / "results_mean.json"
    saved_view.write_text('{"plugin": "X/Y Scatter"}', encoding="utf-8")

    register_perspective_tables([ws / "results_db"], tables_root=tables_root)

    # Saved view preserved
    assert saved_view.is_file()
    assert saved_view.read_text(encoding="utf-8") == '{"plugin": "X/Y Scatter"}'

    # Registered entries include compact + full merged views + per-experiment xp/* views
    entry_names = {
        json.loads(p.read_text(encoding="utf-8"))["name"]
        for p in (tables_root / "entries").glob("*.json")
    }
    assert entry_names == {
        "results_compact",
        "results_wide_compact",
        "results_mean",
        "results_wide",
        "results_raw",
        "xp/xp_alpha",
        "xp/xp_beta",
    }

    # Compact view drops constant curated columns (e.g. n_contextualization_layers=12) while keeping varying ones (lr)
    full_mean = pd.read_parquet(tables_root / "data" / PARQUET_MEAN)
    compact_mean = pd.read_parquet(tables_root / "data" / "results_compact.parquet")
    assert len(compact_mean.columns) < len(full_mean.columns)
    assert "lr" in compact_mean.columns
    assert "n_contextualization_layers" not in compact_mean.columns
    assert "nDCG@10" in compact_mean.columns

    # row_id is present as column 0 with contiguous 0..N-1 values, and experimental params precede metrics
    for fname in (
        "results_compact.parquet",
        "results_wide_compact.parquet",
        PARQUET_MEAN,
        "results_wide.parquet",
        "results_raw.parquet",
    ):
        tbl = pd.read_parquet(tables_root / "data" / fname)
        assert tbl.columns[0] == "row_id"
        assert list(tbl["row_id"]) == list(range(len(tbl)))
    assert list(compact_mean.columns).index("nDCG@10") < list(compact_mean.columns).index("lr")
    assert "config_key" in compact_mean.columns

    # Verify per-experiment slice only contains that experiment's rows
    alpha_df = pd.read_parquet(tables_root / "data" / "xp" / "xp_alpha.parquet")
    assert set(alpha_df["experiment_id"].unique()) == {"xp_alpha"}


def test_results_ui_diff_and_configs_api(tmp_path: Path):
    """Verify the enhanced Perspective FastAPI app serves Compare UI, /api/configs, and /api/diff."""
    from fastapi.testclient import TestClient
    from results_db_ui import create_results_app

    ws = tmp_path / "micev2"
    _make_synthetic_experiment(
        ws / "experiments",
        "xp_a",
        "20261101_090000",
        started_at="2026-11-01T09:00:00",
        configs=[{"learner_id": "a" * 64, "lr": 5e-5, "lambda_reg": 0.1, "ndcg_10": 0.55}],
    )
    _make_synthetic_experiment(
        ws / "experiments",
        "xp_b",
        "20261102_090000",
        started_at="2026-11-02T09:00:00",
        configs=[
            {
                "learner_id": "b" * 64,
                "lr": 1.5e-5,
                "lambda_reg": 0.2,
                "ndcg_10": 0.58,
                "plaid_nbits": 2,
            }
        ],
    )
    build_workspace_db(ws)
    tables_root = tmp_path / "local_db" / "tables"
    ws_local = tmp_path / "local_db" / "mice-jz"
    ws_local.mkdir(parents=True)
    for fname in (DB_FILENAME, PARQUET_MEAN, PARQUET_WIDE, PARQUET_RAW):
        (ws_local / fname).write_bytes((ws / "results_db" / fname).read_bytes())
    register_perspective_tables([ws_local], tables_root=tables_root)

    app, _ = create_results_app(tables_root)
    client = TestClient(app)

    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "compare.js" in r_idx.text
    assert "diff-drawer" in r_idx.text

    r_js = client.get("/static/compare.js")
    assert r_js.status_code == 200
    assert "perspective-click" in r_js.text

    r_cfgs = client.get("/api/configs")
    assert r_cfgs.status_code == 200
    cfgs = r_cfgs.json()["configs"]
    assert len(cfgs) >= 2

    r_diff = client.get(
        "/api/diff",
        params={
            "a": "a" * 12,
            "b": "b" * 12,
            "eval_a": "fs=naver/splade-v3-distilbert|ret=TwoStageRetriever|k=100|nbits=|ckpt=last",
            "eval_b": "fs=naver/splade-v3-distilbert|ret=MicePlaidRetrieverv2|k=100|nbits=2|ckpt=last",
        },
    )
    assert r_diff.status_code == 200
    payload = r_diff.json()
    curated_params = {d["param"] for d in payload["curated_diffs"]}
    eval_params = {d["param"] for d in payload["eval_diffs"]}
    assert {"lr", "lambda_reg"}.issubset(curated_params)
    assert {"eval.retriever_class", "eval.plaid_nbits"}.issubset(eval_params)

    # Unknown prefix returns 404
    r_missing = client.get("/api/diff", params={"a": "deadbeef", "b": "b" * 12})
    assert r_missing.status_code == 404


def test_discover_latest_runs_falls_back_to_newest_timestamp(tmp_path: Path):
    exp_root = tmp_path / "experiments"
    # Older run has raw_results.csv; current/ points to a newer crashed run without raw_results.csv
    _make_synthetic_experiment(
        exp_root,
        "xp_retry",
        "20261020_100000",
        started_at="2026-10-20T10:00:00",
        configs=[{"learner_id": "9" * 64}],
        make_current_symlink=False,
    )
    newer = exp_root / "xp_retry" / "20261025_120000"
    newer.mkdir(parents=True)
    (exp_root / "xp_retry" / "current").symlink_to("20261025_120000")

    refs = discover_latest_runs(exp_root)
    assert len(refs) == 1
    assert refs[0].run_id == "20261020_100000"


def test_none_tag_and_aggregate_blank_nested_tag_matching(tmp_path: Path, caplog):
    """Verify literal 'None' in jobs.jsonl and blank non-grid tags on aggregate CSV rows match cleanly."""
    ws = tmp_path / "micev2"
    run_dir = _make_synthetic_experiment(
        ws / "experiments",
        "xp_nested_tags",
        "20261125_180000",
        started_at="2026-11-25T18:00:00",
        configs=[{"learner_id": "5" * 64, "lr": 1e-4, "ndcg_10": 0.57}],
        include_first_stage_baseline=False,
    )
    # Rewrite jobs.jsonl so from_experiment is literal "None" and add a nested-task tag `features`
    jobs_path = run_dir / "jobs.jsonl"
    jobs = [json.loads(line) for line in jobs_path.read_text().splitlines() if line.strip()]
    for j in jobs:
        j["tags"]["from_experiment"] = "None"
        j["tags"]["features"] = "32768"
    _write_jsonl(jobs_path, jobs)

    # Rewrite raw_results.csv with blank from_experiment everywhere and blank `features` on aggregate row
    csv_path = run_dir / "results" / "raw_results.csv"
    df = pd.read_csv(csv_path, dtype=str)
    df["from_experiment"] = ""
    df["features"] = df["dataset"].map(
        lambda d: "" if d == "BEIR13 Decontaminated" else "32768"
    )
    df.to_csv(csv_path, index=False)

    with caplog.at_level(logging.WARNING):
        summary = build_workspace_db(ws)

    assert summary["raw_rows"] == 3  # 2 datasets + 1 BEIR13 Decontaminated aggregate
    assert not any("could not be matched" in rec.message for rec in caplog.records)
    mean_df = load_results(ws / "results_db", table="mean", dataset="BEIR13 Decontaminated")
    assert len(mean_df) == 1
    assert mean_df.iloc[0]["lr"] == pytest.approx(1e-4)


def test_eval_only_experiment_uses_results_csv_fallback(tmp_path: Path, caplog):
    """Evaluation-only runs (e.g. Evaluation.experiment) only write results/results.csv and have no Learner."""
    ws = tmp_path / "micev2"
    run_dir = ws / "experiments" / "eval_scorer_top100" / "20261208_120000"
    (run_dir / "results").mkdir(parents=True)
    (ws / "experiments" / "eval_scorer_top100" / "current").symlink_to("20261208_120000")

    (run_dir / "status.json").write_text(
        json.dumps({"started": "2026-12-08T12:00:00", "ended": "2026-12-08T13:00:00", "status": "done"}),
        encoding="utf-8",
    )
    (run_dir / "environ.json").write_text(
        json.dumps({"git_commit": "abc123", "git_branch": "victor"}),
        encoding="utf-8",
    )

    scorer_id = "s" * 64
    ret_id = "r" * 64
    fs_ret_id = "f" * 64
    eval_scorer_job = "e1" + "0" * 62
    eval_fs_job = "e2" + "0" * 62

    objects = [
        {
            "id": 1,
            "identifier": scorer_id,
            "type": "STCrossEncoder",
            "fields": {"hf_id": "cross-encoder/ettin-reranker-400m-v1"},
        },
        {
            "id": 2,
            "identifier": ret_id,
            "type": "xpmir.rankers.TwoStageRetriever",
            "fields": {"scorer": {"type": "python", "value": 1}},
        },
        {
            "id": 3,
            "identifier": fs_ret_id,
            "type": "xpmir.rankers.SparseRetriever",
            "fields": {},
        },
        {
            "id": 4,
            "identifier": eval_scorer_job,
            "type": "xpmir.evaluation.Evaluate",
            "fields": {"retriever": {"type": "python", "value": 2}},
            "init-tasks": [],
        },
        {
            "id": 5,
            "identifier": eval_fs_job,
            "type": "xpmir.evaluation.Evaluate",
            "fields": {"retriever": {"type": "python", "value": 3}},
            "init-tasks": [],
        },
    ]
    _write_jsonl(run_dir / "objects.jsonl", objects)

    jobs = [
        {
            "job_id": eval_scorer_job,
            "task_id": "xpmir.evaluation.Evaluate",
            "tags": {
                "dataset": "fiqa_decontaminated",
                "first_stage": "naver/splade-v3-distilbert",
                "scorer": "cross-encoder/ettin-reranker-400m-v1",
                "scorer_type": "st",
            },
        },
        {
            "job_id": eval_fs_job,
            "task_id": "xpmir.evaluation.Evaluate",
            "tags": {
                "dataset": "fiqa_decontaminated",
                "first_stage": "naver/splade-v3-distilbert",
            },
        },
    ]
    _write_jsonl(run_dir / "jobs.jsonl", jobs)

    # Write results/results.csv ONLY (no raw_results.csv)
    pd.DataFrame(
        [
            {
                "dataset": "fiqa_decontaminated",
                "first_stage": "naver/splade-v3-distilbert",
                "scorer": "cross-encoder/ettin-reranker-400m-v1",
                "scorer_type": "st",
                "nDCG@10": 0.5612,
                "RR@10": 0.6100,
            },
            {
                "dataset": "BEIR13 Decontaminated",
                "first_stage": "naver/splade-v3-distilbert",
                "scorer": "cross-encoder/ettin-reranker-400m-v1",
                "scorer_type": "st",
                "nDCG@10": 0.6050,
                "RR@10": 0.6500,
            },
            {
                "dataset": "fiqa_decontaminated",
                "first_stage": "naver/splade-v3-distilbert",
                "scorer": "",
                "scorer_type": "",
                "nDCG@10": 0.3878,
                "RR@10": 0.4559,
            },
            {
                "dataset": "BEIR13 Decontaminated",
                "first_stage": "naver/splade-v3-distilbert",
                "scorer": "",
                "scorer_type": "",
                "nDCG@10": 0.5159,
                "RR@10": 0.5699,
            },
        ]
    ).to_csv(run_dir / "results" / "results.csv", index=False)

    refs = discover_latest_runs(ws / "experiments")
    assert len(refs) == 1
    assert refs[0].experiment_id == "eval_scorer_top100"
    assert refs[0].raw_csv_path.name == "results.csv"

    with caplog.at_level(logging.WARNING):
        summary = build_workspace_db(ws)

    assert summary["experiments_ingested"] == 1
    assert summary["raw_rows"] == 4
    assert not any("could not be matched" in rec.message for rec in caplog.records)

    mean_df = load_results(ws / "results_db", table="mean", dataset="BEIR13 Decontaminated")
    assert len(mean_df) == 2
    by_cls = mean_df.set_index("scorer_class")
    assert by_cls.loc["STCrossEncoder", "nDCG@10"] == pytest.approx(0.6050)
    assert by_cls.loc["STCrossEncoder", "hf_id"] == "cross-encoder/ettin-reranker-400m-v1"
    assert by_cls.loc["FirstStageBaseline", "nDCG@10"] == pytest.approx(0.5159)
