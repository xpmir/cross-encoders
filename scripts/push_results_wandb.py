#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "pandas",
#     "pyarrow",
#     "wandb>=0.15.0",
# ]
# ///

"""Push aggregated local results_db rows to Weights & Biases (standalone, read-only)."""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path
import sys

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from results_db import (  # noqa: E402
    CURATED_PARAM_COLUMNS,
    DEFAULT_LOCAL_DB_ROOT,
    WIDE_PIVOT_METRICS,
    load_results,
)

logger = logging.getLogger("push_results_wandb")


def _clean_scalar(val):
    if val is None:
        return None
    if pd.api.types.is_scalar(val) and pd.isna(val):
        return None
    if hasattr(val, "item"):
        return val.item()
    if isinstance(val, pd.Timestamp):
        return val.isoformat()
    return val


def _is_metric_col(col: str) -> bool:
    if col in WIDE_PIVOT_METRICS:
        return True
    return any(col == f"{m}_std" or col.endswith(f"__{m}") for m in WIDE_PIVOT_METRICS)


def _format_metric_key(col: str) -> str:
    # Convert "BEIR13_Decontaminated__nDCG@10" -> "BEIR13_Decontaminated/nDCG@10"
    if "__" in col:
        ds, m = col.rsplit("__", 1)
        return f"{ds}/{m}"
    return col


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Push local results_wide Parquet to a W&B project."
    )
    parser.add_argument("--project", default="cross-encoders-results")
    parser.add_argument("--entity", default=None)
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=DEFAULT_LOCAL_DB_ROOT / "tables" / "data",
    )
    parser.add_argument(
        "--table",
        default="raw",
        choices=("raw", "mean", "wide", "compact", "wide_compact"),
        help="Results table to push (default: raw)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Max runs to push")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be pushed without calling wandb",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    df = load_results(db_dir=args.db_dir, table=args.table)
    if df.empty:
        raise RuntimeError(f"No rows found in {args.db_dir} ({args.table} table).")

    if args.limit is not None:
        df = df.head(args.limit)

    if not args.dry_run:
        import wandb  # noqa: PLC0415

    meta_cols = {
        "row_id",
        "config_key",
        "eval_key",
        "learner_id",
        "scorer_class",
        "hf_id",
        "first_stage",
        "checkpoint",
        "dataset",
        "seed",
        "n_seeds",
        "n_datasets",
        "experiment_id",
        "experiments_list",
        "first_seen_at",
        "ended_at",
    }
    config_cols = [c for c in CURATED_PARAM_COLUMNS if c in df.columns] + [
        c for c in meta_cols if c in df.columns and c not in CURATED_PARAM_COLUMNS
    ]
    metric_cols = [c for c in df.columns if _is_metric_col(c)]

    logger.info("Preparing %d runs (%s) for W&B project %r ...", len(df), args.table, args.project)
    for idx, row in df.iterrows():
        ck = str(row.get("config_key", ""))
        ek = str(row.get("eval_key", ""))
        ds = str(row.get("dataset", ""))
        seed = _clean_scalar(row.get("seed"))
        run_id = hashlib.sha1(f"{args.table}|{ck}|{ek}|{ds}|{seed}".encode()).hexdigest()[:16]
        exp_id = str(row.get("experiment_id") or "")
        if not exp_id:
            exps = str(row.get("experiments_list") or "")
            exp_id = exps.split(",")[0].strip() if exps else "unknown"
        suffix = f" [{ds} s{seed}]" if ds or seed is not None else ""
        run_name = f"{exp_id} ({ck[:8]}){suffix}"
        group_name = f"{exp_id} ({ck[:8]})"

        cfg = {}
        for c in config_cols:
            v = _clean_scalar(row.get(c))
            if v is not None:
                cfg[c] = v

        metrics = {}
        for c in metric_cols:
            v = _clean_scalar(row.get(c))
            if isinstance(v, (int, float)):
                metrics[_format_metric_key(c)] = v

        if args.dry_run:
            if idx < 3:
                logger.info(
                    "[dry-run] id=%s name=%r group=%r config_keys=%d metrics=%d",
                    run_id,
                    run_name,
                    group_name,
                    len(cfg),
                    len(metrics),
                )
            continue

        run = wandb.init(
            project=args.project,
            entity=args.entity,
            id=run_id,
            name=run_name,
            group=group_name,
            config=cfg,
            resume="allow",
            reinit=True,
        )
        run.log(metrics)
        run.finish(quiet=True)

    logger.info("Done (%d runs).", len(df))


if __name__ == "__main__":
    main()
