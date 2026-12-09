#!/usr/bin/env python3
"""CLI for host-side experiment results aggregation, local pull, and Perspective viewing.

Typical workflows:

1. Build directly on Jean Zay (host-side, torch-free):
   uv run python scripts/aggregate_results.py build --workspace-path /lustre/fsn1/projects/rech/npl/commun/micev2

2. Trigger remote build on JZ, pull compact DB (~1-2 MB) locally, and open Perspective:
   uv run python scripts/aggregate_results.py pull -w mice-jz --remote-build --serve

3. Pull already-built DB without rebuilding:
   uv run python scripts/aggregate_results.py pull -w mice-jz --serve

4. Offline local browsing & terminal queries:
   uv run python scripts/aggregate_results.py serve
   uv run python scripts/aggregate_results.py summary --dataset "BEIR13 Decontaminated" --top 20
   uv run python scripts/aggregate_results.py isolate lambda_reg --dataset "BEIR13 Decontaminated"
   uv run python scripts/aggregate_results.py diff <config_key_a> <config_key_b>
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

# Ensure `src/` is importable when invoked as `python scripts/aggregate_results.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from results_db import (  # noqa: E402
    DB_FILENAME,
    DEFAULT_LOCAL_DB_ROOT,
    PARQUET_COMPACT,
    build_workspace_db,
    diff_configs,
    isolate_param,
    load_results,
    pull_workspace_db,
    register_perspective_tables,
    varying_params,
)

logger = logging.getLogger("aggregate_results")


def _launch_perspective(tables_root: Path, host: str, port: int) -> None:
    from results_db_ui import serve_results_ui

    tables_root = tables_root.resolve()
    if not (tables_root / "entries").is_dir():
        raise FileNotFoundError(
            f"No registered Perspective tables found in {tables_root}. "
            f"Run `scripts/aggregate_results.py pull -w mice-jz` first."
        )

    # Refresh registration automatically if compact views aren't registered yet
    if not (tables_root / "data" / PARQUET_COMPACT).is_file():
        ws_dirs = sorted(
            p.parent for p in tables_root.parent.glob(f"*/{DB_FILENAME}")
        )
        if ws_dirs:
            logger.info("Generating compact Perspective views from existing local DBs...")
            register_perspective_tables(ws_dirs, tables_root=tables_root)

    logger.info(
        "Launching Perspective + Compare UI at http://%s:%d/ (root=%s)",
        host,
        port,
        tables_root,
    )
    try:
        serve_results_ui(tables_root, host=host, port=port)
    except KeyboardInterrupt:
        logger.info("Perspective viewer stopped.")


def _cmd_build(args: argparse.Namespace) -> None:
    if args.workspace_path is not None:
        ws_path = Path(args.workspace_path)
    elif args.workspace is not None:
        from experimaestro.settings import find_workspace

        ws = find_workspace(workspace=args.workspace)
        if ws.is_remote:
            raise ValueError(
                f"Workspace {args.workspace!r} is remote ({ws.ssh.host}:{ws.path}). "
                f"Run `pull -w {args.workspace} --remote-build` locally, "
                f"or run `build --workspace-path {ws.path}` on the host."
            )
        ws_path = Path(ws.path)
    else:
        raise ValueError("Provide either --workspace-path PATH or -w/--workspace NAME")

    summary = build_workspace_db(ws_path, out_dir=args.out_dir)
    print(
        f"Built {summary['workspace']} DB at {summary['out_dir']}: "
        f"{summary['experiments_ingested']} experiments | "
        f"{summary['raw_rows']} raw rows | "
        f"{summary['mean_rows']} mean rows | "
        f"{summary['wide_rows']} wide models"
    )


def pull_and_register(
    workspaces: list[str] | None = None,
    *,
    local_root: Path = DEFAULT_LOCAL_DB_ROOT,
    remote_build: bool = False,
    remote_repo: str | None = None,
) -> Path:
    """Pull results_db from remote workspace(s) and register Perspective/Parquet tables."""
    ws_ids = workspaces or ["mice-jz"]
    local_root = Path(local_root)
    ws_dirs: list[Path] = []
    for ws_id in ws_ids:
        ws_dir = pull_workspace_db(
            ws_id,
            local_root=local_root,
            remote_build=remote_build,
            remote_repo=remote_repo,
        )
        ws_dirs.append(ws_dir)

    tables_root = register_perspective_tables(
        ws_dirs, tables_root=local_root / "tables"
    )
    logger.info(
        "Pulled %d workspace(s) and registered Perspective tables in %s",
        len(ws_dirs),
        tables_root,
    )
    return tables_root


def _cmd_pull(args: argparse.Namespace) -> None:
    tables_root = pull_and_register(
        args.workspace,
        local_root=Path(args.local_root),
        remote_build=args.remote_build,
        remote_repo=args.remote_repo,
    )
    print(f"Pulled workspace(s) and registered Perspective tables in {tables_root}")

    if args.serve:
        _launch_perspective(tables_root, host=args.host, port=args.port)


def _cmd_serve(args: argparse.Namespace) -> None:
    tables_root = Path(args.tables_root)
    _launch_perspective(tables_root, host=args.host, port=args.port)


def _cmd_summary(args: argparse.Namespace) -> None:
    df = load_results(
        db_dir=args.db_dir,
        table=args.table,
        dataset=args.dataset if args.table not in ("wide", "wide_compact") else None,
    )
    if df.empty:
        print("No matching rows found.")
        return

    sort_col = args.sort
    if sort_col not in df.columns:
        raise KeyError(
            f"Sort column {sort_col!r} not in table columns. Available: {list(df.columns)}"
        )

    df = df.sort_values(by=sort_col, ascending=args.asc, na_position="last").head(args.top)
    vp = varying_params(df)
    key_cols = [
        c
        for c in (
            "experiment_id",
            "config_key",
            sort_col,
            "nDCG@10",
            "sparsity",
            "RR@10",
            "n_seeds",
            *vp[:8],
        )
        if c in df.columns
    ]
    # Deduplicate column list while preserving order
    cols = list(dict.fromkeys(key_cols))
    display_df = df[cols].copy()
    if "config_key" in display_df.columns:
        display_df["config_key"] = display_df["config_key"].astype(str).str[:12]

    print(display_df.to_markdown(index=False, floatfmt=".4f"))


def _cmd_isolate(args: argparse.Namespace) -> None:
    df = load_results(db_dir=args.db_dir, table="mean")
    iso = isolate_param(
        df,
        args.param,
        dataset=args.dataset,
        metric=args.metric,
    )
    if iso.empty:
        print(
            f"No controlled ceteris paribus groups found varying only {args.param!r} "
            f"on dataset={args.dataset!r}."
        )
        return
    cols = [
        c
        for c in (
            "ablation_group",
            args.param,
            args.metric,
            f"{args.metric}_delta",
            "sparsity",
            "experiment_id",
            "hf_id",
            "lr",
            "lambda_reg",
            "utility_bias",
            "use_hard_concrete",
        )
        if c in iso.columns
    ]
    cols = list(dict.fromkeys(cols))
    print(iso[cols].to_markdown(index=False, floatfmt=".4f"))


def _resolve_default_sqlite(local_root: Path) -> Path:
    candidates = sorted(local_root.glob(f"*/{DB_FILENAME}"))
    if not candidates:
        raise FileNotFoundError(
            f"No {DB_FILENAME} found under {local_root}. Provide --db PATH or run `pull` first."
        )
    if len(candidates) > 1:
        logger.info("Multiple SQLite DBs found; using %s (override with --db)", candidates[0])
    return candidates[0]


def _cmd_diff(args: argparse.Namespace) -> None:
    db_path = Path(args.db) if args.db else _resolve_default_sqlite(DEFAULT_LOCAL_DB_ROOT)
    diffs = diff_configs(db_path, args.config_a, args.config_b)
    if diffs.empty:
        print("Configs are identical.")
        return
    print(diffs.to_markdown(index=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate Experimaestro experiment results on host and browse locally with Perspective."
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable DEBUG logging"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # build
    p_build = sub.add_parser(
        "build",
        help="Build SQLite + Parquet DB directly from a workspace's experiments/ directory (run on host).",
    )
    p_build.add_argument(
        "--workspace-path",
        type=Path,
        default=None,
        help="Path to the Experimaestro workspace root (containing experiments/)",
    )
    p_build.add_argument(
        "-w",
        "--workspace",
        type=str,
        default=None,
        help="Local Experimaestro workspace ID from settings.yaml",
    )
    p_build.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: <workspace-path>/results_db)",
    )
    p_build.set_defaults(func=_cmd_build)

    # pull
    p_pull = sub.add_parser(
        "pull",
        help="Pull pre-built results_db artifacts from remote workspace(s) and register Perspective views.",
    )
    p_pull.add_argument(
        "-w",
        "--workspace",
        action="append",
        help="Experimaestro workspace ID from settings.yaml (repeatable; default: mice-jz)",
    )
    p_pull.add_argument(
        "--local-root",
        type=Path,
        default=DEFAULT_LOCAL_DB_ROOT,
        help=f"Local destination root (default: {DEFAULT_LOCAL_DB_ROOT})",
    )
    p_pull.add_argument(
        "--remote-build",
        action="store_true",
        help="Trigger `build` on the remote host over SSH before pulling",
    )
    p_pull.add_argument(
        "--remote-repo",
        type=str,
        default=None,
        help="Path to cross-encoders repo on the remote host (default: $XPM_REMOTE_REPO or JZ path)",
    )
    p_pull.add_argument(
        "--serve",
        action="store_true",
        help="Launch Perspective viewer immediately after pulling",
    )
    p_pull.add_argument("--host", default="127.0.0.1", help="Viewer bind host")
    p_pull.add_argument("--port", type=int, default=8765, help="Viewer port")
    p_pull.set_defaults(func=_cmd_pull)

    # serve
    p_serve = sub.add_parser(
        "serve",
        help="Launch local Perspective viewer (xpm-mlboard[tables]) on pulled tables.",
    )
    p_serve.add_argument(
        "--tables-root",
        type=Path,
        default=DEFAULT_LOCAL_DB_ROOT / "tables",
        help="Registered tables root directory",
    )
    p_serve.add_argument("--host", default="127.0.0.1", help="Viewer bind host")
    p_serve.add_argument("--port", type=int, default=8765, help="Viewer port")
    p_serve.set_defaults(func=_cmd_serve)

    # summary
    p_sum = sub.add_parser(
        "summary",
        help="Print a sorted leaderboard table from the pulled Parquet DB.",
    )
    p_sum.add_argument(
        "--db-dir",
        type=Path,
        default=DEFAULT_LOCAL_DB_ROOT / "tables" / "data",
        help="Directory containing results_*.parquet",
    )
    p_sum.add_argument(
        "--table",
        choices=["compact", "wide_compact", "mean", "wide", "raw"],
        default="compact",
        help="Table to query",
    )
    p_sum.add_argument(
        "--dataset", default="BEIR13 Decontaminated", help="Dataset filter (for mean/raw)"
    )
    p_sum.add_argument("--sort", default="nDCG@10", help="Column to sort by")
    p_sum.add_argument("--asc", action="store_true", help="Sort ascending instead of descending")
    p_sum.add_argument("--top", type=int, default=20, help="Number of rows to show")
    p_sum.set_defaults(func=_cmd_summary)

    # isolate
    p_iso = sub.add_parser(
        "isolate",
        help="Find controlled ceteris paribus groups varying only a target hyperparameter.",
    )
    p_iso.add_argument("param", help="Hyperparameter column name to isolate")
    p_iso.add_argument(
        "--db-dir",
        type=Path,
        default=DEFAULT_LOCAL_DB_ROOT / "tables" / "data",
    )
    p_iso.add_argument("--dataset", default="BEIR13 Decontaminated")
    p_iso.add_argument("--metric", default="nDCG@10")
    p_iso.set_defaults(func=_cmd_isolate)

    # diff
    p_diff = sub.add_parser(
        "diff",
        help="Diff two model configs by full config_key or prefix.",
    )
    p_diff.add_argument("config_a", help="First config_key (or prefix)")
    p_diff.add_argument("config_b", help="Second config_key (or prefix)")
    p_diff.add_argument("--db", type=Path, default=None, help="Path to experiments.sqlite")
    p_diff.set_defaults(func=_cmd_diff)

    # table
    from generate_results_table import add_table_arguments, run_table_command

    p_table = sub.add_parser(
        "table",
        help="Generate final Markdown/LaTeX results table from experiment IDs.",
    )
    add_table_arguments(p_table)
    p_table.set_defaults(func=run_table_command)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s:%(name)s: %(message)s",
    )
    args.func(args)


if __name__ == "__main__":
    main()
