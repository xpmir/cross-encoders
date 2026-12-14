#!/usr/bin/env python3
"""Generate final results tables (Markdown or LaTeX) from experiment IDs.

Examples:
    uv run python scripts/generate_results_table.py \\
        baseline_ettin150m_colbert_long_v3="ColBERT 150M" \\
        train_micev2_ettin400m_l12+4_v3="MICE 400M"

    uv run python scripts/generate_results_table.py --config table.yaml --out results.md
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from results_db import DEFAULT_LOCAL_DB_ROOT  # noqa: E402
from results_table import (  # noqa: E402
    DEFAULT_DATASETS,
    DEFAULT_XPS,
    TableConfig,
    build_results_table,
    load_table_config,
    parse_xp_specs,
    render_latex,
    render_markdown,
    update_wiki_results_section,
)

logger = logging.getLogger("generate_results_table")


def add_table_arguments(parser: argparse.ArgumentParser) -> None:
    """Register CLI arguments for generating a final results table."""
    parser.add_argument(
        "xp_ids",
        nargs="*",
        help="Experiment IDs (optionally `xp_id=Display Name`).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML/JSON config with `experiments: {xp_id: display_name}` and optional `datasets`.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help=f"Dataset/suite keys to include (default: {' '.join(DEFAULT_DATASETS)}).",
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=DEFAULT_LOCAL_DB_ROOT / "tables" / "data",
        help="Directory containing results_mean.parquet.",
    )
    parser.add_argument(
        "--metric",
        default=None,
        help="Metric column to pivot (default: nDCG@10).",
    )
    parser.add_argument(
        "--format",
        choices=["md", "latex"],
        default=None,
        help="Output table format (default: inferred from --out .tex suffix, otherwise md).",
    )
    parser.add_argument(
        "--exclude-first-stage",
        action="store_true",
        default=None,
        help="Exclude FirstStageBaseline rows (included by default).",
    )
    parser.add_argument(
        "--full-names",
        action="store_true",
        default=None,
        help="Keep full dataset names instead of DATASET_TO_ABB abbreviations.",
    )
    parser.add_argument(
        "--bold-best",
        action="store_true",
        default=None,
        help="Bold the highest value in each evaluation column (Markdown).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional file path to write the rendered table (prints to stdout otherwise).",
    )
    parser.add_argument(
        "--latex",
        action="store_true",
        help="Write a sibling .tex file next to --out (using --out with a .tex suffix).",
    )
    parser.add_argument(
        "--caption",
        default=None,
        help="LaTeX table caption (default: config caption or 'Results').",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="LaTeX table label (default: config label or 'tab:results').",
    )
    parser.add_argument(
        "--standalone",
        action="store_true",
        help="Wrap LaTeX output in a standalone compilable document.",
    )
    parser.add_argument(
        "--remote-build",
        action="store_true",
        help="Trigger remote build on SSH workspace(s) and pull latest results_db before generating table.",
    )
    parser.add_argument(
        "-w",
        "--workspace",
        action="append",
        default=None,
        help="Experimaestro workspace ID(s) to pull when --remote-build is set (default: mice-jz).",
    )
    parser.add_argument(
        "--remote-repo",
        type=str,
        default=None,
        help="Path to cross-encoders repo on remote host when --remote-build is set.",
    )
    parser.add_argument(
        "--update-wiki",
        action="store_true",
        help="Update the `##* Results` section in .gemini/wiki/Results_table.md with the generated Markdown table.",
    )
    parser.add_argument(
        "--wiki-path",
        type=Path,
        default=REPO_ROOT / ".gemini" / "wiki" / "Results_table.md",
        help="Path to the Obsidian wiki note to update when --update-wiki is set.",
    )


def run_table_command(args: argparse.Namespace) -> None:
    """Execute table generation from parsed CLI arguments."""
    if args.config is not None:
        cfg = load_table_config(args.config)
        if args.xp_ids:
            cfg.experiments.update(parse_xp_specs(args.xp_ids))
    elif args.xp_ids:
        cfg = TableConfig(experiments=parse_xp_specs(args.xp_ids))
    else:
        logger.info("Using DEFAULT_XPS: %s", list(DEFAULT_XPS.keys()))
        cfg = TableConfig(experiments=dict(DEFAULT_XPS), include_varying_params=False)

    if args.datasets is not None:
        cfg.datasets = list(args.datasets)
    if args.metric is not None:
        cfg.metric = args.metric
    if args.exclude_first_stage is not None:
        cfg.exclude_first_stage = args.exclude_first_stage
    if args.full_names is not None:
        cfg.full_names = args.full_names
    if args.bold_best is not None:
        cfg.bold_best = args.bold_best

    db_dir = args.db_dir
    if args.remote_build:
        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from aggregate_results import pull_and_register

        tables_root = pull_and_register(
            args.workspace,
            local_root=DEFAULT_LOCAL_DB_ROOT,
            remote_build=True,
            remote_repo=args.remote_repo,
        )
        db_dir = tables_root / "data"

    display_df, _ = build_results_table(cfg, db_dir=db_dir)

    caption = args.caption if args.caption is not None else cfg.caption
    label = args.label if args.label is not None else cfg.label

    if args.format is not None:
        fmt = args.format
    elif args.out is not None and args.out.suffix.lower() == ".tex":
        fmt = "latex"
        logger.info("Inferred --format latex from output path %s", args.out)
    else:
        fmt = "md"

    if fmt == "md":
        rendered = render_markdown(display_df)
    elif fmt == "latex":
        rendered = render_latex(
            display_df,
            caption=caption,
            label=label,
            standalone=args.standalone,
        )
    else:
        raise ValueError(f"Unsupported format: {fmt!r}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
        logger.info("Wrote %s table (%d rows) to %s", fmt, len(display_df), args.out)
    else:
        print(rendered)

    if args.latex:
        if fmt == "latex":
            logger.debug("--latex ignored because output format is already 'latex'")
        else:
            if args.out is None:
                raise ValueError("--latex requires --out to determine the sibling .tex path")
            latex_path = args.out.with_suffix(".tex")
            if latex_path == args.out:
                raise ValueError(f"--out {args.out} already has a .tex suffix; use --format latex instead")
            latex_rendered = render_latex(
                display_df,
                caption=caption,
                label=label,
                standalone=args.standalone,
            )
            latex_path.parent.mkdir(parents=True, exist_ok=True)
            latex_path.write_text(latex_rendered + "\n", encoding="utf-8")
            logger.info("Wrote latex table (%d rows) to %s", len(display_df), latex_path)

    if args.update_wiki:
        if fmt != "md":
            raise ValueError("--update-wiki requires --format md")
        update_wiki_results_section(args.wiki_path, rendered, metric=cfg.metric)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate final Markdown/LaTeX results tables from experiment IDs."
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable DEBUG logging")
    add_table_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s:%(name)s: %(message)s",
    )
    run_table_command(args)


if __name__ == "__main__":
    main()
