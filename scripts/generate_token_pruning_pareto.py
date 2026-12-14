#!/usr/bin/env python3
"""Plot token pruning sparsity (%) vs. nDCG@10 Pareto frontier from results_db.

Reads aggregated experiment results from ``local/results_db/tables/data/results_mean.parquet``
(via ``results_db.load_results``), renders a Matplotlib figure colored by ``experiment_id``
with markers per ``lr``, draws the global Pareto frontier, and renders any dense baselines
(``sparsity`` is NaN) as horizontal dashed reference lines.

Example Usage:
    /home/victor/.local/bin/uv run python scripts/generate_token_pruning_pareto.py
    /home/victor/.local/bin/uv run python scripts/generate_token_pruning_pareto.py \\
        --experiments ablation_micev2_130m_l0reg_v2_recipe_v2 ablation_micev2_130m_l0reg_v2 \\
        --out local/token_pruning_pareto.pdf
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
from typing import Sequence

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from results_db import DEFAULT_LOCAL_DB_ROOT, load_results  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("generate_token_pruning_pareto")

# Edit this list to compare additional experiments on the same Pareto plot.
XP_IDS: list[str] = [
    "ablation_micev2_130m_l0reg_v2_recipe_v2",
    "ablation_micev2_130m_l0reg_v2_recipe",
]

DEFAULT_DATASET = "BEIR13 Decontaminated"
DEFAULT_OUT = REPO_ROOT / "local" / "token_pruning_pareto.pdf"

PALETTE = [
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#ff7f0e",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
]
MARKERS = ["o", "s", "^", "D", "v", "P", "*", "X"]

plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "font.serif": [""],
        "font.size": 12,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 9.5,
    }
)


def _format_lr(lr: float) -> str:
    """Format learning rate compactly (e.g. 1e-5 instead of 0.00001)."""
    return f"{lr:.0e}".replace("e-0", "e-").replace("e+0", "e+")


def _format_lambda(lam: float) -> str:
    """Format lambda_reg without trailing zeros."""
    return f"{lam:g}"


def load_pruning_results(
    xp_ids: Sequence[str],
    *,
    db_dir: Path = DEFAULT_LOCAL_DB_ROOT / "tables" / "data",
    dataset: str = DEFAULT_DATASET,
    metric: str = "nDCG@10",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and split experiment results into sparse points and dense reference rows.

    Returns ``(sparse_df, dense_df)`` where ``sparse_df`` has ``sparsity_pct``
    in ``[0, 100]`` and ``dense_df`` contains rows with missing ``sparsity``.
    """
    if not xp_ids:
        raise ValueError("xp_ids must not be empty.")

    df = load_results(
        db_dir=db_dir,
        table="mean",
        dataset=dataset,
        experiment_id=list(xp_ids),
    )
    if df.empty:
        raise ValueError(
            f"No rows found for experiment_id={list(xp_ids)!r} and dataset={dataset!r} "
            f"in {db_dir}."
        )

    missing_metric = df[df[metric].isna()]
    if not missing_metric.empty:
        dropped_keys = missing_metric["config_key"].astype(str).str[:10].tolist()
        logger.warning(
            "Dropping %d row(s) missing %s (config_key prefix: %s).",
            len(missing_metric),
            metric,
            dropped_keys,
        )
        df = df.dropna(subset=[metric]).copy()

    if df.empty:
        raise ValueError(
            f"All rows for {list(xp_ids)!r} on {dataset!r} are missing {metric!r}."
        )

    dense_df = df[df["sparsity"].isna()].copy()
    sparse_df = df[df["sparsity"].notna()].copy()
    if not sparse_df.empty:
        sparse_df["sparsity_pct"] = pd.to_numeric(sparse_df["sparsity"]) * 100.0

    if sparse_df.empty and dense_df.empty:
        raise ValueError(
            f"No valid sparse or dense rows found for {list(xp_ids)!r} on {dataset!r}."
        )

    return sparse_df.reset_index(drop=True), dense_df.reset_index(drop=True)


def compute_pareto_frontier(
    df: pd.DataFrame,
    *,
    x_col: str = "sparsity_pct",
    y_col: str = "nDCG@10",
) -> pd.DataFrame:
    """Compute the global Pareto frontier maximizing both ``x_col`` and ``y_col``.

    Returns frontier rows sorted ascending by ``x_col``.
    """
    if df.empty:
        return df.copy()

    # Sweep from highest sparsity downward; keep points strictly improving best y.
    ordered = df.sort_values(by=[x_col, y_col], ascending=[False, False])
    keep_indices: list[int] = []
    best_y = -float("inf")
    for idx, row in ordered.iterrows():
        y_val = float(row[y_col])
        if y_val > best_y:
            keep_indices.append(idx)
            best_y = y_val

    return df.loc[keep_indices].sort_values(by=x_col, ascending=True).reset_index(drop=True)


def build_pareto_figure(
    sparse_df: pd.DataFrame,
    dense_df: pd.DataFrame | None = None,
    *,
    dataset: str = DEFAULT_DATASET,
    metric: str = "nDCG@10",
    annotate: bool = True,
) -> tuple[plt.Figure, pd.DataFrame]:
    """Build Matplotlib figure of sparsity (%) vs. nDCG@10 with one Pareto curve per experiment."""
    if sparse_df.empty and (dense_df is None or dense_df.empty):
        raise ValueError("Cannot build Pareto figure from empty DataFrames.")

    fig, ax = plt.subplots(figsize=(8.8, 5.6), dpi=160)
    ax.grid(True, linestyle="--", alpha=0.35, zorder=0)

    xp_order = list(dict.fromkeys(sparse_df["experiment_id"].tolist()))
    xp_colors = {xp: PALETTE[i % len(PALETTE)] for i, xp in enumerate(xp_order)}

    lr_values: list[float | None] = []
    if "lr" in sparse_df.columns:
        non_null_lrs = sorted(sparse_df["lr"].dropna().unique().tolist())
        lr_values.extend(non_null_lrs)
        if sparse_df["lr"].isna().any():
            lr_values.append(None)
    else:
        lr_values = [None]
    lr_markers = {lr: MARKERS[i % len(MARKERS)] for i, lr in enumerate(lr_values)}

    texts = []
    xp_frontiers: list[pd.DataFrame] = []
    for xp_id in xp_order:
        xp_sub = sparse_df[sparse_df["experiment_id"] == xp_id]
        color = xp_colors[xp_id]
        for lr_val in lr_values:
            if lr_val is None:
                sub = xp_sub[xp_sub["lr"].isna()] if "lr" in xp_sub.columns else xp_sub
            else:
                sub = xp_sub[xp_sub["lr"] == lr_val]
            if sub.empty:
                continue

            marker = lr_markers[lr_val]
            ax.scatter(
                sub["sparsity_pct"],
                sub[metric],
                color=color,
                marker=marker,
                s=75,
                edgecolors="white",
                linewidths=0.7,
                zorder=4,
            )

            if annotate and "lambda_reg" in sub.columns:
                for _, row in sub.iterrows():
                    if pd.isna(row["lambda_reg"]):
                        continue
                    lbl = f"λ={_format_lambda(float(row['lambda_reg']))}"
                    texts.append(
                        ax.text(
                            float(row["sparsity_pct"]),
                            float(row[metric]),
                            lbl,
                            fontsize=8.5,
                            color="#222222",
                            zorder=5,
                        )
                    )

        xp_frontier = compute_pareto_frontier(xp_sub, x_col="sparsity_pct", y_col=metric)
        if not xp_frontier.empty:
            xp_frontiers.append(xp_frontier)
        if len(xp_frontier) >= 2:
            ax.plot(
                xp_frontier["sparsity_pct"],
                xp_frontier[metric],
                linestyle="-",
                linewidth=2.0,
                color=color,
                alpha=0.85,
                zorder=3,
            )

    frontier_df = (
        pd.concat(xp_frontiers, ignore_index=True) if xp_frontiers else sparse_df.iloc[0:0].copy()
    )

    dense_handles: list[Line2D] = []
    if dense_df is not None and not dense_df.empty:
        for i, (_, row) in enumerate(dense_df.iterrows()):
            y_val = float(row[metric])
            xp_id = str(row["experiment_id"])
            color = xp_colors.get(xp_id, PALETTE[(len(xp_order) + i) % len(PALETTE)])
            lr_suffix = (
                f", lr={_format_lr(float(row['lr']))}"
                if "lr" in row and pd.notna(row["lr"])
                else ""
            )
            lbl = f"Dense {xp_id}{lr_suffix} ({y_val:.4f})"
            ax.axhline(
                y_val,
                linestyle="--",
                linewidth=1.4,
                color=color,
                alpha=0.75,
                zorder=2,
            )
            dense_handles.append(
                Line2D([0], [0], color=color, linestyle="--", linewidth=1.4, label=lbl)
            )

    if texts:
        try:
            from adjustText import adjust_text

            adjust_text(
                texts,
                ax=ax,
                force_text=(0.35, 0.55),
                force_static=(0.15, 0.25),
                expand=(1.15, 1.25),
                arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6, "alpha": 0.7},
            )
        except ImportError:
            logger.warning("adjustText not installed; point labels may overlap.")

    ax.set_xlabel("Token Sparsity (%)")
    ax.set_ylabel(metric)
    ax.set_title(f"Token Pruning Pareto Frontier — {dataset}")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}%"))
    ax.set_xlim(-3, 100)

    # Build structured legend separating experiment_id (color + Pareto line) and lr (marker).
    handles: list[Line2D] = []
    for xp_id in xp_order:
        handles.append(
            Line2D(
                [0],
                [0],
                color=xp_colors[xp_id],
                marker="o",
                markerfacecolor=xp_colors[xp_id],
                markeredgecolor="white",
                markersize=7.5,
                linewidth=2.0,
                label=xp_id,
            )
        )
    for lr_val in lr_values:
        if lr_val is None:
            continue
        handles.append(
            Line2D(
                [0],
                [0],
                marker=lr_markers[lr_val],
                color="w",
                markerfacecolor="#555555",
                markersize=7.5,
                label=f"lr = {_format_lr(float(lr_val))}",
            )
        )
    handles.extend(dense_handles)

    ax.legend(handles=handles, loc="lower left", frameon=True, framealpha=0.92)
    fig.tight_layout()
    return fig, frontier_df


def format_summary_table(
    sparse_df: pd.DataFrame,
    frontier_df: pd.DataFrame,
    *,
    metric: str = "nDCG@10",
) -> str:
    """Format a readable terminal table of parsed configurations and Pareto status."""
    pareto_keys = set(frontier_df["config_key"].astype(str)) if not frontier_df.empty else set()
    rows = []
    for _, row in sparse_df.sort_values("sparsity_pct").iterrows():
        rows.append(
            {
                "experiment_id": row["experiment_id"],
                "lr": _format_lr(float(row["lr"])) if pd.notna(row.get("lr")) else "-",
                "lambda_reg": (
                    _format_lambda(float(row["lambda_reg"]))
                    if pd.notna(row.get("lambda_reg"))
                    else "-"
                ),
                "sparsity (%)": f"{float(row['sparsity_pct']):.2f}%",
                metric: f"{float(row[metric]):.4f}",
                "pareto": "*" if str(row["config_key"]) in pareto_keys else "",
            }
        )
    return pd.DataFrame(rows).to_string(index=False)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Plot token pruning sparsity vs. nDCG@10 Pareto frontier from results_db."
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=DEFAULT_LOCAL_DB_ROOT / "tables" / "data",
        help="Directory containing results_mean.parquet.",
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help=f"Evaluation dataset/suite name (default: {DEFAULT_DATASET!r}).",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=None,
        help=f"Experiment IDs to plot (default: XP_IDS = {XP_IDS}).",
    )
    parser.add_argument(
        "--metric",
        default="nDCG@10",
        help="Evaluation metric column for y-axis (default: nDCG@10).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output figure path (default: {DEFAULT_OUT}).",
    )
    parser.add_argument(
        "--no-annotate",
        action="store_true",
        help="Disable per-point lambda_reg annotations.",
    )
    parser.add_argument(
        "--remote-build",
        action="store_true",
        help="Trigger remote build on SSH workspace(s) and pull latest results_db first.",
    )
    parser.add_argument(
        "-w",
        "--workspace",
        action="append",
        default=None,
        help="Experimaestro workspace ID(s) to pull when --remote-build is set (default: mice-jz).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display interactive Matplotlib window after saving.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    db_dir = args.db_dir

    if args.remote_build:
        from aggregate_results import pull_and_register  # noqa: E402

        tables_root = pull_and_register(
            workspaces=args.workspace,
            local_root=DEFAULT_LOCAL_DB_ROOT,
            remote_build=True,
        )
        db_dir = tables_root / "data"

    xp_ids = args.experiments if args.experiments is not None else XP_IDS
    sparse_df, dense_df = load_pruning_results(
        xp_ids,
        db_dir=db_dir,
        dataset=args.dataset,
        metric=args.metric,
    )
    fig, frontier_df = build_pareto_figure(
        sparse_df,
        dense_df,
        dataset=args.dataset,
        metric=args.metric,
        annotate=not args.no_annotate,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    logger.info("Saved Pareto figure to %s", out_path.resolve())

    print()
    print(format_summary_table(sparse_df, frontier_df, metric=args.metric))
    if not dense_df.empty:
        print(f"\nDense reference lines ({len(dense_df)}):")
        for _, row in dense_df.iterrows():
            print(f"  - {row['experiment_id']}: {args.metric}={float(row[args.metric]):.4f}")

    if args.show:
        plt.show()
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
