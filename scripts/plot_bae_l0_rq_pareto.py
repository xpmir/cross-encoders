"""Plot BAE Reconstruction Pareto Front: Single-Stage L0 vs. RQ-L0 (20 epochs).

Compares ablation_BAE_l0_token_rq_65k_ettin150m (20261208_174535) and
ablation_BAE_l0_token_rq_65k_high_k_ettin150m (20261208_214322, M=65,536, 20 ep)
results against existing single-stage L0 and fixed-k baselines on train_micev2_ettin150m_l0_v2.

Usage:
    /home/victor/.local/bin/uv run python scripts/plot_bae_l0_rq_pareto.py
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt


DEFAULT_OUT = (
    Path(__file__).resolve().parent.parent
    / ".gemini/wiki/Assets/ablation_BAE_l0_token_rq_pareto_cosine_vs_avg_k.png"
)


def build_pareto_figure() -> plt.Figure:
    """Build Cosine Similarity vs. avg_k (L0) Pareto plot."""
    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=160)

    # 1. Existing Fixed-k BAE (S=1, 32k, norm W_enc, 20 ep)
    fixed_s1 = [
        (4.0, 0.8823, "k=4 (RankW)", (6, -9)),
        (8.0, 0.8939, "k=8 (Raw)", (6, -9)),
    ]
    ax.plot(
        [p[0] for p in fixed_s1],
        [p[1] for p in fixed_s1],
        "k^--",
        markersize=8,
        linewidth=1.6,
        label="Fixed-k BAE (S=1, 32k, norm W_enc)",
        zorder=3,
    )
    for x, y, lbl, offset in fixed_s1:
        ax.annotate(
            lbl,
            (x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=8,
            color="black",
        )

    # 2. Existing Unnorm W_enc L0 (S=1, v2, 32k, 20 ep)
    unnorm_x, unnorm_y = 4.289, 0.8935
    ax.scatter(
        [unnorm_x],
        [unnorm_y],
        marker="s",
        s=70,
        color="gray",
        zorder=4,
        label="Unnorm W_enc L0 (S=1, v2, 32k)",
    )
    ax.annotate(
        "Unnorm 32k (4.3, 0.894)",
        (unnorm_x, unnorm_y),
        xytext=(6, -9),
        textcoords="offset points",
        fontsize=8,
        color="dimgray",
    )

    # 3. Existing Token 32k (S=1, linear lambda, 20 ep)
    tok32 = [
        (4.899, 0.8993, "32k lin λ=0.1", (6, -9)),
        (10.149, 0.9146, "32k lin λ=0.05", (6, -8)),
    ]
    ax.plot(
        [p[0] for p in tok32],
        [p[1] for p in tok32],
        "o:",
        color="#8c564b",
        markersize=6.5,
        linewidth=1.6,
        alpha=0.85,
        label="Token 32k (S=1, linear λ)",
        zorder=3,
    )
    for x, y, lbl, offset in tok32:
        ax.annotate(
            lbl,
            (x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=8,
            color="#8c564b",
        )

    # 4. Fixed-k RQ controls (S=2, 65k, rw=False, 2k->k schedule)
    fixed_rq_s2 = [
        (4.0, 0.896, "S=2 Fixed k=4", (7, -3), "left"),
        (8.0, 0.910, "S=2 Fixed k=8", (6, -10), "left"),
    ]
    ax.plot(
        [p[0] for p in fixed_rq_s2],
        [p[1] for p in fixed_rq_s2],
        "s--",
        color="#9467bd",
        markersize=7,
        linewidth=1.8,
        label="Fixed-k RQ (S=2, 65k, rw=False)",
        zorder=4,
    )
    for x, y, lbl, offset, ha in fixed_rq_s2:
        ax.annotate(
            lbl,
            (x, y),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            fontsize=8,
            color="#9467bd",
        )

    # 5. S=1, L0 token, rw=True (65k, temp=1.0)
    # Includes K_cand=32 (k=4, 8, 16/32) & K_cand=64 (k=8, 16/32) from rq_65k run,
    # plus K_cand=32 lam=0.05 (9.4, 0.917) from 65k baseline run.
    s1_l0 = [
        (3.4, 0.896, "K=32 k=4", (-7, -6), "right"),
        (4.2, 0.902, "", (0, 0), "left"),
        (4.3, 0.902, "K=32 k=16/32", (4, -12), "left"),
        (6.6, 0.912, "K=64 k=8", (6, -10), "left"),
        (7.6, 0.916, "K=64 k=16/32", (5, -10), "left"),
        (9.4, 0.917, "K=32 λ=0.05", (6, -5), "left"),
    ]
    ax.plot(
        [p[0] for p in s1_l0],
        [p[1] for p in s1_l0],
        "o-",
        color="#1f77b4",
        markersize=6.5,
        linewidth=2.0,
        label="S=1, L0 token (65k, rw=True)",
        zorder=5,
    )
    for x, y, lbl, offset, ha in s1_l0:
        if lbl:
            ax.annotate(
                lbl,
                (x, y),
                xytext=offset,
                textcoords="offset points",
                ha=ha,
                fontsize=7.8,
                color="#1f77b4",
            )

    # 6. S=2, RQ-L0 token, rw=False (65k, unordered-per-stage)
    s2_rq_unord = [
        (3.4, 0.897, "", (0, 0), "left"),
        (4.5, 0.907, "K=32 k=8", (-7, -3), "right"),
        (4.8, 0.908, "K=32 k=16", (6, -10), "left"),
        (6.9, 0.914, "", (0, 0), "left"),
        (8.8, 0.922, "K=64 k=16 (rw=F)", (7, -6), "left"),
        (13.7, 0.930, "", (0, 0), "left"),
        (16.6, 0.935, "K=128 k=32 (rw=F)\n(0.935)", (6, -12), "left"),
        (28.2, 0.945, "K=128 λ=0.07 (rw=F)\n(0.945)", (-6, -18), "right"),
    ]
    ax.plot(
        [p[0] for p in s2_rq_unord],
        [p[1] for p in s2_rq_unord],
        "D--",
        color="#ff7f0e",
        markersize=6.5,
        linewidth=1.8,
        label="S=2, RQ-L0 token (65k, rw=False)",
        zorder=6,
    )
    for x, y, lbl, offset, ha in s2_rq_unord:
        if lbl:
            ax.annotate(
                lbl,
                (x, y),
                xytext=offset,
                textcoords="offset points",
                ha=ha,
                fontsize=7.8,
                color="#d96400",
            )

    # 7. S=2, RQ-L0 token, rw=True (65k) — hero Pareto curve
    s2_rq_rw = [
        (3.5, 0.897, "K=32 k=4", (-7, 5), "right"),
        (4.7, 0.909, "K=32 k=8", (-7, 5), "right"),
        (5.0, 0.911, "K=32 k=16", (-4, 8), "left"),
        (6.9, 0.916, "K=64 k=8", (-6, 6), "right"),
        (8.8, 0.924, "K=64 k=16\n(0.924)", (-4, 8), "right"),
        (13.6, 0.933, "K=128 k=16", (-6, 6), "right"),
        (16.2, 0.937, "K=128 λ=0.10\n(0.937)", (-4, 8), "right"),
        (19.1, 0.940, "K=128 λ=0.085\n(0.940)", (-5, 7), "right"),
        (23.5, 0.944, "K=128 b=-1 k=32", (-8, 5), "right"),
        (25.0, 0.945, "K=128 λ=0.07 20ep\n(0.945)", (-8, -16), "right"),
        (25.9, 0.946, "K=128 λ=0.07 40ep\n(0.946)", (4, 6), "left"),
    ]
    ax.plot(
        [p[0] for p in s2_rq_rw],
        [p[1] for p in s2_rq_rw],
        "*-",
        color="#d62728",
        markersize=11,
        linewidth=2.4,
        label="S=2, RQ-L0 token (65k, rw=True)",
        zorder=7,
    )
    for x, y, lbl, offset, ha in s2_rq_rw:
        ax.annotate(
            lbl,
            (x, y),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            fontsize=8,
            fontweight="bold",
            color="#d62728",
        )

    # 7b. K=64 λ=0.07 reference (15.3, 0.932) showing K=128 > K=64 at matched L0
    ax.scatter(
        [15.3],
        [0.932],
        marker="^",
        s=75,
        color="#e377c2",
        zorder=5,
        label="S=2, K=64 λ=0.07 (0.932 @ 15.3)",
    )
    ax.annotate(
        "K=64 λ=0.07\n(0.932 @ 15.3)",
        (15.3, 0.932),
        xytext=(8, -18),
        textcoords="offset points",
        ha="left",
        fontsize=7.5,
        color="#c24ea0",
    )

    # 8. S=4, RQ-L0 token, rw=True (65k)
    s4_rq_rw = [
        (7.5, 0.913, "S=4 K=32 k=32", (7, -7), "left"),
        (11.8, 0.927, "S=4 K=64 k=32", (-6, -13), "right"),
        (13.5, 0.928, "S=4 K=64 k=64\n(0.928)", (6, -16), "left"),
        (47.3, 0.948, "S=4 K=128 k=64\n(0.948)", (-6, 6), "right"),
        (58.9, 0.951, "S=4 K=128 k=128\n(0.951)", (-6, -18), "right"),
    ]
    ax.plot(
        [p[0] for p in s4_rq_rw],
        [p[1] for p in s4_rq_rw],
        "p-",
        color="#2ca02c",
        markersize=8.5,
        linewidth=2.0,
        label="S=4, RQ-L0 token (65k, rw=True)",
        zorder=6,
    )
    for x, y, lbl, offset, ha in s4_rq_rw:
        ax.annotate(
            lbl,
            (x, y),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            fontsize=8,
            fontweight="bold",
            color="#2ca02c",
        )

    ax.set_xlabel(
        "Mean Active Features per Token (L0 / avg_k)",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_ylabel(
        "Eval Cosine Similarity (Higher is Better)",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_title(
        "BAE Reconstruction Pareto Front: Single-Stage vs. High-k RQ-L0 (M=65,536, 20 epochs)",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax.set_xlim(2.5, 62.0)
    ax.set_ylim(0.878, 0.956)
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig = build_pareto_figure()
    fig.savefig(args.out, dpi=160)
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
