"""
Memory-efficient evaluation of document representation reconstruction quality
as a function of Top-k active latents for:
1. SlideOn-SAE (22 ModernBERT layers, full backbone)
2. MICE V2 with InitMiceFromSlideOn (18 contextualization layers, 4 interaction layers)

Optimized for:
- Low-memory execution on Apple Silicon (MPS) via token chunking & F.embedding_bag.
- Offline cluster execution (Jean Zay / SLURM nodes without internet access):
  supports direct paths to local parquet files, downloaded directories, or cached datasets.
- Scalable to high-end hardware (NVIDIA H100) via command-line arguments.

Usage:
    # Online or local auto-detect:
    uv run python scripts/eval_sae_reconstruction.py --n_samples 50 --output_dir plots/sae_reconstruction

    # Offline on cluster with local parquet file:
    uv run python scripts/eval_sae_reconstruction.py \
        --dataset /path/to/corpus.parquet \
        --slideon_path /path/to/SlideOn-SAE \
        --n_samples 100 \
        --device cuda
"""

import argparse
import gc
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from MICE.modeling.mice_v2.modernbert_xpm import InitMiceFromSlideOn, SaeConfig, mice_v2_scorer

try:
    from xpmir.text.huggingface.base import is_local_files_only
except ImportError:
    def is_local_files_only() -> bool:
        return os.environ.get("HF_HUB_OFFLINE", "").lower() in ["1", "true", "on"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("eval_sae")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate Top-k SAE reconstruction quality: SlideOn vs MICE V2 (18 layers)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="lightonai/arguana-decontaminated",
        help="Hugging Face dataset repo name, or local directory / parquet file path",
    )
    parser.add_argument(
        "--dataset_config",
        type=str,
        default="corpus",
        help="Dataset config/subset name (default: corpus)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="corpus",
        help="Dataset split name (default: corpus)",
    )
    parser.add_argument(
        "--slideon_path",
        type=str,
        default="lightonai/SlideOn-SAE",
        help="Hugging Face repo id or local path to SlideOn-SAE checkpoint",
    )
    parser.add_argument(
        "--n_samples",
        type=int,
        default=20,
        help="Number of document samples to evaluate (default: 20 for quick RAM-friendly test, 200 for full)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=2,
        help="Batch size for model inference (default: 2 for low RAM, 32 for H100)",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=128,
        help="Max sequence length for tokenization (default: 128 for low RAM, 512 for H100)",
    )
    parser.add_argument(
        "--token_chunk_size",
        type=int,
        default=256,
        help="Token chunk size for SAE projection/reconstruction to cap peak memory (default: 256)",
    )
    parser.add_argument(
        "--k_values",
        type=str,
        default="8,16,32,64,128",
        help="Comma-separated list of k values to test",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="plots/sae_reconstruction",
        help="Directory to save generated plots and results",
    )
    parser.add_argument(
        "--artifact_dir",
        type=str,
        default=None,
        help="Optional artifact directory to copy plots for embedding",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use ('cuda', 'mps', or 'cpu')",
    )
    return parser.parse_args()


def get_device(requested_device: str = None) -> torch.device:
    if requested_device:
        return torch.device(requested_device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def clear_memory(device: torch.device):
    gc.collect()
    if device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()
    elif device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_documents_from_parquet(parquet_file: Path, n_samples: int) -> List[str]:
    import pyarrow.parquet as pq

    logger.info(f"Loading up to {n_samples} documents from local parquet: {parquet_file}")
    pf = pq.ParquetFile(str(parquet_file))
    texts = []
    for batch in pf.iter_batches(batch_size=min(n_samples * 2, 256)):
        cols = {name: batch.column(name).to_pylist() for name in batch.schema.names}
        text_col = next(
            (c for c in ["text", "document", "passage", "body"] if c in cols), None
        )
        title_col = "title" if "title" in cols else None

        if not text_col and not title_col:
            continue

        num_rows = len(next(iter(cols.values())))
        for i in range(num_rows):
            t = cols[text_col][i] if text_col else ""
            title = cols[title_col][i] if title_col else ""
            t_str = str(t).strip() if t is not None else ""
            title_str = str(title).strip() if title is not None else ""
            if title_str and t_str and not t_str.startswith(title_str):
                combined = f"{title_str} {t_str}"
            elif t_str:
                combined = t_str
            else:
                combined = title_str
            if combined:
                texts.append(combined)
                if len(texts) >= n_samples:
                    break
        if len(texts) >= n_samples:
            break
    logger.info(f"Loaded {len(texts)} document texts from local parquet.")
    return texts


def load_documents(
    dataset_name_or_path: str, n_samples: int
) -> List[str]:
    p = Path(dataset_name_or_path).expanduser()

    # 1. Direct local file (e.g. .parquet, .jsonl, .txt)
    if p.is_file():
        if p.suffix == ".parquet":
            return load_documents_from_parquet(p, n_samples)
        texts = []
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("{"):
                    d = json.loads(line)
                    t = d.get("text") or d.get("document") or d.get("passage") or d.get("title")
                    if t:
                        texts.append(str(t).strip())
                else:
                    texts.append(line)
                if len(texts) >= n_samples:
                    break
        return texts

    # 2. Direct local directory
    if p.is_dir():
        parquets = list(p.glob("**/corpus*.parquet")) or list(p.glob("**/*.parquet"))
        if parquets:
            best = next((f for f in parquets if "corpus" in f.name.lower()), parquets[0])
            return load_documents_from_parquet(best, n_samples)
        raise FileNotFoundError(f"No parquet files found in directory '{p}'")

    # 3. Hugging Face repo ID: try hf_hub_download for corpus.parquet or snapshot_download
    from huggingface_hub import hf_hub_download, snapshot_download

    logger.info(
        f"Resolving dataset repo '{dataset_name_or_path}' (local_files_only={is_local_files_only()})..."
    )
    for filename in ["corpus.parquet", "data/corpus.parquet", "corpus/corpus.parquet"]:
        try:
            parquet_path = hf_hub_download(
                repo_id=dataset_name_or_path,
                filename=filename,
                repo_type="dataset",
                local_files_only=is_local_files_only(),
            )
            return load_documents_from_parquet(Path(parquet_path), n_samples)
        except Exception:
            continue

    snapshot_dir = Path(
        snapshot_download(
            repo_id=dataset_name_or_path,
            repo_type="dataset",
            local_files_only=is_local_files_only(),
        )
    )
    parquets = list(snapshot_dir.glob("**/corpus*.parquet")) or list(snapshot_dir.glob("**/*.parquet"))
    if parquets:
        best = next((f for f in parquets if "corpus" in f.name.lower()), parquets[0])
        return load_documents_from_parquet(best, n_samples)

    raise FileNotFoundError(
        f"No parquet files found for dataset '{dataset_name_or_path}'"
    )


def build_slideon_model(slideon_path: str, device: torch.device):
    logger.info(f"Loading SlideOn model from '{slideon_path}' (local_files_only={is_local_files_only()})...")
    model = AutoModel.from_pretrained(
        slideon_path,
        trust_remote_code=True,
        local_files_only=is_local_files_only(),
    ).to(device)
    model.eval()
    return model


def build_mice_v2_model(slideon_path: str, device: torch.device):
    logger.info(
        f"Building MICE V2 (18 contextualization layers, 4 interaction layers) with SlideOn Init from '{slideon_path}'..."
    )
    hf_id = slideon_path
    p = Path(slideon_path).expanduser()
    if not p.is_dir() or not (p / "config.json").is_file():
        # Hub id: use slideon_path directly (or answerdotai/ModernBERT-base)
        hf_id = slideon_path

    scorer_cfg, _ = mice_v2_scorer(
        hf_id=hf_id,
        n_contextualization_layers=18,
        n_interaction_layers=4,
        sae_config=SaeConfig.C(features=32768, k=32),
        doc_norm_mode="l2",
        normalize_doc_embeds=True,
    )
    init_task = InitMiceFromSlideOn.C(
        scorer=scorer_cfg,
        slideon_source=slideon_path,
    ).instance()
    init_task.execute()

    model = init_task.scorer.hf_model.to(device)
    model.eval()
    return model


@torch.no_grad()
def evaluate_reconstruction_slideon(
    slideon_model,
    batches: List[dict],
    k_values: List[int],
    device: torch.device,
    token_chunk_size: int = 512,
) -> Dict[int, Dict[str, float]]:
    logger.info(
        f"Evaluating SlideOn-SAE (22 layers) across k={k_values} (chunk_size={token_chunk_size})..."
    )
    head = slideon_model.head
    b_dec = head.b_dec.to(device)  # (768,)
    w_enc = head.W_enc.to(device)  # (768, 32768)
    b_enc = head.b_enc.to(device)  # (32768,)

    if hasattr(head, "W_dec") and head.W_dec is not None:
        w_dec = head.W_dec.to(device)  # (32768, 768)
    else:
        sae_path = getattr(slideon_model.config, "sae_path", None)
        w_dec = None
        if sae_path:
            logger.info(f"Loading W_dec from sae_path '{sae_path}'...")
            try:
                from huggingface_hub import hf_hub_download
                import safetensors.torch
                sae_file = hf_hub_download(
                    sae_path,
                    "model.safetensors",
                    local_files_only=is_local_files_only(),
                )
                with safetensors.torch.safe_open(sae_file, framework="pt") as f:
                    if "head.W_dec" in f.keys():
                        w_dec = f.get_tensor("head.W_dec").to(device)
            except Exception as e:
                logger.warning(f"Could not load W_dec from sae_path '{sae_path}': {e}")

        if w_dec is None:
            logger.info("Using tied W_enc.t() as decoder codebook...")
            w_dec = w_enc.t().contiguous()

    k_stats = {
        k: {
            "sum_sq_err": 0.0,
            "sum_cos_sim": 0.0,
            "sum_var_target": 0.0,
            "n_tokens": 0,
        }
        for k in k_values
    }

    for batch in batches:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        mask = attention_mask.bool()

        out = slideon_model.backbone(
            input_ids=input_ids, attention_mask=attention_mask
        )
        tokens = out.last_hidden_state[mask]  # (N_tokens, 768)
        x_target = F.normalize(tokens, p=2, dim=-1)  # (N_tokens, 768)

        n_total = x_target.size(0)
        for c_start in range(0, n_total, token_chunk_size):
            chunk = x_target[c_start : c_start + token_chunk_size]
            c_len = chunk.size(0)

            centered = chunk - b_dec
            pre_acts = F.relu(centered @ w_enc + b_enc)  # (chunk_len, 32768)

            mean_chunk = chunk.mean(dim=0, keepdim=True)
            chunk_var = ((chunk - mean_chunk) ** 2).sum().item()

            for k in k_values:
                top_vals, top_idx = torch.topk(
                    pre_acts, k=k, dim=-1, sorted=False
                )
                recon = (
                    F.embedding_bag(
                        input=top_idx,
                        weight=w_dec,
                        per_sample_weights=top_vals,
                        mode="sum",
                    )
                    + b_dec
                )

                sq_err = ((chunk - recon) ** 2).sum().item()
                cos_sim = F.cosine_similarity(chunk, recon, dim=-1).sum().item()

                k_stats[k]["sum_sq_err"] += sq_err
                k_stats[k]["sum_cos_sim"] += cos_sim
                k_stats[k]["sum_var_target"] += chunk_var
                k_stats[k]["n_tokens"] += c_len

        clear_memory(device)

    results = {}
    for k in k_values:
        n = max(k_stats[k]["n_tokens"], 1)
        mse = k_stats[k]["sum_sq_err"] / n
        cos_mean = k_stats[k]["sum_cos_sim"] / n
        var_tot = max(k_stats[k]["sum_var_target"], 1e-8)
        r2 = 1.0 - (k_stats[k]["sum_sq_err"] / var_tot)
        results[k] = {"mse": float(mse), "cos_sim": float(cos_mean), "r2": float(r2)}

    return results


@torch.no_grad()
def evaluate_reconstruction_mice_v2(
    mice_model,
    batches: List[dict],
    k_values: List[int],
    device: torch.device,
    token_chunk_size: int = 512,
) -> Dict[int, Dict[str, float]]:
    logger.info(
        f"Evaluating MICE V2 (18 layers) across k={k_values} (chunk_size={token_chunk_size})..."
    )
    bottleneck = mice_model.bottleneck

    k_stats = {
        k: {
            "sum_sq_err": 0.0,
            "sum_cos_sim": 0.0,
            "sum_var_target": 0.0,
            "n_tokens": 0,
        }
        for k in k_values
    }

    for batch in batches:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        mask = attention_mask.bool()

        out = mice_model.model(
            input_ids=input_ids, attention_mask=attention_mask
        )
        tokens_18 = out.last_hidden_state[mask]  # (N_tokens, 768)
        x_target_18 = F.normalize(tokens_18, p=2, dim=-1)  # (N_tokens, 768)

        n_total = x_target_18.size(0)
        for c_start in range(0, n_total, token_chunk_size):
            chunk = x_target_18[c_start : c_start + token_chunk_size]
            c_len = chunk.size(0)

            mean_chunk = chunk.mean(dim=0, keepdim=True)
            chunk_var = ((chunk - mean_chunk) ** 2).sum().item()

            for k in k_values:
                top_indices, top_mags = bottleneck.encode(chunk, k=k)
                recon = bottleneck.decode((top_indices, top_mags))

                sq_err = ((chunk - recon) ** 2).sum().item()
                cos_sim = F.cosine_similarity(chunk, recon, dim=-1).sum().item()

                k_stats[k]["sum_sq_err"] += sq_err
                k_stats[k]["sum_cos_sim"] += cos_sim
                k_stats[k]["sum_var_target"] += chunk_var
                k_stats[k]["n_tokens"] += c_len

        clear_memory(device)

    results = {}
    for k in k_values:
        n = max(k_stats[k]["n_tokens"], 1)
        mse = k_stats[k]["sum_sq_err"] / n
        cos_mean = k_stats[k]["sum_cos_sim"] / n
        var_tot = max(k_stats[k]["sum_var_target"], 1e-8)
        r2 = 1.0 - (k_stats[k]["sum_sq_err"] / var_tot)
        results[k] = {"mse": float(mse), "cos_sim": float(cos_mean), "r2": float(r2)}

    return results


def plot_results(
    k_values: List[int],
    slideon_res: Dict[int, Dict[str, float]],
    mice_res: Dict[int, Dict[str, float]],
    output_dir: Path,
    artifact_dir: Path = None,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Generating comparison plots in {output_dir}...")

    s_mse = [slideon_res[k]["mse"] for k in k_values]
    m_mse = [mice_res[k]["mse"] for k in k_values]

    s_cos = [slideon_res[k]["cos_sim"] for k in k_values]
    m_cos = [mice_res[k]["cos_sim"] for k in k_values]

    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    colors = {"slideon": "#1f77b4", "mice": "#ff7f0e"}

    # --- Plot 1: MSE vs Top-k ---
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=150)
    ax.plot(
        k_values,
        s_mse,
        marker="o",
        color=colors["slideon"],
        linewidth=2.2,
        label="SlideOn (22 layers, Pretrained Target)",
    )
    ax.plot(
        k_values,
        m_mse,
        marker="s",
        color=colors["mice"],
        linewidth=2.2,
        linestyle="--",
        label="MICE V2 (18 layers, Zero-Shot Init)",
    )

    if 32 in slideon_res:
        ref_mse = slideon_res[32]["mse"]
        ax.axhline(
            ref_mse,
            color=colors["slideon"],
            linestyle=":",
            alpha=0.7,
            label=f"SlideOn k=32 Target MSE ({ref_mse:.4f})",
        )
        ax.scatter([32], [ref_mse], color=colors["slideon"], s=100, zorder=5)

    ax.set_xscale("log", base=2)
    ax.set_xticks(k_values)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Top-$k$ Active Features per Token", fontsize=12, fontweight="bold")
    ax.set_ylabel("Reconstruction MSE (Lower is Better)", fontsize=12, fontweight="bold")
    ax.set_title(
        "SAE Reconstruction MSE vs. Top-$k$ Latents",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.legend(frameon=True, fontsize=10)
    fig.tight_layout()
    p1 = output_dir / "reconstruction_mse_vs_k.png"
    fig.savefig(p1)
    plt.close(fig)

    # --- Plot 2: Cosine Similarity vs Top-k ---
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=150)
    ax.plot(
        k_values,
        s_cos,
        marker="o",
        color=colors["slideon"],
        linewidth=2.2,
        label="SlideOn (22 layers)",
    )
    ax.plot(
        k_values,
        m_cos,
        marker="s",
        color=colors["mice"],
        linewidth=2.2,
        linestyle="--",
        label="MICE V2 (18 layers)",
    )

    ax.set_xscale("log", base=2)
    ax.set_xticks(k_values)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Top-$k$ Active Features per Token", fontsize=12, fontweight="bold")
    ax.set_ylabel("Mean Cosine Similarity (Higher is Better)", fontsize=12, fontweight="bold")
    ax.set_title(
        "Reconstruction Cosine Similarity vs. Top-$k$",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.legend(frameon=True, fontsize=10)
    fig.tight_layout()
    p2 = output_dir / "cosine_similarity_vs_k.png"
    fig.savefig(p2)
    plt.close(fig)

    # --- Plot 3: Combined 1x3 Panel Figure ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=150)

    # (a) MSE
    axes[0].plot(
        k_values,
        s_mse,
        marker="o",
        color=colors["slideon"],
        linewidth=2.0,
        label="SlideOn (22L)",
    )
    axes[0].plot(
        k_values,
        m_mse,
        marker="s",
        color=colors["mice"],
        linewidth=2.0,
        linestyle="--",
        label="MICE V2 (18L)",
    )
    if 32 in slideon_res:
        axes[0].axhline(
            slideon_res[32]["mse"], color=colors["slideon"], linestyle=":", alpha=0.6
        )
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(k_values)
    axes[0].get_xaxis().set_major_formatter(plt.ScalarFormatter())
    axes[0].set_xlabel("Top-$k$", fontweight="bold")
    axes[0].set_ylabel("Reconstruction MSE", fontweight="bold")
    axes[0].set_title("(a) Reconstruction MSE (Lower is Better)", fontweight="bold")
    axes[0].legend(frameon=True)

    # (b) Cosine Sim
    axes[1].plot(
        k_values,
        s_cos,
        marker="o",
        color=colors["slideon"],
        linewidth=2.0,
        label="SlideOn (22L)",
    )
    axes[1].plot(
        k_values,
        m_cos,
        marker="s",
        color=colors["mice"],
        linewidth=2.0,
        linestyle="--",
        label="MICE V2 (18L)",
    )
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(k_values)
    axes[1].get_xaxis().set_major_formatter(plt.ScalarFormatter())
    axes[1].set_xlabel("Top-$k$", fontweight="bold")
    axes[1].set_ylabel("Cosine Similarity", fontweight="bold")
    axes[1].set_title("(b) Cosine Similarity (Higher is Better)", fontweight="bold")
    axes[1].legend(frameon=True)

    # (c) Relative MSE Ratio
    ratio = [m / max(s, 1e-8) for m, s in zip(m_mse, s_mse)]
    axes[2].plot(k_values, ratio, marker="^", color="#2ca02c", linewidth=2.0)
    axes[2].axhline(1.0, color="gray", linestyle="--", alpha=0.7)
    axes[2].set_xscale("log", base=2)
    axes[2].set_xticks(k_values)
    axes[2].get_xaxis().set_major_formatter(plt.ScalarFormatter())
    axes[2].set_xlabel("Top-$k$", fontweight="bold")
    axes[2].set_ylabel("MSE Ratio ($MSE_{18} / MSE_{22}$)", fontweight="bold")
    axes[2].set_title("(c) Relative Zero-Shot Gap", fontweight="bold")

    fig.tight_layout()
    p3 = output_dir / "combined_reconstruction_comparison.png"
    fig.savefig(p3)
    plt.close(fig)

    if artifact_dir:
        import shutil

        artifact_dir.mkdir(parents=True, exist_ok=True)
        for p in [p1, p2, p3]:
            shutil.copy(p, artifact_dir / p.name)

    logger.info("Plots successfully saved.")


def print_summary_table(
    k_values: List[int],
    slideon_res: Dict[int, Dict[str, float]],
    mice_res: Dict[int, Dict[str, float]],
    output_dir: Path,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    header = f"{'k':>6} | {'SlideOn MSE':>12} {'CosSim':>8} {'R^2 (%)':>8} | {'MICE-18 MSE':>12} {'CosSim':>8} {'R^2 (%)':>8} | {'MSE Ratio':>10}"
    sep = "-" * len(header)
    lines = [sep, header, sep]

    table_data = []
    for k in k_values:
        s = slideon_res[k]
        m = mice_res[k]
        ratio = m["mse"] / max(s["mse"], 1e-8)
        row = f"{k:>6} | {s['mse']:>12.5f} {s['cos_sim']:>8.4f} {s['r2']*100:>7.2f}% | {m['mse']:>12.5f} {m['cos_sim']:>8.4f} {m['r2']*100:>7.2f}% | {ratio:>9.2f}x"
        lines.append(row)
        table_data.append(
            {
                "k": k,
                "slideon_mse": s["mse"],
                "slideon_cossim": s["cos_sim"],
                "slideon_r2": s["r2"],
                "mice_18_mse": m["mse"],
                "mice_18_cossim": m["cos_sim"],
                "mice_18_r2": m["r2"],
                "mse_ratio": ratio,
            }
        )
    lines.append(sep)
    output_text = "\n".join(lines)
    print("\n" + output_text + "\n")

    with open(output_dir / "results.json", "w") as f:
        json.dump(table_data, f, indent=2)

    with open(output_dir / "results.md", "w") as f:
        f.write("# SAE Reconstruction Quality: SlideOn (22L) vs MICE V2 (18L)\n\n")
        f.write("```text\n" + output_text + "\n```\n")


def main():
    args = parse_args()
    device = get_device(args.device)
    logger.info(f"Using device: {device}")

    k_values = [int(k.strip()) for k in args.k_values.split(",") if k.strip()]
    logger.info(f"Target Top-k values: {k_values}")

    # 1. Load document texts (supports local parquet, local dir, or HF repo)
    documents = load_documents(args.dataset, args.n_samples)
    if not documents:
        raise ValueError(f"No documents loaded from {args.dataset}!")

    # 2. Tokenize batches
    tokenizer = AutoTokenizer.from_pretrained(
        args.slideon_path,
        trust_remote_code=True,
        local_files_only=is_local_files_only(),
    )

    batches = []
    for i in range(0, len(documents), args.batch_size):
        chunk = documents[i : i + args.batch_size]
        encoded = tokenizer(
            chunk,
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        batches.append(encoded)

    logger.info(
        f"Prepared {len(batches)} evaluation batches (batch_size={args.batch_size}, max_length={args.max_length})."
    )

    # 3. Evaluate SlideOn (22 layers)
    slideon_model = build_slideon_model(args.slideon_path, device)
    slideon_results = evaluate_reconstruction_slideon(
        slideon_model,
        batches,
        k_values,
        device,
        token_chunk_size=args.token_chunk_size,
    )
    del slideon_model
    clear_memory(device)

    # 4. Evaluate MICE V2 (18 contextualization layers, 4 interaction layers)
    mice_model = build_mice_v2_model(args.slideon_path, device)
    mice_results = evaluate_reconstruction_mice_v2(
        mice_model,
        batches,
        k_values,
        device,
        token_chunk_size=args.token_chunk_size,
    )
    del mice_model
    clear_memory(device)

    # 5. Output summary table and plots
    out_dir = Path(args.output_dir)
    artifact_dir = Path(args.artifact_dir) if args.artifact_dir else None
    print_summary_table(k_values, slideon_results, mice_results, out_dir)
    plot_results(
        k_values, slideon_results, mice_results, out_dir, artifact_dir=artifact_dir
    )
    logger.info(f"Benchmark completed successfully! Results written to {out_dir}")


if __name__ == "__main__":
    main()
