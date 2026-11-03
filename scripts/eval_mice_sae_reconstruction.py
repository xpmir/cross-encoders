"""
Evaluation of MICE V2 document representation reconstruction quality
using a trained Sparse Autoencoder (SAE) bottleneck on out-of-distribution (OOD) data.

This script:
1. Loads a pretrained MICE model (e.g. Ettin-150m, Ettin-68m, ModernBERT, or trained checkpoint).
2. Grafts a trained Top-k Sparse Autoencoder (from TrainSAE / sae.safetensors) into the MICE bottleneck.
3. Evaluates representation reconstruction across a range of active latent budgets (Top-k):
   - Reconstruction MSE: ||x - recon||^2
   - Cosine Similarity: cos(x, recon)
   - FVU (Fraction of Variance Unexplained) & R^2: 1 - FVU
   - Effective Sparsity: Mean L_0, k_90, k_95, and dictionary feature coverage.
4. Optionally compares side-by-side with SlideOn-SAE (22 ModernBERT layers) if provided.
5. Generates summary comparison tables (Markdown & JSON) and visual plots.

Usage:
    # Basic evaluation with local/cached data:
    uv run python scripts/eval_mice_sae_reconstruction.py \
        --sae_path /path/to/sae.safetensors \
        --mice_source cross-encoder/ettin-reranker-150m-v1 \
        --dataset lightonai/arguana-decontaminated \
        --n_samples 50 \
        --k_values 4,8,16,32,64,128 \
        --output_dir plots/mice_sae_reconstruction

    # Side-by-side comparison with SlideOn:
    uv run python scripts/eval_mice_sae_reconstruction.py \
        --sae_path /path/to/sae.safetensors \
        --mice_source cross-encoder/ettin-reranker-150m-v1 \
        --slideon_path lightonai/SlideOn-SAE \
        --dataset lightonai/arguana-decontaminated \
        --n_samples 50 \
        --output_dir plots/mice_vs_slideon_sae
"""

import argparse
import gc
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import safetensors.torch
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from MICE.modeling.mice_v2.modernbert_hf import SparseTopKSAEDocumentBottleneck
from MICE.modeling.mice_v2.modernbert_xpm import (
    SaeConfig,
    is_slideon_checkpoint,
    mice_v2_scorer,
)

try:
    from experimaestro import tqdm
except ImportError:
    from tqdm import tqdm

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
logger = logging.getLogger("eval_mice_sae")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate trained SAE bottleneck grafted on MICE V2 on OOD data"
    )
    parser.add_argument(
        "--sae_path",
        type=str,
        required=True,
        help="Path to trained sae.safetensors, checkpoint dir, or Experimaestro task workdir",
    )
    parser.add_argument(
        "--mice_source",
        type=str,
        default=None,
        help="Pretrained MICE model source: experiment ID, local checkpoint directory, or Hugging Face repo ID",
    )
    parser.add_argument(
        "--from_experiment",
        type=str,
        default=None,
        help="Experiment ID to load pretrained MICE checkpoint from (alias for --mice_source)",
    )
    parser.add_argument(
        "--n_contextualization_layers",
        type=int,
        default=None,
        help="Number of contextualization layers (default: 12 for ettin-150m, 10 for ettin-68m, 18 for ModernBERT)",
    )
    parser.add_argument(
        "--n_interaction_layers",
        type=int,
        default=4,
        help="Number of interaction layers (default: 4)",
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
        "--n_samples",
        type=int,
        default=50,
        help="Number of document samples to evaluate (default: 50 for quick test, 200 for full)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size for document contextualization inference (default: 4)",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=512,
        help="Max sequence length for tokenization (default: 512)",
    )
    parser.add_argument(
        "--token_chunk_size",
        type=int,
        default=512,
        help="Token chunk size for SAE projection/reconstruction to cap peak memory (default: 512)",
    )
    parser.add_argument(
        "--k_values",
        type=str,
        default="4,8,16,32,64,128",
        help="Comma-separated list of Top-k active features to test (default: 4,8,16,32,64,128)",
    )
    parser.add_argument(
        "--slideon_path",
        type=str,
        default=None,
        help="Optional Hugging Face repo id or local path to SlideOn-SAE checkpoint for baseline comparison",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="plots/mice_sae_reconstruction",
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


def get_device(requested_device: Optional[str] = None) -> torch.device:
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


def load_documents(dataset_name_or_path: str, n_samples: int) -> List[str]:
    p = Path(dataset_name_or_path).expanduser()

    # 1. Direct local file (parquet, jsonl, txt)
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

    # 3. Hugging Face repo ID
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


def resolve_sae_weights_file(sae_path_str: str) -> Tuple[Path, Dict[str, Any]]:
    """Resolves sae.safetensors and extracts dictionary metadata (features, d_model)."""
    p = Path(sae_path_str).expanduser()
    if p.is_file():
        sae_file = p
        search_dirs = [p.parent, p.parent.parent]
    elif p.is_dir():
        candidates = [
            p / "final" / "sae.safetensors",
            p / "sae.safetensors",
            p / "model.safetensors",
        ]
        found = next((c for c in candidates if c.is_file()), None)
        if found is None:
            # Check all safetensors in directory
            all_safe = list(p.glob("**/*.safetensors"))
            if all_safe:
                found = all_safe[0]
            else:
                raise FileNotFoundError(f"No safetensors found in directory '{p}'")
        sae_file = found
        search_dirs = [p, p / "final", p.parent]
    else:
        raise FileNotFoundError(f"SAE path does not exist: '{p}'")

    logger.info(f"Resolved SAE weights file: {sae_file}")

    # Read hyperparameters if params.json exists
    metadata = {}
    for d in search_dirs:
        pj = d / "params.json"
        if pj.is_file():
            try:
                with open(pj, "r", encoding="utf-8") as f:
                    params_data = json.load(f)
                    metadata["params"] = params_data
                    if "recipe" in params_data:
                        r = params_data["recipe"]
                        metadata["model_source"] = r.get("model_source")
                        metadata["lr"] = r.get("lr")
                        metadata["sae_k"] = r.get("sae", {}).get("k")
                    break
            except Exception as e:
                logger.warning(f"Could not parse params.json from {pj}: {e}")

    # Inspect tensor shapes directly from safetensors
    with safetensors.torch.safe_open(str(sae_file), framework="pt") as f:
        keys = set(f.keys())
        w_dec_key = "head.W_dec" if "head.W_dec" in keys else "W_dec"
        if w_dec_key in keys:
            t = f.get_slice(w_dec_key)
            metadata["features"] = t.get_shape()[0]
            metadata["d_model"] = t.get_shape()[1]
        elif "head.W_enc" in keys or "W_enc" in keys:
            w_enc_key = "head.W_enc" if "head.W_enc" in keys else "W_enc"
            t = f.get_slice(w_enc_key)
            shape = t.get_shape()
            metadata["d_model"] = shape[0]
            metadata["features"] = shape[1]
        else:
            raise KeyError(f"Neither W_dec nor W_enc found in {sae_file}. Keys: {keys}")

    logger.info(
        f"SAE architecture: features={metadata.get('features')}, "
        f"d_model={metadata.get('d_model')}, default_k={metadata.get('sae_k')}"
    )
    return sae_file, metadata


def determine_default_n_ctx(model_name: str) -> int:
    """Infers contextualization layer count based on model architecture convention."""
    lower = model_name.lower()
    if "150m" in lower:
        return 12
    elif "68m" in lower:
        return 10
    elif "32m" in lower:
        return 6
    elif "17m" in lower:
        return 3
    elif "modernbert" in lower or "slideon" in lower:
        return 18
    return 12


def load_mice_model_with_sae(
    mice_source: str,
    sae_file: Path,
    sae_metadata: Dict[str, Any],
    n_ctx: Optional[int],
    n_inter: int,
    device: torch.device,
) -> Tuple[torch.nn.Module, Any]:
    """Loads MICE model, grafts trained SAE weights into its bottleneck, and freezes parameters."""
    features = sae_metadata["features"]
    d_model = sae_metadata["d_model"]
    default_k = sae_metadata.get("sae_k", 32)

    if n_ctx is None:
        n_ctx = determine_default_n_ctx(mice_source)

    logger.info(
        f"Initializing MICE V2 (n_ctx={n_ctx}, n_inter={n_inter}) with backbone '{mice_source}'..."
    )

    from training_utils import find_candidate_experiment_dirs, resolve_trained_model_loader

    is_exp = bool(find_candidate_experiment_dirs(mice_source)) or Path(mice_source).is_dir()
    if is_exp:
        logger.info(f"Loading trained MICE experiment checkpoint '{mice_source}'...")
        loader = resolve_trained_model_loader(mice_source)
        loader_inst = loader.instance() if hasattr(loader, "instance") else loader
        if hasattr(loader_inst, "execute"):
            loader_inst.execute()
        scorer = loader_inst.model
        if hasattr(scorer, "instance"):
            scorer = scorer.instance()
        if not getattr(scorer, "_initialized", False):
            scorer.initialize()
        model_dir = Path(getattr(loader_inst, "path", mice_source))
        if (
            hasattr(scorer, "load_model")
            and model_dir.is_dir()
            and not getattr(scorer, "_loaded", False)
        ):
            scorer.load_model(model_dir)
        model = scorer.hf_model
        tokenizer = getattr(scorer.tokenizer, "tokenizer", scorer.tokenizer)
    else:
        logger.info(f"Instantiating MICE from base model / hub ID '{mice_source}'...")
        scorer_cfg, init_tasks = mice_v2_scorer(
            hf_id=mice_source,
            n_contextualization_layers=n_ctx,
            n_interaction_layers=n_inter,
            sae_config=SaeConfig.C(features=features, k=default_k),
            doc_norm_mode="l2",
            normalize_doc_embeds=True,
        )
        scorer = scorer_cfg.instance()
        scorer.initialize()
        for task in init_tasks:
            t = task.instance()
            t.scorer = scorer
            t.execute()
        model = scorer.hf_model
        tokenizer = scorer.tokenizer.tokenizer

    # Ensure bottleneck module is active
    if model.bottleneck is None:
        logger.info(
            f"Attaching SparseTopKSAEDocumentBottleneck (features={features}, d_model={d_model}, k={default_k})..."
        )
        model.bottleneck = SparseTopKSAEDocumentBottleneck(
            in_features=d_model,
            num_features=features,
            k=default_k,
            out_features=d_model,
            use_pre_bias=True,
            backend="native",
        )
        model.config.doc_sae_features = features
        model.config.doc_sae_k = default_k
        model.config.bottleneck_type = "sae"

    # Graft trained SAE weights
    logger.info(f"Grafting trained SAE weights from {sae_file} into model.bottleneck...")
    with safetensors.torch.safe_open(str(sae_file), framework="pt") as f:
        keys = set(f.keys())

        def get_t(name: str):
            if f"head.{name}" in keys:
                return f.get_tensor(f"head.{name}")
            elif name in keys:
                return f.get_tensor(name)
            return None

        w_enc = get_t("W_enc")
        if w_enc is not None:
            if w_enc.shape[0] == d_model and w_enc.shape[1] == features:
                w_enc_t = w_enc.t().contiguous()
            else:
                w_enc_t = w_enc.contiguous()
            model.bottleneck.compress.W_enc.weight.data.copy_(w_enc_t)

        b_enc = get_t("b_enc")
        if b_enc is not None:
            model.bottleneck.compress.W_enc.bias.data.copy_(b_enc)

        b_dec = get_t("b_dec")
        if b_dec is not None:
            if getattr(model.bottleneck.compress, "b_pre", None) is not None:
                model.bottleneck.compress.b_pre.data.copy_(b_dec)
            if getattr(model.bottleneck.decompress, "b_dec", None) is not None:
                model.bottleneck.decompress.b_dec.data.copy_(b_dec)

        w_dec = get_t("W_dec")
        if w_dec is not None:
            if hasattr(model.bottleneck.decompress, "codebook"):
                model.bottleneck.decompress.codebook.weight.data.copy_(w_dec)
            elif hasattr(model.bottleneck.decompress, "W_dec_T"):
                model.bottleneck.decompress.W_dec_T.data.copy_(w_dec.t().contiguous())

    # Freeze all parameters and move to device
    for p in model.parameters():
        p.requires_grad = False
    model.to(device)
    model.eval()
    logger.info("MICE model with grafted SAE successfully initialized.")
    return model, tokenizer


def build_slideon_model(slideon_path: str, device: torch.device):
    logger.info(f"Loading SlideOn model from '{slideon_path}' (local_files_only={is_local_files_only()})...")
    model = AutoModel.from_pretrained(
        slideon_path,
        trust_remote_code=True,
        local_files_only=is_local_files_only(),
    ).to(device)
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
    b_dec = head.b_dec.to(device)
    w_enc = head.W_enc.to(device)
    b_enc = head.b_enc.to(device)

    if hasattr(head, "W_dec") and head.W_dec is not None:
        w_dec = head.W_dec.to(device)
    else:
        sae_path = getattr(slideon_model.config, "sae_path", None)
        w_dec = None
        if sae_path:
            try:
                from huggingface_hub import hf_hub_download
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

    for batch in tqdm(batches, desc="Evaluating SlideOn"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        mask = attention_mask.bool()

        out = slideon_model.backbone(
            input_ids=input_ids, attention_mask=attention_mask
        )
        tokens = out.last_hidden_state[mask]
        x_target = F.normalize(tokens, p=2, dim=-1)

        n_total = x_target.size(0)
        for c_start in range(0, n_total, token_chunk_size):
            chunk = x_target[c_start : c_start + token_chunk_size]
            c_len = chunk.size(0)

            centered = chunk - b_dec
            pre_acts = F.relu(centered @ w_enc + b_enc)

            mean_chunk = chunk.mean(dim=0, keepdim=True)
            chunk_var = ((chunk - mean_chunk) ** 2).sum().item()

            for k in k_values:
                top_vals, top_idx = torch.topk(pre_acts, k=k, dim=-1, sorted=False)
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
        fvu = k_stats[k]["sum_sq_err"] / var_tot
        r2 = 1.0 - fvu
        results[k] = {
            "mse": float(mse),
            "cos_sim": float(cos_mean),
            "fvu": float(fvu),
            "r2": float(r2),
        }

    return results


@torch.no_grad()
def evaluate_reconstruction_mice_sae(
    mice_model,
    batches: List[dict],
    k_values: List[int],
    device: torch.device,
    token_chunk_size: int = 512,
) -> Dict[int, Dict[str, float]]:
    logger.info(
        f"Evaluating MICE V2 with grafted SAE across k={k_values} (chunk_size={token_chunk_size})..."
    )
    bottleneck = mice_model.bottleneck
    total_features = bottleneck.num_features

    k_stats = {
        k: {
            "sum_sq_err": 0.0,
            "sum_cos_sim": 0.0,
            "sum_var_target": 0.0,
            "sum_l0": 0.0,
            "sum_k90": 0.0,
            "sum_k95": 0.0,
            "active_features": set(),
            "n_tokens": 0,
        }
        for k in k_values
    }

    for batch in tqdm(batches, desc="Evaluating MICE-SAE"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        # Extract target uncompressed representations by temporarily detaching bottleneck
        saved_bottleneck = mice_model.bottleneck
        mice_model.bottleneck = None
        target_hidden, doc_mask = mice_model.encode_documents(
            input_ids, doc_mask=attention_mask
        )
        mice_model.bottleneck = saved_bottleneck

        mask = doc_mask.bool() if doc_mask is not None else attention_mask.bool()
        tokens = target_hidden[mask]  # (N_tokens, d_model)

        n_total = tokens.size(0)
        for c_start in range(0, n_total, token_chunk_size):
            chunk = tokens[c_start : c_start + token_chunk_size]
            c_len = chunk.size(0)

            mean_chunk = chunk.mean(dim=0, keepdim=True)
            chunk_var = ((chunk - mean_chunk) ** 2).sum().item()

            for k in k_values:
                top_indices, top_mags = bottleneck.encode(chunk, k=k)
                recon = bottleneck.decode((top_indices, top_mags))

                sq_err = ((chunk - recon) ** 2).sum().item()
                cos_sim = F.cosine_similarity(chunk, recon, dim=-1).sum().item()

                # Effective sparsity metrics
                l0 = (top_mags > 0).float().sum(dim=-1).sum().item()

                # k_90 and k_95
                sorted_mags, _ = torch.sort(top_mags, descending=True, dim=-1)
                cum_mags = torch.cumsum(sorted_mags, dim=-1)
                total_mags = cum_mags[:, -1:] + 1e-10
                ratio = cum_mags / total_mags

                k90 = torch.clamp((ratio < 0.90).sum(dim=-1) + 1, max=k).float().sum().item()
                k95 = torch.clamp((ratio < 0.95).sum(dim=-1) + 1, max=k).float().sum().item()

                # Unique active dictionary features
                active_idx = top_indices[top_mags > 0].detach().cpu().tolist()
                k_stats[k]["active_features"].update(active_idx)

                k_stats[k]["sum_sq_err"] += sq_err
                k_stats[k]["sum_cos_sim"] += cos_sim
                k_stats[k]["sum_var_target"] += chunk_var
                k_stats[k]["sum_l0"] += l0
                k_stats[k]["sum_k90"] += k90
                k_stats[k]["sum_k95"] += k95
                k_stats[k]["n_tokens"] += c_len

        clear_memory(device)

    results = {}
    for k in k_values:
        n = max(k_stats[k]["n_tokens"], 1)
        mse = k_stats[k]["sum_sq_err"] / n
        cos_mean = k_stats[k]["sum_cos_sim"] / n
        var_tot = max(k_stats[k]["sum_var_target"], 1e-8)
        fvu = k_stats[k]["sum_sq_err"] / var_tot
        r2 = 1.0 - fvu
        mean_l0 = k_stats[k]["sum_l0"] / n
        mean_k90 = k_stats[k]["sum_k90"] / n
        mean_k95 = k_stats[k]["sum_k95"] / n
        n_active = len(k_stats[k]["active_features"])
        pct_active = (n_active / total_features) * 100.0

        results[k] = {
            "mse": float(mse),
            "cos_sim": float(cos_mean),
            "fvu": float(fvu),
            "r2": float(r2),
            "mean_l0": float(mean_l0),
            "k90": float(mean_k90),
            "k95": float(mean_k95),
            "active_features": int(n_active),
            "active_feature_pct": float(pct_active),
            "total_tokens": int(n),
        }

    return results


def plot_results(
    k_values: List[int],
    mice_res: Dict[int, Dict[str, float]],
    slideon_res: Optional[Dict[int, Dict[str, float]]],
    output_dir: Path,
    artifact_dir: Optional[Path] = None,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Generating evaluation plots in {output_dir}...")

    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )

    colors = {"mice": "#ff7f0e", "slideon": "#1f77b4", "k90": "#2ca02c", "k95": "#d62728"}
    m_mse = [mice_res[k]["mse"] for k in k_values]
    m_cos = [mice_res[k]["cos_sim"] for k in k_values]
    m_fvu = [mice_res[k]["fvu"] for k in k_values]
    m_k90 = [mice_res[k]["k90"] for k in k_values]
    m_k95 = [mice_res[k]["k95"] for k in k_values]

    # --- Plot 1: MSE vs Top-k ---
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=150)
    ax.plot(
        k_values,
        m_mse,
        marker="s",
        color=colors["mice"],
        linewidth=2.2,
        label="MICE V2 with Trained SAE",
    )
    if slideon_res:
        s_mse = [slideon_res[k]["mse"] for k in k_values]
        ax.plot(
            k_values,
            s_mse,
            marker="o",
            color=colors["slideon"],
            linewidth=2.2,
            linestyle="--",
            label="SlideOn (22 layers)",
        )
        if 32 in slideon_res:
            ref_mse = slideon_res[32]["mse"]
            ax.axhline(
                ref_mse,
                color=colors["slideon"],
                linestyle=":",
                alpha=0.7,
                label=f"SlideOn k=32 Target ({ref_mse:.4f})",
            )
            ax.scatter([32], [ref_mse], color=colors["slideon"], s=100, zorder=5)

    ax.set_xscale("log", base=2)
    ax.set_xticks(k_values)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Top-$k$ Active Features per Token", fontsize=12, fontweight="bold")
    ax.set_ylabel("Reconstruction MSE (Lower is Better)", fontsize=12, fontweight="bold")
    ax.set_title("MICE V2 SAE Reconstruction MSE vs. Top-$k$", fontsize=14, fontweight="bold", pad=12)
    ax.legend(frameon=True, fontsize=10)
    fig.tight_layout()
    p1 = output_dir / "reconstruction_mse_vs_k.png"
    fig.savefig(p1)
    plt.close(fig)

    # --- Plot 2: Cosine Similarity vs Top-k ---
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=150)
    ax.plot(
        k_values,
        m_cos,
        marker="s",
        color=colors["mice"],
        linewidth=2.2,
        label="MICE V2 with Trained SAE",
    )
    if slideon_res:
        s_cos = [slideon_res[k]["cos_sim"] for k in k_values]
        ax.plot(
            k_values,
            s_cos,
            marker="o",
            color=colors["slideon"],
            linewidth=2.2,
            linestyle="--",
            label="SlideOn (22 layers)",
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(k_values)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Top-$k$ Active Features per Token", fontsize=12, fontweight="bold")
    ax.set_ylabel("Cosine Similarity (Higher is Better)", fontsize=12, fontweight="bold")
    ax.set_title("Reconstruction Cosine Similarity vs. Top-$k$", fontsize=14, fontweight="bold", pad=12)
    ax.legend(frameon=True, fontsize=10)
    fig.tight_layout()
    p2 = output_dir / "cosine_similarity_vs_k.png"
    fig.savefig(p2)
    plt.close(fig)

    # --- Plot 3: Effective Sparsity (k90 & k95 vs k) ---
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=150)
    ax.plot(
        k_values,
        m_k90,
        marker="^",
        color=colors["k90"],
        linewidth=2.2,
        label="Latents for 90% Mass ($k_{90}$)",
    )
    ax.plot(
        k_values,
        m_k95,
        marker="v",
        color=colors["k95"],
        linewidth=2.2,
        label="Latents for 95% Mass ($k_{95}$)",
    )
    ax.plot(
        k_values,
        k_values,
        color="gray",
        linestyle=":",
        alpha=0.7,
        label="Total Latents $k$",
    )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(k_values)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.get_yaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Top-$k$ Active Budget", fontsize=12, fontweight="bold")
    ax.set_ylabel("Effective Latents", fontsize=12, fontweight="bold")
    ax.set_title("SAE Activation Concentration ($k_{90}$ and $k_{95}$)", fontsize=14, fontweight="bold", pad=12)
    ax.legend(frameon=True, fontsize=10)
    fig.tight_layout()
    p3 = output_dir / "effective_sparsity_vs_k.png"
    fig.savefig(p3)
    plt.close(fig)

    # --- Plot 4: Combined Multi-Panel Figure ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=150)

    # (a) MSE
    axes[0].plot(
        k_values, m_mse, marker="s", color=colors["mice"], linewidth=2.0, label="MICE-SAE"
    )
    if slideon_res:
        axes[0].plot(
            k_values, s_mse, marker="o", color=colors["slideon"], linewidth=2.0, linestyle="--", label="SlideOn (22L)"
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
        k_values, m_cos, marker="s", color=colors["mice"], linewidth=2.0, label="MICE-SAE"
    )
    if slideon_res:
        axes[1].plot(
            k_values, s_cos, marker="o", color=colors["slideon"], linewidth=2.0, linestyle="--", label="SlideOn (22L)"
        )
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(k_values)
    axes[1].get_xaxis().set_major_formatter(plt.ScalarFormatter())
    axes[1].set_xlabel("Top-$k$", fontweight="bold")
    axes[1].set_ylabel("Cosine Similarity", fontweight="bold")
    axes[1].set_title("(b) Cosine Similarity (Higher is Better)", fontweight="bold")
    axes[1].legend(frameon=True)

    # (c) FVU (%)
    m_fvu_pct = [f * 100.0 for f in m_fvu]
    axes[2].plot(
        k_values, m_fvu_pct, marker="^", color="#2ca02c", linewidth=2.0, label="MICE-SAE FVU"
    )
    if slideon_res:
        s_fvu_pct = [slideon_res[k]["fvu"] * 100.0 for k in k_values]
        axes[2].plot(
            k_values, s_fvu_pct, marker="o", color=colors["slideon"], linewidth=2.0, linestyle="--", label="SlideOn FVU"
        )
    axes[2].set_xscale("log", base=2)
    axes[2].set_xticks(k_values)
    axes[2].get_xaxis().set_major_formatter(plt.ScalarFormatter())
    axes[2].set_xlabel("Top-$k$", fontweight="bold")
    axes[2].set_ylabel("FVU (%)", fontweight="bold")
    axes[2].set_title("(c) Fraction of Variance Unexplained", fontweight="bold")
    axes[2].legend(frameon=True)

    fig.tight_layout()
    p4 = output_dir / "combined_reconstruction_comparison.png"
    fig.savefig(p4)
    plt.close(fig)

    if artifact_dir:
        import shutil
        artifact_dir.mkdir(parents=True, exist_ok=True)
        for p in [p1, p2, p3, p4]:
            shutil.copy(p, artifact_dir / p.name)

    logger.info("Plots successfully generated and saved.")


def print_and_save_summary_table(
    k_values: List[int],
    mice_res: Dict[int, Dict[str, float]],
    slideon_res: Optional[Dict[int, Dict[str, float]]],
    output_dir: Path,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    if slideon_res:
        header = (
            f"{'k':>5} | {'MICE MSE':>10} {'CosSim':>7} {'FVU (%)':>8} {'R^2 (%)':>8} {'k90':>5} {'k95':>5} | "
            f"{'SlideOn MSE':>11} {'CosSim':>7} {'FVU (%)':>8} | {'MSE Ratio':>9}"
        )
    else:
        header = (
            f"{'k':>5} | {'MICE MSE':>10} {'CosSim':>8} {'FVU (%)':>8} {'R^2 (%)':>8} | "
            f"{'L0':>6} {'k90':>6} {'k95':>6} | {'Active Features':>16}"
        )

    sep = "-" * len(header)
    lines = [sep, header, sep]
    table_data = []

    for k in k_values:
        m = mice_res[k]
        if slideon_res:
            s = slideon_res[k]
            ratio = m["mse"] / max(s["mse"], 1e-8)
            row = (
                f"{k:>5} | {m['mse']:>10.5f} {m['cos_sim']:>7.4f} {m['fvu']*100:>7.2f}% {m['r2']*100:>7.2f}% "
                f"{m['k90']:>5.1f} {m['k95']:>5.1f} | "
                f"{s['mse']:>11.5f} {s['cos_sim']:>7.4f} {s['fvu']*100:>7.2f}% | {ratio:>8.2f}x"
            )
            table_data.append({**m, "k": k, "slideon_mse": s["mse"], "slideon_cos_sim": s["cos_sim"], "slideon_fvu": s["fvu"]})
        else:
            active_str = f"{m['active_features']} ({m['active_feature_pct']:.1f}%)"
            row = (
                f"{k:>5} | {m['mse']:>10.5f} {m['cos_sim']:>8.4f} {m['fvu']*100:>7.2f}% {m['r2']*100:>7.2f}% | "
                f"{m['mean_l0']:>6.1f} {m['k90']:>6.1f} {m['k95']:>6.1f} | {active_str:>16}"
            )
            table_data.append({**m, "k": k})

        lines.append(row)

    lines.append(sep)
    output_text = "\n".join(lines)
    print("\n" + output_text + "\n")

    with open(output_dir / "results.json", "w") as f:
        json.dump(table_data, f, indent=2)

    with open(output_dir / "results.md", "w") as f:
        f.write("# MICE V2 SAE Reconstruction Quality Benchmark\n\n")
        f.write("```text\n" + output_text + "\n```\n\n")
        f.write("### Metric Definitions:\n")
        f.write("- **MSE**: Mean Squared Error between uncompressed token representation and reconstructed vector.\n")
        f.write("- **CosSim**: Mean Cosine Similarity between uncompressed token representation and reconstructed vector.\n")
        f.write("- **FVU (%)**: Fraction of Variance Unexplained `Var(x - recon) / Var(x)`. Lower is better (0% = perfect).\n")
        f.write("- **R^2 (%)**: Reconstruction coefficient of determination `100% * (1 - FVU)`. Higher is better.\n")
        f.write("- **k90 / k95**: Average number of latents accounting for 90% and 95% of total activated mass.\n")
        f.write("- **Active Features**: Number of unique dictionary latents activated across all evaluation tokens.\n")


def main():
    args = parse_args()
    device = get_device(args.device)
    logger.info(f"Using device: {device}")

    k_values = [int(k.strip()) for k in args.k_values.split(",") if k.strip()]
    logger.info(f"Target Top-k values: {k_values}")

    # 1. Resolve SAE weights and architecture dimensions
    sae_file, sae_meta = resolve_sae_weights_file(args.sae_path)

    # 2. Determine MICE source (CLI override or auto-detect from SAE metadata / params.json)
    mice_source = args.from_experiment or args.mice_source
    if not mice_source:
        if sae_meta.get("model_source"):
            mice_source = sae_meta["model_source"]
            logger.info(
                f"Auto-detected mice_source '{mice_source}' from SAE params.json"
            )
        else:
            mice_source = "cross-encoder/ettin-reranker-150m-v1"
            logger.info(
                f"No mice_source or from_experiment specified; defaulting to '{mice_source}'"
            )

    # 3. Load MICE model and graft SAE weights into bottleneck
    mice_model, tokenizer = load_mice_model_with_sae(
        mice_source=mice_source,
        sae_file=sae_file,
        sae_metadata=sae_meta,
        n_ctx=args.n_contextualization_layers,
        n_inter=args.n_interaction_layers,
        device=device,
    )

    # 3. Load OOD document corpus
    documents = load_documents(args.dataset, args.n_samples)
    if not documents:
        raise ValueError(f"No documents loaded from {args.dataset}!")
    logger.info(f"Loaded {len(documents)} document texts from {args.dataset}")

    # 4. Tokenize document batches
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
        f"Prepared {len(batches)} evaluation batches (batch_size={args.batch_size}, max_length={args.max_length})"
    )

    # 5. Evaluate MICE with grafted SAE
    mice_results = evaluate_reconstruction_mice_sae(
        mice_model,
        batches,
        k_values,
        device,
        token_chunk_size=args.token_chunk_size,
    )
    del mice_model
    clear_memory(device)

    # 6. Optional: Evaluate SlideOn baseline
    slideon_results = None
    if args.slideon_path:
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

    # 7. Print summary table and generate plots
    out_dir = Path(args.output_dir)
    artifact_dir = Path(args.artifact_dir) if args.artifact_dir else None
    print_and_save_summary_table(k_values, mice_results, slideon_results, out_dir)
    plot_results(
        k_values,
        mice_results,
        slideon_results,
        out_dir,
        artifact_dir=artifact_dir,
    )
    logger.info(f"Benchmark completed successfully! Results written to {out_dir}")


if __name__ == "__main__":
    main()
