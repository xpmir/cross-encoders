"""Evaluation of document representation reconstruction quality for MICE models with trained SAE bottlenecks."""

import gc
import json
import logging
from pathlib import Path
import shutil
import textwrap
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import safetensors.torch
import torch
import torch.nn.functional as F
from transformers import AutoModel

from experimaestro import Meta, Param, PathGenerator, Task, field, tqdm
from xpm_torch.configuration import FabricConfiguration
from xpm_torch.module import ModuleLoader

from MICE.modeling.mice_v2.modernbert_hf import (
    BaseSAEDocumentBottleneck,
    BinaryTopKSAEDocumentBottleneck,
    SparseTopKSAEDocumentBottleneck,
)
from MICE.modeling.mice_v2.modernbert_xpm import SaeConfig, mice_v2_scorer
from MICE.sae.config import SAERecipeTaskConfig
from MICE.sae.tasks import TrainSAE

try:
    from xpmir.text.huggingface.base import is_local_files_only
except ImportError:
    import os

    def is_local_files_only() -> bool:
        return os.environ.get("HF_HUB_OFFLINE", "").lower() in ["1", "true", "on"]


logger = logging.getLogger("mice.sae.evaluation")


def clear_memory(device: torch.device):
    """Frees cached memory on the target device."""
    gc.collect()
    if device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()
    elif device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def clean_results_for_json(obj: Any) -> Any:
    """Recursively removes private fields (starting with '_') and converts numpy types for JSON serialization."""
    if isinstance(obj, dict):
        return {
            k: clean_results_for_json(v)
            for k, v in obj.items()
            if not k.startswith("_")
        }
    elif isinstance(obj, (list, tuple)):
        return [clean_results_for_json(v) for v in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.floating, float)):
        return float(obj)
    elif isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def compute_activation_distribution_stats(
    feature_act_sum: torch.Tensor,
    feature_act_count: torch.Tensor,
    rank_mags_sum: torch.Tensor,
    n_tokens: int,
    total_features: int,
) -> Dict[str, Any]:
    """Computes distribution statistics for feature activations sorted by magnitude."""
    n = max(n_tokens, 1)
    mean_mag_per_feature = (feature_act_sum / n).cpu()
    sorted_mags, sorted_indices = torch.sort(mean_mag_per_feature, descending=True)

    active_mask = sorted_mags > 0
    num_active = int(active_mask.sum().item())
    active_mags = sorted_mags[active_mask]

    total_mass = float(sorted_mags.sum().item())
    if total_mass > 0:
        cum_mass = torch.cumsum(sorted_mags, dim=0) / total_mass
        top1_idx = max(int(total_features * 0.01), 1) - 1
        top5_idx = max(int(total_features * 0.05), 1) - 1
        top10_idx = max(int(total_features * 0.10), 1) - 1
        top1_mass = float(cum_mass[top1_idx].item()) * 100.0
        top5_mass = float(cum_mass[top5_idx].item()) * 100.0
        top10_mass = float(cum_mass[top10_idx].item()) * 100.0

        sorted_asc = torch.sort(mean_mag_per_feature)[0]
        n_feat = total_features
        idx_weights = torch.arange(1, n_feat + 1, dtype=torch.float64)
        gini = float(
            (
                (2.0 * torch.sum(idx_weights * sorted_asc))
                / (n_feat * torch.sum(sorted_asc))
            )
            - ((n_feat + 1.0) / n_feat)
        )
    else:
        top1_mass = top5_mass = top10_mass = 0.0
        gini = 0.0

    rank_decay = (rank_mags_sum / n).cpu().tolist()

    if len(active_mags) > 0:
        max_mag = float(active_mags[0].item())
        p50 = float(torch.quantile(active_mags, 0.50).item())
        p90 = float(torch.quantile(active_mags, 0.90).item())
        p99 = float(torch.quantile(active_mags, 0.99).item())
        mean_active = float(active_mags.mean().item())
    else:
        max_mag = p50 = p90 = p99 = mean_active = 0.0

    top_10 = []
    for i in range(min(10, num_active)):
        feat_id = int(sorted_indices[i].item())
        mag = float(sorted_mags[i].item())
        cnt = int(feature_act_count[feat_id].item())
        top_10.append(
            {
                "feature_id": feat_id,
                "mean_magnitude": mag,
                "firing_rate": cnt / n,
            }
        )

    n_sample_points = min(200, total_features)
    sample_indices = np.unique(
        np.round(np.geomspace(1, total_features, n_sample_points)).astype(int) - 1
    )
    sampled_curve = [
        {"rank": int(idx + 1), "magnitude": float(sorted_mags[idx].item())}
        for idx in sample_indices
    ]

    return {
        "max_magnitude": max_mag,
        "mean_active_magnitude": mean_active,
        "median_active_magnitude": p50,
        "p90_magnitude": p90,
        "p99_magnitude": p99,
        "top1_pct_mass": top1_mass,
        "top5_pct_mass": top5_mass,
        "top10_pct_mass": top10_mass,
        "gini_coefficient": gini,
        "active_features_count": num_active,
        "dead_features_count": total_features - num_active,
        "rank_decay": rank_decay,
        "top_10_features": top_10,
        "sorted_curve_sampled": sampled_curve,
        "_sorted_mags": sorted_mags.cpu().numpy(),
    }


def load_documents_from_parquet(parquet_file: Path, n_samples: int) -> List[str]:
    """Loads up to n_samples document texts from a local parquet file."""
    import pyarrow.parquet as pq

    logger.info(
        f"Loading up to {n_samples} documents from local parquet: {parquet_file}"
    )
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


def load_evaluation_documents(dataset_source: str, n_samples: int) -> List[str]:
    """Loads document texts from a local file, local dir, Hugging Face Hub, or Datamaestro."""
    p = Path(dataset_source).expanduser()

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
                    t = (
                        d.get("text")
                        or d.get("document")
                        or d.get("passage")
                        or d.get("title")
                    )
                    if t:
                        texts.append(str(t).strip())
                else:
                    texts.append(line)
                if len(texts) >= n_samples:
                    break
        return texts

    # 2. Direct local directory containing parquets
    if p.is_dir():
        parquets = list(p.glob("**/corpus*.parquet")) or list(p.glob("**/*.parquet"))
        if parquets:
            best = next(
                (f for f in parquets if "corpus" in f.name.lower()), parquets[0]
            )
            return load_documents_from_parquet(best, n_samples)
        raise FileNotFoundError(f"No parquet files found in directory '{p}'")

    # 3. Datamaestro dataset (if prefix matches datamaestro identifiers)
    if dataset_source.startswith("cross_encoder.") or dataset_source.startswith(
        "irds."
    ):
        from MICE.sae.data import stream_document_texts

        logger.info(
            f"Streaming {n_samples} documents from Datamaestro collection '{dataset_source}'..."
        )
        texts = list(
            stream_document_texts(dataset_source=dataset_source, limit=n_samples)
        )
        if texts:
            return texts

    # 4. Hugging Face repo ID
    from huggingface_hub import hf_hub_download, snapshot_download

    logger.info(
        f"Resolving evaluation dataset repo '{dataset_source}' (local_files_only={is_local_files_only()})..."
    )
    for filename in ["corpus.parquet", "data/corpus.parquet", "corpus/corpus.parquet"]:
        try:
            parquet_path = hf_hub_download(
                repo_id=dataset_source,
                filename=filename,
                repo_type="dataset",
                local_files_only=is_local_files_only(),
            )
            return load_documents_from_parquet(Path(parquet_path), n_samples)
        except Exception:
            continue

    try:
        snapshot_dir = Path(
            snapshot_download(
                repo_id=dataset_source,
                repo_type="dataset",
                local_files_only=is_local_files_only(),
            )
        )
        parquets = list(snapshot_dir.glob("**/corpus*.parquet")) or list(
            snapshot_dir.glob("**/*.parquet")
        )
        if parquets:
            best = next(
                (f for f in parquets if "corpus" in f.name.lower()), parquets[0]
            )
            return load_documents_from_parquet(best, n_samples)
    except Exception as e:
        logger.debug(f"HF snapshot download failed for '{dataset_source}': {e}")

    raise FileNotFoundError(
        f"No document data found for dataset source '{dataset_source}'"
    )


def resolve_sae_weights_file(
    sae_path_str: Union[str, Path],
) -> Tuple[Path, Dict[str, Any]]:
    """Resolves sae.safetensors and extracts dictionary metadata (features, d_model, default_k)."""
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
            all_safe = list(p.glob("**/*.safetensors"))
            if all_safe:
                found = all_safe[0]
            else:
                raise FileNotFoundError(f"No safetensors found in directory '{p}'")
        sae_file = found
        search_dirs = [p, p / "final", p.parent]
    else:
        raise FileNotFoundError(f"SAE path does not exist: '{p}'")

    metadata: Dict[str, Any] = {}
    for d in search_dirs:
        for fname in ["config.json", "params.json"]:
            pj = d / fname
            if pj.is_file():
                try:
                    with open(pj, "r", encoding="utf-8") as f:
                        cfg_data = json.load(f)
                        metadata["config"] = cfg_data
                        if "features" in cfg_data:
                            metadata["features"] = cfg_data["features"]
                        if "k" in cfg_data:
                            metadata["sae_k"] = cfg_data["k"]
                        if "binary" in cfg_data:
                            metadata["binary"] = cfg_data["binary"]
                        if "d_model" in cfg_data:
                            metadata["d_model"] = cfg_data["d_model"]
                        if "recipe" in cfg_data:
                            r = cfg_data["recipe"]
                            metadata["load_from_experiment"] = r.get(
                                "load_from_experiment"
                            ) or r.get("model_source")
                            metadata["model_source"] = metadata["load_from_experiment"]
                            metadata["sae_k"] = r.get("sae", {}).get(
                                "k", metadata.get("sae_k")
                            )
                        break
                except Exception as e:
                    logger.debug(f"Could not parse {pj}: {e}")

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

    return sae_file, metadata


def determine_default_n_ctx(model_name: str) -> int:
    """Infers contextualization layer count based on model architecture naming conventions."""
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
    n_ctx: Optional[int] = None,
    n_inter: int = 4,
    model_loader: Optional[ModuleLoader] = None,
    device: Optional[torch.device] = None,
) -> Tuple[torch.nn.Module, Any]:
    """Loads MICE model, grafts trained SAE weights into its bottleneck, and freezes parameters."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = sae_metadata.get("features", 32768)
    d_model = sae_metadata.get("d_model", 768)
    default_k = sae_metadata.get("sae_k", 32)
    with safetensors.torch.safe_open(str(sae_file), framework="pt") as f:
        keys = set(f.keys())

    is_binary = bool(
        sae_metadata.get("binary", False)
        or "head.log_tau" in keys
        or "log_tau" in keys
    )

    if n_ctx is None:
        n_ctx = determine_default_n_ctx(mice_source)

    from training_utils import (
        find_candidate_experiment_dirs,
        resolve_trained_model_loader,
    )

    if model_loader is not None:
        loader = model_loader
    elif (
        bool(find_candidate_experiment_dirs(mice_source)) or Path(mice_source).is_dir()
    ):
        loader = resolve_trained_model_loader(mice_source)
    else:
        loader = None

    if loader is not None:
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
            sae_config=SaeConfig.C(features=features, k=default_k, binary=is_binary),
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
        tokenizer = getattr(scorer.tokenizer, "tokenizer", scorer.tokenizer)

    is_binary = is_binary or (getattr(model.config, "doc_sae_binary", False) is True)

    # Attach (or rebuild if binary mode mismatches) SAE document bottleneck
    needs_attach = getattr(model, "bottleneck", None) is None or (
        isinstance(model.bottleneck, BaseSAEDocumentBottleneck)
        and model.bottleneck.binary != is_binary
    )
    if needs_attach:
        if is_binary:
            logger.info(
                f"Attaching BinaryTopKSAEDocumentBottleneck (features={features}, d_model={d_model}, k={default_k})..."
            )
            bottleneck: BaseSAEDocumentBottleneck = BinaryTopKSAEDocumentBottleneck(
                in_features=d_model,
                num_features=features,
                k=default_k,
                out_features=d_model,
                backend="native",
                tau_init=getattr(model.config, "doc_sae_tau_init", 3.0),
                tau_max=getattr(model.config, "doc_sae_tau_max", 5.0),
            )
            norm_recon = True
        else:
            norm_recon = getattr(
                model.config, "doc_sae_normalize_reconstruction", False
            )
            logger.info(
                f"Attaching SparseTopKSAEDocumentBottleneck (features={features}, d_model={d_model}, k={default_k}, normalize_reconstruction={norm_recon})..."
            )
            bottleneck = SparseTopKSAEDocumentBottleneck(
                in_features=d_model,
                num_features=features,
                k=default_k,
                out_features=d_model,
                use_pre_bias=True,
                backend="native",
                normalize_reconstruction=norm_recon,
            )
        try:
            ref_param = next(model.parameters())
            bottleneck = bottleneck.to(device=ref_param.device, dtype=ref_param.dtype)
        except StopIteration:
            pass
        model.bottleneck = bottleneck
        model.config.doc_sae_features = features
        model.config.doc_sae_k = default_k
        model.config.doc_sae_use_pre_bias = not is_binary
        model.config.doc_sae_normalize_reconstruction = norm_recon
        model.config.doc_sae_binary = is_binary
        model.config.bottleneck_type = "sae"
    elif is_binary:
        model.config.doc_sae_use_pre_bias = False
        model.config.doc_sae_normalize_reconstruction = True
        model.config.doc_sae_binary = True
        model.config.bottleneck_type = "sae"

    # Graft trained SAE weights
    logger.info(
        f"Grafting trained SAE weights from {sae_file} into model.bottleneck..."
    )
    with safetensors.torch.safe_open(str(sae_file), framework="pt") as f:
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
            if is_binary:
                w_enc_t = F.normalize(w_enc_t.float(), p=2, dim=-1, eps=1e-8).to(
                    w_enc_t.dtype
                )
            model.bottleneck.compress.W_enc.weight.data.copy_(w_enc_t)

        b_enc = get_t("b_enc")
        if b_enc is not None:
            model.bottleneck.compress.W_enc.bias.data.copy_(b_enc)

        log_tau = get_t("log_tau")
        if log_tau is not None and isinstance(
            model.bottleneck, BinaryTopKSAEDocumentBottleneck
        ):
            model.bottleneck.compress.log_tau.data.copy_(log_tau.reshape(()))
            logger.info(
                "Loaded log_tau=%.4f (tau=%.4f) into BinaryTopKSAEEncoder.",
                float(model.bottleneck.compress.log_tau.item()),
                float(model.bottleneck.compress.log_tau.exp().item()),
            )

        b_dec = get_t("b_dec")
        if b_dec is not None:
            if is_binary:
                logger.debug(
                    "Ignoring b_dec from checkpoint in binary SAE mode."
                )
            else:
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

    for p_t in model.parameters():
        p_t.requires_grad = False
    model.to(device)
    model.eval()
    return model, tokenizer


def build_slideon_model(slideon_path: str, device: torch.device):
    """Loads SlideOn-SAE (22 ModernBERT layers) reference model."""
    logger.info(
        f"Loading SlideOn model from '{slideon_path}' (local_files_only={is_local_files_only()})..."
    )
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
    """Evaluates SlideOn-SAE (22 layers) across k_values."""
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

    total_features = b_enc.size(0)
    k_stats = {
        k: {
            "sum_sq_err": 0.0,
            "sum_cos_sim": 0.0,
            "sum_var_target": 0.0,
            "n_tokens": 0,
            "feature_act_sum": torch.zeros(
                total_features, dtype=torch.float64, device=device
            ),
            "feature_act_count": torch.zeros(
                total_features, dtype=torch.int64, device=device
            ),
            "rank_mags_sum": torch.zeros(k, dtype=torch.float64, device=device),
        }
        for k in k_values
    }

    for batch in tqdm(batches, desc="Evaluating SlideOn"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        mask = attention_mask.bool()

        out = slideon_model.backbone(input_ids=input_ids, attention_mask=attention_mask)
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
                top_vals, top_idx = torch.topk(pre_acts, k=k, dim=-1, sorted=True)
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

                active_mask = top_vals > 0
                if active_mask.any():
                    k_stats[k]["feature_act_sum"].scatter_add_(
                        0,
                        top_idx[active_mask],
                        top_vals[active_mask].to(torch.float64),
                    )
                    k_stats[k]["feature_act_count"].scatter_add_(
                        0,
                        top_idx[active_mask],
                        torch.ones_like(top_idx[active_mask], dtype=torch.int64),
                    )
                k_stats[k]["rank_mags_sum"] += top_vals.sum(dim=0).to(torch.float64)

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
        act_dist = compute_activation_distribution_stats(
            feature_act_sum=k_stats[k]["feature_act_sum"],
            feature_act_count=k_stats[k]["feature_act_count"],
            rank_mags_sum=k_stats[k]["rank_mags_sum"],
            n_tokens=n,
            total_features=total_features,
        )
        results[k] = {
            "mse": float(mse),
            "cos_sim": float(cos_mean),
            "fvu": float(fvu),
            "r2": float(r2),
            "total_tokens": int(n),
            "activation_distribution": act_dist,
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
    """Evaluates MICE V2 model with grafted SAE bottleneck across k_values."""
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
            "feature_act_sum": torch.zeros(
                total_features, dtype=torch.float64, device=device
            ),
            "feature_act_count": torch.zeros(
                total_features, dtype=torch.int64, device=device
            ),
            "rank_mags_sum": torch.zeros(k, dtype=torch.float64, device=device),
        }
        for k in k_values
    }

    for batch in tqdm(batches, desc="Evaluating MICE-SAE"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        # Extract uncompressed target representations by temporarily bypassing bottleneck
        saved_bottleneck = mice_model.bottleneck
        mice_model.bottleneck = None
        target_hidden, doc_mask = mice_model.encode_documents(
            input_ids, doc_mask=attention_mask
        )
        mice_model.bottleneck = saved_bottleneck

        mask = doc_mask.bool() if doc_mask is not None else attention_mask.bool()
        tokens = target_hidden[mask]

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

                l0 = (top_mags > 0).float().sum(dim=-1).sum().item()

                sorted_mags, _ = torch.sort(top_mags, descending=True, dim=-1)
                cum_mags = torch.cumsum(sorted_mags, dim=-1)
                total_mags = cum_mags[:, -1:] + 1e-10
                ratio = cum_mags / total_mags

                k90 = (
                    torch.clamp((ratio < 0.90).sum(dim=-1) + 1, max=k)
                    .float()
                    .sum()
                    .item()
                )
                k95 = (
                    torch.clamp((ratio < 0.95).sum(dim=-1) + 1, max=k)
                    .float()
                    .sum()
                    .item()
                )

                active_idx = top_indices[top_mags > 0].detach().cpu().tolist()
                k_stats[k]["active_features"].update(active_idx)

                active_mask = top_mags > 0
                if active_mask.any():
                    k_stats[k]["feature_act_sum"].scatter_add_(
                        0,
                        top_indices[active_mask],
                        top_mags[active_mask].to(torch.float64),
                    )
                    k_stats[k]["feature_act_count"].scatter_add_(
                        0,
                        top_indices[active_mask],
                        torch.ones_like(top_indices[active_mask], dtype=torch.int64),
                    )
                k_stats[k]["rank_mags_sum"] += sorted_mags.sum(dim=0).to(torch.float64)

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

        act_dist = compute_activation_distribution_stats(
            feature_act_sum=k_stats[k]["feature_act_sum"],
            feature_act_count=k_stats[k]["feature_act_count"],
            rank_mags_sum=k_stats[k]["rank_mags_sum"],
            n_tokens=n,
            total_features=total_features,
        )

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
            "activation_distribution": act_dist,
        }

    return results


def plot_reconstruction_results(
    k_values: List[int],
    mice_res: Dict[int, Dict[str, float]],
    slideon_res: Optional[Dict[int, Dict[str, float]]],
    output_dir: Path,
    artifact_dir: Optional[Path] = None,
):
    """Generates comparison curves between MICE V2 + SAE and SlideOn on the SAME figure."""
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Generating evaluation plots in {output_dir}...")

    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )

    colors = {
        "mice": "#ff7f0e",
        "slideon": "#1f77b4",
        "k90": "#2ca02c",
        "k95": "#d62728",
    }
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
    ax.set_ylabel(
        "Reconstruction MSE (Lower is Better)", fontsize=12, fontweight="bold"
    )
    ax.set_title(
        "MICE V2 SAE Reconstruction MSE vs. Top-$k$",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    p1 = output_dir / "reconstruction_mse_vs_k.png"
    fig.savefig(p1, bbox_inches="tight", pad_inches=0.12)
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
    ax.set_ylabel(
        "Cosine Similarity (Higher is Better)", fontsize=12, fontweight="bold"
    )
    ax.set_title(
        "Reconstruction Cosine Similarity vs. Top-$k$",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    p2 = output_dir / "cosine_similarity_vs_k.png"
    fig.savefig(p2, bbox_inches="tight", pad_inches=0.12)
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
    ax.set_title(
        "SAE Activation Concentration ($k_{90}$ and $k_{95}$)",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    p3 = output_dir / "effective_sparsity_vs_k.png"
    fig.savefig(p3, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    # --- Plot 4: Combined Multi-Panel Figure ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=150)

    # (a) MSE
    axes[0].plot(
        k_values,
        m_mse,
        marker="s",
        color=colors["mice"],
        linewidth=2.0,
        label="MICE-SAE",
    )
    if slideon_res:
        axes[0].plot(
            k_values,
            s_mse,
            marker="o",
            color=colors["slideon"],
            linewidth=2.0,
            linestyle="--",
            label="SlideOn (22L)",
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
        m_cos,
        marker="s",
        color=colors["mice"],
        linewidth=2.0,
        label="MICE-SAE",
    )
    if slideon_res:
        axes[1].plot(
            k_values,
            s_cos,
            marker="o",
            color=colors["slideon"],
            linewidth=2.0,
            linestyle="--",
            label="SlideOn (22L)",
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
        k_values,
        m_fvu_pct,
        marker="^",
        color="#2ca02c",
        linewidth=2.0,
        label="MICE-SAE FVU",
    )
    if slideon_res:
        s_fvu_pct = [slideon_res[k]["fvu"] * 100.0 for k in k_values]
        axes[2].plot(
            k_values,
            s_fvu_pct,
            marker="o",
            color=colors["slideon"],
            linewidth=2.0,
            linestyle="--",
            label="SlideOn FVU",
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
    fig.savefig(p4, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    if artifact_dir:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        for p in [p1, p2, p3, p4]:
            shutil.copy(p, artifact_dir / p.name)

    logger.info("Plots successfully generated and saved.")


def plot_activation_distribution(
    k_values: List[int],
    mice_res: Dict[int, Dict[str, Any]],
    slideon_res: Optional[Dict[int, Dict[str, Any]]],
    output_dir: Path,
    artifact_dir: Optional[Path] = None,
):
    """Generates distribution plots of activations sorted by feature magnitude and intra-token rank."""
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Generating activation distribution plots in {output_dir}...")

    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )

    colors = {
        "mice": "#ff7f0e",
        "slideon": "#1f77b4",
    }

    ref_k = 32 if 32 in mice_res else max(k_values)
    m_dist = mice_res.get(ref_k, {}).get("activation_distribution", {})
    s_dist = (
        slideon_res.get(ref_k, {}).get("activation_distribution", {})
        if slideon_res
        else {}
    )

    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=150)

    # (a) Feature Magnitude vs Feature Rank (Log-Log)
    ax_rank = axes[0, 0]
    if "_sorted_mags" in m_dist:
        m_mags = m_dist["_sorted_mags"]
        ranks = np.arange(1, len(m_mags) + 1)
        pos_mask = m_mags > 0
        if pos_mask.any():
            ax_rank.plot(
                ranks[pos_mask],
                m_mags[pos_mask],
                color=colors["mice"],
                linewidth=2.2,
                label=f"MICE-SAE (k={ref_k})",
            )
    if s_dist and "_sorted_mags" in s_dist:
        s_mags = s_dist["_sorted_mags"]
        ranks_s = np.arange(1, len(s_mags) + 1)
        pos_mask_s = s_mags > 0
        if pos_mask_s.any():
            ax_rank.plot(
                ranks_s[pos_mask_s],
                s_mags[pos_mask_s],
                color=colors["slideon"],
                linewidth=2.0,
                linestyle="--",
                label=f"SlideOn (k={ref_k})",
            )
    ax_rank.set_xscale("log")
    ax_rank.set_yscale("log")
    ax_rank.set_xlabel(
        "Feature Rank (Sorted by Magnitude)", fontsize=11, fontweight="bold"
    )
    ax_rank.set_ylabel("Mean Activation Magnitude", fontsize=11, fontweight="bold")
    ax_rank.set_title(
        "(a) Feature Activation Magnitude by Rank (Log-Log)",
        fontsize=12,
        fontweight="bold",
    )
    ax_rank.legend(frameon=True, fontsize=10)

    # (b) Cumulative Activation Mass (Lorenz Curve)
    ax_lorenz = axes[0, 1]
    if "_sorted_mags" in m_dist:
        m_mags = m_dist["_sorted_mags"]
        total_m = m_mags.sum()
        if total_m > 0:
            cum_m = np.cumsum(m_mags) / total_m * 100.0
            pct_feat = (np.arange(1, len(m_mags) + 1) / len(m_mags)) * 100.0
            ax_lorenz.plot(
                pct_feat,
                cum_m,
                color=colors["mice"],
                linewidth=2.2,
                label=f"MICE-SAE (Gini={m_dist.get('gini_coefficient', 0.0):.2f})",
            )
    if s_dist and "_sorted_mags" in s_dist:
        s_mags = s_dist["_sorted_mags"]
        total_s = s_mags.sum()
        if total_s > 0:
            cum_s = np.cumsum(s_mags) / total_s * 100.0
            pct_feat_s = (np.arange(1, len(s_mags) + 1) / len(s_mags)) * 100.0
            ax_lorenz.plot(
                pct_feat_s,
                cum_s,
                color=colors["slideon"],
                linewidth=2.0,
                linestyle="--",
                label=f"SlideOn (Gini={s_dist.get('gini_coefficient', 0.0):.2f})",
            )
    ax_lorenz.plot(
        [0, 100],
        [0, 100],
        color="gray",
        linestyle=":",
        alpha=0.7,
        label="Equal Distribution",
    )
    ax_lorenz.set_xlim(0, 100)
    ax_lorenz.set_ylim(0, 100)
    ax_lorenz.set_xlabel("% of Dictionary Features", fontsize=11, fontweight="bold")
    ax_lorenz.set_ylabel(
        "Cumulative Activation Mass (%)", fontsize=11, fontweight="bold"
    )
    ax_lorenz.set_title(
        "(b) Cumulative Activation Energy Concentration",
        fontsize=12,
        fontweight="bold",
    )
    ax_lorenz.legend(frameon=True, fontsize=10)

    # (c) Head of Distribution (Top 200 Features, Linear Scale)
    ax_head = axes[1, 0]
    n_head = 200
    if "_sorted_mags" in m_dist:
        m_mags = m_dist["_sorted_mags"][:n_head]
        ax_head.plot(
            np.arange(1, len(m_mags) + 1),
            m_mags,
            color=colors["mice"],
            linewidth=2.2,
            label="MICE-SAE",
        )
    if s_dist and "_sorted_mags" in s_dist:
        s_mags = s_dist["_sorted_mags"][:n_head]
        ax_head.plot(
            np.arange(1, len(s_mags) + 1),
            s_mags,
            color=colors["slideon"],
            linewidth=2.0,
            linestyle="--",
            label="SlideOn",
        )
    ax_head.set_xlabel(f"Top {n_head} Feature Rank", fontsize=11, fontweight="bold")
    ax_head.set_ylabel("Mean Activation Magnitude", fontsize=11, fontweight="bold")
    ax_head.set_title(
        f"(c) Most Active Features (Top {n_head})", fontsize=12, fontweight="bold"
    )
    ax_head.legend(frameon=True, fontsize=10)

    # (d) Intra-Token Activation Decay by Rank (1 .. k)
    ax_decay = axes[1, 1]
    palette_k = ["#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#1f77b4", "#8c564b"]
    for idx_k, k in enumerate([val for val in [4, 8, 16, 32, 64] if val in mice_res]):
        k_dist = mice_res[k].get("activation_distribution", {})
        if "rank_decay" in k_dist:
            decay = k_dist["rank_decay"]
            ax_decay.plot(
                np.arange(1, len(decay) + 1),
                decay,
                marker="o",
                markersize=4,
                color=palette_k[idx_k % len(palette_k)],
                linewidth=1.8,
                label=f"MICE k={k}",
            )
    if s_dist and "rank_decay" in s_dist:
        s_decay = s_dist["rank_decay"]
        ax_decay.plot(
            np.arange(1, len(s_decay) + 1),
            s_decay,
            marker="s",
            markersize=4,
            color="#1f77b4",
            linewidth=2.0,
            linestyle="--",
            label=f"SlideOn k={ref_k}",
        )
    ax_decay.set_xlabel(
        "Latent Rank within Token ($1 \\dots k$)", fontsize=11, fontweight="bold"
    )
    ax_decay.set_ylabel("Mean Activation Magnitude", fontsize=11, fontweight="bold")
    ax_decay.set_title(
        "(d) Intra-Token Activation Magnitude Decay",
        fontsize=12,
        fontweight="bold",
    )
    ax_decay.legend(frameon=True, fontsize=10)

    fig.tight_layout()
    p_act = output_dir / "activation_magnitude_distribution.png"
    fig.savefig(p_act, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    if artifact_dir:
        shutil.copy(p_act, artifact_dir / p_act.name)

    logger.info("Activation distribution plots successfully generated and saved.")


def format_and_save_summary_tables(
    k_values: List[int],
    mice_res: Dict[int, Dict[str, Any]],
    slideon_res: Optional[Dict[int, Dict[str, Any]]],
    output_dir: Path,
) -> Tuple[List[Dict[str, Any]], str]:
    """Formats ASCII summary table and saves results.json and results.md."""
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
                f"{k:>5} | {m['mse']:>10.5f} {m['cos_sim']:>7.4f} {m['fvu'] * 100:>7.2f}% {m['r2'] * 100:>7.2f}% "
                f"{m['k90']:>5.1f} {m['k95']:>5.1f} | "
                f"{s['mse']:>11.5f} {s['cos_sim']:>7.4f} {s['fvu'] * 100:>7.2f}% | {ratio:>8.2f}x"
            )
            table_data.append(
                {
                    **m,
                    "k": k,
                    "slideon_mse": s["mse"],
                    "slideon_cos_sim": s["cos_sim"],
                    "slideon_fvu": s["fvu"],
                    "mse_ratio": ratio,
                }
            )
        else:
            active_str = f"{m['active_features']} ({m['active_feature_pct']:.1f}%)"
            row = (
                f"{k:>5} | {m['mse']:>10.5f} {m['cos_sim']:>8.4f} {m['fvu'] * 100:>7.2f}% {m['r2'] * 100:>7.2f}% | "
                f"{m['mean_l0']:>6.1f} {m['k90']:>6.1f} {m['k95']:>6.1f} | {active_str:>16}"
            )
            table_data.append({**m, "k": k})

        lines.append(row)

    lines.append(sep)
    output_text = "\n".join(lines)
    print("\n" + output_text + "\n")

    # Clean private fields like _sorted_mags before saving results.json
    cleaned_table_data = clean_results_for_json(table_data)
    with open(output_dir / "results.json", "w") as f:
        json.dump(cleaned_table_data, f, indent=2)

    # Reference k for activation distribution summary table
    ref_k = 32 if 32 in mice_res else max(k_values)
    m_dist = mice_res.get(ref_k, {}).get("activation_distribution", {})
    s_dist = (
        slideon_res.get(ref_k, {}).get("activation_distribution", {})
        if slideon_res
        else {}
    )

    with open(output_dir / "results.md", "w") as f:
        f.write("# MICE V2 SAE Reconstruction Quality Benchmark\n\n")
        f.write("```text\n" + output_text + "\n```\n\n")

        # Activation distribution table
        if m_dist:
            f.write("## Feature Activation Magnitude Distribution\n\n")
            f.write(
                f"Distribution of all activations sorted by feature magnitude (evaluated at k={ref_k}):\n\n"
            )
            f.write(
                "| Metric | MICE-SAE | SlideOn | Description |\n"
                "| :--- | :---: | :---: | :--- |\n"
            )
            s_max = f"{s_dist.get('max_magnitude', 0.0):.4f}" if s_dist else "-"
            s_med = (
                f"{s_dist.get('median_active_magnitude', 0.0):.4f}" if s_dist else "-"
            )
            s_gini = f"{s_dist.get('gini_coefficient', 0.0):.2f}" if s_dist else "-"
            s_top1 = f"{s_dist.get('top1_pct_mass', 0.0):.1f}%" if s_dist else "-"
            s_top5 = f"{s_dist.get('top5_pct_mass', 0.0):.1f}%" if s_dist else "-"
            s_top10 = f"{s_dist.get('top10_pct_mass', 0.0):.1f}%" if s_dist else "-"
            s_act_dead = (
                f"{s_dist.get('active_features_count', 0)} / {s_dist.get('dead_features_count', 0)}"
                if s_dist
                else "-"
            )

            f.write(
                f"| **Max Feature Magnitude** | {m_dist.get('max_magnitude', 0.0):.4f} | {s_max} | Peak average magnitude of top feature |\n"
            )
            f.write(
                f"| **Median Active Magnitude** | {m_dist.get('median_active_magnitude', 0.0):.4f} | {s_med} | Median magnitude among active features |\n"
            )
            f.write(
                f"| **Gini Concentration** | {m_dist.get('gini_coefficient', 0.0):.2f} | {s_gini} | 0 = perfectly uniform, 1 = concentrated in single feature |\n"
            )
            f.write(
                f"| **Top 1% Features Mass** | {m_dist.get('top1_pct_mass', 0.0):.1f}% | {s_top1} | Share of activation energy in top 1% features |\n"
            )
            f.write(
                f"| **Top 5% Features Mass** | {m_dist.get('top5_pct_mass', 0.0):.1f}% | {s_top5} | Share of activation energy in top 5% features |\n"
            )
            f.write(
                f"| **Top 10% Features Mass** | {m_dist.get('top10_pct_mass', 0.0):.1f}% | {s_top10} | Share of activation energy in top 10% features |\n"
            )
            f.write(
                f"| **Active / Dead Features** | {m_dist.get('active_features_count', 0)} / {m_dist.get('dead_features_count', 0)} | {s_act_dead} | Total fired vs dead features |\n\n"
            )

            # Top 10 features list
            top_10 = m_dist.get("top_10_features", [])
            if top_10:
                f.write("#### Top-10 Most Active Features (MICE-SAE):\n\n")
                f.write("| Rank | Feature ID | Mean Magnitude | Firing Rate (%) |\n")
                f.write("| :---: | :---: | :---: | :---: |\n")
                for rank_idx, feat in enumerate(top_10, 1):
                    f.write(
                        f"| {rank_idx} | `{feat['feature_id']}` | {feat['mean_magnitude']:.5f} | {feat['firing_rate'] * 100.0:.2f}% |\n"
                    )
                f.write("\n")

            f.write(
                "![Activation Magnitude Distribution](activation_magnitude_distribution.png)\n\n"
            )

        f.write("### Metric Definitions:\n")
        f.write(
            "- **MSE**: Mean Squared Error between uncompressed token representation and reconstructed vector.\n"
        )
        f.write(
            "- **CosSim**: Mean Cosine Similarity between uncompressed token representation and reconstructed vector.\n"
        )
        f.write(
            "- **FVU (%)**: Fraction of Variance Unexplained `Var(x - recon) / Var(x)`. Lower is better (0% = perfect).\n"
        )
        f.write(
            "- **R^2 (%)**: Reconstruction coefficient of determination `100% * (1 - FVU)`. Higher is better.\n"
        )
        f.write(
            "- **k90 / k95**: Average number of latents accounting for 90% and 95% of total activated mass.\n"
        )
        f.write(
            "- **Active Features**: Number of unique dictionary latents activated across all evaluation tokens.\n"
        )

    return table_data, output_text


class EvaluateSAEReconstruction(Task):
    """Evaluates representation reconstruction quality of a trained MICE + SAE model against SlideOn."""

    train_task: Param[TrainSAE]
    """Trained TrainSAE task providing weights_path."""

    recipe: Param[SAERecipeTaskConfig]
    """Training recipe containing load_from_experiment and architecture settings."""

    dataset: Param[str] = field(
        default="lightonai/arguana-decontaminated", ignore_default=True
    )
    """Evaluation dataset source (HF repo ID, local parquet/jsonl, or Datamaestro collection)."""

    slideon_path: Param[Optional[str]] = field(
        default="lightonai/SlideOn-SAE", ignore_default=True
    )
    """Hugging Face repo ID or local path to SlideOn-SAE reference model."""

    n_samples: Param[int] = field(default=100, ignore_default=True)
    """Number of document samples to evaluate (default: 100)."""

    k_values: Param[list[int]] = field(
        default_factory=lambda: [2, 4, 8, 16, 32, 64, 128], ignore_default=True
    )
    """Target Top-k active features to test."""

    batch_size: Param[int] = field(default=16, ignore_default=True)
    """Batch size for document inference."""

    max_length: Param[int] = field(default=256, ignore_default=True)
    """Max sequence length for document tokenization."""

    token_chunk_size: Param[int] = field(default=256, ignore_default=True)
    """Token chunk size for projection to cap peak memory."""

    fabric_config: Meta[FabricConfiguration] = field(
        default_factory=FabricConfiguration.C
    )
    """Fabric configuration for device management."""

    output_dir: Meta[Path] = field(default_factory=PathGenerator("eval_reconstruction"))
    """Task directory to store plots and results."""

    results_dir: Meta[Optional[Path]] = None
    """Optional path in experiment resultspath to copy plots and summary tables."""

    logpath: Meta[Path] = field(default_factory=PathGenerator("runs_eval"))
    """Directory to store TensorBoard evaluation logs."""

    def execute(self) -> None:
        devices_cfg = getattr(self.fabric_config, "devices", None)
        strategy_cfg = getattr(self.fabric_config, "strategy", None)
        is_ddp = isinstance(strategy_cfg, str) and "ddp" in strategy_cfg.lower()

        num_devices = 1
        if isinstance(devices_cfg, (list, tuple)):
            num_devices = len(devices_cfg)
        elif isinstance(devices_cfg, int):
            num_devices = devices_cfg
        elif isinstance(devices_cfg, str) and devices_cfg.isdigit():
            num_devices = int(devices_cfg)
        elif devices_cfg == "auto" and torch.cuda.is_available():
            num_devices = torch.cuda.device_count()

        if num_devices > 1 or is_ddp:
            import lightning as L

            fabric = L.Fabric(
                accelerator=self.fabric_config.accelerator,
                devices=1,
                strategy="auto",
                num_nodes=1,
                precision=self.fabric_config.precision,
            )
        else:
            fabric = self.fabric_config.get_fabric()

        fabric.launch()
        device = fabric.device

        # 1. Resolve SAE weights file from train_task
        weights_path = getattr(self.train_task, "weights_path", None)
        if weights_path is None or not Path(weights_path).exists():
            out_d = getattr(self.train_task, "output_dir", None)
            if out_d:
                weights_path = Path(out_d) / "final" / "sae.safetensors"

        sae_file, sae_meta = resolve_sae_weights_file(weights_path)

        # 2. Load MICE model and graft trained SAE into its bottleneck
        mice_model, tokenizer = load_mice_model_with_sae(
            mice_source=self.recipe.load_from_experiment,
            sae_file=sae_file,
            sae_metadata=sae_meta,
            model_loader=self.recipe.model_loader,
            device=device,
        )

        # 3. Load SlideOn reference model if requested
        slideon_model = None
        if self.slideon_path:
            try:
                slideon_model = build_slideon_model(self.slideon_path, device)
            except Exception as e:
                logger.warning(
                    f"Could not load SlideOn reference model from '{self.slideon_path}': {e}. "
                    "Proceeding with MICE-SAE evaluation alone."
                )

        # 4. Load evaluation documents
        documents = load_evaluation_documents(self.dataset, self.n_samples)
        if not documents:
            raise ValueError(
                f"No documents loaded from evaluation dataset '{self.dataset}'"
            )

        # 5. Tokenize into batches
        batches = []
        for i in range(0, len(documents), self.batch_size):
            chunk = documents[i : i + self.batch_size]
            encoded = tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            batches.append(encoded)

        # 6. Evaluate SlideOn reference
        slideon_results = None
        if slideon_model is not None:
            slideon_results = evaluate_reconstruction_slideon(
                slideon_model,
                batches,
                self.k_values,
                device,
                token_chunk_size=self.token_chunk_size,
            )
            del slideon_model
            clear_memory(device)

        # 7. Evaluate MICE + SAE
        mice_results = evaluate_reconstruction_mice_sae(
            mice_model,
            batches,
            self.k_values,
            device,
            token_chunk_size=self.token_chunk_size,
        )
        del mice_model
        clear_memory(device)

        # 8. Plot and save summary
        self.output_dir.mkdir(parents=True, exist_ok=True)
        format_and_save_summary_tables(
            self.k_values, mice_results, slideon_results, self.output_dir
        )
        plot_reconstruction_results(
            self.k_values, mice_results, slideon_results, self.output_dir
        )
        plot_activation_distribution(
            self.k_values, mice_results, slideon_results, self.output_dir
        )

        # 9. Copy to results_dir (in xp.resultspath) if provided
        if self.results_dir:
            res_dir = Path(self.results_dir)
            res_dir.mkdir(parents=True, exist_ok=True)
            for f in self.output_dir.iterdir():
                if f.is_file() and (f.suffix in [".png", ".json", ".md"]):
                    shutil.copy(f, res_dir / f.name)
            logger.info(
                f"Evaluation plots and results successfully copied to {res_dir}"
            )

        # 10. Log scalars to TensorBoard
        self.logpath.mkdir(parents=True, exist_ok=True)
        try:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(self.logpath)
            for k in self.k_values:
                m = mice_results[k]
                writer.add_scalar(f"eval/mse_k{k}", m["mse"], 0)
                writer.add_scalar(f"eval/cossim_k{k}", m["cos_sim"], 0)
                writer.add_scalar(f"eval/fvu_k{k}", m["fvu"], 0)
                writer.add_scalar(f"eval/r2_k{k}", m["r2"], 0)
                writer.add_scalar(f"eval/k90_k{k}", m["k90"], 0)
                writer.add_scalar(f"eval/k95_k{k}", m["k95"], 0)
                writer.add_scalar(f"eval/l0_k{k}", m["mean_l0"], 0)
            writer.flush()
            writer.close()
        except Exception as e:
            logger.debug(f"Could not log evaluation metrics to TensorBoard: {e}")


_GRID_PALETTE = [
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#17becf",
    "#bcbd22",
    "#7f7f7f",
    "#393b79",
]


def _split_comma_outside_brackets(text: str) -> List[str]:
    """Splits a string on ', ' while keeping bracketed groups like '[2, 4]' intact."""
    parts: List[str] = []
    buf: List[str] = []
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in "([{":
            depth += 1
            buf.append(ch)
            i += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
            i += 1
        elif depth == 0 and ch == "," and i + 1 < n and text[i + 1] == " ":
            parts.append("".join(buf))
            buf = []
            i += 2
        else:
            buf.append(ch)
            i += 1
    if buf or not parts:
        parts.append("".join(buf))
    return parts


def _wrap_legend_label(label: str, max_width: int = 72) -> str:
    """Wraps long grid-search legend labels across multiple lines at comma boundaries."""
    if len(label) <= max_width:
        return label

    parts = _split_comma_outside_brackets(label)
    if len(parts) == 1:
        return textwrap.fill(
            label,
            width=max_width,
            break_long_words=False,
            break_on_hyphens=False,
        )

    lines: List[str] = []
    current = ""
    for idx, part in enumerate(parts):
        suffix = "," if idx < len(parts) - 1 else ""
        token = f"{part}{suffix}"
        if not current:
            if len(token) > max_width:
                wrapped_token = textwrap.wrap(
                    token,
                    width=max_width,
                    break_long_words=False,
                    break_on_hyphens=False,
                )
                lines.extend(wrapped_token[:-1])
                current = wrapped_token[-1]
            else:
                current = token
        elif len(current) + 1 + len(token) <= max_width:
            current = f"{current} {token}"
        else:
            lines.append(current)
            if len(token) > max_width:
                wrapped_token = textwrap.wrap(
                    token,
                    width=max_width,
                    break_long_words=False,
                    break_on_hyphens=False,
                )
                lines.extend(wrapped_token[:-1])
                current = wrapped_token[-1]
            else:
                current = token
    if current:
        lines.append(current)
    return "\n".join(lines)


def _add_external_grid_legend(
    fig: plt.Figure,
    handles: List[Any],
    labels: List[str],
    *,
    ax: Optional[plt.Axes] = None,
) -> Optional[Any]:
    """Places a compact, line-wrapped legend below the figure so it never obscures data."""
    if not handles:
        return None

    fig_width_in = float(fig.get_figwidth())
    max_len = max(len(lbl) for lbl in labels)

    if max_len <= 35:
        ncol = min(len(labels), 3 if fig_width_in >= 12.0 else 2)
        max_width = 40
    elif fig_width_in >= 13.0:
        ncol = min(len(labels), 2)
        max_width = 80
    else:
        ncol = 1
        max_width = 95

    wrapped_labels = [_wrap_legend_label(lbl, max_width=max_width) for lbl in labels]

    # Estimate total vertical legend rows to pick a compact font size
    n_rows = (len(wrapped_labels) + ncol - 1) // ncol
    est_lines = 0
    for r in range(n_rows):
        row_entries = wrapped_labels[r * ncol : (r + 1) * ncol]
        est_lines += max(entry.count("\n") + 1 for entry in row_entries)

    if est_lines <= 6:
        fontsize = 8.5
    elif est_lines <= 14:
        fontsize = 8.0
    elif est_lines <= 24:
        fontsize = 7.5
    else:
        fontsize = 7.0

    # Run tight_layout BEFORE attaching the outside legend so axes stay full-size
    fig.tight_layout()

    legend_kwargs = dict(
        loc="upper center",
        ncol=ncol,
        frameon=True,
        fontsize=fontsize,
        handlelength=2.2,
        columnspacing=1.3,
        labelspacing=0.45,
        borderpad=0.5,
    )
    if ax is not None:
        return ax.legend(
            handles,
            wrapped_labels,
            bbox_to_anchor=(0.5, -0.14),
            **legend_kwargs,
        )
    return fig.legend(
        handles,
        wrapped_labels,
        bbox_to_anchor=(0.5, 0.0),
        **legend_kwargs,
    )


def plot_grid_comparison_results(
    k_values: List[int],
    grid_results: Dict[str, Dict[int, Dict[str, float]]],
    slideon_res: Optional[Dict[int, Dict[str, float]]],
    output_dir: Path,
):
    """Plots multi-model comparison curves (SlideOn vs all MICE variants) on the same figures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )

    palette = _GRID_PALETTE

    # 1. Multi-model MSE vs Top-k
    fig, ax = plt.subplots(figsize=(9.0, 5.8), dpi=150)
    if slideon_res:
        s_mse = [slideon_res[k]["mse"] for k in k_values]
        ax.plot(
            k_values,
            s_mse,
            marker="o",
            color="#1f77b4",
            linewidth=2.5,
            label="SlideOn (22 layers)",
        )
        if 32 in slideon_res:
            ref_mse = slideon_res[32]["mse"]
            ax.axhline(
                ref_mse,
                color="#1f77b4",
                linestyle=":",
                alpha=0.6,
                label=f"SlideOn k=32 Target ({ref_mse:.4f})",
            )

    for i, (name, m_res) in enumerate(grid_results.items()):
        color = palette[i % len(palette)]
        m_mse = [m_res[k]["mse"] for k in k_values]
        ax.plot(
            k_values,
            m_mse,
            marker="s",
            color=color,
            linewidth=2.0,
            linestyle="--",
            label=f"MICE: {name}",
        )

    ax.set_xscale("log", base=2)
    ax.set_xticks(k_values)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Top-$k$ Active Features per Token", fontsize=12, fontweight="bold")
    ax.set_ylabel(
        "Reconstruction MSE (Lower is Better)", fontsize=12, fontweight="bold"
    )
    ax.set_title(
        "Grid Comparison: SAE Reconstruction MSE vs. Top-$k$",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    handles, labels = ax.get_legend_handles_labels()
    _add_external_grid_legend(fig, handles, labels, ax=ax)
    fig.savefig(
        output_dir / "grid_reconstruction_mse_vs_k.png",
        bbox_inches="tight",
        pad_inches=0.15,
    )
    fig.savefig(
        output_dir / "reconstruction_mse_vs_k.png",
        bbox_inches="tight",
        pad_inches=0.15,
    )
    plt.close(fig)

    # 2. Multi-model Cosine Similarity vs Top-k
    fig, ax = plt.subplots(figsize=(9.0, 5.8), dpi=150)
    if slideon_res:
        s_cos = [slideon_res[k]["cos_sim"] for k in k_values]
        ax.plot(
            k_values,
            s_cos,
            marker="o",
            color="#1f77b4",
            linewidth=2.5,
            label="SlideOn (22 layers)",
        )

    for i, (name, m_res) in enumerate(grid_results.items()):
        color = palette[i % len(palette)]
        m_cos = [m_res[k]["cos_sim"] for k in k_values]
        ax.plot(
            k_values,
            m_cos,
            marker="s",
            color=color,
            linewidth=2.0,
            linestyle="--",
            label=f"MICE: {name}",
        )

    ax.set_xscale("log", base=2)
    ax.set_xticks(k_values)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Top-$k$ Active Features per Token", fontsize=12, fontweight="bold")
    ax.set_ylabel(
        "Cosine Similarity (Higher is Better)", fontsize=12, fontweight="bold"
    )
    ax.set_title(
        "Grid Comparison: Reconstruction Cosine Similarity vs. Top-$k$",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    handles, labels = ax.get_legend_handles_labels()
    _add_external_grid_legend(fig, handles, labels, ax=ax)
    fig.savefig(
        output_dir / "grid_cosine_similarity_vs_k.png",
        bbox_inches="tight",
        pad_inches=0.15,
    )
    fig.savefig(
        output_dir / "cosine_similarity_vs_k.png",
        bbox_inches="tight",
        pad_inches=0.15,
    )
    plt.close(fig)


def plot_grid_activation_distribution(
    k_values: List[int],
    grid_results: Dict[str, Dict[int, Dict[str, Any]]],
    slideon_res: Optional[Dict[int, Dict[str, Any]]],
    output_dir: Path,
):
    """Plots multi-model feature activation magnitude distributions on the same figures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )

    palette = _GRID_PALETTE

    ref_k = 32 if 32 in k_values else max(k_values)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=150)

    def _label_with_gini(base_label: str, dist: Dict[str, Any]) -> str:
        gini = dist.get("gini_coefficient")
        if gini is not None:
            return f"{base_label} (Gini={gini:.2f})"
        return base_label

    # 1. Feature Rank vs Magnitude (Log-Log)
    ax_rank = axes[0]
    if slideon_res and ref_k in slideon_res:
        s_dist = slideon_res[ref_k].get("activation_distribution", {})
        s_label = _label_with_gini("SlideOn (22L)", s_dist)
        if "_sorted_mags" in s_dist:
            s_mags = s_dist["_sorted_mags"]
            ranks_s = np.arange(1, len(s_mags) + 1)
            pos_mask_s = s_mags > 0
            if pos_mask_s.any():
                ax_rank.plot(
                    ranks_s[pos_mask_s],
                    s_mags[pos_mask_s],
                    color="#1f77b4",
                    linewidth=2.2,
                    linestyle=":",
                    label=s_label,
                )
        elif "sorted_curve_sampled" in s_dist:
            pts = s_dist["sorted_curve_sampled"]
            r_s = [
                p["rank"] if isinstance(p, dict) else p[0]
                for p in pts
                if (p["magnitude"] if isinstance(p, dict) else p[1]) > 0
            ]
            m_s = [
                p["magnitude"] if isinstance(p, dict) else p[1]
                for p in pts
                if (p["magnitude"] if isinstance(p, dict) else p[1]) > 0
            ]
            if r_s:
                ax_rank.plot(
                    r_s,
                    m_s,
                    color="#1f77b4",
                    linewidth=2.2,
                    linestyle=":",
                    label=s_label,
                )

    for i, (name, m_res) in enumerate(grid_results.items()):
        color = palette[i % len(palette)]
        model_k = ref_k if ref_k in m_res else max(m_res.keys())
        m_dist = m_res.get(model_k, {}).get("activation_distribution", {})
        m_label = _label_with_gini(name, m_dist)
        if "_sorted_mags" in m_dist:
            m_mags = m_dist["_sorted_mags"]
            ranks = np.arange(1, len(m_mags) + 1)
            pos_mask = m_mags > 0
            if pos_mask.any():
                ax_rank.plot(
                    ranks[pos_mask],
                    m_mags[pos_mask],
                    color=color,
                    linewidth=1.8,
                    label=m_label,
                )
        elif "sorted_curve_sampled" in m_dist:
            pts = m_dist["sorted_curve_sampled"]
            r_m = [
                p["rank"] if isinstance(p, dict) else p[0]
                for p in pts
                if (p["magnitude"] if isinstance(p, dict) else p[1]) > 0
            ]
            m_m = [
                p["magnitude"] if isinstance(p, dict) else p[1]
                for p in pts
                if (p["magnitude"] if isinstance(p, dict) else p[1]) > 0
            ]
            if r_m:
                ax_rank.plot(
                    r_m,
                    m_m,
                    color=color,
                    linewidth=1.8,
                    label=m_label,
                )

    ax_rank.set_xscale("log")
    ax_rank.set_yscale("log")
    ax_rank.set_xlabel(
        "Feature Rank (Sorted by Magnitude)", fontsize=11, fontweight="bold"
    )
    ax_rank.set_ylabel("Mean Activation Magnitude", fontsize=11, fontweight="bold")
    ax_rank.set_title(
        "Grid Comparison: Feature Activation Magnitude by Rank",
        fontsize=12,
        fontweight="bold",
    )

    # 2. Intra-Token Rank Decay
    ax_decay = axes[1]
    if slideon_res and ref_k in slideon_res:
        s_dist = slideon_res[ref_k].get("activation_distribution", {})
        if "rank_decay" in s_dist:
            s_decay = s_dist["rank_decay"]
            ax_decay.plot(
                np.arange(1, len(s_decay) + 1),
                s_decay,
                marker="o",
                markersize=4,
                color="#1f77b4",
                linewidth=2.0,
                linestyle=":",
                label=_label_with_gini("SlideOn (22L)", s_dist),
            )

    for i, (name, m_res) in enumerate(grid_results.items()):
        color = palette[i % len(palette)]
        model_k = ref_k if ref_k in m_res else max(m_res.keys())
        m_dist = m_res.get(model_k, {}).get("activation_distribution", {})
        if "rank_decay" in m_dist:
            decay = m_dist["rank_decay"]
            ax_decay.plot(
                np.arange(1, len(decay) + 1),
                decay,
                marker="s",
                markersize=4,
                color=color,
                linewidth=1.8,
                label=_label_with_gini(name, m_dist),
            )

    ax_decay.set_xlabel(
        "Latent Rank within Token ($1 \\dots k$)", fontsize=11, fontweight="bold"
    )
    ax_decay.set_ylabel("Mean Activation Magnitude", fontsize=11, fontweight="bold")
    ax_decay.set_title(
        "Grid Comparison: Intra-Token Activation Decay",
        fontsize=12,
        fontweight="bold",
    )

    # Collect deduplicated shared legend entries across both subplots
    seen_labels: Dict[str, Any] = {}
    for axis in (ax_decay, ax_rank):
        axis_handles, axis_labels = axis.get_legend_handles_labels()
        for h, lbl in zip(axis_handles, axis_labels):
            if lbl not in seen_labels:
                seen_labels[lbl] = h
    if seen_labels:
        _add_external_grid_legend(
            fig,
            list(seen_labels.values()),
            list(seen_labels.keys()),
            ax=None,
        )
    else:
        fig.tight_layout()

    fig.savefig(
        output_dir / "grid_activation_magnitude_distribution.png",
        bbox_inches="tight",
        pad_inches=0.15,
    )
    fig.savefig(
        output_dir / "activation_magnitude_distribution.png",
        bbox_inches="tight",
        pad_inches=0.15,
    )
    plt.close(fig)


def aggregate_grid_evaluation_results(
    eval_tasks_with_tags: List[Tuple[Any, Dict[str, Any]]],
    results_dir: Optional[Path] = None,
) -> Optional[pd.DataFrame]:
    """Aggregates evaluation results across multiple grid search variants in the main process.

    Uses the grid search tags to differentiate rows in summary tables, CSV, JSON, and comparison plots.

    Args:
        eval_tasks_with_tags: List of (task, cfg_tags) pairs from the experiment grid.
        results_dir: Experiment results directory (helper.xp.resultspath) to write plots and summaries.

    Returns:
        pd.DataFrame of the summarized grid results, or None if no results found.
    """
    if not eval_tasks_with_tags:
        logger.warning("No evaluation tasks provided for aggregation.")
        return None

    grid_results: Dict[str, Dict[int, Dict[str, float]]] = {}
    valid_tasks: List[Tuple[Any, Dict[str, Any]]] = []
    slideon_results: Optional[Dict[int, Dict[str, float]]] = None
    k_values: Optional[List[int]] = None

    # Determine unique tag keys across all variants
    all_tag_keys = set()
    for _, tags in eval_tasks_with_tags:
        all_tag_keys.update(k for k in tags.keys() if k != "model")
    tag_keys = sorted(list(all_tag_keys))

    for task, tags in eval_tasks_with_tags:
        results_json = None
        for candidate in [
            getattr(task, "output_dir", None),
            getattr(task, "results_dir", None),
        ]:
            if candidate and (Path(candidate) / "results.json").is_file():
                results_json = Path(candidate) / "results.json"
                break

        if not results_json:
            continue

        try:
            with open(results_json, "r") as f:
                data = json.load(f)
        except Exception as e:
            logger.warning(f"Could not read results from {results_json}: {e}")
            continue

        task_m_res = {}
        task_s_res = {}
        task_k_vals = []
        for item in data:
            k = item["k"]
            task_k_vals.append(k)
            task_m_res[k] = item
            if "slideon_mse" in item:
                task_s_res[k] = {
                    "mse": item["slideon_mse"],
                    "cos_sim": item["slideon_cos_sim"],
                    "fvu": item.get("slideon_fvu", 0.0),
                }

        # Build clean label for plot curves
        label_parts = [f"{k}={tags[k]}" for k in tag_keys if k in tags]
        variant_label = ", ".join(label_parts) or f"variant_{len(grid_results) + 1}"

        grid_results[variant_label] = task_m_res
        valid_tasks.append((task, tags))
        if slideon_results is None and task_s_res:
            slideon_results = task_s_res
        if k_values is None:
            k_values = task_k_vals

    if not grid_results or not k_values:
        logger.warning("No completed evaluation results found to aggregate.")
        return None

    # Build DataFrame rows with tag columns differentiating the rows
    summary_rows = []
    numeric_rows = []

    if slideon_results:
        s_summary = {"model": "SlideOn (22L)"}
        s_numeric = {"model": "SlideOn (22L)"}
        for t_k in tag_keys:
            s_summary[t_k] = "-"
            s_numeric[t_k] = "-"
        for k in k_values:
            s_mse = slideon_results[k]["mse"]
            s_cos = slideon_results[k]["cos_sim"]
            s_fvu = slideon_results[k].get("fvu", 0.0) * 100.0
            s_summary[f"k={k} MSE (CosSim)"] = f"{s_mse:.4f} ({s_cos:.3f})"
            s_numeric[f"k{k}_mse"] = s_mse
            s_numeric[f"k{k}_cos"] = s_cos
            s_numeric[f"k{k}_fvu%"] = round(s_fvu, 2)
        summary_rows.append(s_summary)
        numeric_rows.append(s_numeric)

    for (task, tags), (variant_label, m_res) in zip(valid_tasks, grid_results.items()):
        m_summary = {"model": "MICE"}
        m_numeric = {"model": "MICE"}
        for t_k in tag_keys:
            val = tags.get(t_k, "-")
            m_summary[t_k] = val
            m_numeric[t_k] = val
        for k in k_values:
            if k in m_res:
                m_mse = m_res[k]["mse"]
                m_cos = m_res[k]["cos_sim"]
                m_fvu = m_res[k].get("fvu", 0.0) * 100.0
                m_summary[f"k={k} MSE (CosSim)"] = f"{m_mse:.4f} ({m_cos:.3f})"
                m_numeric[f"k{k}_mse"] = m_mse
                m_numeric[f"k{k}_cos"] = m_cos
                m_numeric[f"k{k}_fvu%"] = round(m_fvu, 2)
        summary_rows.append(m_summary)
        numeric_rows.append(m_numeric)

    summary_df = pd.DataFrame(summary_rows)
    numeric_df = pd.DataFrame(numeric_rows)

    if results_dir:
        res_dir = Path(results_dir)
        res_dir.mkdir(parents=True, exist_ok=True)

        # 1. Comparison plots
        plot_grid_comparison_results(k_values, grid_results, slideon_results, res_dir)
        try:
            plot_grid_activation_distribution(
                k_values, grid_results, slideon_results, res_dir
            )
        except Exception as e:
            logger.warning(f"Could not generate grid activation distribution plot: {e}")

        # 2. Markdown summary table
        with open(res_dir / "grid_results.md", "w") as f:
            f.write("# Grid Search SAE Reconstruction Summary\n\n")
            f.write(
                f"Evaluated {len(grid_results)} model variant(s) across Top-k active latents.\n\n"
            )
            f.write("### Reconstruction Error (MSE) & Cosine Similarity\n\n")
            header_cols = [
                "model",
                *tag_keys,
                *[f"k={k} MSE (CosSim)" for k in k_values],
            ]
            f.write("| " + " | ".join(header_cols) + " |\n")
            f.write("| " + " | ".join(["---"] * len(header_cols)) + " |\n")
            for row in summary_rows:
                line_cols = [str(row.get(c, "-")) for c in header_cols]
                f.write("| " + " | ".join(line_cols) + " |\n")

            f.write("\n### Feature Activation Concentration & Utilization\n\n")
            act_header = [
                "model",
                *tag_keys,
                "Gini",
                "Top 1% Mass",
                "Top 5% Mass",
                "Top 10% Mass",
                "Active Features",
            ]
            f.write("| " + " | ".join(act_header) + " |\n")
            f.write("| " + " | ".join(["---"] * len(act_header)) + " |\n")

            # SlideOn row if present
            ref_k = max(k_values)
            if slideon_results and ref_k in slideon_results:
                s_dist = slideon_results[ref_k].get("activation_distribution", {})
                if s_dist:
                    s_gini = f"{s_dist.get('gini_coefficient', 0.0):.3f}"
                    s_t1 = f"{s_dist.get('top1_pct_mass', 0.0):.1f}%"
                    s_t5 = f"{s_dist.get('top5_pct_mass', 0.0):.1f}%"
                    s_t10 = f"{s_dist.get('top10_pct_mass', 0.0):.1f}%"
                    s_active = s_dist.get("active_features_count", 0)
                    s_total = s_active + s_dist.get("dead_features_count", 0)
                    s_act = f"{s_active} / {s_total}"
                    s_row = [
                        "SlideOn (22L)",
                        *["-" for _ in tag_keys],
                        s_gini,
                        s_t1,
                        s_t5,
                        s_t10,
                        s_act,
                    ]
                    f.write("| " + " | ".join(s_row) + " |\n")

            for (task, tags), (variant_label, m_res) in zip(
                valid_tasks, grid_results.items()
            ):
                m_k = ref_k if ref_k in m_res else max(m_res.keys())
                m_dist = m_res.get(m_k, {}).get("activation_distribution", {})
                if m_dist:
                    m_gini = f"{m_dist.get('gini_coefficient', 0.0):.3f}"
                    m_t1 = f"{m_dist.get('top1_pct_mass', 0.0):.1f}%"
                    m_t5 = f"{m_dist.get('top5_pct_mass', 0.0):.1f}%"
                    m_t10 = f"{m_dist.get('top10_pct_mass', 0.0):.1f}%"
                    m_active = m_dist.get("active_features_count", 0)
                    m_total = m_active + m_dist.get("dead_features_count", 0)
                    m_act = f"{m_active} / {m_total}"
                else:
                    m_gini, m_t1, m_t5, m_t10, m_act = "-", "-", "-", "-", "-"

                row_vals = [
                    "MICE",
                    *[str(tags.get(k, "-")) for k in tag_keys],
                    m_gini,
                    m_t1,
                    m_t5,
                    m_t10,
                    m_act,
                ]
                f.write("| " + " | ".join(row_vals) + " |\n")

            f.write("\n### Metric Descriptions\n")
            f.write(
                "- **MSE (CosSim)**: Mean Squared Error (lower is better) and Cosine Similarity (higher is better).\n"
            )
            f.write(
                "- **FVU (%)**: Fraction of Variance Unexplained `Var(x - recon) / Var(x)`. Lower is better (0% = perfect).\n"
            )
            f.write(
                "- **Gini**: Gini concentration coefficient across mean feature activations ($0 = \\text{uniform}$, $1 = \\text{all mass on one feature}$).\n"
            )
            f.write(
                "- **Top 1%/5%/10% Mass**: Fraction of total activation mass concentrated in the top percentile of features.\n\n"
            )
            f.write("### Visualizations\n\n")
            f.write("![Reconstruction Comparison](reconstruction_comparison.png)\n\n")
            f.write(
                "![Grid Activation Magnitude Distribution](grid_activation_magnitude_distribution.png)\n"
            )

        # 3. CSV summary table
        numeric_df.to_csv(res_dir / "grid_results.csv", index=False)

        # 4. JSON structured results
        json_data = {
            "tag_keys": tag_keys,
            "k_values": k_values,
            "slideon": slideon_results,
            "variants": [
                {
                    "tags": tags,
                    "label": label,
                    "metrics": m_res,
                }
                for (task, tags), (label, m_res) in zip(
                    valid_tasks, grid_results.items()
                )
            ],
        }
        with open(res_dir / "grid_results.json", "w") as f:
            json.dump(json_data, f, indent=2)

        logger.info(f"[SAETraining] Aggregated evaluation results written to {res_dir}")

    return summary_df
