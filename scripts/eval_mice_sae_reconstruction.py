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
4. Optionally compares side-by-side with SlideOn-SAE (22 ModernBERT layers) on the same figures.
5. Generates summary comparison tables (Markdown & JSON) and visual plots.

Usage:
    # Basic evaluation with local/cached data:
    uv run python scripts/eval_mice_sae_reconstruction.py \
        --sae_path /path/to/sae.safetensors \
        --mice_source cross-encoder/ettin-reranker-150m-v1 \
        --dataset lightonai/arguana-decontaminated \
        --n_samples 100 \
        --k_values 2,4,8,16,32,64,128 \
        --output_dir plots/mice_sae_reconstruction

    # Side-by-side comparison with SlideOn on the same figure:
    uv run python scripts/eval_mice_sae_reconstruction.py \
        --sae_path /path/to/sae.safetensors \
        --mice_source cross-encoder/ettin-reranker-150m-v1 \
        --slideon_path lightonai/SlideOn-SAE \
        --dataset lightonai/arguana-decontaminated \
        --n_samples 100 \
        --output_dir plots/mice_vs_slideon_sae
"""

import argparse
import logging
from pathlib import Path
from typing import Optional

import torch

from MICE.sae.evaluation import (
    build_slideon_model,
    clear_memory,
    determine_default_n_ctx,
    evaluate_reconstruction_mice_sae,
    evaluate_reconstruction_slideon,
    format_and_save_summary_tables as print_and_save_summary_table,
    load_documents_from_parquet,
    load_evaluation_documents as load_documents,
    load_mice_model_with_sae,
    plot_activation_distribution,
    plot_reconstruction_results as plot_results,
    resolve_sae_weights_file,
)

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
        "--load_from_experiment",
        type=str,
        default=None,
        help="Experiment ID to load pretrained MICE checkpoint from",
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
        help="Deprecated alias for --load_from_experiment",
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
        default=100,
        help="Number of document samples to evaluate (default: 100)",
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
        default="2,4,8,16,32,64,128",
        help="Comma-separated list of Top-k active features to test (default: 2,4,8,16,32,64,128)",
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


def main():
    args = parse_args()
    device = get_device(args.device)
    logger.info(f"Using device: {device}")

    k_values = [int(k.strip()) for k in args.k_values.split(",") if k.strip()]
    logger.info(f"Target Top-k values: {k_values}")

    # 1. Resolve SAE weights and architecture dimensions
    sae_file, sae_meta = resolve_sae_weights_file(args.sae_path)

    # 2. Determine MICE source (CLI override or auto-detect from SAE metadata / params.json)
    mice_source = args.load_from_experiment or args.from_experiment or args.mice_source
    if not mice_source:
        detected = sae_meta.get("load_from_experiment") or sae_meta.get("model_source")
        if detected:
            mice_source = detected
            logger.info(
                f"Auto-detected mice_source '{mice_source}' from SAE metadata"
            )
        else:
            mice_source = "cross-encoder/ettin-reranker-150m-v1"
            logger.info(
                f"No mice_source or load_from_experiment specified; defaulting to '{mice_source}'"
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

    # 4. Load evaluation documents
    documents = load_documents(args.dataset, args.n_samples)
    if not documents:
        raise ValueError(f"No documents loaded from {args.dataset}!")
    logger.info(f"Loaded {len(documents)} document texts from {args.dataset}")

    # 5. Tokenize document batches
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

    # 6. Evaluate optional SlideOn-SAE reference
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

    # 7. Evaluate MICE V2 with grafted SAE
    mice_results = evaluate_reconstruction_mice_sae(
        mice_model,
        batches,
        k_values,
        device,
        token_chunk_size=args.token_chunk_size,
    )
    del mice_model
    clear_memory(device)

    # 8. Output summary table and plots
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
    plot_activation_distribution(
        k_values,
        mice_results,
        slideon_results,
        out_dir,
        artifact_dir=artifact_dir,
    )
    logger.info(
        f"MICE SAE benchmark completed successfully! Results written to {out_dir}"
    )


if __name__ == "__main__":
    main()
