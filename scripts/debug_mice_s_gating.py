#!/usr/bin/env python3
"""Standalone train / eval parity verification for MICE V2 gating & caching paths.

Verifies that end-to-end scoring (`forward(doc_ids=...)`) matches cached / PLAID-style
scoring (`encode_documents(...) -> forward(doc_hidden=...)`) in both `eval()` and
`train()` modes, and that omitting `doc_utilities` when deferred top-layer gating is
active fails loudly with `ValueError`.

Modes:
  1. Default (synthetic, offline, zero downloads): tests MICE-S (`top_layers_doc_ln=True,
     gate_target="h"`), Value-only (`gate_target="v"`), Dense bottleneck, Concat-Self-Attn,
     and Soft-gating (`hard_pruning=False`) with deliberately induced partial gates
     (`0 < u < 1`).
  2. Real checkpoint (`--model <hf-id-or-local-dir>`): loads the specified model/tokenizer
     with local `ModernBertMiceForSequenceClassification` code and runs long inline
     query/document examples (no dataset downloads).

Examples:
  uv run python scripts/debug_mice_s_gating.py
  uv run python scripts/debug_mice_s_gating.py --model Linkup-Platform/Mice-S-ettin130-128 --device cpu
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from MICE.modeling.mice_v2.modernbert_hf import (  # noqa: E402
    ModernBertMiceConfig,
    ModernBertMiceForSequenceClassification,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("debug_mice_s_gating")


LONG_EXAMPLES: List[Tuple[str, str]] = [
    (
        "How does Hard Concrete L0 regularization avoid kept-token magnitude drift compared to L1 soft gating?",
        (
            "In mid-fusion cross-encoders such as MICE V2, document tokens are contextualized "
            "independently in the bottom layers before entering upper cross-attention blocks. "
            "When token pruning is trained with continuous sigmoid soft gating and an L1 penalty, "
            "the optimizer reduces loss by shrinking even informative kept tokens down toward 0.2 "
            "or 0.3, creating kept-token drift and ghost keys whose zeroed key vectors produce "
            "phantom softmax mass. By contrast, Louizos et al. (2018) Hard Concrete L0 "
            "regularization stretches and rectifies a Binary Concrete random variable onto [0, 1] "
            "with exact point masses at 0 and 1, penalizing only the closed-form retention "
            "probability P(u > 0) rather than token magnitude. Once a token is retained at u = 1, "
            "there is zero regularizer pressure to attenuate its representation."
        ),
    ),
    (
        "Why does FastPLAID require unit-normalized embeddings for residual quantization?",
        (
            "FastPLAID builds an IVF-PQ style multi-vector index by clustering token embeddings "
            "with k-means on the unit hypersphere and quantizing residuals into 2-bit or 4-bit "
            "codes. If a linear compression bottleneck projects 768-dimensional contextualized "
            "vectors down to 128 dimensions without L2 normalization, the output vector norm "
            "shrinks to roughly 0.45, creating a large radial offset from unit-norm centroids "
            "that degrades residual quantization fidelity and lowers nDCG@10. Applying L2 "
            "normalization after compression places every stored token vector back on the unit "
            "sphere, while post-decompression LayerNorm in MICE top layers absorbs the scale "
            "factor with exact mathematical parity."
        ),
    ),
    (
        "What is the difference between Cross-Attention and Concat-Self-Attention in MICE upper layers?",
        (
            "Standard MICE V2 upper layers apply multi-head cross-attention from query tokens "
            "to cached document token embeddings, followed by query self-attention and a GeGLU "
            "feedforward MLP. Document tokens remain static across all upper interaction layers "
            "and never attend back to query tokens. In Concat-Self-Attention mode, query and "
            "cached document embeddings are concatenated into a single joint sequence with fresh "
            "rotary position embeddings so every upper layer performs bidirectional self-attention "
            "across both query and document tokens at higher compute cost."
        ),
    ),
    (
        "Quantum chromodynamics confinement and asymptotic freedom at high energy scales",
        (
            "The Mediterranean diet emphasizes extra virgin olive oil, legumes, whole grains, "
            "seasonal vegetables, moderate fish consumption, and limited red meat. Long-term "
            "epidemiological studies associate adherence to Mediterranean dietary patterns with "
            "reduced cardiovascular risk, improved endothelial function, and lower systemic "
            "inflammatory markers across diverse adult populations."
        ),
    ),
]


def _check_model_parity(
    name: str,
    model: ModernBertMiceForSequenceClassification,
    query_ids: torch.Tensor,
    query_mask: torch.Tensor,
    doc_ids: torch.Tensor,
    doc_mask: torch.Tensor,
    tol: float = 1e-4,
) -> None:
    """Verify eval() and train() parity between forward(doc_ids) and encode_documents -> forward(doc_hidden)."""
    logger.info("=== [%s] ===", name)

    # 1. eval() parity
    model.eval()
    eval_policy = model.resolve_gating_policy()
    with torch.no_grad():
        out_e2e = model(
            query_ids=query_ids,
            query_mask=query_mask,
            doc_ids=doc_ids,
            doc_mask=doc_mask,
        )
        d_hidden, d_mask, d_utils = model.encode_documents(
            doc_ids, doc_mask, return_utilities=True
        )

        if eval_policy.scaling == "top_layers":
            assert d_utils is not None, f"[{name}] eval expected non-None doc_utilities"
            try:
                model(
                    query_ids=query_ids,
                    query_mask=query_mask,
                    doc_hidden=d_hidden,
                    doc_mask=d_mask,
                )
                raise AssertionError(
                    f"[{name}] eval: omitting doc_utilities should have raised ValueError"
                )
            except ValueError:
                pass
            out_cached = model(
                query_ids=query_ids,
                query_mask=query_mask,
                doc_hidden=d_hidden,
                doc_mask=d_mask,
                doc_utilities=d_utils,
            )
        else:
            assert d_utils is None, f"[{name}] eval expected None doc_utilities"
            out_cached = model(
                query_ids=query_ids,
                query_mask=query_mask,
                doc_hidden=d_hidden,
                doc_mask=d_mask,
            )

    eval_diff = (out_e2e.logits - out_cached.logits).abs().max().item()
    n_partial = 0
    if out_e2e.utilities is not None:
        valid_u = out_e2e.utilities[doc_mask.bool().unsqueeze(-1)]
        n_partial = int(((valid_u > 0.0) & (valid_u < 1.0)).sum().item())
    logger.info(
        "  eval()  policy=%s | partial(0<u<1)=%d | max|e2e - cached|=%.2e",
        eval_policy,
        n_partial,
        eval_diff,
    )
    assert eval_diff <= tol, f"[{name}] eval parity failed: {eval_diff:.2e} > {tol}"

    # 2. train() parity (reset RNG seed before each pass so Hard Concrete noise matches)
    model.train()
    train_policy = model.resolve_gating_policy()
    with torch.no_grad():
        torch.manual_seed(12345)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(12345)
        out_train_e2e = model(
            query_ids=query_ids,
            query_mask=query_mask,
            doc_ids=doc_ids,
            doc_mask=doc_mask,
        )

        torch.manual_seed(12345)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(12345)
        d_hidden_tr, d_mask_tr, d_utils_tr = model.encode_documents(
            doc_ids, doc_mask, return_utilities=True
        )

        if train_policy.scaling == "top_layers":
            assert d_utils_tr is not None, (
                f"[{name}] train expected non-None doc_utilities"
            )
            try:
                model(
                    query_ids=query_ids,
                    query_mask=query_mask,
                    doc_hidden=d_hidden_tr,
                    doc_mask=d_mask_tr,
                )
                raise AssertionError(
                    f"[{name}] train: omitting doc_utilities should have raised ValueError"
                )
            except ValueError:
                pass
            out_train_cached = model(
                query_ids=query_ids,
                query_mask=query_mask,
                doc_hidden=d_hidden_tr,
                doc_mask=d_mask_tr,
                doc_utilities=d_utils_tr,
            )
        else:
            assert d_utils_tr is None, f"[{name}] train expected None doc_utilities"
            out_train_cached = model(
                query_ids=query_ids,
                query_mask=query_mask,
                doc_hidden=d_hidden_tr,
                doc_mask=d_mask_tr,
            )

    train_diff = (out_train_e2e.logits - out_train_cached.logits).abs().max().item()
    logger.info(
        "  train() policy=%s | max|e2e - cached|=%.2e",
        train_policy,
        train_diff,
    )
    assert train_diff <= tol, f"[{name}] train parity failed: {train_diff:.2e} > {tol}"


def run_synthetic_suite(device: torch.device, tol: float) -> None:
    """Run train/eval parity checks across synthetic MICE V2 gating configurations."""
    torch.manual_seed(42)
    base = dict(
        vocab_size=256,
        pad_token_id=0,
        cls_token_id=1,
        sep_token_id=2,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_hidden_layers=3,
        n_contextualization_layers=1,
        utility_pred=True,
        utility_bias=0.0,
        utility_temp=1.0,
        normalize_doc_embeds=True,
        _attn_implementation="sdpa",
    )
    configs = [
        (
            "MICE-S (HC, top_layers_doc_ln=True, gate_target=h, thr=0.0)",
            ModernBertMiceConfig(
                **base,
                use_hard_concrete=True,
                hard_pruning=True,
                hard_prune_threshold=0.0,
                top_layers_doc_ln=True,
                gate_target="h",
            ),
        ),
        (
            "HC Value-only (top_layers_doc_ln=True, gate_target=v)",
            ModernBertMiceConfig(
                **base,
                use_hard_concrete=True,
                hard_pruning=True,
                hard_prune_threshold=0.0,
                top_layers_doc_ln=True,
                gate_target="v",
            ),
        ),
        (
            "HC Dense bottleneck (16d, top_layers_doc_ln=True, gate_target=h)",
            ModernBertMiceConfig(
                **base,
                use_hard_concrete=True,
                hard_pruning=True,
                hard_prune_threshold=0.0,
                top_layers_doc_ln=True,
                gate_target="h",
                doc_bottleneck_dim=16,
            ),
        ),
        (
            "HC Concat-Self-Attn (use_cross_attn=False)",
            ModernBertMiceConfig(
                **base,
                use_hard_concrete=True,
                hard_pruning=True,
                hard_prune_threshold=0.0,
                top_layers_doc_ln=True,
                gate_target="h",
                use_cross_attn=False,
            ),
        ),
        (
            "Soft gating (hard_pruning=False, top_layers_doc_ln=True)",
            ModernBertMiceConfig(
                **base,
                use_hard_concrete=False,
                hard_pruning=False,
                top_layers_doc_ln=True,
                gate_target="h",
            ),
        ),
    ]

    query_ids = torch.randint(4, 250, (3, 12), device=device)
    query_mask = torch.tensor(
        [
            [1] * 12,
            [1] * 8 + [0] * 4,
            [1] * 5 + [0] * 7,
        ],
        dtype=torch.long,
        device=device,
    )
    doc_ids = torch.randint(4, 250, (3, 40), device=device)
    doc_mask = torch.tensor(
        [
            [1] * 40,
            [1] * 28 + [0] * 12,
            [1] * 18 + [0] * 22,
        ],
        dtype=torch.long,
        device=device,
    )

    for name, cfg in configs:
        model = ModernBertMiceForSequenceClassification(cfg).to(device)
        _check_model_parity(
            name, model, query_ids, query_mask, doc_ids, doc_mask, tol=tol
        )


def run_checkpoint_check(
    model_id: str,
    revision: str | None,
    device: torch.device,
    tol: float,
) -> None:
    """Load a checkpoint with local ModernBertMiceForSequenceClassification and verify train/eval parity on long examples."""
    from transformers import AutoTokenizer

    logger.info("Loading checkpoint '%s' (revision=%s) on %s...", model_id, revision, device)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    config = ModernBertMiceConfig.from_pretrained(model_id, revision=revision)
    if device.type != "cuda":
        config._attn_implementation = "sdpa"
    model = ModernBertMiceForSequenceClassification.from_pretrained(
        model_id, revision=revision, config=config
    ).to(device)

    queries = [q for q, _ in LONG_EXAMPLES]
    docs = [d for _, d in LONG_EXAMPLES]
    q_tok = tokenizer(queries, padding=True, truncation=True, return_tensors="pt").to(device)
    d_tok = tokenizer(docs, padding=True, truncation=True, return_tensors="pt").to(device)

    _check_model_parity(
        model_id,
        model,
        q_tok["input_ids"],
        q_tok["attention_mask"],
        d_tok["input_ids"],
        d_tok["attention_mask"],
        tol=tol,
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--model",
        default=None,
        help="Optional HF repo ID or local checkpoint path (defaults to offline synthetic suite).",
    )
    ap.add_argument("--revision", default=None, help="Optional HF revision.")
    ap.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device (default: cuda if available else cpu).",
    )
    ap.add_argument("--tol", type=float, default=1e-4, help="Max absolute logit tolerance.")
    args = ap.parse_args()

    device = torch.device(args.device)
    if args.model is None:
        run_synthetic_suite(device=device, tol=args.tol)
    else:
        run_checkpoint_check(
            model_id=args.model, revision=args.revision, device=device, tol=args.tol
        )
    logger.info("ALL PARITY CHECKS PASSED.")


if __name__ == "__main__":
    main()
