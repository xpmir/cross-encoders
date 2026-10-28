#!/usr/bin/env python3
"""
Test script verifying numerical parity between:
  1. The live Hugging Face model: VictorMorand/Mice-P-130m (which contains utility predictor code)
  2. The cleaned MICE v1 model: staged locally using modernbert_hf_v1.py and pruned config.json
"""

import json
import logging
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from sentence_transformers import CrossEncoder
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("test_mice_v1_parity")

REPO_ID = "VictorMorand/Mice-P-130m"
STAGE_DIR = Path("local/staged_mice_v1")

# The 9 utility-related keys to prune from config.json
UTILITY_KEYS = {
    "gate_target",
    "hard_prune_threshold",
    "hard_pruning",
    "hc_gamma",
    "hc_zeta",
    "use_hard_concrete",
    "utility_bias",
    "utility_pred",
    "utility_temp",
}


def stage_clean_v1_model():
    """Prepares the local staging directory with clean v1 files and pruned config."""
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Staging clean MICE v1 model in '%s'...", STAGE_DIR)

    # 1. Download original config and prune utility keys
    orig_config_path = hf_hub_download(REPO_ID, "config.json")
    with open(orig_config_path, "r") as f:
        config_data = json.load(f)

    removed_keys = []
    for k in UTILITY_KEYS:
        if k in config_data:
            removed_keys.append(k)
            del config_data[k]

    logger.info("Pruned %d utility keys from config: %s", len(removed_keys), sorted(removed_keys))

    staged_config_path = STAGE_DIR / "config.json"
    with open(staged_config_path, "w") as f:
        json.dump(config_data, f, indent=2)

    # 2. Copy src/MICE/modeling/mice_v2/modernbert_hf_v1.py as modernbert_hf.py in staging dir
    v1_source = Path("src/MICE/modeling/mice_v2/modernbert_hf_v1.py")
    assert v1_source.exists(), f"Source file {v1_source} does not exist!"
    shutil.copyfile(v1_source, STAGE_DIR / "modernbert_hf.py")
    logger.info("Copied '%s' -> '%s/modernbert_hf.py'", v1_source, STAGE_DIR)

    # 3. Symlink / copy remaining necessary repo files
    files_to_link = [
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "modules.json",
        "config_sentence_transformers.json",
        "sentence_bert_config.json",
    ]
    for filename in files_to_link:
        try:
            cached_path = hf_hub_download(REPO_ID, filename)
            target = STAGE_DIR / filename
            if target.exists():
                target.unlink()
            target.symlink_to(Path(cached_path).resolve())
        except Exception as e:
            logger.warning("Could not link %s: %s", filename, e)

    logger.info("Staging directory setup complete.\n")


def test_parity():
    # Setup test pairs
    pairs = [
        (
            "What is the capital of France?",
            "Paris is the capital and most populous city of France.",
        ),
        (
            "How fast is a cheetah?",
            "The cheetah is a large cat native to Africa and central Iran. It is capable of running at 93 to 104 km/h.",
        ),
        (
            "Information retrieval evaluation metrics",
            "Mean Reciprocal Rank (MRR) and Normalized Discounted Cumulative Gain (NDCG) are standard evaluation metrics in IR.",
        ),
        (
            "Query with zero lexical overlap",
            "Completely irrelevant passage describing something entirely different like astrophysics.",
        ),
    ]
    queries = [p[0] for p in pairs]
    docs = [p[1] for p in pairs]

    logger.info("============================================================")
    logger.info("1. Loading Remote Model (%s)...", REPO_ID)
    tokenizer = AutoTokenizer.from_pretrained(REPO_ID, trust_remote_code=True)
    remote_model = AutoModelForSequenceClassification.from_pretrained(
        REPO_ID, trust_remote_code=True
    )
    remote_model.eval()

    logger.info("2. Loading Staged Clean v1 Model (%s)...", STAGE_DIR)
    staged_model = AutoModelForSequenceClassification.from_pretrained(
        str(STAGE_DIR), trust_remote_code=True
    )
    staged_model.eval()

    # Verify that staged model has NO utility predictor
    assert not hasattr(staged_model, "utility_predictor") or staged_model.utility_predictor is None
    assert not hasattr(staged_model.config, "utility_pred") or not staged_model.config.utility_pred
    logger.info("Confirmed: Staged clean v1 model does not have utility predictor.")

    # ------------------------------------------------------------
    # MODE 1: Standard HF Joint Tokenization (input_ids, attention_mask)
    # ------------------------------------------------------------
    logger.info("\n--- Test Mode 1: Standard Joint Pair Tokenization ---")
    inputs = tokenizer(queries, docs, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        out_remote = remote_model(**inputs).logits.squeeze(-1)
        out_staged = staged_model(**inputs).logits.squeeze(-1)

    diff1 = (out_remote - out_staged).abs().max().item()
    logger.info("Remote logits: %s", out_remote.tolist())
    logger.info("Staged logits: %s", out_staged.tolist())
    logger.info("Mode 1 Max Absolute Difference: %.2e", diff1)
    assert diff1 <= 1e-6, f"Mode 1 parity failed! Diff: {diff1}"
    logger.info(">>> Mode 1 PASS!")

    # ------------------------------------------------------------
    # MODE 2: Separate Query and Document Tokens
    # ------------------------------------------------------------
    logger.info("\n--- Test Mode 2: Separate Query & Document Forward ---")
    q_inputs = tokenizer(queries, padding=True, truncation=True, return_tensors="pt")
    d_inputs = tokenizer(docs, padding=True, truncation=True, return_tensors="pt")

    with torch.no_grad():
        out_remote_sep = remote_model(
            query_ids=q_inputs["input_ids"],
            query_mask=q_inputs["attention_mask"],
            doc_ids=d_inputs["input_ids"],
            doc_mask=d_inputs["attention_mask"],
        ).logits.squeeze(-1)

        out_staged_sep = staged_model(
            query_ids=q_inputs["input_ids"],
            query_mask=q_inputs["attention_mask"],
            doc_ids=d_inputs["input_ids"],
            doc_mask=d_inputs["attention_mask"],
        ).logits.squeeze(-1)

    diff2 = (out_remote_sep - out_staged_sep).abs().max().item()
    logger.info("Remote sep logits: %s", out_remote_sep.tolist())
    logger.info("Staged sep logits: %s", out_staged_sep.tolist())
    logger.info("Mode 2 Max Absolute Difference: %.2e", diff2)
    assert diff2 <= 1e-6, f"Mode 2 parity failed! Diff: {diff2}"
    logger.info(">>> Mode 2 PASS!")

    # ------------------------------------------------------------
    # MODE 3: Document Embedding Caching (encode_documents -> doc_hidden)
    # ------------------------------------------------------------
    logger.info("\n--- Test Mode 3: Document Embedding Pre-encoding & Caching ---")
    with torch.no_grad():
        d_hidden_remote, d_mask_remote = remote_model.encode_documents(
            d_inputs["input_ids"], doc_mask=d_inputs["attention_mask"]
        )
        d_hidden_staged, d_mask_staged = staged_model.encode_documents(
            d_inputs["input_ids"], doc_mask=d_inputs["attention_mask"]
        )

        diff_emb = (d_hidden_remote - d_hidden_staged).abs().max().item()
        logger.info("Encoded doc_hidden Max Absolute Difference: %.2e", diff_emb)
        assert diff_emb <= 1e-6, f"encode_documents parity failed! Diff: {diff_emb}"

        out_remote_cached = remote_model(
            query_ids=q_inputs["input_ids"],
            query_mask=q_inputs["attention_mask"],
            doc_hidden=d_hidden_remote,
            doc_mask=d_mask_remote,
        ).logits.squeeze(-1)

        out_staged_cached = staged_model(
            query_ids=q_inputs["input_ids"],
            query_mask=q_inputs["attention_mask"],
            doc_hidden=d_hidden_staged,
            doc_mask=d_mask_staged,
        ).logits.squeeze(-1)

    diff3 = (out_remote_cached - out_staged_cached).abs().max().item()
    logger.info("Remote cached logits: %s", out_remote_cached.tolist())
    logger.info("Staged cached logits: %s", out_staged_cached.tolist())
    logger.info("Mode 3 Max Absolute Difference: %.2e", diff3)
    assert diff3 <= 1e-6, f"Mode 3 parity failed! Diff: {diff3}"
    logger.info(">>> Mode 3 PASS!")

    # ------------------------------------------------------------
    # MODE 4: SentenceTransformers CrossEncoder
    # ------------------------------------------------------------
    logger.info("\n--- Test Mode 4: SentenceTransformers CrossEncoder ---")
    ce_remote = CrossEncoder(REPO_ID, trust_remote_code=True, device="cpu")
    ce_staged = CrossEncoder(str(STAGE_DIR), trust_remote_code=True, device="cpu")

    preds_remote = ce_remote.predict(pairs)
    preds_staged = ce_staged.predict(pairs)

    diff4 = np.max(np.abs(preds_remote - preds_staged))
    logger.info("Remote CrossEncoder predictions: %s", preds_remote)
    logger.info("Staged CrossEncoder predictions: %s", preds_staged)
    logger.info("Mode 4 Max Absolute Difference: %.2e", diff4)
    assert diff4 <= 1e-6, f"Mode 4 parity failed! Diff: {diff4}"
    logger.info(">>> Mode 4 PASS!")

    logger.info("\n============================================================")
    logger.info("SUMMARY: ALL 4 PARITY CHECKS PASSED WITH EXACT NUMERICAL MATCH!")
    logger.info("============================================================")


def main():
    stage_clean_v1_model()
    test_parity()


if __name__ == "__main__":
    main()
