#!/usr/bin/env python3
"""
Upload cleaned modernbert_hf.py and pruned config.json to:
  1. VictorMorand/Mice-P-130m
  2. VictorMorand/Mice-P-61m
"""

import json
import logging
from pathlib import Path
import tempfile
from huggingface_hub import HfApi, hf_hub_download

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("publish_to_hub")

REPOS = ["VictorMorand/Mice-P-130m", "VictorMorand/Mice-P-61m"]
SOURCE_CODE = Path("src/MICE/modeling/mice_v2/modernbert_hf_v1.py")
UTILITY_KEYS = {
    "gate_target", "hard_prune_threshold", "hard_pruning", "hc_gamma",
    "hc_zeta", "use_hard_concrete", "utility_bias", "utility_pred", "utility_temp"
}


def publish():
    api = HfApi()
    user = api.whoami()
    logger.info("Authenticated as Hugging Face user: %s", user["name"])
    assert SOURCE_CODE.exists(), f"Source code {SOURCE_CODE} not found!"

    for repo_id in REPOS:
        logger.info("\n==================================================")
        logger.info("Processing repository: %s", repo_id)
        logger.info("==================================================")

        # 1. Download & prune config.json
        orig_config_path = hf_hub_download(repo_id, "config.json")
        with open(orig_config_path) as f:
            cfg = json.load(f)

        removed = []
        for k in UTILITY_KEYS:
            if k in cfg:
                removed.append(k)
                del cfg[k]

        logger.info("Pruned %d keys from %s: %s", len(removed), repo_id, sorted(removed))

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp_cfg:
            json.dump(cfg, tmp_cfg, indent=2)
            tmp_cfg_path = tmp_cfg.name

        # 2. Upload config.json
        logger.info("Uploading pruned config.json to %s...", repo_id)
        api.upload_file(
            path_or_fileobj=tmp_cfg_path,
            path_in_repo="config.json",
            repo_id=repo_id,
            commit_message="Clean MICE v1 release: prune unused utility predictor parameters from config",
        )
        logger.info("config.json successfully uploaded!")

        # 3. Upload modernbert_hf.py
        logger.info("Uploading cleaned modernbert_hf.py to %s...", repo_id)
        api.upload_file(
            path_or_fileobj=str(SOURCE_CODE),
            path_in_repo="modernbert_hf.py",
            repo_id=repo_id,
            commit_message="Clean MICE v1 release: publish pure cross-encoder without utility predictor",
        )
        logger.info("modernbert_hf.py successfully uploaded!")

    logger.info("\nAll repositories successfully updated on Hugging Face Hub!")


if __name__ == "__main__":
    publish()
