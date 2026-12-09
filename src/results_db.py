"""Host-side Experimaestro experiment results aggregator, local pull, and analysis helpers.

This module is intentionally torch-free (only stdlib + pandas + pyarrow) so
``build_workspace_db()`` runs fast on cluster login nodes (e.g. Jean Zay) with
zero extra dependencies, writing a compact SQLite database plus 3 Parquet views
into ``<workspace>/results_db/``.

On a local workstation, ``pull_workspace_db()`` fetches only those compact files,
``register_perspective_tables()`` registers merged and per-experiment views for
``xpm-mlboard[tables]`` (Perspective), and the query/plotting helpers power
terminal inspection and ``MiceV2Results.ipynb``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import re
import shlex
import sqlite3
import subprocess
from typing import Any, Iterable, Sequence

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & Schema Definitions
# ---------------------------------------------------------------------------

DEFAULT_REMOTE_REPO = "/lustre/fsn1/projects/rech/cdt/uqo57sk/code/agents/cross-encoders"
DEFAULT_LOCAL_DB_ROOT = Path("local/results_db")

DB_FILENAME = "experiments.sqlite"
PARQUET_MEAN = "results_mean.parquet"
PARQUET_WIDE = "results_wide.parquet"
PARQUET_RAW = "results_raw.parquet"
PARQUET_COMPACT = "results_compact.parquet"
PARQUET_WIDE_COMPACT = "results_wide_compact.parquet"
ALL_DB_ARTIFACTS = (DB_FILENAME, PARQUET_MEAN, PARQUET_WIDE, PARQUET_RAW)

RUN_ID_RE = re.compile(r"^\d{8}_\d{6}$")

# Curated hyperparameter columns stored as first-class columns in SQLite `model_configs`
# and always exposed in Parquet exports.
CURATED_PARAM_COLUMNS: tuple[str, ...] = (
    # Model architecture
    "scorer_class",
    "hf_id",
    "n_contextualization_layers",
    "n_docs_ctx_layers",
    "n_interaction_layers",
    "bound_bottom_layers",
    "utility_pred",
    "hard_pruning",
    "hard_prune_threshold",
    "utility_temp",
    "utility_bias",
    "gate_target",
    "use_hard_concrete",
    "compress_dim",
    "doc_bottleneck_dim",
    "doc_norm_mode",
    "top_layers_doc_ln",
    "bottom_final_norm",
    "top_final_norm",
    "use_upper_rope",
    "use_cross_attn",
    "head_type",
    # SAE config
    "sae_features",
    "sae_k",
    "sae_backend",
    "sae_use_pre_bias",
    "sae_aux_loss_weight",
    "sae_normalize_codebook",
    "sae_normalize_reconstruction",
    # Tokenizer
    "max_length",
    "max_query_length",
    "max_doc_length",
    # Training
    "trainer_class",
    "loss_class",
    "batch_size",
    "max_epochs",
    "steps_per_epoch",
    "lr",
    "weight_decay",
    "lr_schedule",
    "num_warmup_steps",
    "grad_clip_max_norm",
    # Utility regularization
    "lambda_reg",
    "reg_budget",
    "l2_reg",
    "temp_start",
    "temp_end",
    "temp_schedule",
    "temp_anneal_steps",
    "sparsity_threshold",
    # Initialization & freezing
    "init_type",
    "init_from_learner_id",
    "init_from_experiment",
    "freeze_bottom_layers",
    "freeze_top_layers",
    "freeze_utility",
    "freeze_sae",
    "frozen_patterns",
)

# Columns that describe provenance / metrics / identifiers rather than hyperparameters
NON_PARAM_COLUMNS: frozenset[str] = frozenset(
    {
        "workspace",
        "experiment_id",
        "run_id",
        "started_at",
        "ended_at",
        "first_seen_at",
        "experiments_list",
        "n_experiments",
        "git_commit",
        "git_branch",
        "config_key",
        "eval_job_id",
        "eval_key",
        "dataset",
        "is_aggregate",
        "seed",
        "n_seeds",
        "n_datasets",
        "nDCG@10",
        "nDCG@10_std",
        "nDCG@20",
        "RR@10",
        "Success@5",
        "R@100",
        "sparsity",
        "sparsity_std",
        "index_size_mb",
        "latency_ms",
        "extra_params_json",
        "extra_metrics_json",
    }
)

# Canonical SQLite metric column name -> display column name in Parquet / DataFrames
METRIC_SQL_TO_DISPLAY: dict[str, str] = {
    "ndcg_10": "nDCG@10",
    "ndcg_20": "nDCG@20",
    "rr_10": "RR@10",
    "success_5": "Success@5",
    "r_100": "R@100",
    "sparsity": "sparsity",
    "index_size_mb": "index_size_mb",
    "latency_ms": "latency_ms",
}

METRIC_DISPLAY_TO_SQL: dict[str, str] = {v: k for k, v in METRIC_SQL_TO_DISPLAY.items()}

# Key aggregate datasets pivoted into `results_wide.parquet`
WIDE_PIVOT_DATASETS: tuple[str, ...] = (
    "BEIR13 Decontaminated",
    "BEIR13",
    "In Domain",
    "mean",
    "minified",
)

WIDE_PIVOT_METRICS: tuple[str, ...] = (
    "nDCG@10",
    "sparsity",
    "RR@10",
    "Success@5",
)

# Fields ignored when collecting generic extra leaf parameters from objects.jsonl
IGNORED_EXTRA_FIELDS: frozenset[str] = frozenset(
    {
        "doc",
        "bibtex",
        "_version",
        "version",
        "documents",
        "topics",
        "assessments",
        "sampler",
        "validation",
        "listeners",
        "logpath",
        "checkpointspath",
        "fabric_config",
        "histogram_interval",
        "path",
        "id",
        "settings",
        "run",
        "store",
        "batcher",
        "num_workers",
        # Sub-objects already extracted separately as curated columns
        "scorer",
        "model",
        "lossfn",
        "hooks",
        "checkpoint_loader",
        "mice_source",
        "sae_source",
    }
)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExperimentRunRef:
    """Reference to the selected run directory of a single experiment."""

    experiment_id: str
    run_id: str
    run_dir: Path
    raw_csv_path: Path


@dataclass
class ParsedExperimentRun:
    """Parsed metadata, model configs, and per-seed evaluation rows for one run."""

    workspace: str
    experiment_id: str
    run_id: str
    started_at: str | None
    ended_at: str | None
    status: str | None
    git_commit: str | None
    git_branch: str | None
    model_configs: dict[str, dict[str, Any]] = field(default_factory=dict)
    eval_rows: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Discovery & Object Graph Helpers
# ---------------------------------------------------------------------------


def _find_results_csv(run_dir: Path) -> Path | None:
    """Return ``results/raw_results.csv`` if present, else ``results/results.csv``."""
    results_dir = run_dir / "results"
    raw_csv = results_dir / "raw_results.csv"
    if raw_csv.is_file():
        return raw_csv
    eval_csv = results_dir / "results.csv"
    if eval_csv.is_file():
        return eval_csv
    return None


def discover_latest_runs(experiments_root: Path) -> list[ExperimentRunRef]:
    """Discover the latest run containing ``results/raw_results.csv`` or ``results/results.csv`` per experiment.

    Preference order per experiment directory:
    1. ``current/results/raw_results.csv`` (or ``current/results/results.csv`` for eval-only runs)
    2. Newest timestamped ``YYYYMMDD_HHMMSS`` directory containing ``results/raw_results.csv`` or ``results/results.csv``

    Experiments without either CSV are skipped (logged at DEBUG).
    Runs that have a results CSV but lack ``objects.jsonl`` or ``jobs.jsonl``
    log a ``WARNING`` and are skipped.
    """
    if not experiments_root.is_dir():
        raise FileNotFoundError(
            f"Experiments directory does not exist: {experiments_root}"
        )

    found: list[ExperimentRunRef] = []
    skipped_no_raw = 0
    skipped_missing_meta = 0

    for xp_dir in sorted(experiments_root.iterdir()):
        if not xp_dir.is_dir() or xp_dir.name.startswith("."):
            continue

        selected_dir: Path | None = None
        selected_run_id: str | None = None
        selected_csv: Path | None = None

        cur_dir = xp_dir / "current"
        cur_csv = _find_results_csv(cur_dir)
        if cur_csv is not None:
            selected_dir = cur_dir
            selected_csv = cur_csv
            resolved = cur_dir.resolve()
            selected_run_id = (
                resolved.name if RUN_ID_RE.match(resolved.name) else "current"
            )
        else:
            ts_dirs = sorted(
                (d for d in xp_dir.iterdir() if d.is_dir() and RUN_ID_RE.match(d.name)),
                key=lambda p: p.name,
                reverse=True,
            )
            for cand in ts_dirs:
                cand_csv = _find_results_csv(cand)
                if cand_csv is not None:
                    selected_dir = cand
                    selected_csv = cand_csv
                    selected_run_id = cand.name
                    break

        if selected_dir is None or selected_run_id is None or selected_csv is None:
            skipped_no_raw += 1
            logger.debug(
                "Skipping experiment %s: no results/raw_results.csv or results/results.csv found",
                xp_dir.name,
            )
            continue

        if selected_csv.name != "raw_results.csv":
            logger.debug(
                "Using %s for evaluation-only experiment %s/%s",
                selected_csv.name,
                xp_dir.name,
                selected_run_id,
            )

        objects_path = selected_dir / "objects.jsonl"
        jobs_path = selected_dir / "jobs.jsonl"
        if not objects_path.is_file() or not jobs_path.is_file():
            missing = [p.name for p in (objects_path, jobs_path) if not p.is_file()]
            skipped_missing_meta += 1
            logger.warning(
                "Skipping %s/%s: missing %s (required to recover untagged params)",
                xp_dir.name,
                selected_run_id,
                ", ".join(missing),
            )
            continue

        found.append(
            ExperimentRunRef(
                experiment_id=xp_dir.name,
                run_id=selected_run_id,
                run_dir=selected_dir,
                raw_csv_path=selected_csv,
            )
        )

    logger.info(
        "Discovered %d experiments with raw_results.csv + objects.jsonl "
        "(skipped %d without raw_results.csv, %d missing objects.jsonl/jobs.jsonl)",
        len(found),
        skipped_no_raw,
        skipped_missing_meta,
    )
    return found


class ObjectGraph:
    """Lightweight read-only index over an Experimaestro ``objects.jsonl`` file."""

    def __init__(self, objects: list[dict[str, Any]]):
        self.by_id: dict[int, dict[str, Any]] = {}
        self.by_ident: dict[str, dict[str, Any]] = {}
        for obj in objects:
            oid = obj.get("id")
            if oid is not None:
                self.by_id[int(oid)] = obj
            ident = obj.get("identifier")
            if ident:
                # Prefer full (non-stub) object definitions over stubs if both appear
                existing = self.by_ident.get(ident)
                if existing is None or (existing.get("stub") and not obj.get("stub")):
                    self.by_ident[ident] = obj

    @classmethod
    def from_jsonl(cls, path: Path) -> "ObjectGraph":
        objects: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fp:
            for lineno, line in enumerate(fp, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    objects.append(json.loads(stripped))
                except json.JSONDecodeError as exc:
                    logger.warning(
                        "Ignoring malformed JSON line %d in %s: %s",
                        lineno,
                        path,
                        exc,
                    )
        return cls(objects)

    def resolve_ref(self, val: Any) -> dict[str, Any] | None:
        if isinstance(val, dict) and val.get("type") == "python":
            return self.by_id.get(int(val["value"]))
        return None

    def resolve_id(self, oid: int | None) -> dict[str, Any] | None:
        if oid is None:
            return None
        return self.by_id.get(int(oid))

    def unwrap_scalar(self, val: Any) -> Any:
        """Convert serialized Experimaestro leaf values to plain JSON-safe scalars."""
        if val is None or isinstance(val, (bool, int, float, str)):
            return val
        if isinstance(val, dict):
            vtype = val.get("type")
            if vtype == "enum":
                return str(val.get("value"))
            if vtype in ("path", "path.serialized"):
                return str(val.get("value"))
        return None

    def collect_leaf_scalars(
        self,
        obj: dict[str, Any] | None,
        prefix: str,
        out: dict[str, Any],
        *,
        max_depth: int = 3,
        visited: set[int] | None = None,
    ) -> None:
        """Recursively flatten scalar fields of ``obj`` into ``out`` under ``prefix``."""
        if obj is None or max_depth < 0:
            return
        oid = obj.get("id")
        if visited is None:
            visited = set()
        if oid is not None:
            if int(oid) in visited:
                return
            visited = visited | {int(oid)}

        fields = obj.get("fields")
        if not isinstance(fields, dict):
            return

        for key, raw_val in fields.items():
            if key in IGNORED_EXTRA_FIELDS:
                continue
            full_key = f"{prefix}.{key}" if prefix else key
            if raw_val is None or isinstance(raw_val, (bool, int, float, str)):
                out[full_key] = raw_val
            elif isinstance(raw_val, dict):
                vtype = raw_val.get("type")
                if vtype == "enum":
                    out[full_key] = str(raw_val.get("value"))
                elif vtype == "python":
                    sub = self.by_id.get(int(raw_val["value"]))
                    if sub is not None:
                        self.collect_leaf_scalars(
                            sub,
                            full_key,
                            out,
                            max_depth=max_depth - 1,
                            visited=visited,
                        )
                elif vtype not in ("path", "path.serialized"):
                    # Plain dict of scalars
                    if all(
                        v is None or isinstance(v, (bool, int, float, str))
                        for v in raw_val.values()
                    ):
                        for dk, dv in raw_val.items():
                            out[f"{full_key}.{dk}"] = dv
            elif isinstance(raw_val, list):
                if raw_val and all(
                    isinstance(x, (bool, int, float, str)) for x in raw_val
                ):
                    out[full_key] = ",".join(str(x) for x in raw_val)


def _short_type(obj: dict[str, Any] | None) -> str | None:
    if obj is None:
        return None
    return obj.get("type")


def _extract_optimizer_fields(
    graph: ObjectGraph, learner_fields: dict[str, Any]
) -> dict[str, Any]:
    """Extract primary lr, weight_decay, scheduler, and warmup steps from Learner.optimizers."""
    raw_opts = learner_fields.get("optimizers")
    if not isinstance(raw_opts, list) or not raw_opts:
        return {}

    parsed: list[dict[str, Any]] = []
    for item in raw_opts:
        po = graph.resolve_ref(item)
        if po is None:
            continue
        po_fields = po.get("fields", {})
        opt = graph.resolve_ref(po_fields.get("optimizer"))
        sched = graph.resolve_ref(po_fields.get("scheduler"))
        flt = graph.resolve_ref(po_fields.get("filter"))
        opt_fields = opt.get("fields", {}) if opt else {}
        sched_fields = sched.get("fields", {}) if sched else {}
        flt_type = _short_type(flt) or ""
        flt_includes = flt.get("fields", {}).get("includes") if flt else None
        is_bias_norm_filter = (
            "Regex" in flt_type
            and isinstance(flt_includes, list)
            and any("bias" in str(x) or "norm" in str(x) for x in flt_includes)
        )
        parsed.append(
            {
                "lr": opt_fields.get("lr"),
                "weight_decay": opt_fields.get("weight_decay"),
                "lr_schedule": _short_type(sched),
                "num_warmup_steps": sched_fields.get("num_warmup_steps"),
                "is_bias_norm": is_bias_norm_filter,
            }
        )

    if not parsed:
        return {}

    # Prefer the main (non-bias/norm) ParameterOptimizer group for weight_decay & lr
    main_opt = next((p for p in parsed if not p["is_bias_norm"]), parsed[0])
    result: dict[str, Any] = {
        "lr": main_opt["lr"],
        "weight_decay": main_opt["weight_decay"],
        "lr_schedule": main_opt["lr_schedule"],
        "num_warmup_steps": main_opt["num_warmup_steps"],
    }
    return result


def _extract_retriever_info(
    graph: ObjectGraph, eval_obj: dict[str, Any], eval_tags: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Extract evaluation/retriever settings and locate the scorer object if present."""
    retriever = graph.resolve_ref(eval_obj.get("fields", {}).get("retriever"))
    info: dict[str, Any] = {
        "retriever_class": _short_type(retriever),
        "first_stage": _clean_tag_str(eval_tags.get("first_stage")),
        "eval_top_k": None,
        "plaid_nbits": None,
        "checkpoint": _clean_tag_str(eval_tags.get("checkpoint")),
    }
    scorer_obj: dict[str, Any] | None = None

    if retriever is not None:
        rfields = retriever.get("fields", {})
        info["eval_top_k"] = rfields.get("top_k") or rfields.get("k")
        scorer_obj = graph.resolve_ref(rfields.get("scorer"))

        # Handle Plaid / MicePlaidRetrieverv2 index nbits
        idx_obj = graph.resolve_ref(rfields.get("index"))
        if idx_obj is not None:
            idx_fields = idx_obj.get("fields", {})
            if "nbits" in idx_fields:
                info["plaid_nbits"] = idx_fields.get("nbits")
            elif "n_bits" in idx_fields:
                info["plaid_nbits"] = idx_fields.get("n_bits")
            # Sometimes PlaidIndex is produced by PlaidIndexBuilder task
            if info["plaid_nbits"] is None and idx_obj.get("task") is not None:
                builder = graph.resolve_id(idx_obj.get("task"))
                if builder is not None:
                    bf = builder.get("fields", {})
                    info["plaid_nbits"] = bf.get("nbits") or bf.get("n_bits")

        # Also check nested retriever inside TwoStageRetriever
        if info["plaid_nbits"] is None:
            inner = graph.resolve_ref(rfields.get("retriever"))
            if inner is not None:
                inner_idx = graph.resolve_ref(inner.get("fields", {}).get("index"))
                if inner_idx is not None:
                    info["plaid_nbits"] = inner_idx.get("fields", {}).get(
                        "nbits"
                    ) or inner_idx.get("fields", {}).get("n_bits")

    # Fallback if n_bits was explicitly tagged
    if info["plaid_nbits"] is None and eval_tags.get("n_bits") is not None:
        info["plaid_nbits"] = _to_int_or_none(eval_tags.get("n_bits"))

    return info, scorer_obj


def _locate_learner_from_eval(
    graph: ObjectGraph, eval_obj: dict[str, Any]
) -> dict[str, Any] | None:
    """Follow ``Evaluate -> init-tasks (SimpleModuleLoader / STModuleLoader) -> task (Learner)``."""
    for init_oid in eval_obj.get("init-tasks") or []:
        loader = graph.resolve_id(init_oid)
        if loader is None:
            continue
        task_oid = loader.get("task")
        if task_oid is None:
            continue
        task_obj = graph.resolve_id(task_oid)
        if task_obj is not None and _short_type(task_obj) == "Learner":
            return task_obj
    return None


def extract_config_and_eval_from_job(
    graph: ObjectGraph,
    eval_job_id: str,
    eval_tags: dict[str, Any],
) -> tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Extract ``(config_key, curated_params, extra_params, eval_info)`` for an Evaluate job."""
    eval_obj = graph.by_ident.get(eval_job_id)
    if eval_obj is None:
        raise KeyError(f"Evaluate job {eval_job_id} not found in objects.jsonl")

    eval_info, retriever_scorer = _extract_retriever_info(graph, eval_obj, eval_tags)
    learner_obj = _locate_learner_from_eval(graph, eval_obj)

    curated: dict[str, Any] = {col: None for col in CURATED_PARAM_COLUMNS}
    extra: dict[str, Any] = {}

    scorer_obj = retriever_scorer
    if learner_obj is not None:
        lfields = learner_obj.get("fields", {})
        learner_model = graph.resolve_ref(lfields.get("model"))
        if learner_model is not None:
            scorer_obj = learner_model

        curated["max_epochs"] = lfields.get("max_epochs")
        curated["steps_per_epoch"] = lfields.get("steps_per_epoch")

        # Optimizers
        for k, v in _extract_optimizer_fields(graph, lfields).items():
            curated[k] = v

        # Trainer & loss & trainer hooks (e.g. UtilityRegularizer)
        trainer_obj = graph.resolve_ref(lfields.get("trainer"))
        if trainer_obj is not None:
            tfields = trainer_obj.get("fields", {})
            curated["trainer_class"] = _short_type(trainer_obj)
            curated["batch_size"] = tfields.get("batch_size")
            loss_obj = graph.resolve_ref(tfields.get("lossfn"))
            if loss_obj is not None:
                curated["loss_class"] = _short_type(loss_obj)
                graph.collect_leaf_scalars(loss_obj, "loss", extra, max_depth=2)
            raw_trainer_extra: dict[str, Any] = {}
            graph.collect_leaf_scalars(
                trainer_obj, "trainer", raw_trainer_extra, max_depth=1
            )
            for ek, ev in raw_trainer_extra.items():
                if ek != "trainer.batch_size":
                    extra[ek] = ev

            for hook_ref in tfields.get("hooks") or []:
                hook = graph.resolve_ref(hook_ref)
                if hook is None:
                    continue
                htype = _short_type(hook)
                hfields = hook.get("fields", {})
                if htype == "UtilityRegularizer":
                    curated["lambda_reg"] = hfields.get("lambda_reg")
                    curated["reg_budget"] = hfields.get("budget")
                    curated["l2_reg"] = hfields.get("l2_reg")
                    curated["temp_start"] = hfields.get("temp_start")
                    curated["temp_end"] = hfields.get("temp_end")
                    curated["temp_schedule"] = hfields.get("temp_schedule")
                    curated["temp_anneal_steps"] = hfields.get("temp_anneal_steps")
                    curated["sparsity_threshold"] = hfields.get("sparsity_threshold")
                else:
                    graph.collect_leaf_scalars(
                        hook, f"trainer_hook.{htype}", extra, max_depth=2
                    )

        # Learner hooks (GradientClippingHook, FreezeParameterHook, ...)
        frozen_patterns: list[str] = []
        for hook_ref in lfields.get("hooks") or []:
            hook = graph.resolve_ref(hook_ref)
            if hook is None:
                continue
            htype = _short_type(hook)
            hfields = hook.get("fields", {})
            if htype == "GradientClippingHook":
                curated["grad_clip_max_norm"] = hfields.get("max_norm")
            elif htype == "FreezeParameterHook":
                pat = hfields.get("pattern")
                if pat:
                    frozen_patterns.append(str(pat))
            elif htype != "GradientLogHook":
                graph.collect_leaf_scalars(
                    hook, f"learner_hook.{htype}", extra, max_depth=2
                )
        if frozen_patterns:
            curated["frozen_patterns"] = "; ".join(sorted(set(frozen_patterns)))

        # Learner init-tasks (InitMICEV2FromCheckpoint, InitMICEV2ModernBERTFromHFID, InitMiceWithSAE)
        init_types: list[str] = []
        for init_oid in learner_obj.get("init-tasks") or []:
            it = graph.resolve_id(init_oid)
            if it is None:
                continue
            itype = _short_type(it)
            if itype:
                init_types.append(itype)
            ifields = it.get("fields", {})
            for flag in (
                "freeze_bottom_layers",
                "freeze_top_layers",
                "freeze_utility",
                "freeze_sae",
            ):
                if flag in ifields and ifields[flag] is not None:
                    curated[flag] = ifields[flag]

            ckpt_loader = graph.resolve_ref(ifields.get("checkpoint_loader"))
            if ckpt_loader is not None and ckpt_loader.get("task") is not None:
                parent_learner = graph.resolve_id(ckpt_loader.get("task"))
                if parent_learner is not None and parent_learner.get("identifier"):
                    curated["init_from_learner_id"] = parent_learner["identifier"]

            raw_init_extra: dict[str, Any] = {}
            graph.collect_leaf_scalars(it, f"init.{itype}", raw_init_extra, max_depth=1)
            already_curated_init = {
                "freeze_bottom_layers",
                "freeze_top_layers",
                "freeze_utility",
                "freeze_sae",
            }
            for ek, ev in raw_init_extra.items():
                leaf = ek.rsplit(".", 1)[-1]
                if leaf not in already_curated_init:
                    extra[ek] = ev
        if init_types:
            curated["init_type"] = ", ".join(init_types)

    # Extract scorer fields (ModernBertMiceScorer, STMultiVectorEncoder, HFCrossScorer, ...)
    if scorer_obj is not None:
        sfields = scorer_obj.get("fields", {})
        curated["scorer_class"] = _short_type(scorer_obj)
        curated["hf_id"] = (
            sfields.get("hf_id")
            or sfields.get("model_id")
            or _clean_tag_str(eval_tags.get("base"))
        )

        # Direct ModernBertMiceScorer fields
        direct_scorer_keys = (
            "n_contextualization_layers",
            "n_docs_ctx_layers",
            "n_interaction_layers",
            "bound_bottom_layers",
            "utility_pred",
            "hard_pruning",
            "hard_prune_threshold",
            "utility_temp",
            "utility_bias",
            "gate_target",
            "use_hard_concrete",
            "compress_dim",
            "doc_bottleneck_dim",
            "doc_norm_mode",
            "top_layers_doc_ln",
            "bottom_final_norm",
            "top_final_norm",
            "use_upper_rope",
            "use_cross_attn",
            "head_type",
        )
        for key in direct_scorer_keys:
            if key in sfields:
                curated[key] = sfields[key]

        # Tokenizer lengths (MICEQueryDocTokenizer or STMultiVectorEncoder direct fields)
        tok_obj = graph.resolve_ref(sfields.get("tokenizer"))
        if tok_obj is not None:
            tfields = tok_obj.get("fields", {})
            curated["max_length"] = tfields.get("max_length")
            curated["max_query_length"] = tfields.get("max_query_length")
            curated["max_doc_length"] = tfields.get("max_doc_length")
        else:
            if "query_maxlen" in sfields:
                curated["max_query_length"] = sfields.get("query_maxlen")
            if "doc_maxlen" in sfields:
                curated["max_doc_length"] = sfields.get("doc_maxlen")

        # SAE config
        sae_obj = graph.resolve_ref(sfields.get("sae_config"))
        if sae_obj is not None:
            sae_fields = sae_obj.get("fields", {})
            curated["sae_features"] = sae_fields.get("features")
            curated["sae_k"] = sae_fields.get("k")
            curated["sae_backend"] = sae_fields.get("backend")
            curated["sae_use_pre_bias"] = sae_fields.get("use_pre_bias")
            curated["sae_aux_loss_weight"] = sae_fields.get("aux_loss_weight")
            curated["sae_normalize_codebook"] = sae_fields.get("normalize_codebook")
            curated["sae_normalize_reconstruction"] = sae_fields.get(
                "normalize_reconstruction"
            )
            # Capture any new/future SAE fields (e.g. binary, log_tau, etc.)
            for k, v in sae_fields.items():
                if k not in {
                    "features",
                    "k",
                    "backend",
                    "use_pre_bias",
                    "aux_loss_weight",
                    "normalize_codebook",
                    "normalize_reconstruction",
                }:
                    scalar = graph.unwrap_scalar(v)
                    if scalar is not None:
                        extra[f"sae.{k}"] = scalar

        # Collect any remaining extra leaf fields on scorer
        raw_scorer_extra: dict[str, Any] = {}
        graph.collect_leaf_scalars(scorer_obj, "scorer", raw_scorer_extra, max_depth=2)
        already_curated_scorer = set(direct_scorer_keys) | {
            "hf_id",
            "model_id",
            "query_maxlen",
            "doc_maxlen",
        }
        for ek, ev in raw_scorer_extra.items():
            leaf = ek.split(".", 1)[1] if "." in ek else ek
            if leaf in already_curated_scorer or leaf.startswith(
                ("tokenizer.", "sae_config.")
            ):
                continue
            extra[ek] = ev

    # Preserve `from_experiment` tag if present (handy human-readable parent xp name)
    from_xp = _clean_tag_str(eval_tags.get("from_experiment"))
    if from_xp:
        curated["init_from_experiment"] = from_xp

    # Determine canonical config_key
    if learner_obj is not None and learner_obj.get("identifier"):
        config_key = str(learner_obj["identifier"])
    elif scorer_obj is not None and scorer_obj.get("identifier"):
        config_key = str(scorer_obj["identifier"])
    else:
        first_stage = eval_info["first_stage"] or "unknown"
        config_key = f"first_stage::{first_stage}"

    # Remove keys from extra that duplicate curated values
    extra = {k: v for k, v in extra.items() if v is not None}

    return config_key, curated, extra, eval_info


# ---------------------------------------------------------------------------
# CSV & Tag Normalization Helpers
# ---------------------------------------------------------------------------


def _clean_tag_str(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none"):
        return None
    return s


def _normalize_tag_value(val: Any) -> str:
    """Normalize a tag value from CSV or jobs.jsonl for exact matching."""
    cleaned = _clean_tag_str(val)
    if cleaned is None:
        return ""
    # Normalize numeric formatting differences (e.g. "0.0" vs 0, "1e-05" vs 0.00001)
    if cleaned.lower() in ("true", "false"):
        return cleaned.lower()
    try:
        num = float(cleaned)
        if math.isfinite(num):
            if num.is_integer():
                return str(int(num))
            return f"{num:.12g}"
    except ValueError:
        pass
    return cleaned


def _to_float_or_none(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _to_int_or_none(val: Any) -> int | None:
    f = _to_float_or_none(val)
    if f is None:
        return None
    return int(round(f))


def _make_eval_key(eval_info: dict[str, Any]) -> str:
    parts = [
        f"fs={eval_info.get('first_stage') or ''}",
        f"ret={eval_info.get('retriever_class') or ''}",
        f"k={eval_info.get('eval_top_k') or ''}",
        f"nbits={eval_info.get('plaid_nbits') or ''}",
        f"ckpt={eval_info.get('checkpoint') or ''}",
    ]
    return "|".join(parts)


def _extract_metrics_from_row(
    row: pd.Series, metric_columns: Sequence[str]
) -> tuple[dict[str, float | None], dict[str, float]]:
    """Map raw CSV metric columns to canonical SQLite metric columns + extra_metrics."""
    canonical: dict[str, float | None] = {k: None for k in METRIC_SQL_TO_DISPLAY}
    extra_metrics: dict[str, float] = {}

    for col in metric_columns:
        val = _to_float_or_none(row[col])
        if val is None:
            continue
        if col in METRIC_DISPLAY_TO_SQL:
            canonical[METRIC_DISPLAY_TO_SQL[col]] = val
        elif "index_size" in col.lower():
            # Prefer Plaid/Sparse index_size; keep first non-null in index_size_mb and all in extra
            if canonical["index_size_mb"] is None:
                canonical["index_size_mb"] = val
            extra_metrics[col] = val
        elif "latency" in col.lower():
            if canonical["latency_ms"] is None:
                canonical["latency_ms"] = val
            extra_metrics[col] = val
        else:
            extra_metrics[col] = val

    return canonical, extra_metrics


def _load_status_and_env(
    run_dir: Path,
) -> tuple[str | None, str | None, str | None, str | None, str | None]:
    """Read started_at, ended_at, status from status.json and git info from environment.json."""
    started_at = ended_at = status_str = git_commit = git_branch = None

    status_path = run_dir / "status.json"
    if status_path.is_file():
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
            started_at = status.get("started_at")
            ended_at = status.get("ended_at")
            status_str = status.get("status")
        except Exception as exc:
            logger.warning("Failed to parse %s: %s", status_path, exc)

    env_path = run_dir / "environment.json"
    if env_path.is_file():
        try:
            env = json.loads(env_path.read_text(encoding="utf-8"))
            projects = env.get("projects")
            if isinstance(projects, list) and projects:
                first_proj = projects[0]
                if isinstance(first_proj, dict):
                    git_commit = first_proj.get("commit_short") or first_proj.get(
                        "commit"
                    )
                    git_branch = first_proj.get("branch")
        except Exception as exc:
            logger.warning("Failed to parse %s: %s", env_path, exc)

    return started_at, ended_at, status_str, git_commit, git_branch


def parse_experiment_run(
    run_ref: ExperimentRunRef, workspace: str
) -> ParsedExperimentRun:
    """Parse one experiment run (``raw_results.csv`` + ``jobs.jsonl`` + ``objects.jsonl``)."""
    started_at, ended_at, status_str, git_commit, git_branch = _load_status_and_env(
        run_ref.run_dir
    )

    # 1. Load jobs.jsonl (filter to Evaluate jobs)
    eval_jobs: list[dict[str, Any]] = []
    with (run_ref.run_dir / "jobs.jsonl").open("r", encoding="utf-8") as fp:
        for line in fp:
            stripped = line.strip()
            if not stripped:
                continue
            job = json.loads(stripped)
            if "evaluate" in str(job.get("task_id", "")).lower():
                eval_jobs.append(job)

    # 2. Load objects.jsonl
    graph = ObjectGraph.from_jsonl(run_ref.run_dir / "objects.jsonl")

    # 3. Load raw_results.csv (keep strings raw so tag formatting matches cleanly)
    df = pd.read_csv(run_ref.raw_csv_path, dtype=str)
    if df.empty or "dataset" not in df.columns:
        logger.warning(
            "Experiment %s/%s has empty or dataset-less raw_results.csv; skipping",
            run_ref.experiment_id,
            run_ref.run_id,
        )
        return ParsedExperimentRun(
            workspace=workspace,
            experiment_id=run_ref.experiment_id,
            run_id=run_ref.run_id,
            started_at=started_at,
            ended_at=ended_at,
            status=status_str,
            git_commit=git_commit,
            git_branch=git_branch,
        )

    # Exact tag column detection directly from Evaluate jobs in jobs.jsonl
    job_tag_keys: set[str] = set()
    evaluated_datasets: set[str] = set()
    for job in eval_jobs:
        tags = job.get("tags") or {}
        job_tag_keys.update(tags.keys())
        ds = _clean_tag_str(tags.get("dataset"))
        if ds:
            evaluated_datasets.add(ds)

    model_tag_cols = sorted(
        col for col in df.columns if col != "dataset" and col in job_tag_keys
    )
    metric_cols = [
        col for col in df.columns if col != "dataset" and col not in job_tag_keys
    ]

    # Index Evaluate jobs by (dataset, model_tags) and by model_tags alone (for aggregates)
    exact_index: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    model_index: dict[tuple[str, ...], dict[str, Any]] = {}
    collision_count = 0
    for job in eval_jobs:
        tags = job.get("tags") or {}
        ds = _normalize_tag_value(tags.get("dataset"))
        sig = tuple(_normalize_tag_value(tags.get(c)) for c in model_tag_cols)
        if ds:
            if (ds, sig) in exact_index and exact_index[(ds, sig)]["job_id"] != job[
                "job_id"
            ]:
                collision_count += 1
            exact_index[(ds, sig)] = job
        if sig not in model_index:
            model_index[sig] = job
    if collision_count > 0:
        logger.warning(
            "%s/%s: %d Evaluate job(s) shared identical tag signatures in jobs.jsonl",
            run_ref.experiment_id,
            run_ref.run_id,
            collision_count,
        )

    # Precompute normalized tag dicts per unique model signature for aggregate subset fallback
    unique_model_jobs: list[tuple[dict[str, str], dict[str, Any]]] = [
        ({c: v for c, v in zip(model_tag_cols, sig)}, job)
        for sig, job in model_index.items()
    ]

    # Cache extracted config/eval info per matched job_id
    job_extract_cache: dict[
        str, tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]
    ] = {}

    parsed = ParsedExperimentRun(
        workspace=workspace,
        experiment_id=run_ref.experiment_id,
        run_id=run_ref.run_id,
        started_at=started_at,
        ended_at=ended_at,
        status=status_str,
        git_commit=git_commit,
        git_branch=git_branch,
    )

    unmatched_count = 0
    for _, row in df.iterrows():
        dataset = _clean_tag_str(row["dataset"])
        if not dataset:
            continue
        is_aggregate = dataset not in evaluated_datasets
        sig = tuple(_normalize_tag_value(row[c]) for c in model_tag_cols)

        matched_job = exact_index.get((_normalize_tag_value(dataset), sig))
        if matched_job is None:
            matched_job = model_index.get(sig)
        if matched_job is None and is_aggregate:
            # Aggregate rows created by groupby(grid_keys) may leave non-grid tags
            # (e.g. `features`, `model` from nested tasks) blank. Match on non-empty tags,
            # preferring non-baseline jobs when `base` is present and baseline jobs when `base` is blank.
            non_empty = {c: v for c, v in zip(model_tag_cols, sig) if v != ""}
            row_has_scorer = bool(non_empty.get("base") or non_empty.get("scorer"))
            cands = [
                job
                for j_tags, job in unique_model_jobs
                if bool(j_tags.get("base") or j_tags.get("scorer")) == row_has_scorer
                and all(j_tags.get(c, "") == v for c, v in non_empty.items())
            ]
            if len(cands) == 1:
                matched_job = cands[0]
            elif len(cands) > 1:
                # If all candidate jobs share the same learner/config_key, pick the first safely
                matched_job = cands[0]
                logger.debug(
                    "%s/%s: aggregate row dataset=%s matched %d candidate jobs via non-empty tags; using %s",
                    run_ref.experiment_id,
                    run_ref.run_id,
                    dataset,
                    len(cands),
                    matched_job["job_id"][:12],
                )

        if matched_job is None:
            unmatched_count += 1
            continue

        eval_job_id = str(matched_job["job_id"])
        eval_tags = matched_job.get("tags") or {}

        if eval_job_id not in job_extract_cache:
            try:
                job_extract_cache[eval_job_id] = extract_config_and_eval_from_job(
                    graph, eval_job_id, eval_tags
                )
            except KeyError as exc:
                logger.warning(
                    "%s/%s: %s (skipping row for dataset=%s)",
                    run_ref.experiment_id,
                    run_ref.run_id,
                    exc,
                    dataset,
                )
                continue

        config_key, curated_params, extra_params, eval_info = job_extract_cache[
            eval_job_id
        ]

        # First-stage-only baseline detection: no `base` tag AND retriever has no scorer
        if (
            curated_params["scorer_class"] is None
            and _clean_tag_str(eval_tags.get("base")) is None
        ):
            fs_name = eval_info["first_stage"] or _clean_tag_str(
                row["first_stage"] if "first_stage" in df.columns else None
            )
            config_key = f"first_stage::{fs_name or 'unknown'}"
            curated_params = dict(curated_params)
            curated_params["scorer_class"] = "FirstStageBaseline"
            curated_params["hf_id"] = fs_name

        if config_key not in parsed.model_configs:
            parsed.model_configs[config_key] = {
                **curated_params,
                "extra_params_json": json.dumps(
                    extra_params, sort_keys=True, default=str
                ),
            }

        canonical_metrics, extra_metrics = _extract_metrics_from_row(row, metric_cols)
        seed_val = _clean_tag_str(row["seed"]) if "seed" in df.columns else None
        if seed_val is None:
            seed_val = _clean_tag_str(eval_tags.get("seed"))

        parsed.eval_rows.append(
            {
                "workspace": workspace,
                "experiment_id": run_ref.experiment_id,
                "run_id": run_ref.run_id,
                "config_key": config_key,
                "eval_job_id": None if is_aggregate else eval_job_id,
                "eval_key": _make_eval_key(eval_info),
                "dataset": dataset,
                "is_aggregate": int(is_aggregate),
                "first_stage": eval_info["first_stage"],
                "retriever_class": eval_info["retriever_class"],
                "eval_top_k": eval_info["eval_top_k"],
                "plaid_nbits": eval_info["plaid_nbits"],
                "checkpoint": eval_info["checkpoint"],
                "seed": seed_val or "",
                **canonical_metrics,
                "extra_metrics_json": json.dumps(
                    extra_metrics, sort_keys=True, default=str
                ),
            }
        )

    if unmatched_count > 0:
        logger.warning(
            "%s/%s: %d rows in raw_results.csv could not be matched to jobs.jsonl",
            run_ref.experiment_id,
            run_ref.run_id,
            unmatched_count,
        )

    return parsed


# ---------------------------------------------------------------------------
# SQLite Database & Atomic Parquet Export
# ---------------------------------------------------------------------------


def _build_schema_sql() -> str:
    curated_defs = ",\n    ".join(f'"{col}" TEXT' for col in CURATED_PARAM_COLUMNS)
    return f"""
    CREATE TABLE IF NOT EXISTS experiments (
        workspace TEXT NOT NULL,
        experiment_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        started_at TEXT,
        ended_at TEXT,
        status TEXT,
        git_commit TEXT,
        git_branch TEXT,
        ingested_at TEXT NOT NULL,
        PRIMARY KEY (workspace, experiment_id, run_id)
    );

    CREATE TABLE IF NOT EXISTS model_configs (
        config_key TEXT PRIMARY KEY,
        {curated_defs},
        extra_params_json TEXT
    );

    CREATE TABLE IF NOT EXISTS eval_results (
        workspace TEXT NOT NULL,
        experiment_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        config_key TEXT NOT NULL,
        eval_job_id TEXT,
        eval_key TEXT NOT NULL,
        dataset TEXT NOT NULL,
        is_aggregate INTEGER NOT NULL,
        first_stage TEXT,
        retriever_class TEXT,
        eval_top_k INTEGER,
        plaid_nbits INTEGER,
        checkpoint TEXT,
        seed TEXT NOT NULL,
        ndcg_10 REAL,
        ndcg_20 REAL,
        rr_10 REAL,
        success_5 REAL,
        r_100 REAL,
        sparsity REAL,
        index_size_mb REAL,
        latency_ms REAL,
        extra_metrics_json TEXT,
        PRIMARY KEY (workspace, experiment_id, run_id, config_key, eval_key, dataset, seed),
        FOREIGN KEY (config_key) REFERENCES model_configs(config_key)
    );

    CREATE INDEX IF NOT EXISTS idx_eval_dataset ON eval_results(dataset);
    CREATE INDEX IF NOT EXISTS idx_eval_config ON eval_results(config_key);
    """


def _serialize_cell(val: Any) -> Any:
    """Serialize Python scalar values cleanly for SQLite storage."""
    if val is None:
        return None
    if isinstance(val, bool):
        return "true" if val else "false"
    return val


STRING_ID_COLUMNS: frozenset[str] = frozenset(
    {
        "config_key",
        "eval_job_id",
        "eval_key",
        "git_commit",
        "git_branch",
        "seed",
        "run_id",
        "init_from_learner_id",
        "init_from_experiment",
        "experiment_id",
        "experiments_list",
        "workspace",
        "dataset",
        "hf_id",
        "first_stage",
        "checkpoint",
        "scorer_class",
        "trainer_class",
        "loss_class",
        "retriever_class",
        "init_type",
        "frozen_patterns",
    }
)


def _coerce_column_types(df: pd.DataFrame) -> pd.DataFrame:
    """Restore numeric and boolean dtypes on columns stored as TEXT in SQLite."""
    out = df.copy()
    for col in out.columns:
        if col in STRING_ID_COLUMNS:
            continue
        series = out[col]
        if series.dtype != object and not pd.api.types.is_string_dtype(series):
            continue
        non_null = series.dropna()
        if non_null.empty:
            continue
        # Detect booleans ("true"/"false")
        lower_vals = set(non_null.astype(str).str.lower().unique())
        if lower_vals.issubset({"true", "false"}):
            out[col] = series.map(
                lambda x: None if pd.isna(x) else str(x).lower() == "true"
            ).astype("boolean")
            continue
        # Detect numerics (only if every non-null value parses cleanly as float)
        converted = pd.to_numeric(non_null, errors="coerce")
        if converted.notna().all():
            full_num = pd.to_numeric(series, errors="coerce")
            # Keep integers as nullable Int64 when all values are whole numbers
            finite = full_num.dropna()
            if (
                not finite.empty
                and (finite % 1 == 0).all()
                and (finite.abs() < 2**53).all()
            ):
                out[col] = full_num.astype("Int64")
            else:
                out[col] = full_num.astype("float64")
    return out


def _promote_varying_extra_params(
    df: pd.DataFrame, extra_json_series: pd.Series
) -> tuple[pd.DataFrame, list[str]]:
    """Auto-promote any key inside ``extra_params_json`` that varies across ``df``."""
    parsed_dicts: list[dict[str, Any]] = []
    all_keys: set[str] = set()
    for raw in extra_json_series:
        if raw and isinstance(raw, str):
            d = json.loads(raw)
            parsed_dicts.append(d)
            all_keys.update(d.keys())
        else:
            parsed_dicts.append({})

    promoted_cols: dict[str, list[Any]] = {}
    existing_cols = set(df.columns)
    scorer_classes = (
        df["scorer_class"].fillna("").astype(str).tolist()
        if "scorer_class" in df.columns
        else [""] * len(df)
    )
    for key in sorted(all_keys):
        col_name = key.replace(".", "__")
        if col_name in existing_cols:
            continue
        vals = [d.get(key) for d in parsed_dicts]
        non_null_distinct = {str(v) for v in vals if v is not None}
        if len(non_null_distinct) > 1:
            promoted_cols[col_name] = vals
            continue
        # Also promote if present vs absent varies within the same scorer_class
        # (e.g. an optional sub-config flag like sae.binary=True vs None on ModernBertMiceScorer),
        # without being fooled by FirstStageBaseline rows having None for every scorer field.
        by_class: dict[str, set[bool]] = {}
        for sc, v in zip(scorer_classes, vals):
            by_class.setdefault(sc, set()).add(v is not None)
        if any(len(pres) > 1 for pres in by_class.values()):
            promoted_cols[col_name] = vals

    if not promoted_cols:
        return df, []

    extra_df = _coerce_column_types(pd.DataFrame(promoted_cols, index=df.index))
    return pd.concat([df, extra_df], axis=1), list(promoted_cols.keys())


def _safe_pivot_prefix(dataset_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", dataset_name).strip("_")


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, path)


class ResultsDatabase:
    """SQLite ground-truth store + deduplicated Parquet exporter."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def initialize(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_build_schema_sql())

    def ingest_runs(self, runs: Sequence[ParsedExperimentRun]) -> None:
        """Upsert parsed experiment runs, model configs, and eval rows into SQLite."""
        now_iso = datetime.now(timezone.utc).isoformat()
        model_cols = ("config_key", *CURATED_PARAM_COLUMNS, "extra_params_json")
        model_placeholders = ", ".join("?" for _ in model_cols)
        model_col_sql = ", ".join(f'"{c}"' for c in model_cols)

        eval_cols = (
            "workspace",
            "experiment_id",
            "run_id",
            "config_key",
            "eval_job_id",
            "eval_key",
            "dataset",
            "is_aggregate",
            "first_stage",
            "retriever_class",
            "eval_top_k",
            "plaid_nbits",
            "checkpoint",
            "seed",
            "ndcg_10",
            "ndcg_20",
            "rr_10",
            "success_5",
            "r_100",
            "sparsity",
            "index_size_mb",
            "latency_ms",
            "extra_metrics_json",
        )
        eval_placeholders = ", ".join("?" for _ in eval_cols)
        eval_col_sql = ", ".join(f'"{c}"' for c in eval_cols)

        with self._connect() as conn:
            for run in runs:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO experiments (
                        workspace, experiment_id, run_id, started_at, ended_at,
                        status, git_commit, git_branch, ingested_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run.workspace,
                        run.experiment_id,
                        run.run_id,
                        run.started_at,
                        run.ended_at,
                        run.status,
                        run.git_commit,
                        run.git_branch,
                        now_iso,
                    ),
                )

                for config_key, cfg in run.model_configs.items():
                    values = [
                        config_key,
                        *(_serialize_cell(cfg.get(c)) for c in CURATED_PARAM_COLUMNS),
                        cfg.get("extra_params_json"),
                    ]
                    conn.execute(
                        f"INSERT OR REPLACE INTO model_configs ({model_col_sql}) VALUES ({model_placeholders})",
                        values,
                    )

                for row in run.eval_rows:
                    values = [row.get(c) for c in eval_cols]
                    conn.execute(
                        f"INSERT OR REPLACE INTO eval_results ({eval_col_sql}) VALUES ({eval_placeholders})",
                        values,
                    )

    def build_dataframes(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Build ``(df_raw, df_mean, df_wide)`` from SQLite with auto-promoted varying params."""
        curated_select = ", ".join(f'mc."{c}"' for c in CURATED_PARAM_COLUMNS)
        query = f"""
            SELECT
                er.workspace,
                er.experiment_id,
                er.run_id,
                e.started_at,
                e.ended_at,
                e.git_commit,
                e.git_branch,
                er.config_key,
                er.eval_job_id,
                er.eval_key,
                er.dataset,
                er.is_aggregate,
                er.first_stage,
                er.retriever_class,
                er.eval_top_k,
                er.plaid_nbits,
                er.checkpoint,
                er.seed,
                er.ndcg_10,
                er.ndcg_20,
                er.rr_10,
                er.success_5,
                er.r_100,
                er.sparsity,
                er.index_size_mb,
                er.latency_ms,
                {curated_select},
                mc.extra_params_json
            FROM eval_results er
            JOIN experiments e
              ON er.workspace = e.workspace
             AND er.experiment_id = e.experiment_id
             AND er.run_id = e.run_id
            JOIN model_configs mc
              ON er.config_key = mc.config_key
            ORDER BY e.started_at ASC, er.experiment_id ASC, er.dataset ASC
        """
        with self._connect() as conn:
            raw_df = pd.read_sql_query(query, conn)

        if raw_df.empty:
            empty = pd.DataFrame()
            return empty, empty, empty

        # Rename SQL metric columns to IR display names
        raw_df = raw_df.rename(columns=METRIC_SQL_TO_DISPLAY)
        raw_df["is_aggregate"] = raw_df["is_aggregate"].astype(bool)

        # Restore numeric & boolean dtypes
        raw_df = _coerce_column_types(raw_df)

        # Auto-promote varying extra parameters from extra_params_json
        extra_series = raw_df.pop("extra_params_json")
        raw_df, promoted_cols = _promote_varying_extra_params(raw_df, extra_series)
        if promoted_cols:
            logger.info(
                "Auto-promoted %d varying extra parameters: %s",
                len(promoted_cols),
                ", ".join(promoted_cols),
            )

        # ------------------------------------------------------------------
        # Build deduplicated, seed-averaged `results_mean`
        # Group key: (config_key, eval_key, dataset)
        # ------------------------------------------------------------------
        param_cols_all = [
            *CURATED_PARAM_COLUMNS,
            *promoted_cols,
        ]
        eval_meta_cols = [
            "first_stage",
            "retriever_class",
            "eval_top_k",
            "plaid_nbits",
            "checkpoint",
        ]

        # Sort chronologically so `.first()` picks earliest started_at / origin experiment
        sorted_raw = raw_df.sort_values(
            by=["started_at", "experiment_id", "seed"],
            ascending=[True, True, True],
            na_position="last",
        )

        # First deduplicate identical (config_key, eval_key, dataset, seed) across experiments
        # so the same trained seed evaluated in 2 experiments isn't double-counted in mean/std!
        per_seed_dedup = sorted_raw.drop_duplicates(
            subset=["config_key", "eval_key", "dataset", "seed"], keep="first"
        )

        # Provenance across ALL experiments containing (config_key, eval_key, dataset)
        prov_rows = []
        for (cfg_k, ev_k, ds), grp in sorted_raw.groupby(
            ["config_key", "eval_key", "dataset"], sort=False, dropna=False
        ):
            exps = sorted(grp["experiment_id"].dropna().unique().tolist())
            started_vals = grp["started_at"].dropna()
            first_seen = started_vals.min() if not started_vals.empty else None
            # Prefer earliest non-debug experiment_id as canonical origin label
            non_debug = grp[~grp["experiment_id"].str.startswith("debug")]
            canon_row = non_debug.iloc[0] if not non_debug.empty else grp.iloc[0]
            prov_rows.append(
                {
                    "config_key": cfg_k,
                    "eval_key": ev_k,
                    "dataset": ds,
                    "workspace": canon_row["workspace"],
                    "experiment_id": canon_row["experiment_id"],
                    "run_id": canon_row["run_id"],
                    "first_seen_at": first_seen,
                    "git_commit": canon_row["git_commit"],
                    "git_branch": canon_row["git_branch"],
                    "is_aggregate": bool(canon_row["is_aggregate"]),
                    "experiments_list": ", ".join(exps),
                    "n_experiments": len(exps),
                }
            )
        prov_df = pd.DataFrame(prov_rows)

        # Aggregate metrics across unique seeds
        metric_display_cols = list(METRIC_SQL_TO_DISPLAY.values())
        seed_groups = per_seed_dedup.groupby(
            ["config_key", "eval_key", "dataset"], sort=False, dropna=False
        )
        mean_metrics = seed_groups[metric_display_cols].mean().reset_index()
        std_metrics = (
            seed_groups[["nDCG@10", "sparsity"]]
            .std(ddof=0)
            .rename(columns={"nDCG@10": "nDCG@10_std", "sparsity": "sparsity_std"})
            .reset_index()
        )
        n_seeds = seed_groups["seed"].nunique().rename("n_seeds").reset_index()
        meta_first = seed_groups[eval_meta_cols + param_cols_all].first().reset_index()

        mean_df = (
            prov_df.merge(n_seeds, on=["config_key", "eval_key", "dataset"])
            .merge(mean_metrics, on=["config_key", "eval_key", "dataset"])
            .merge(std_metrics, on=["config_key", "eval_key", "dataset"])
            .merge(meta_first, on=["config_key", "eval_key", "dataset"])
        )

        # Reorder columns cleanly for Perspective
        lead_cols = [
            "experiment_id",
            "dataset",
            "is_aggregate",
            "nDCG@10",
            "nDCG@10_std",
            "sparsity",
            "sparsity_std",
            "RR@10",
            "Success@5",
            "nDCG@20",
            "R@100",
            "index_size_mb",
            "latency_ms",
            "n_seeds",
            "first_seen_at",
            "scorer_class",
            "hf_id",
            "first_stage",
            "checkpoint",
        ]
        ordered_mean = [c for c in lead_cols if c in mean_df.columns] + [
            c for c in mean_df.columns if c not in lead_cols
        ]
        mean_df = mean_df[ordered_mean]

        # ------------------------------------------------------------------
        # Build 1-row-per-(config_key, eval_key) leaderboard `results_wide`
        # ------------------------------------------------------------------
        wide_rows = []
        for (cfg_k, ev_k), grp in mean_df.groupby(
            ["config_key", "eval_key"], sort=False, dropna=False
        ):
            first = grp.iloc[0]
            all_exps: set[str] = set()
            for s in grp["experiments_list"].dropna():
                all_exps.update(x.strip() for x in str(s).split(",") if x.strip())

            rec: dict[str, Any] = {
                "experiment_id": first["experiment_id"],
                "first_seen_at": grp["first_seen_at"].dropna().min()
                if grp["first_seen_at"].notna().any()
                else None,
                "n_datasets": int((~grp["is_aggregate"]).sum()),
                "n_seeds": int(grp["n_seeds"].max()),
                "workspace": first["workspace"],
                "run_id": first["run_id"],
                "git_commit": first["git_commit"],
                "git_branch": first["git_branch"],
                "experiments_list": ", ".join(sorted(all_exps)),
                "n_experiments": len(all_exps),
                "config_key": cfg_k,
                "eval_key": ev_k,
            }
            for col in eval_meta_cols + param_cols_all:
                rec[col] = first[col]

            # Pivot key aggregate datasets into side-by-side columns
            by_ds = grp.set_index("dataset")
            for ds_name in WIDE_PIVOT_DATASETS:
                if ds_name not in by_ds.index:
                    continue
                ds_row = by_ds.loc[ds_name]
                if isinstance(ds_row, pd.DataFrame):
                    ds_row = ds_row.iloc[0]
                prefix = _safe_pivot_prefix(ds_name)
                for m in WIDE_PIVOT_METRICS:
                    val = ds_row.get(m)
                    if pd.notna(val):
                        rec[f"{prefix}__{m}"] = float(val)

            wide_rows.append(rec)

        wide_df = pd.DataFrame(wide_rows)
        if not wide_df.empty:
            # Place pivoted metric columns near the front right after experiment_id
            pivot_cols = [
                c
                for c in wide_df.columns
                if "__" in c and any(c.endswith(f"__{m}") for m in WIDE_PIVOT_METRICS)
            ]
            front = [
                "experiment_id",
                *pivot_cols,
                "n_datasets",
                "n_seeds",
                "first_seen_at",
                "scorer_class",
                "hf_id",
                "first_stage",
                "checkpoint",
            ]
            ordered_wide = [c for c in front if c in wide_df.columns] + [
                c for c in wide_df.columns if c not in front
            ]
            wide_df = wide_df[ordered_wide]

        return raw_df, mean_df, wide_df


def build_workspace_db(
    workspace_path: Path,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Scan ``<workspace_path>/experiments/`` on the host and atomically write SQLite + Parquet.

    Writes:
    - ``<out_dir>/experiments.sqlite``
    - ``<out_dir>/results_mean.parquet``
    - ``<out_dir>/results_wide.parquet``
    - ``<out_dir>/results_raw.parquet``
    """
    workspace_path = Path(workspace_path).expanduser().resolve()
    workspace_name = workspace_path.name
    experiments_root = workspace_path / "experiments"
    target_dir = (
        Path(out_dir).expanduser().resolve()
        if out_dir
        else (workspace_path / "results_db")
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    run_refs = discover_latest_runs(experiments_root)
    parsed_runs: list[ParsedExperimentRun] = []
    for ref in run_refs:
        logger.info("Parsing %s/%s ...", ref.experiment_id, ref.run_id)
        parsed_runs.append(parse_experiment_run(ref, workspace=workspace_name))

    # Build SQLite into a staging file and atomically swap into place
    tmp_db_path = target_dir / f"{DB_FILENAME}.tmp"
    if tmp_db_path.exists():
        tmp_db_path.unlink()

    db = ResultsDatabase(tmp_db_path)
    db.initialize()
    db.ingest_runs(parsed_runs)
    raw_df, mean_df, wide_df = db.build_dataframes()

    final_db_path = target_dir / DB_FILENAME
    os.replace(tmp_db_path, final_db_path)

    _write_parquet_atomic(raw_df, target_dir / PARQUET_RAW)
    _write_parquet_atomic(mean_df, target_dir / PARQUET_MEAN)
    _write_parquet_atomic(wide_df, target_dir / PARQUET_WIDE)

    summary = {
        "workspace": workspace_name,
        "out_dir": str(target_dir),
        "experiments_ingested": len(parsed_runs),
        "raw_rows": len(raw_df),
        "mean_rows": len(mean_df),
        "wide_rows": len(wide_df),
    }
    logger.info(
        "Built results DB at %s: %d experiments, %d raw rows, %d mean rows, %d wide models",
        target_dir,
        summary["experiments_ingested"],
        summary["raw_rows"],
        summary["mean_rows"],
        summary["wide_rows"],
    )
    return summary


# ---------------------------------------------------------------------------
# Remote Build Trigger, Local Pull & Perspective Table Registration
# ---------------------------------------------------------------------------


def pull_workspace_db(
    workspace_id: str,
    local_root: Path = DEFAULT_LOCAL_DB_ROOT,
    *,
    remote_build: bool = False,
    remote_repo: str | None = None,
) -> Path:
    """Pull pre-built ``results_db/`` artifacts from a configured Experimaestro workspace.

    Uses ``experimaestro.settings.find_workspace(workspace=workspace_id)`` to resolve
    host, SSH options, and workspace path. When ``remote_build=True``, triggers
    ``scripts/aggregate_results.py build --workspace-path <ws.path>`` over SSH first.
    """
    from experimaestro.settings import find_workspace

    ws = find_workspace(workspace=workspace_id)
    ws_path = Path(ws.path)
    local_ws_dir = Path(local_root) / ws.id
    local_ws_dir.mkdir(parents=True, exist_ok=True)

    if not ws.is_remote:
        if remote_build:
            build_workspace_db(ws_path, out_dir=local_ws_dir)
            return local_ws_dir
        src_dir = ws_path / "results_db"
        if not src_dir.is_dir():
            raise FileNotFoundError(
                f"Local workspace results_db not found at {src_dir}. "
                f"Run with --remote-build or `build --workspace-path {ws_path}` first."
            )
        for fname in ALL_DB_ARTIFACTS:
            src = src_dir / fname
            if not src.is_file():
                raise FileNotFoundError(f"Missing expected artifact: {src}")
            dst = local_ws_dir / fname
            dst.write_bytes(src.read_bytes())
        return local_ws_dir

    ssh_cfg = ws.ssh
    assert ssh_cfg is not None, f"Remote workspace {ws.id} has no SSH configuration"
    host = ssh_cfg.host
    ssh_opts = list(ssh_cfg.options or [])

    if remote_build:
        repo = remote_repo or os.environ.get("XPM_REMOTE_REPO", DEFAULT_REMOTE_REPO)
        remote_cmd = (
            f"cd {shlex.quote(repo)} && "
            f"uv run --no-sync python scripts/aggregate_results.py build "
            f"--workspace-path {shlex.quote(str(ws_path))}"
        )
        ssh_cmd = ["ssh", *ssh_opts, host, remote_cmd]
        logger.info("Triggering host-side build on %s: %s", host, remote_cmd)
        subprocess.run(ssh_cmd, check=True)

    # Pull only the 4 compact files from <ws.path>/results_db/
    rsync_cmd = [
        "rsync",
        "-az",
        "--info=progress2",
        *(
            [
                "-e",
                "ssh " + " ".join(shlex.quote(opt) for opt in ssh_opts),
            ]
            if ssh_opts
            else []
        ),
        *[f"{host}:{ws_path}/results_db/{fname}" for fname in ALL_DB_ARTIFACTS],
        f"{local_ws_dir}/",
    ]
    logger.info(
        "Pulling results DB from %s:%s/results_db/ -> %s", host, ws_path, local_ws_dir
    )
    subprocess.run(rsync_cmd, check=True)
    return local_ws_dir


def make_compact_view(df: pd.DataFrame) -> pd.DataFrame:
    """Drop hyperparameter columns that never vary across scorer runs.

    Always preserves core identity, provenance, evaluation-setting, and metric
    columns so the resulting Perspective table stays concise (~15-25 columns)
    instead of showing dozens of constant curated fields.
    """
    if df.empty:
        return df

    always_keep = {
        "experiment_id",
        "dataset",
        "is_aggregate",
        "nDCG@10",
        "nDCG@10_std",
        "sparsity",
        "sparsity_std",
        "RR@10",
        "Success@5",
        "nDCG@20",
        "R@100",
        "index_size_mb",
        "latency_ms",
        "n_seeds",
        "n_datasets",
        "first_seen_at",
        "config_key",
        "eval_key",
        "experiments_list",
        "scorer_class",
        "hf_id",
        "first_stage",
        "checkpoint",
    }

    # Evaluate parameter variance on scorer rows (ignoring FirstStageBaseline NaNs)
    if "scorer_class" in df.columns:
        scorers = df[df["scorer_class"] != "FirstStageBaseline"]
        check_df = scorers if not scorers.empty else df
    else:
        check_df = df

    def _varies_meaningfully(col: str) -> bool:
        # 2+ distinct non-null values across scorers -> always interesting
        if check_df[col].nunique(dropna=True) > 1:
            return True
        # Otherwise only interesting if present vs absent varies *within* a single scorer_class
        # (e.g. sae_features or doc_bottleneck_dim set on some MICE runs and None on others),
        # NOT merely because MICE has a constant field that ColBERT lacks.
        if "scorer_class" in check_df.columns:
            for _, grp in check_df.groupby("scorer_class", dropna=False):
                if grp[col].nunique(dropna=False) > 1:
                    return True
            return False
        return check_df[col].nunique(dropna=False) > 1

    keep_cols: list[str] = []
    for col in df.columns:
        if col in always_keep or any(
            col.endswith(f"__{m}") for m in WIDE_PIVOT_METRICS
        ):
            keep_cols.append(col)
            continue
        # Skip legacy redundant init.*.scorer.* columns if reading an older pulled Parquet
        if col.startswith("init__") and "__scorer__" in col:
            continue
        if col in ("workspace", "run_id", "git_commit", "git_branch", "n_experiments"):
            if df[col].nunique(dropna=False) > 1:
                keep_cols.append(col)
            continue
        if _varies_meaningfully(col):
            keep_cols.append(col)

    return df[keep_cols].copy()


def register_perspective_tables(
    workspace_dirs: Sequence[Path],
    tables_root: Path = DEFAULT_LOCAL_DB_ROOT / "tables",
) -> Path:
    """Register merged views, compact views, AND per-experiment ``xp/<experiment_id>`` views for Perspective.

    Writes entry files under ``<tables_root>/entries/`` via ``xpm_mlboard.tables.write_entry``
    while preserving any user-saved Perspective views in ``<tables_root>/views/``.
    """
    from xpm_mlboard.tables import ENTRIES_DIR, write_entry

    tables_root = Path(tables_root).resolve()
    entries_dir = tables_root / ENTRIES_DIR
    data_dir = tables_root / "data"
    xp_data_dir = data_dir / "xp"

    # Clear stale entry registrations (never touch views/)
    if entries_dir.is_dir():
        for old_entry in entries_dir.glob("*.json"):
            old_entry.unlink()
    if xp_data_dir.is_dir():
        for old_pq in xp_data_dir.glob("*.parquet"):
            old_pq.unlink()
    xp_data_dir.mkdir(parents=True, exist_ok=True)

    mean_frames: list[pd.DataFrame] = []
    wide_frames: list[pd.DataFrame] = []
    raw_frames: list[pd.DataFrame] = []

    for ws_dir in workspace_dirs:
        ws_dir = Path(ws_dir)
        for fname, bucket in (
            (PARQUET_MEAN, mean_frames),
            (PARQUET_WIDE, wide_frames),
            (PARQUET_RAW, raw_frames),
        ):
            p = ws_dir / fname
            if p.is_file():
                df = pd.read_parquet(p)
                if not df.empty:
                    bucket.append(df)
            else:
                logger.warning("Expected Parquet file missing in %s: %s", ws_dir, p)

    merged_mean = (
        pd.concat(mean_frames, ignore_index=True) if mean_frames else pd.DataFrame()
    )
    merged_wide = (
        pd.concat(wide_frames, ignore_index=True) if wide_frames else pd.DataFrame()
    )
    merged_raw = (
        pd.concat(raw_frames, ignore_index=True) if raw_frames else pd.DataFrame()
    )
    compact_mean = make_compact_view(merged_mean)
    compact_wide = make_compact_view(merged_wide)

    # Register top-level merged views (compact views first for quick browsing)
    for table_name, df, fname in (
        ("results_compact", compact_mean, PARQUET_COMPACT),
        ("results_wide_compact", compact_wide, PARQUET_WIDE_COMPACT),
        ("results_mean", merged_mean, PARQUET_MEAN),
        ("results_wide", merged_wide, PARQUET_WIDE),
        ("results_raw", merged_raw, PARQUET_RAW),
    ):
        if df.empty:
            logger.warning("Table %s is empty; skipping registration", table_name)
            continue
        df = df.reset_index(drop=True)
        if "row_id" not in df.columns:
            df.insert(0, "row_id", range(len(df)))
        if "learner_id" not in df.columns and "config_key" in df.columns:
            ck_str = df["config_key"].astype(str)
            df["learner_id"] = df["config_key"].where(
                ~ck_str.str.startswith("first_stage::"), None
            )
        for ts_col in ("first_seen_at", "ended_at"):
            if ts_col in df.columns:
                df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
        id_cols = [
            c
            for c in ("row_id", "experiment_id", "experiments_list")
            if c in df.columns
        ]
        metric_cols = [
            c
            for c in df.columns
            if c not in id_cols
            and (
                c in WIDE_PIVOT_METRICS
                or any(
                    c == f"{m}_std" or c.endswith(f"__{m}") for m in WIDE_PIVOT_METRICS
                )
            )
        ]
        param_cols = [
            c
            for c in CURATED_PARAM_COLUMNS
            if c in df.columns and c not in id_cols and c not in metric_cols
        ]
        lead = set(id_cols) | set(metric_cols) | set(param_cols)
        other_cols = [c for c in df.columns if c not in lead]
        df = df[[*id_cols, *metric_cols, *param_cols, *other_cols]]
        out_pq = data_dir / fname
        _write_parquet_atomic(df, out_pq)
        write_entry(
            tables_root,
            {
                "name": table_name,
                "path": str(out_pq.resolve()),
                "format": "parquet",
                "run": None,
                "tags": {},
            },
        )

    # Register one dedicated raw view per experiment: `xp/<experiment_id>`
    n_xp_views = 0
    if not merged_raw.empty and "experiment_id" in merged_raw.columns:
        multi_ws = (
            merged_raw["workspace"].nunique() > 1
            if "workspace" in merged_raw.columns
            else False
        )
        group_cols = ["workspace", "experiment_id"] if multi_ws else ["experiment_id"]
        for key, grp in merged_raw.groupby(group_cols, sort=True):
            if multi_ws:
                ws_name, xp_id = key
                view_name = f"xp/{ws_name}/{xp_id}"
                safe_fname = f"{ws_name}__{xp_id}.parquet"
            else:
                xp_id = key[0] if isinstance(key, tuple) else key
                view_name = f"xp/{xp_id}"
                safe_fname = f"{xp_id}.parquet"

            # Drop columns that are completely null for this experiment so the view stays crisp
            slim = grp.dropna(axis=1, how="all").reset_index(drop=True)
            xp_pq = xp_data_dir / safe_fname
            _write_parquet_atomic(slim, xp_pq)
            write_entry(
                tables_root,
                {
                    "name": view_name,
                    "path": str(xp_pq.resolve()),
                    "format": "parquet",
                    "run": None,
                    "tags": {},
                },
            )
            n_xp_views += 1

    logger.info(
        "Registered Perspective tables in %s: results_mean (%d rows), "
        "results_wide (%d rows), results_raw (%d rows), + %d per-experiment xp/* views",
        tables_root,
        len(merged_mean),
        len(merged_wide),
        len(merged_raw),
        n_xp_views,
    )
    return tables_root


# ---------------------------------------------------------------------------
# Notebook & Terminal Analysis Helpers
# ---------------------------------------------------------------------------


def load_results(
    db_dir: Path | str = DEFAULT_LOCAL_DB_ROOT / "tables" / "data",
    table: str = "mean",
    dataset: str | Sequence[str] | None = None,
    **filters: Any,
) -> pd.DataFrame:
    """Load a Parquet view (``mean``, ``wide``, or ``raw``) with optional dataset & param filters."""
    file_map = {
        "mean": PARQUET_MEAN,
        "wide": PARQUET_WIDE,
        "raw": PARQUET_RAW,
        "compact": PARQUET_COMPACT,
        "wide_compact": PARQUET_WIDE_COMPACT,
    }
    if table not in file_map:
        raise ValueError(f"Unknown table {table!r}; expected one of {tuple(file_map)}")

    base = Path(db_dir)
    pq_path = base / file_map[table]
    if not pq_path.is_file():
        raise FileNotFoundError(
            f"Results Parquet not found at {pq_path}. Run `scripts/aggregate_results.py pull` first."
        )
    df = pd.read_parquet(pq_path)

    if dataset is not None:
        if "dataset" not in df.columns:
            raise ValueError(
                f"Cannot filter by dataset on table={table!r} (no 'dataset' column)"
            )
        if isinstance(dataset, str):
            df = df[df["dataset"] == dataset]
        else:
            df = df[df["dataset"].isin(list(dataset))]

    for col, target in filters.items():
        if col not in df.columns:
            raise KeyError(f"Filter column {col!r} not in columns: {list(df.columns)}")
        if isinstance(target, (list, tuple, set)):
            df = df[df[col].isin(list(target))]
        else:
            df = df[df[col] == target]

    return df.reset_index(drop=True)


def varying_params(
    df: pd.DataFrame,
    exclude: Iterable[str] | None = None,
) -> list[str]:
    """Return hyperparameter columns that actually vary across ``df``."""
    excluded = set(NON_PARAM_COLUMNS)
    if exclude is not None:
        excluded.update(exclude)

    varying: list[str] = []
    for col in df.columns:
        if col in excluded:
            continue
        if any(col.endswith(f"__{m}") for m in WIDE_PIVOT_METRICS):
            continue
        if df[col].nunique(dropna=False) > 1:
            varying.append(col)
    return varying


def isolate_param(
    df: pd.DataFrame,
    param: str,
    *,
    dataset: str | None = "BEIR13 Decontaminated",
    metric: str = "nDCG@10",
    ignore_params: Iterable[str] = (),
) -> pd.DataFrame:
    """Find *ceteris paribus* groups where all other varying hyperparameters match and only ``param`` varies."""
    sub = df.copy()
    if dataset is not None and "dataset" in sub.columns:
        sub = sub[sub["dataset"] == dataset]
    if param not in sub.columns:
        raise KeyError(f"Parameter {param!r} not found in DataFrame columns")
    if metric not in sub.columns:
        raise KeyError(f"Metric {metric!r} not found in DataFrame columns")

    sub = sub.dropna(subset=[metric])
    if sub.empty:
        return pd.DataFrame()

    other_varying = [
        c
        for c in varying_params(sub, exclude=set(ignore_params) | {param})
        if c != param
    ]

    if not other_varying:
        if sub[param].nunique(dropna=False) > 1:
            out = sub.copy()
            out.insert(0, "ablation_group", 0)
            return out.sort_values(param).reset_index(drop=True)
        return pd.DataFrame()

    # Use string sentinel for NaN so pandas groupby matches NaN==NaN cleanly
    key_df = sub[other_varying].apply(
        lambda col: col.map(lambda x: "__NA__" if pd.isna(x) else str(x))
    )
    sub = sub.copy()
    sub["_ctrl_sig"] = key_df.agg("|".join, axis=1)

    groups: list[pd.DataFrame] = []
    group_idx = 0
    for _, grp in sub.groupby("_ctrl_sig", sort=False):
        if grp[param].nunique(dropna=False) > 1:
            g = grp.drop(columns=["_ctrl_sig"]).copy()
            g.insert(0, "ablation_group", group_idx)
            # Compute delta relative to minimum metric in this controlled group
            g[f"{metric}_delta"] = g[metric] - g[metric].min()
            groups.append(g)
            group_idx += 1

    if not groups:
        return pd.DataFrame()

    result = pd.concat(groups, ignore_index=True)
    front_cols = [
        "ablation_group",
        param,
        metric,
        f"{metric}_delta",
        *(c for c in ("sparsity", "experiment_id") if c in result.columns),
        *other_varying,
    ]
    ordered = [c for c in front_cols if c in result.columns] + [
        c for c in result.columns if c not in front_cols
    ]
    return result[ordered]


def diff_configs(
    db_path: Path | str,
    config_key_a: str,
    config_key_b: str,
) -> pd.DataFrame:
    """Return a field-by-field diff of two model configs stored in ``experiments.sqlite``.

    Accepts full 64-char hashes or unambiguous prefixes.
    """
    db_path = Path(db_path)
    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite DB not found: {db_path}")

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row

        def _fetch(prefix: str) -> dict[str, Any]:
            rows = conn.execute(
                "SELECT * FROM model_configs WHERE config_key LIKE ?",
                (f"{prefix}%",),
            ).fetchall()
            if not rows:
                raise KeyError(f"No model_config matching prefix {prefix!r}")
            if len(rows) > 1:
                matches = [r["config_key"][:12] for r in rows[:5]]
                raise ValueError(
                    f"Ambiguous config_key prefix {prefix!r}: matches {matches}"
                )
            d = dict(rows[0])
            extra = json.loads(d.pop("extra_params_json") or "{}")
            flat = {k: v for k, v in d.items() if k != "config_key"}
            for ek, ev in extra.items():
                flat[f"extra.{ek}"] = ev
            return flat

        cfg_a = _fetch(config_key_a)
        cfg_b = _fetch(config_key_b)

    diffs = []
    for key in sorted(set(cfg_a) | set(cfg_b)):
        va = cfg_a.get(key)
        vb = cfg_b.get(key)
        if str(va) != str(vb):
            diffs.append({"param": key, "config_a": va, "config_b": vb})

    return pd.DataFrame(diffs, columns=["param", "config_a", "config_b"])


def _parse_eval_key(eval_key: str | None) -> dict[str, str]:
    if not eval_key:
        return {}
    label_map = {
        "fs": "eval.first_stage",
        "ret": "eval.retriever_class",
        "k": "eval.top_k",
        "nbits": "eval.plaid_nbits",
        "ckpt": "eval.checkpoint",
    }
    parsed: dict[str, str] = {}
    for part in eval_key.split("|"):
        if "=" in part:
            k, v = part.split("=", 1)
            parsed[label_map.get(k, f"eval.{k}")] = v
    return parsed


def diff_run_pair(
    db_paths: Sequence[Path],
    config_key_a: str,
    config_key_b: str,
    *,
    eval_key_a: str | None = None,
    eval_key_b: str | None = None,
) -> dict[str, Any]:
    """Compare two runs across one or more SQLite DBs, including eval-setting diffs.

    Returns a JSON-serializable dict with resolved keys and separated curated,
    eval-setting, and extra parameter diffs for the interactive UI.
    """

    def _lookup(prefix: str) -> tuple[str, dict[str, Any]]:
        matches: list[tuple[str, dict[str, Any]]] = []
        seen_keys: set[str] = set()
        for db_path in db_paths:
            if not db_path.is_file():
                continue
            with sqlite3.connect(db_path) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT * FROM model_configs WHERE config_key LIKE ?",
                    (f"{prefix}%",),
                ).fetchall()
                for row in rows:
                    ck = str(row["config_key"])
                    if ck in seen_keys:
                        continue
                    seen_keys.add(ck)
                    d = dict(row)
                    extra = json.loads(d.pop("extra_params_json") or "{}")
                    flat = {k: v for k, v in d.items() if k != "config_key"}
                    for ek, ev in extra.items():
                        flat[f"extra.{ek}"] = ev
                    matches.append((ck, flat))
        if not matches:
            raise KeyError(f"No model_config matching prefix {prefix!r}")
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous config_key prefix {prefix!r}: matches {[m[0][:12] for m in matches[:5]]}"
            )
        return matches[0]

    full_a, cfg_a = _lookup(config_key_a)
    full_b, cfg_b = _lookup(config_key_b)

    eval_diffs: list[dict[str, Any]] = []
    eval_same: list[dict[str, Any]] = []
    if eval_key_a is not None or eval_key_b is not None:
        ea = _parse_eval_key(eval_key_a)
        eb = _parse_eval_key(eval_key_b)
        for k in sorted(set(ea) | set(eb)):
            va, vb = ea.get(k), eb.get(k)
            entry = {"param": k, "a": va, "b": vb, "group": "eval"}
            if str(va) != str(vb):
                eval_diffs.append(entry)
            elif va is not None:
                eval_same.append(entry)

    curated_diffs: list[dict[str, Any]] = []
    curated_same: list[dict[str, Any]] = []
    extra_diffs: list[dict[str, Any]] = []
    extra_same: list[dict[str, Any]] = []
    for k in sorted(set(cfg_a) | set(cfg_b)):
        va, vb = cfg_a.get(k), cfg_b.get(k)
        entry = {"param": k, "a": va, "b": vb}
        is_extra = k.startswith("extra.")
        entry["group"] = "extra" if is_extra else "curated"
        if str(va) != str(vb):
            (extra_diffs if is_extra else curated_diffs).append(entry)
        elif va is not None:
            (extra_same if is_extra else curated_same).append(entry)

    return {
        "config_key_a": full_a,
        "config_key_b": full_b,
        "eval_key_a": eval_key_a,
        "eval_key_b": eval_key_b,
        "eval_diffs": eval_diffs,
        "curated_diffs": curated_diffs,
        "extra_diffs": extra_diffs,
        "eval_same": eval_same,
        "curated_same": curated_same,
        "extra_same": extra_same,
    }


def plot_pareto(
    df: pd.DataFrame,
    *,
    x: str = "sparsity",
    y: str = "nDCG@10",
    color: str | None = "lambda_reg",
    symbol: str | None = None,
    dataset: str | None = "BEIR13 Decontaminated",
    hover_keys: Sequence[str] | None = None,
    show_frontier: bool = True,
    higher_x_better: bool = True,
    export_html: Path | str | None = None,
):
    """Interactive Plotly scatter plot with auto-detected varying-param hover & Pareto frontier."""
    import plotly.express as px
    import plotly.graph_objects as go

    data = df.copy()
    if dataset is not None and "dataset" in data.columns:
        data = data[data["dataset"] == dataset]
    data = data.dropna(subset=[x, y])
    if data.empty:
        raise ValueError(
            f"No rows left after filtering dataset={dataset!r} and dropna({x}, {y})"
        )

    if color is not None and color not in data.columns:
        logger.warning("Color column %r not found; plotting uncolored", color)
        color = None
    if symbol is not None and symbol not in data.columns:
        logger.warning("Symbol column %r not found; ignoring symbol", symbol)
        symbol = None

    if hover_keys is None:
        hover_keys = ["experiment_id", *varying_params(data)[:12]]

    hover_lines = []
    for _, row in data.iterrows():
        parts = [
            f"{k}: {row[k]}"
            for k in hover_keys
            if k in data.columns and pd.notna(row[k])
        ]
        hover_lines.append("<br>".join(parts))
    data["_hover"] = hover_lines

    error_x = (
        f"{x}_std"
        if f"{x}_std" in data.columns and data[f"{x}_std"].notna().any()
        else None
    )
    error_y = (
        f"{y}_std"
        if f"{y}_std" in data.columns and data[f"{y}_std"].notna().any()
        else None
    )

    fig = px.scatter(
        data,
        x=x,
        y=y,
        color=color,
        symbol=symbol,
        error_x=error_x,
        error_y=error_y,
        custom_data=["_hover"],
        title=f"{y} vs {x}" + (f" — {dataset}" if dataset else ""),
    )
    fig.update_traces(
        marker=dict(size=10),
        hovertemplate=f"%{{customdata[0]}}<br>{x}: %{{x:.4f}}<br>{y}: %{{y:.4f}}<extra></extra>",
    )

    if show_frontier:
        ordered = data.sort_values(by=[x, y], ascending=[not higher_x_better, False])
        fx, fy = [], []
        best_y = -float("inf")
        for _, row in ordered.iterrows():
            if row[y] > best_y:
                fx.append(row[x])
                fy.append(row[y])
                best_y = row[y]
        if len(fx) >= 2:
            fig.add_trace(
                go.Scatter(
                    x=fx,
                    y=fy,
                    mode="lines",
                    name="Pareto frontier",
                    line=dict(dash="dash", width=1.5, color="rgba(60,60,60,0.6)"),
                    hoverinfo="skip",
                )
            )

    fig.update_layout(template="plotly_white", hovermode="closest")
    if export_html is not None:
        out = Path(export_html)
        fig.write_html(out)
        logger.info("Saved Plotly figure to %s", out.resolve())
    return fig


def plot_progression(
    df: pd.DataFrame,
    *,
    y: str = "nDCG@10",
    color: str | None = "scorer_class",
    dataset: str | None = "BEIR13 Decontaminated",
    export_html: Path | str | None = None,
):
    """Plot metric progression over ``first_seen_at`` with running-best envelope."""
    import plotly.express as px
    import plotly.graph_objects as go

    data = df.copy()
    if dataset is not None and "dataset" in data.columns:
        data = data[data["dataset"] == dataset]
    time_col = "first_seen_at" if "first_seen_at" in data.columns else "started_at"
    data = data.dropna(subset=[time_col, y]).sort_values(time_col)
    if data.empty:
        raise ValueError(f"No rows with valid {time_col!r} and {y!r}")

    if color is not None and color not in data.columns:
        color = None

    fig = px.scatter(
        data,
        x=time_col,
        y=y,
        color=color,
        hover_data=[
            c
            for c in ("experiment_id", "hf_id", "lambda_reg", "lr", "sparsity")
            if c in data.columns
        ],
        title=f"{y} Progression Over Time" + (f" — {dataset}" if dataset else ""),
    )
    running_best = data[y].cummax()
    fig.add_trace(
        go.Scatter(
            x=data[time_col],
            y=running_best,
            mode="lines",
            name="Best so far",
            line=dict(shape="hv", dash="dot", width=2, color="rgba(30,30,30,0.65)"),
        )
    )
    fig.update_layout(template="plotly_white", hovermode="closest")
    if export_html is not None:
        out = Path(export_html)
        fig.write_html(out)
        logger.info("Saved Plotly figure to %s", out.resolve())
    return fig
