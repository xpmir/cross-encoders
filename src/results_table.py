"""Generate formatted Markdown (and future LaTeX) results tables from results_db."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
import json
import logging
from pathlib import Path
import re
from typing import Any, Sequence

import pandas as pd

from eval_registry import AGGREGATION_SPECS, INDOMAIN_KEYS, LOTTE_KEYS
from format import DATASET_TO_ABB, backbone_names_mice, escape_latex
from results_db import DEFAULT_LOCAL_DB_ROOT, load_results, varying_params

logger = logging.getLogger("results_table")

DEFAULT_DATASETS: tuple[str, ...] = ("beir13_decontaminated", "lotte_search")

DEFAULT_XPS = {
    "train_micev2_ettin150m_l0_v2": "MICE-S-130m",
    "train_micev2_ettin150m_l0_ada_rq_bae": "MICE-150m Ada-RQ-BAE",
    "baseline_ettin150m_infonce_kl": "FT Ettin 150M",
    "eval_scorer_top100": "Cross-Encoder Ettin 150M",
}


# Build suite lookup (canonical name, display name, and aliases -> (members, display_name))
# from eval_registry.AGGREGATION_SPECS (single source of truth shared with tests.py).
_AGG_BY_NAME: dict[str, tuple[list[str], str]] = {
    name: (members, display_name) for name, members, display_name, _ in AGGREGATION_SPECS
}


def _resolve_agg_members(agg_name: str, seen: set[str] | None = None) -> list[str]:
    seen = seen or set()
    if agg_name in seen:
        return []
    seen.add(agg_name)
    members, _ = _AGG_BY_NAME[agg_name]
    out: list[str] = []
    for m in members:
        if m in _AGG_BY_NAME:
            out.extend(_resolve_agg_members(m, seen))
        elif m not in out:
            out.append(m)
    return out


_SUITE_EXPANSIONS: dict[str, tuple[list[str], str]] = {}
for _name, _members, _display_name, _aliases in AGGREGATION_SPECS:
    _resolved = _resolve_agg_members(_name)
    for _key in (_name, _display_name, *_aliases):
        _SUITE_EXPANSIONS[_key.strip().lower().replace(" ", "_")] = (_resolved, _display_name)

_AGGREGATE_ORDER: tuple[str, ...] = tuple(
    display_name for _, _, display_name, _ in AGGREGATION_SPECS
)

_SCORER_SHORT_NAMES: dict[str, str] = {
    "FirstStageBaseline": "1st Stage",
    "ModernBertMiceScorer": "MICE",
    "STMultiVectorEncoder": "ColBERT",
    "ColBERTScorer": "ColBERT",
    "CrossEncoderScorer": "Cross-Encoder",
}


@dataclass
class TableConfig:
    """Configuration for building a final results table."""

    experiments: dict[str, str | None]
    datasets: list[str] = field(default_factory=lambda: list(DEFAULT_DATASETS))
    metric: str = "nDCG@10"
    exclude_first_stage: bool = False
    full_names: bool = False
    bold_best: bool = False
    include_varying_params: bool = True
    caption: str = "Results"
    label: str = "tab:results"


def parse_xp_specs(specs: Sequence[str]) -> dict[str, str | None]:
    """Parse CLI experiment specs of the form ``xp_id`` or ``xp_id=Display Name``."""
    parsed: dict[str, str | None] = {}
    for spec in specs:
        if "=" in spec:
            xp_id, label = spec.split("=", 1)
            xp_id = xp_id.strip()
            label = label.strip()
            if not xp_id:
                raise ValueError(f"Empty experiment ID in spec {spec!r}")
            parsed[xp_id] = label or None
        else:
            xp_id = spec.strip()
            if not xp_id:
                raise ValueError("Empty experiment ID in specs")
            parsed[xp_id] = None
    return parsed


def load_table_config(config_path: Path) -> TableConfig:
    """Load a TableConfig from a YAML or JSON file."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Table config file not found: {path}")

    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        raw = yaml.safe_load(text)
    elif path.suffix.lower() == ".json":
        raw = json.loads(text)
    else:
        raise ValueError(f"Unsupported config format {path.suffix!r}; expected .yaml, .yml, or .json")

    if not isinstance(raw, dict) or "experiments" not in raw:
        raise ValueError(f"Config {path} must be a mapping with an 'experiments' key")

    raw_exps = raw["experiments"]
    if isinstance(raw_exps, dict):
        experiments = {str(k): (None if v is None else str(v)) for k, v in raw_exps.items()}
    elif isinstance(raw_exps, list):
        experiments = parse_xp_specs([str(x) for x in raw_exps])
    else:
        raise ValueError("'experiments' in config must be a dict {xp_id: display_name} or a list")

    datasets = raw.get("datasets", list(DEFAULT_DATASETS))
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("'datasets' in config must be a non-empty list")

    return TableConfig(
        experiments=experiments,
        datasets=[str(d) for d in datasets],
        metric=str(raw.get("metric", "nDCG@10")),
        exclude_first_stage=bool(raw.get("exclude_first_stage", False)),
        full_names=bool(raw.get("full_names", False)),
        bold_best=bool(raw.get("bold_best", False)),
        include_varying_params=bool(raw.get("include_varying_params", True)),
        caption=str(raw.get("caption", "Results")),
        label=str(raw.get("label", "tab:results")),
    )


def expand_dataset_keys(dataset_keys: Sequence[str]) -> tuple[list[str], list[str]]:
    """Expand suite keys into ordered (individual_datasets, aggregate_datasets)."""
    individuals: list[str] = []
    aggregates: list[str] = []

    for key in dataset_keys:
        norm = key.strip().lower().replace(" ", "_")
        if norm in _SUITE_EXPANSIONS:
            members, agg_name = _SUITE_EXPANSIONS[norm]
            for m in members:
                if m not in individuals:
                    individuals.append(m)
            if agg_name not in aggregates:
                aggregates.append(agg_name)
        elif key in _AGGREGATE_ORDER:
            if key not in aggregates:
                aggregates.append(key)
        else:
            if key not in individuals:
                individuals.append(key)

    return individuals, aggregates


def _order_individual_datasets(datasets: Sequence[str]) -> list[str]:
    """Order individual datasets: In-Domain -> BEIR (by abbreviation) -> LoTTE (by abbreviation)."""
    ds_set = set(datasets)
    preferred = [d for d in INDOMAIN_KEYS if d in ds_set]
    lotte = sorted(
        (d for d in ds_set if d in LOTTE_KEYS or d.startswith("lotte_")),
        key=lambda d: DATASET_TO_ABB.get(d, d),
    )
    beir = sorted(
        (d for d in ds_set if d not in INDOMAIN_KEYS and d not in LOTTE_KEYS and not d.startswith("lotte_")),
        key=lambda d: DATASET_TO_ABB.get(d, d),
    )
    return preferred + beir + lotte


def _order_aggregate_datasets(aggregates: Sequence[str]) -> list[str]:
    agg_set = set(aggregates)
    ordered = [a for a in _AGGREGATE_ORDER if a in agg_set]
    extras = sorted(a for a in agg_set if a not in _AGGREGATE_ORDER)
    return ordered + extras


def _matches_xp_id(df: pd.DataFrame, xp_id: str) -> pd.Series:
    """Match rows where experiment_id == xp_id or xp_id is an exact token in experiments_list."""
    mask = df["experiment_id"] == xp_id
    if "experiments_list" in df.columns:
        token_mask = df["experiments_list"].fillna("").apply(
            lambda s: xp_id in (tok.strip() for tok in str(s).split(",") if tok.strip())
        )
        mask = mask | token_mask
    return mask


def _auto_model_label(row: pd.Series) -> str:
    """Build a readable default model label from hf_id and scorer_class."""
    scorer = row.get("scorer_class")
    hf_id = row.get("hf_id")

    if scorer == "FirstStageBaseline":
        name = str(hf_id or row.get("first_stage") or "1st Stage")
        return f"1st Stage ({name.split('/')[-1]})"

    parts: list[str] = []
    if pd.notna(hf_id) and str(hf_id):
        hf_str = str(hf_id)
        parts.append(backbone_names_mice.get(hf_str, hf_str.split("/")[-1]))
    if pd.notna(scorer) and str(scorer):
        sc_str = str(scorer)
        parts.append(_SCORER_SHORT_NAMES.get(sc_str, sc_str))

    return " ".join(parts) if parts else str(row.get("experiment_id", "model"))


def _format_param_value(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)) or pd.isna(val):
        return "-"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, float):
        return f"{val:g}"
    return str(val)


def _format_metric_cell(val: Any) -> str:
    if val is None or pd.isna(val):
        return "-"
    return f"{100.0 * float(val):.1f}"


def build_results_table(
    config: TableConfig,
    *,
    db_dir: Path | str = DEFAULT_LOCAL_DB_ROOT / "tables" / "data",
    df_mean: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build formatted display DataFrame and raw numeric DataFrame for the requested experiments.

    Returns:
        (display_df, numeric_df)
    """
    if not config.experiments:
        raise ValueError("No experiments specified in TableConfig")

    if df_mean is None:
        df_mean = load_results(db_dir=db_dir, table="mean")

    if config.metric not in df_mean.columns:
        raise KeyError(
            f"Metric {config.metric!r} not in results columns. "
            f"Available: {[c for c in df_mean.columns if '@' in c or c in ('sparsity', 'index_size_mb', 'latency_ms')]}"
        )

    individuals, aggregates = expand_dataset_keys(config.datasets)
    allowed_datasets = set(individuals) | set(aggregates)

    # Collect per-experiment matched rows while preserving input order
    ordered_rows: list[pd.DataFrame] = []
    seen_first_stage: set[tuple[str, str]] = set()
    seen_models: set[tuple[str, str]] = set()
    xp_varying_cols: list[str] = []

    for xp_id, custom_label in config.experiments.items():
        xp_df = df_mean[_matches_xp_id(df_mean, xp_id)].copy()
        if xp_df.empty:
            raise ValueError(f"No results found for experiment_id {xp_id!r}")

        is_fs = xp_df["scorer_class"].eq("FirstStageBaseline") | xp_df["config_key"].astype(str).str.startswith("first_stage::")
        if config.exclude_first_stage:
            xp_df = xp_df[~is_fs]
            if xp_df.empty:
                logger.warning("Experiment %r only had FirstStageBaseline rows (excluded).", xp_id)
                continue

        xp_df = xp_df[xp_df["dataset"].isin(allowed_datasets)].copy()
        if xp_df.empty:
            logger.warning(
                "Experiment %r has no evaluations matching configured datasets %s.",
                xp_id,
                config.datasets,
            )
            continue

        # Deduplicate FirstStageBaseline rows across experiments so each appears once
        fs_mask = xp_df["scorer_class"].eq("FirstStageBaseline") | xp_df["config_key"].astype(str).str.startswith("first_stage::")
        model_df = xp_df[~fs_mask].copy()
        fs_df = xp_df[fs_mask].copy()

        # Check if this xp_id has multiple distinct non-baseline models -> compute diff columns
        if config.include_varying_params and not model_df.empty:
            n_models = model_df.groupby(["config_key", "eval_key"], dropna=False).ngroups
            if n_models > 1:
                per_model_meta = model_df.groupby(["config_key", "eval_key"], as_index=False, dropna=False).first()
                diff_cols = varying_params(per_model_meta, exclude={"row_id", "learner_id", "eval_key"})
                for col in diff_cols:
                    if col not in xp_varying_cols:
                        xp_varying_cols.append(col)

        for part_df, is_baseline in ((fs_df, True), (model_df, False)):
            if part_df.empty:
                continue
            for (cfg_k, ev_k), grp in part_df.groupby(["config_key", "eval_key"], sort=False, dropna=False):
                key = (str(cfg_k), str(ev_k))
                if is_baseline:
                    if key in seen_first_stage:
                        continue
                    seen_first_stage.add(key)
                else:
                    if key in seen_models:
                        logger.debug("Skipping duplicate model %s from %s", key, xp_id)
                        continue
                    seen_models.add(key)

                grp = grp.copy()
                first_row = grp.iloc[0]
                if is_baseline:
                    grp["_model_label"] = _auto_model_label(first_row)
                else:
                    grp["_model_label"] = custom_label if custom_label else _auto_model_label(first_row)
                grp["_is_baseline"] = is_baseline
                ordered_rows.append(grp)

    if not ordered_rows:
        raise ValueError("No matching evaluation rows found for the given experiments and datasets.")

    combined = pd.concat(ordered_rows, ignore_index=True)

    # Determine which dataset columns actually have data
    present_datasets = set(combined["dataset"].dropna().unique())
    ordered_inds = _order_individual_datasets([d for d in individuals if d in present_datasets])
    ordered_aggs = _order_aggregate_datasets([a for a in aggregates if a in present_datasets])
    dataset_cols = ordered_inds + ordered_aggs

    missing_ds = [d for d in individuals + aggregates if d not in present_datasets]
    if missing_ds:
        logger.info("Configured datasets with no data in selection (omitted): %s", missing_ds)

    # Build one summary row per (config_key, eval_key) preserving ordered_rows sequence
    has_sparsity = "sparsity" in combined.columns and combined["sparsity"].notna().any()
    has_avg_k = "avg_k" in combined.columns and combined["avg_k"].notna().any()
    if not has_avg_k:
        logger.debug("No non-null 'avg_k' column in results; omitting avg_k column.")
    display_rows: list[dict[str, Any]] = []
    numeric_rows: list[dict[str, Any]] = []

    for grp in ordered_rows:
        first = grp.iloc[0]
        model_label = first["_model_label"]

        disp_row: dict[str, Any] = {"Model": model_label}
        num_row: dict[str, Any] = {"Model": model_label}

        if config.include_varying_params:
            for col in xp_varying_cols:
                val_str = _format_param_value(first.get(col))
                disp_row[col] = val_str
                num_row[col] = first.get(col)

        if has_sparsity:
            sp_vals = grp["sparsity"].dropna()
            sp_mean = float(sp_vals.mean()) if not sp_vals.empty else None
            disp_row["Sparsity"] = f"{sp_mean:.3f}" if sp_mean is not None else "-"
            num_row["Sparsity"] = sp_mean

        if has_avg_k:
            ak_vals = grp["avg_k"].dropna()
            ak_mean = float(ak_vals.mean()) if not ak_vals.empty else None
            disp_row["avg_k"] = f"{ak_mean:.2f}" if ak_mean is not None else "-"
            num_row["avg_k"] = ak_mean

        ds_to_val = grp.set_index("dataset")[config.metric].to_dict()
        for ds in dataset_cols:
            col_name = ds if config.full_names else DATASET_TO_ABB.get(ds, ds)
            val = ds_to_val.get(ds)
            disp_row[col_name] = _format_metric_cell(val)
            num_row[col_name] = None if (val is None or pd.isna(val)) else float(val)

        display_rows.append(disp_row)
        numeric_rows.append(num_row)

    display_df = pd.DataFrame(display_rows)
    numeric_df = pd.DataFrame(numeric_rows)

    if config.bold_best:
        eval_col_names = [ds if config.full_names else DATASET_TO_ABB.get(ds, ds) for ds in dataset_cols]
        for col_name in eval_col_names:
            col_nums = pd.to_numeric(numeric_df[col_name], errors="coerce")
            if col_nums.notna().any():
                max_val = col_nums.max()
                best_mask = col_nums == max_val
                display_df.loc[best_mask, col_name] = display_df.loc[best_mask, col_name].apply(
                    lambda s: f"**{s}**" if s != "-" else s
                )

    return display_df, numeric_df


def render_markdown(display_df: pd.DataFrame) -> str:
    """Render a formatted results DataFrame as a GitHub-flavored Markdown table."""
    return display_df.to_markdown(index=False)


_RESULTS_HEADING_RE = re.compile(r"^(#{2,6})\s+.*Results\b.*$", re.MULTILINE)
_NEXT_HEADING_RE = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_FRONTMATTER_UPDATED_RE = re.compile(r"^(updated:\s*).*$", re.MULTILINE)


def update_wiki_results_section(
    wiki_path: Path,
    rendered_md: str,
    *,
    metric: str = "nDCG@10",
) -> None:
    """Replace the `##* Results` section in an Obsidian wiki note with ``rendered_md``."""
    path = Path(wiki_path)
    if not path.is_file():
        raise FileNotFoundError(f"Wiki note not found: {path}")

    content = path.read_text(encoding="utf-8")
    match = _RESULTS_HEADING_RE.search(content)
    if match is None:
        raise ValueError(
            f"No Markdown heading matching '##... Results' found in {path}"
        )

    section_start = match.end()
    next_heading = _NEXT_HEADING_RE.search(content, pos=section_start)
    section_end = next_heading.start() if next_heading is not None else len(content)

    replacement_body = f"\n\nMetric: `{metric}` ($\\times 100$).\n\n{rendered_md.rstrip()}\n"
    if next_heading is not None:
        replacement_body += "\n"

    updated_content = content[:section_start] + replacement_body + content[section_end:]
    updated_content = _FRONTMATTER_UPDATED_RE.sub(
        rf"\g<1>{date.today().isoformat()}",
        updated_content,
        count=1,
    )
    path.write_text(updated_content, encoding="utf-8")
    logger.info("Updated Results section in %s", path)


def _format_latex_cell(val: Any) -> Any:
    if not isinstance(val, str):
        return val
    if len(val) > 4 and val.startswith("**") and val.endswith("**"):
        return f"\\textbf{{{escape_latex(val[2:-2])}}}"
    return escape_latex(val)


def render_latex(
    display_df: pd.DataFrame,
    *,
    caption: str = "Results",
    label: str = "tab:results",
    standalone: bool = False,
) -> str:
    """Render a formatted results DataFrame as a LaTeX booktabs table."""
    latex_df = display_df.copy()
    latex_df.columns = [escape_latex(str(c)) for c in latex_df.columns]
    for col in latex_df.columns:
        latex_df[col] = latex_df[col].apply(_format_latex_cell)
    col_fmt = "l" + "c" * (len(latex_df.columns) - 1)
    body = latex_df.to_latex(index=False, column_format=col_fmt, escape=False)
    table = "\n".join(
        [
            "\\begin{table*}[t]",
            "\\centering",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            body.rstrip(),
            "\\end{table*}",
        ]
    )
    if not standalone:
        return table
    return "\n".join(
        [
            "\\documentclass{article}",
            "\\usepackage{booktabs}",
            "\\begin{document}",
            table,
            "\\end{document}",
        ]
    )
