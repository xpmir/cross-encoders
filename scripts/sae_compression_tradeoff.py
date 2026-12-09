#!/usr/bin/env python3
"""Interactive SAE Quality vs. Real Compressed Storage Tradeoff Visualizer.

Reads benchmark anchors and model entries from a human-editable YAML file
(default: `configs/sae_compression_benchmarks.yaml`) and generates a
self-contained interactive Plotly/HTML dashboard comparing all SAE modeling
variants across real entropy/delta compression schemes.

Example Usage:
    uv run python scripts/sae_compression_tradeoff.py \
        --config configs/sae_compression_benchmarks.yaml \
        --output local/sae_compression_tradeoff.html
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

# Ensure `src` is importable when invoked directly as a script.
_SRC_PATH = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_PATH not in sys.path:
    sys.path.insert(0, _SRC_PATH)

from MICE.sae.compression_model import (
    ALL_SCHEMES,
    BenchmarkConfig,
    compute_bit_cost,
    compute_pareto_frontier,
    load_benchmark_config,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("sae_compression_tradeoff")


def serialize_config_for_js(config: BenchmarkConfig) -> dict[str, Any]:
    """Convert `BenchmarkConfig` into a clean JSON-serializable dict for the HTML app."""
    return {
        "defaults": {
            "pruning_sparsity": config.pruning_sparsity,
            "avg_doc_len": config.avg_doc_len,
            "perm_entropy_factor": config.perm_entropy_factor,
            "default_dataset": config.default_dataset,
            "raw_text_bytes_per_orig_token": config.raw_text_bytes_per_orig_token,
            "compressed_text_bytes_per_orig_token": config.compressed_text_bytes_per_orig_token,
            "uncompressed_baseline": {
                "name": config.uncompressed_baseline.name,
                "ndcg10": config.uncompressed_baseline.ndcg10,
                "bits_per_kept_token": config.uncompressed_baseline.bits_per_kept_token,
            },
        },
        "reference_codec": {
            "ref_k": config.reference_codec.ref_k,
            "vocab_features": config.reference_codec.vocab_features,
            "fixed_feature_bits": config.reference_codec.fixed_feature_bits,
            "raw_golomb_feature_bits": config.reference_codec.raw_golomb_feature_bits,
            "step1_freq_pi2_feature_bits": config.reference_codec.step1_freq_pi2_feature_bits,
            "step2_per_word_gamma_feature_bits": (
                config.reference_codec.step2_per_word_gamma_feature_bits
            ),
            "token_id_fixed_bits": config.reference_codec.token_id_fixed_bits,
            "token_id_pi2_bits": config.reference_codec.token_id_pi2_bits,
        },
        "beir_datasets": [
            {
                "name": d.name,
                "tokens": d.tokens,
                "start_bits": d.start_bits,
                "final_bits": d.final_bits,
                "gain": round(d.gain, 3),
            }
            for d in config.beir_datasets
        ],
        "models": [
            {
                "id": m.id,
                "name": m.name,
                "variant": m.variant,
                "k": m.k,
                "status": m.status,
                "ndcg10": m.ndcg10,
                "base_ndcg10": m.base_ndcg10,
                "delta_ndcg10": m.delta_ndcg10,
                "n_stages": m.n_stages,
                "mag_bits": m.mag_bits,
                "length_header_bits": m.length_header_bits,
                "measured_feature_bits": dict(m.measured_feature_bits),
                "notes": m.notes,
            }
            for m in config.models
        ],
    }


def _get_plotly_script_tag(use_cdn: bool) -> str:
    if use_cdn:
        return '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>'
    import plotly.offline

    plotly_js = plotly.offline.get_plotlyjs()
    return f"<script>{plotly_js}</script>"


def build_html_dashboard(config: BenchmarkConfig, use_cdn: bool = False) -> str:
    """Render a self-contained interactive HTML dashboard for SAE compression tradeoffs."""
    payload_json = json.dumps(serialize_config_for_js(config), ensure_ascii=False)
    plotly_tag = _get_plotly_script_tag(use_cdn=use_cdn)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SAE Feature Compression — Quality vs. Storage Tradeoff Explorer</title>
  {plotly_tag}
  <style>
    :root {{
      --bg: #0f172a;
      --panel: #1e293b;
      --border: #334155;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --good: #22c55e;
      --warn: #f59e0b;
      --bad: #ef4444;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }}
    header {{
      padding: 18px 24px;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      flex-wrap: wrap;
      gap: 12px;
    }}
    header h1 {{
      margin: 0;
      font-size: 1.35rem;
      font-weight: 600;
    }}
    header .subtitle {{
      color: var(--muted);
      font-size: 0.9rem;
    }}
    .layout {{
      display: grid;
      grid-template-columns: 330px 1fr;
      gap: 16px;
      padding: 16px 24px 32px;
      max-width: 1700px;
      margin: 0 auto;
    }}
    @media (max-width: 1050px) {{
      .layout {{ grid-template-columns: 1fr; }}
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
    }}
    .controls h2, .section-title {{
      margin: 0 0 12px;
      font-size: 0.95rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--accent);
    }}
    .control-group {{
      margin-bottom: 14px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
    }}
    .control-group:last-child {{
      border-bottom: none;
      margin-bottom: 0;
      padding-bottom: 0;
    }}
    label.field-label {{
      display: flex;
      justify-content: space-between;
      font-size: 0.85rem;
      color: var(--text);
      margin-bottom: 4px;
    }}
    label.field-label span.val {{
      color: var(--accent);
      font-weight: 600;
      font-variant-numeric: tabular-nums;
    }}
    select, input[type="range"] {{
      width: 100%;
    }}
    select {{
      background: var(--bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 8px;
      font-size: 0.88rem;
      margin-bottom: 8px;
    }}
    .checkbox-row {{
      display: flex;
      align-items: flex-start;
      gap: 8px;
      font-size: 0.84rem;
      margin: 6px 0;
      cursor: pointer;
    }}
    .checkbox-row input {{
      margin-top: 3px;
    }}
    .hint {{
      font-size: 0.76rem;
      color: var(--muted);
      margin-top: 2px;
    }}
    .main-col {{
      display: flex;
      flex-direction: column;
      gap: 16px;
    }}
    .plot-box {{
      width: 100%;
      min-height: 780px;
    }}
    .breakdown-box {{
      width: 100%;
      min-height: 360px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.84rem;
      font-variant-numeric: tabular-nums;
    }}
    th, td {{
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
      text-align: right;
    }}
    th:first-child, td:first-child,
    th:nth-child(2), td:nth-child(2),
    th:last-child, td:last-child {{
      text-align: left;
    }}
    th {{
      color: var(--muted);
      font-weight: 600;
      font-size: 0.78rem;
      text-transform: uppercase;
    }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 600;
    }}
    .badge-win {{ background: rgba(34, 197, 94, 0.18); color: #4ade80; }}
    .badge-lose {{ background: rgba(239, 68, 68, 0.18); color: #f87171; }}
    .badge-ref {{ background: rgba(56, 189, 248, 0.18); color: #7dd3fc; }}
    button.reset-btn {{
      width: 100%;
      background: #0ea5e9;
      color: #0f172a;
      border: none;
      border-radius: 6px;
      padding: 8px;
      font-weight: 600;
      cursor: pointer;
      margin-top: 6px;
    }}
    button.reset-btn:hover {{ background: #38bdf8; }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>SAE Feature Compression — Quality vs. Storage Tradeoff Explorer</h1>
      <div class="subtitle">
        Compare Unordered BAE, Rank-Weighted BAE, RQ-BAE, Adaptive L0 BAE, and Continuous SAE under real entropy/delta codes
      </div>
    </div>
    <div class="subtitle" id="summary-banner"></div>
  </header>

  <div class="layout">
    <aside class="card controls">
      <h2>Compression &amp; Serving Controls</h2>

      <div class="control-group">
        <label class="field-label" for="scheme-select">Compression Scheme</label>
        <select id="scheme-select">
          <option value="best_per_model" selected>Best Scheme per Model (Auto)</option>
          <option value="step2_per_word_gamma">Step 2: Per-Word Ranking + Elias γ</option>
          <option value="step1_freq_pi2">Step 1: Global Freq + π₂</option>
          <option value="raw_golomb">Raw Sorted + Golomb</option>
          <option value="fixed_uint16">Fixed (15b × k)</option>
          <option value="compare_all">Compare All Schemes Together</option>
        </select>

        <label class="field-label" for="dataset-select">Corpus / Table Amortization (BEIR)</label>
        <select id="dataset-select"></select>

        <label class="field-label" for="unit-select">Storage Unit (Pareto &amp; Breakdown)</label>
        <select id="unit-select">
          <option value="bytes_per_doc" selected>Bytes / document (with L0 pruning)</option>
          <option value="bits_per_kept_token">Bits / kept token</option>
          <option value="bytes_per_orig_token">Bytes / original token (with L0 pruning)</option>
          <option value="gb_per_1m_docs">GB / 1M documents</option>
        </select>
      </div>

      <div class="control-group">
        <div class="section-title" style="margin-bottom:6px;">Token ID &amp; Display Options</div>
        <label class="checkbox-row">
          <input type="checkbox" id="cb-standalone" checked />
          <span>Count token ID when required by decoder (+10.8b for Step 2, 0b for Step 1)</span>
        </label>
        <label class="checkbox-row">
          <input type="checkbox" id="cb-always-token-id" />
          <span>Store token ID for ALL schemes (+10.8b / +16b fixed, PDF comparison mode)</span>
        </label>
        <label class="checkbox-row">
          <input type="checkbox" id="cb-show-raw-text" checked />
          <span>Show raw UTF-8 &amp; zstd document text size lines</span>
        </label>
        <label class="checkbox-row">
          <input type="checkbox" id="cb-show-projected" checked />
          <span>Show unmeasured [proj] what-if variants (RQ-BAE, Continuous)</span>
        </label>
        <div class="hint">
          Uncheck both Token ID boxes if the decoder already has document text (0b token ID everywhere).
        </div>
      </div>

      <div class="control-group">
        <label class="field-label">
          <span>Token Pruning Sparsity (L0)</span>
          <span class="val" id="val-sparsity"></span>
        </label>
        <input type="range" id="slider-sparsity" min="0" max="0.90" step="0.01" />

        <label class="field-label" style="margin-top:8px;">
          <span>Avg Document Length (tokens)</span>
          <span class="val" id="val-doclen"></span>
        </label>
        <input type="range" id="slider-doclen" min="50" max="1000" step="50" />
      </div>

      <div class="control-group">
        <div class="section-title" style="margin-bottom:6px;">What-If Sensitivity Sliders</div>

        <label class="field-label">
          <span>Permutation Entropy α_perm</span>
          <span class="val" id="val-perm"></span>
        </label>
        <input type="range" id="slider-perm" min="0.0" max="1.0" step="0.05" />
        <div class="hint">1.0 = full log₂(k!) cost; &lt;1.0 if rank correlates with word frequency.</div>

        <label class="field-label" style="margin-top:10px;">
          <span>Rank-Weighted ΔnDCG@10</span>
          <span class="val" id="val-rank-delta"></span>
        </label>
        <input type="range" id="slider-rank-delta" min="-0.005" max="0.025" step="0.001" />

        <label class="field-label" style="margin-top:8px;">
          <span>RQ-BAE (S=2) ΔnDCG@10</span>
          <span class="val" id="val-rq-delta"></span>
        </label>
        <input type="range" id="slider-rq-delta" min="-0.005" max="0.025" step="0.001" />

        <label class="field-label" style="margin-top:8px;">
          <span>Adaptive L0 BAE ΔnDCG@10</span>
          <span class="val" id="val-l0-delta"></span>
        </label>
        <input type="range" id="slider-l0-delta" min="-0.005" max="0.025" step="0.001" />

        <label class="field-label" style="margin-top:8px;">
          <span>Continuous SAE ΔnDCG@10</span>
          <span class="val" id="val-cont-delta"></span>
        </label>
        <input type="range" id="slider-cont-delta" min="-0.005" max="0.025" step="0.001" />

        <button class="reset-btn" id="btn-reset">Reset to YAML Defaults</button>
      </div>
    </aside>

    <main class="main-col">
      <section class="card">
        <div class="section-title">1. Quality (nDCG@10) vs. Real Compressed Storage Pareto Frontier</div>
        <div id="pareto-plot" class="plot-box"></div>
      </section>

      <section class="card">
        <div class="section-title" id="breakdown-title">2. Storage Budget Breakdown</div>
        <div id="breakdown-plot" class="breakdown-box"></div>
      </section>

      <section class="card">
        <div class="section-title">3. Iso-Budget &amp; Break-Even Analysis vs. Unordered BAE</div>
        <div class="hint" style="margin-bottom:10px;">
          For each variant, interpolates Unordered BAE nDCG@10 at the exact same compressed bit budget to show how much ΔnDCG@10 lift a method must deliver to beat simply increasing k on Unordered BAE.
        </div>
        <div style="overflow-x:auto;">
          <table id="breakeven-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Codec</th>
                <th>Bits / Tok</th>
                <th>GB / 1M Docs</th>
                <th>Model nDCG@10</th>
                <th>Unordered BAE @ Same Bits</th>
                <th>Break-Even ΔnDCG</th>
                <th>Verdict</th>
              </tr>
            </thead>
            <tbody></tbody>
          </table>
        </div>
      </section>
    </main>
  </div>

  <script>
    const CONFIG = {payload_json};

    const ALL_SCHEMES = [
      "fixed_uint16",
      "raw_golomb",
      "step1_freq_pi2",
      "step2_per_word_gamma"
    ];

    const SCHEME_LABELS = {{
      fixed_uint16: "Fixed (15b×k)",
      raw_golomb: "Raw + Golomb",
      step1_freq_pi2: "Step 1 (Freq+π₂)",
      step2_per_word_gamma: "Step 2 (Per-Word+γ)"
    }};

    const VARIANT_META = {{
      unordered_bae:     {{ label: "Unordered BAE",     color: "#38bdf8", symbol: "circle" }},
      rank_weighted_bae: {{ label: "Rank-Weighted BAE", color: "#f97316", symbol: "diamond" }},
      rq_bae:            {{ label: "RQ-BAE (S=2)",      color: "#a855f7", symbol: "square" }},
      adaptive_l0_bae:   {{ label: "Adaptive L0 BAE",   color: "#22c55e", symbol: "star" }},
      continuous_sae:    {{ label: "Continuous SAE",    color: "#ef4444", symbol: "triangle-up" }}
    }};

    // Lanczos approximation for ln(Gamma(z)) so fractional avg_k matches Python math.lgamma
    function lgamma(z) {{
      const g = 7;
      const p = [
        0.99999999999980993, 676.5203681218851, -1259.1392167224028,
        771.32342877765313, -176.61502916214059, 12.507343278686905,
        -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7
      ];
      z -= 1;
      let x = p[0];
      for (let i = 1; i < g + 2; i++) x += p[i] / (z + i);
      const t = z + g + 0.5;
      return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
    }}

    function log2Fact(n) {{
      return lgamma(n + 1) / Math.LN2;
    }}

    function log2Comb(n, k) {{
      return (lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)) / Math.LN2;
    }}

    function orderingBits(model, scheme, permFactor) {{
      if (scheme === "fixed_uint16") return 0.0;
      if (model.variant === "rank_weighted_bae") {{
        return permFactor * log2Fact(model.k);
      }}
      if (model.variant === "rq_bae") {{
        const perStage = model.k / model.n_stages;
        return permFactor * (log2Fact(model.k) - model.n_stages * log2Fact(perStage));
      }}
      return 0.0;
    }}

    function featureIdBits(model, scheme) {{
      if (model.measured_feature_bits && model.measured_feature_bits[scheme] !== undefined) {{
        return model.measured_feature_bits[scheme];
      }}
      const rc = CONFIG.reference_codec;
      const k = model.k;
      const m = rc.vocab_features;
      if (scheme === "fixed_uint16") return k * Math.ceil(Math.log2(m));
      if (scheme === "raw_golomb") {{
        return rc.raw_golomb_feature_bits * (log2Comb(m, k) / log2Comb(m, rc.ref_k));
      }}
      if (scheme === "step1_freq_pi2") return rc.step1_freq_pi2_feature_bits * (k / rc.ref_k);
      if (scheme === "step2_per_word_gamma") return rc.step2_per_word_gamma_feature_bits * (k / rc.ref_k);
      throw new Error("Unknown scheme: " + scheme);
    }}

    function tokenIdBits(scheme, standalone, alwaysStore) {{
      const rc = CONFIG.reference_codec;
      if (alwaysStore) {{
        return scheme === "fixed_uint16" ? rc.token_id_fixed_bits : rc.token_id_pi2_bits;
      }}
      if (standalone) {{
        return scheme === "step2_per_word_gamma" ? rc.token_id_pi2_bits : 0.0;
      }}
      return 0.0;
    }}

    function getDataset(name) {{
      return CONFIG.beir_datasets.find(d => d.name === name);
    }}

    function computeRow(model, scheme, state) {{
      const quora = getDataset("Quora");
      const ds = getDataset(state.dataset);
      const fid = featureIdBits(model, scheme);
      const ord = orderingBits(model, scheme, state.permFactor);
      const lenH = model.variant === "adaptive_l0_bae" ? model.length_header_bits : 0.0;
      const mag = model.variant === "continuous_sae" ? model.k * model.mag_bits : 0.0;
      const tok = tokenIdBits(scheme, state.standalone, state.alwaysStore);
      const tbl = scheme === "step2_per_word_gamma" ? (ds.final_bits - quora.final_bits) : 0.0;
      const totalBits = fid + ord + lenH + mag + tok + tbl;

      let ndcg10 = model.ndcg10;
      if (model.status === "projected") {{
        const base = model.base_ndcg10;
        if (model.variant === "rank_weighted_bae") ndcg10 = base + state.rankDelta;
        else if (model.variant === "rq_bae") ndcg10 = base + state.rqDelta;
        else if (model.variant === "adaptive_l0_bae") ndcg10 = base + state.l0Delta;
        else if (model.variant === "continuous_sae") {{
          // Preserve relative offset between int4 and int8 around the slider
          const offset = model.mag_bits > 4 ? 0.002 : 0.0;
          ndcg10 = base + state.contDelta + offset;
        }}
      }}

      const bytesPerOrigTok = (1.0 - state.sparsity) * totalBits / 8.0;
      const bytesPerDoc = bytesPerOrigTok * state.docLen;
      const gbPer1MDocs = (bytesPerDoc * 1e6) / (1024 ** 3);
      return {{
        model, scheme, fid, ord, lenH, mag, tok, tbl, totalBits,
        bytesPerOrigTok, bytesPerDoc, gbPer1MDocs, ndcg10
      }};
    }}

    function unitScaleFromBits(state) {{
      if (state.unit === "bytes_per_doc") return (1.0 - state.sparsity) * state.docLen / 8.0;
      if (state.unit === "bytes_per_orig_token") return (1.0 - state.sparsity) / 8.0;
      if (state.unit === "gb_per_1m_docs") return ((1.0 - state.sparsity) * state.docLen * 1e6) / (8.0 * (1024 ** 3));
      return 1.0;
    }}

    function unitShortSuffix(unit) {{
      if (unit === "bytes_per_doc") return "B/doc";
      if (unit === "bytes_per_orig_token") return "B/tok";
      if (unit === "gb_per_1m_docs") return "GB";
      return "b/tok";
    }}

    function getX(row, unit) {{
      if (unit === "bytes_per_doc") return row.bytesPerDoc;
      if (unit === "bytes_per_orig_token") return row.bytesPerOrigTok;
      if (unit === "gb_per_1m_docs") return row.gbPer1MDocs;
      return row.totalBits;
    }}

    function unitLabel(unit) {{
      if (unit === "bytes_per_doc") return "Bytes / document (after L0 pruning)";
      if (unit === "bytes_per_orig_token") return "Bytes / original token (after L0 pruning)";
      if (unit === "gb_per_1m_docs") return "Index Size (GB / 1M documents)";
      return "Compressed Bits / kept token";
    }}

    function computePareto(rows, unit) {{
      const sorted = [...rows].sort((a, b) => getX(a, unit) - getX(b, unit) || b.ndcg10 - a.ndcg10);
      const frontier = [];
      let bestY = -Infinity;
      for (const r of sorted) {{
        if (r.ndcg10 > bestY + 1e-12) {{
          frontier.push(r);
          bestY = r.ndcg10;
        }}
      }}
      return frontier;
    }}

    function interpUnorderedBae(bits, baeRows) {{
      const sorted = [...baeRows].sort((a, b) => a.totalBits - b.totalBits);
      if (sorted.length === 0) return null;
      if (bits <= sorted[0].totalBits) return sorted[0].ndcg10;
      if (bits >= sorted[sorted.length - 1].totalBits) return sorted[sorted.length - 1].ndcg10;
      for (let i = 0; i < sorted.length - 1; i++) {{
        const a = sorted[i], b = sorted[i + 1];
        if (bits >= a.totalBits && bits <= b.totalBits) {{
          const t = (bits - a.totalBits) / (b.totalBits - a.totalBits);
          return a.ndcg10 + t * (b.ndcg10 - a.ndcg10);
        }}
      }}
      return null;
    }}

    function readState() {{
      return {{
        schemeMode: document.getElementById("scheme-select").value,
        dataset: document.getElementById("dataset-select").value,
        unit: document.getElementById("unit-select").value,
        standalone: document.getElementById("cb-standalone").checked,
        alwaysStore: document.getElementById("cb-always-token-id").checked,
        showRawText: document.getElementById("cb-show-raw-text").checked,
        showProjected: document.getElementById("cb-show-projected").checked,
        sparsity: parseFloat(document.getElementById("slider-sparsity").value),
        docLen: parseInt(document.getElementById("slider-doclen").value, 10),
        permFactor: parseFloat(document.getElementById("slider-perm").value),
        rankDelta: parseFloat(document.getElementById("slider-rank-delta").value),
        rqDelta: parseFloat(document.getElementById("slider-rq-delta").value),
        l0Delta: parseFloat(document.getElementById("slider-l0-delta").value),
        contDelta: parseFloat(document.getElementById("slider-cont-delta").value),
      }};
    }}

    function textSizeInUnit(bytesPerOrigTok, state) {{
      if (state.unit === "bytes_per_doc") return bytesPerOrigTok * state.docLen;
      if (state.unit === "bytes_per_orig_token") return bytesPerOrigTok;
      if (state.unit === "gb_per_1m_docs") {{
        return (bytesPerOrigTok * state.docLen * 1e6) / (1024 ** 3);
      }}
      // Equivalent bits per KEPT token (since raw text stores ALL original tokens)
      return (bytesPerOrigTok * 8.0) / (1.0 - state.sparsity);
    }}

    function updateReadouts(state) {{
      document.getElementById("val-sparsity").textContent = (state.sparsity * 100).toFixed(1) + "%";
      document.getElementById("val-doclen").textContent = state.docLen + " tok";
      document.getElementById("val-perm").textContent = state.permFactor.toFixed(2);
      const fmtD = v => (v >= 0 ? "+" : "") + (v * 100).toFixed(2) + " pts";
      document.getElementById("val-rank-delta").textContent = fmtD(state.rankDelta);
      document.getElementById("val-rq-delta").textContent = fmtD(state.rqDelta);
      document.getElementById("val-l0-delta").textContent = fmtD(state.l0Delta);
      document.getElementById("val-cont-delta").textContent = fmtD(state.contDelta);
    }}

    function render() {{
      const state = readState();
      updateReadouts(state);

      const activeModels = CONFIG.models.filter(m => state.showProjected || m.status === "measured");
      let rows = [];
      if (state.schemeMode === "compare_all") {{
        for (const m of activeModels) {{
          for (const sc of ALL_SCHEMES) rows.push(computeRow(m, sc, state));
        }}
      }} else if (state.schemeMode === "best_per_model") {{
        for (const m of activeModels) {{
          const candidates = ALL_SCHEMES.map(sc => computeRow(m, sc, state));
          candidates.sort((a, b) => a.totalBits - b.totalBits);
          rows.push(candidates[0]);
        }}
      }} else {{
        for (const m of activeModels) rows.push(computeRow(m, state.schemeMode, state));
      }}

      const frontier = computePareto(rows, state.unit);
      const frontierIds = new Set(frontier.map(r => r.model.id + "::" + r.scheme));
      const ds = getDataset(state.dataset);
      const rawTextX = textSizeInUnit(CONFIG.defaults.raw_text_bytes_per_orig_token, state);
      const zstdTextX = textSizeInUnit(CONFIG.defaults.compressed_text_bytes_per_orig_token, state);
      const uSuffix = unitShortSuffix(state.unit);
      document.getElementById("summary-banner").textContent =
        `Dataset: ${{ds.name}} (${{(ds.tokens/1e6).toFixed(2)}}M tok) · Raw text: ${{rawTextX.toFixed(1)}} ${{uSuffix}} (zstd: ${{zstdTextX.toFixed(1)}} ${{uSuffix}}) · Pareto: ${{frontier.length}}`;

      function wrapPlotLabel(name, scheme, schemeMode) {{
        let label = name
          .replace("Unordered ", "")
          .replace("Adaptive L0 Token-Gate ", "L0 ")
          .replace("40-ep Warm-Start ", "40ep ")
          .replace("1-ep ", "1ep ")
          .replace("Rank-Weighted BAE ", "Rank-W ")
          .replace("Continuous SAE ", "Cont ")
          .replace(" [proj]", "");
        if (schemeMode === "compare_all") {{
          label += "<br>[" + SCHEME_LABELS[scheme] + "]";
        }} else if (label.length > 16 && label.includes(" (")) {{
          label = label.replace(" (", "<br>(");
        }}
        return label;
      }}

      // 1. Pareto Plot — push Pareto Frontier line FIRST so it renders behind markers
      const traces = [{{
        type: "scatter",
        mode: "lines",
        name: "Pareto Frontier",
        x: frontier.map(r => getX(r, state.unit)),
        y: frontier.map(r => r.ndcg10),
        line: {{ color: "#22c55e", width: 2.5, dash: "solid" }},
        hoverinfo: "skip"
      }}];
      for (const [variant, meta] of Object.entries(VARIANT_META)) {{
        const vRows = rows.filter(r => r.model.variant === variant);
        if (vRows.length === 0) continue;
        traces.push({{
          type: "scatter",
          mode: "markers+text",
          name: meta.label,
          x: vRows.map(r => getX(r, state.unit)),
          y: vRows.map(r => r.ndcg10),
          text: vRows.map(r => wrapPlotLabel(r.model.name, r.scheme, state.schemeMode)),
          textposition: "top center",
          textfont: {{
            size: 10,
            color: vRows.map(r => r.model.status === "projected" ? "#fb7185" : "#cbd5e1")
          }},
          marker: {{
            size: vRows.map(r => r.model.status === "measured" ? 12 : 10),
            color: meta.color,
            symbol: meta.symbol,
            line: {{
              width: vRows.map(r => frontierIds.has(r.model.id + "::" + r.scheme) ? 2.5 : 1),
              color: vRows.map(r => frontierIds.has(r.model.id + "::" + r.scheme) ? "#ffffff" : "#0f172a")
            }}
          }},
          hovertemplate: vRows.map(r =>
            `<b>${{r.model.name}}</b> [${{r.model.status}}]<br>` +
            `Codec: ${{SCHEME_LABELS[r.scheme]}}<br>` +
            `nDCG@10: <b>${{r.ndcg10.toFixed(4)}}</b><br>` +
            `Total: <b>${{r.totalBits.toFixed(1)}}</b> bits/kept tok (${{r.gbPer1MDocs.toFixed(2)}} GB/1M docs)<br>` +
            `Breakdown: IDs ${{r.fid.toFixed(1)}} + Ord ${{r.ord.toFixed(1)}} + Len ${{r.lenH.toFixed(1)}} + Mag ${{r.mag.toFixed(1)}} + TokID ${{r.tok.toFixed(1)}} + Tbl ${{r.tbl.toFixed(1)}}<br>` +
            `<extra></extra>`
          )
        }});
      }}

      const ub = CONFIG.defaults.uncompressed_baseline;
      const allXs = rows.map(r => getX(r, state.unit));
      if (state.showRawText) allXs.push(rawTextX, zstdTextX);
      const maxX = Math.max(...allXs) * 1.10;
      const minX = Math.max(0, Math.min(...allXs) * 0.80);
      const minY = Math.min(...rows.map(r => r.ndcg10)) - 0.004;
      const maxY = Math.max(ub.ndcg10, ...rows.map(r => r.ndcg10)) + 0.004;

      const shapes = [{{
        type: "line",
        x0: minX, x1: maxX, y0: ub.ndcg10, y1: ub.ndcg10,
        line: {{ color: "#94a3b8", width: 1.5, dash: "dash" }}
      }}];
      const annotations = [{{
        x: maxX * 0.99, y: ub.ndcg10,
        xanchor: "right", yanchor: "bottom",
        text: `${{ub.name}} (${{ub.ndcg10.toFixed(4)}})`,
        showarrow: false, font: {{ size: 11, color: "#94a3b8" }}
      }}];

      if (state.showRawText) {{
        shapes.push(
          {{
            type: "line",
            x0: rawTextX, x1: rawTextX, y0: minY, y1: maxY,
            line: {{ color: "#facc15", width: 1.8, dash: "dot" }}
          }},
          {{
            type: "line",
            x0: zstdTextX, x1: zstdTextX, y0: minY, y1: maxY,
            line: {{ color: "#2dd4bf", width: 1.8, dash: "dot" }}
          }}
        );
        annotations.push(
          {{
            x: rawTextX, y: minY + 0.001,
            xanchor: "left", yanchor: "bottom", xshift: 4,
            text: `Raw UTF-8 Text (${{rawTextX.toFixed(1)}})`,
            showarrow: false, font: {{ size: 11, color: "#facc15" }}
          }},
          {{
            x: zstdTextX, y: minY + 0.001,
            xanchor: "left", yanchor: "bottom", xshift: 4,
            text: `zstd Text ~3× (${{zstdTextX.toFixed(1)}})`,
            showarrow: false, font: {{ size: 11, color: "#2dd4bf" }}
          }}
        );
      }}

      Plotly.react("pareto-plot", traces, {{
        height: 780,
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "#0f172a",
        font: {{ color: "#e2e8f0" }},
        margin: {{ l: 64, r: 24, t: 28, b: 56 }},
        xaxis: {{ title: unitLabel(state.unit), gridcolor: "#1e293b", range: [minX, maxX] }},
        yaxis: {{ title: "BEIR13 Decontaminated nDCG@10", gridcolor: "#1e293b", range: [minY, maxY] }},
        legend: {{ orientation: "h", y: -0.18 }},
        shapes,
        annotations
      }}, {{ responsive: true }});

      // 2. Stacked Storage Budget Breakdown (synced to selected unit & pruning sparsity)
      const scale = unitScaleFromBits(state);
      document.getElementById("breakdown-title").textContent =
        `2. Storage Budget Breakdown — ${{unitLabel(state.unit)}}`;
      const barRows = (state.schemeMode === "compare_all")
        ? activeModels.map(m => {{
            const cands = ALL_SCHEMES.map(sc => computeRow(m, sc, state));
            cands.sort((a, b) => a.totalBits - b.totalBits);
            return cands[0];
          }})
        : rows;
      const sortedBar = [...barRows].sort((a, b) => b.totalBits - a.totalBits);
      const yLabels = sortedBar.map(r => `${{r.model.name}} [${{SCHEME_LABELS[r.scheme]}}]`);

      const stackDefs = [
        ["Feature IDs", r => r.fid * scale, "#38bdf8"],
        ["Ordering / Rank", r => r.ord * scale, "#f97316"],
        ["Length Header", r => r.lenH * scale, "#22c55e"],
        ["Magnitudes", r => r.mag * scale, "#ef4444"],
        ["Token ID", r => r.tok * scale, "#94a3b8"],
        ["Dataset Table Overhead", r => r.tbl * scale, "#eab308"]
      ];
      const barTraces = stackDefs.map(([name, fn, color]) => ({{
        type: "bar",
        orientation: "h",
        name,
        y: yLabels,
        x: sortedBar.map(fn),
        marker: {{ color }},
        hovertemplate: `%{{y}}<br>${{name}}: <b>%{{x:.2f}}</b> ${{uSuffix}}<extra></extra>`
      }}));

      const barShapes = [];
      const barAnnotations = [];
      if (state.showRawText) {{
        barShapes.push(
          {{
            type: "line", x0: rawTextX, x1: rawTextX, y0: -0.5, y1: yLabels.length - 0.5,
            line: {{ color: "#facc15", width: 1.8, dash: "dot" }}
          }},
          {{
            type: "line", x0: zstdTextX, x1: zstdTextX, y0: -0.5, y1: yLabels.length - 0.5,
            line: {{ color: "#2dd4bf", width: 1.8, dash: "dot" }}
          }}
        );
        barAnnotations.push(
          {{
            x: rawTextX, y: yLabels.length - 0.5, yanchor: "bottom",
            text: `Raw UTF-8 (${{rawTextX.toFixed(1)}} ${{uSuffix}})`,
            showarrow: false, font: {{ size: 10, color: "#facc15" }}
          }},
          {{
            x: zstdTextX, y: yLabels.length - 0.5, yanchor: "bottom",
            text: `zstd Text (${{zstdTextX.toFixed(1)}} ${{uSuffix}})`,
            showarrow: false, font: {{ size: 10, color: "#2dd4bf" }}
          }}
        );
      }}

      Plotly.react("breakdown-plot", barTraces, {{
        barmode: "stack",
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "#0f172a",
        font: {{ color: "#e2e8f0" }},
        margin: {{ l: 270, r: 24, t: 28, b: 48 }},
        xaxis: {{ title: unitLabel(state.unit), gridcolor: "#1e293b" }},
        yaxis: {{ automargin: true }},
        legend: {{ orientation: "h", y: -0.22 }},
        shapes: barShapes,
        annotations: barAnnotations
      }}, {{ responsive: true }});

      // 3. Break-Even Table
      const baeRows = barRows.filter(r => r.model.variant === "unordered_bae");
      const tbody = document.querySelector("#breakeven-table tbody");
      tbody.innerHTML = "";
      const tableRows = [...barRows].sort((a, b) => a.totalBits - b.totalBits);
      for (const r of tableRows) {{
        const refNdcg = interpUnorderedBae(r.totalBits, baeRows);
        const isRef = r.model.variant === "unordered_bae";
        const baseNdcg = r.model.base_ndcg10 ?? r.model.ndcg10;
        const breakEvenDelta = (refNdcg !== null) ? (refNdcg - baseNdcg) : null;
        let verdictHtml = '<span class="badge badge-ref">Reference BAE</span>';
        if (!isRef && refNdcg !== null) {{
          const wins = r.ndcg10 >= refNdcg - 1e-6;
          verdictHtml = wins
            ? '<span class="badge badge-win">Wins Pareto</span>'
            : '<span class="badge badge-lose">Below Unordered BAE</span>';
        }}
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td>${{r.model.name}}</td>
          <td>${{SCHEME_LABELS[r.scheme]}}</td>
          <td>${{r.totalBits.toFixed(1)}}</td>
          <td>${{r.gbPer1MDocs.toFixed(2)}}</td>
          <td><b>${{r.ndcg10.toFixed(4)}}</b></td>
          <td>${{refNdcg !== null ? refNdcg.toFixed(4) : "—"}}</td>
          <td>${{isRef || breakEvenDelta === null ? "—" : ((breakEvenDelta >= 0 ? "+" : "") + (breakEvenDelta * 100).toFixed(2) + " pts")}}</td>
          <td>${{verdictHtml}}</td>
        `;
        tbody.appendChild(tr);
      }}
    }}

    function initDefaults() {{
      const dsSelect = document.getElementById("dataset-select");
      dsSelect.innerHTML = "";
      for (const d of CONFIG.beir_datasets) {{
        const opt = document.createElement("option");
        opt.value = d.name;
        opt.textContent = `${{d.name}} (${{(d.tokens/1e6).toFixed(2)}}M tok · ${{d.final_bits}}b · ${{d.gain.toFixed(1)}}×)`;
        if (d.name === CONFIG.defaults.default_dataset) opt.selected = true;
        dsSelect.appendChild(opt);
      }}
      document.getElementById("scheme-select").value = "best_per_model";
      document.getElementById("unit-select").value = "bytes_per_doc";
      document.getElementById("cb-standalone").checked = true;
      document.getElementById("cb-always-token-id").checked = false;
      document.getElementById("cb-show-raw-text").checked = true;
      document.getElementById("cb-show-projected").checked = true;
      document.getElementById("slider-sparsity").value = CONFIG.defaults.pruning_sparsity;
      document.getElementById("slider-doclen").value = CONFIG.defaults.avg_doc_len;
      document.getElementById("slider-perm").value = CONFIG.defaults.perm_entropy_factor;

      const findDelta = (variant, fallback) => {{
        const m = CONFIG.models.find(x => x.variant === variant);
        return m ? m.delta_ndcg10 : fallback;
      }};
      document.getElementById("slider-rank-delta").value = findDelta("rank_weighted_bae", 0.005);
      document.getElementById("slider-rq-delta").value = findDelta("rq_bae", 0.010);
      document.getElementById("slider-l0-delta").value = findDelta("adaptive_l0_bae", 0.008);
      document.getElementById("slider-cont-delta").value = findDelta("continuous_sae", 0.009);
    }}

    initDefaults();
    for (const id of [
      "scheme-select", "dataset-select", "unit-select",
      "cb-standalone", "cb-always-token-id", "cb-show-raw-text", "cb-show-projected",
      "slider-sparsity", "slider-doclen", "slider-perm",
      "slider-rank-delta", "slider-rq-delta", "slider-l0-delta", "slider-cont-delta"
    ]) {{
      document.getElementById(id).addEventListener("input", render);
      document.getElementById(id).addEventListener("change", render);
    }}
    document.getElementById("btn-reset").addEventListener("click", () => {{
      initDefaults();
      render();
    }});
    render();
  </script>
</body>
</html>
"""


def export_static_pngs(config: BenchmarkConfig, png_dir: Path) -> list[Path]:
    """Export static matplotlib Pareto and bit-breakdown PNGs for wiki/paper use."""
    import matplotlib.pyplot as plt

    png_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in config.models:
        candidates = [
            compute_bit_cost(m, sc, config, token_id_mode="standalone") for sc in ALL_SCHEMES
        ]
        best = min(candidates, key=lambda b: b.total_bits_per_kept_token)
        rows.append((m, best))

    # 1. Pareto figure
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    colors = {
        "unordered_bae": "#0284c7",
        "rank_weighted_bae": "#ea580c",
        "rq_bae": "#9333ea",
        "adaptive_l0_bae": "#16a34a",
        "continuous_sae": "#dc2626",
    }
    points = [(b.total_bits_per_kept_token, m.ndcg10) for m, b in rows]
    frontier_idx = compute_pareto_frontier(points)

    for m, b in rows:
        ax.scatter(
            b.total_bits_per_kept_token,
            m.ndcg10,
            color=colors[m.variant],
            s=75 if m.status == "measured" else 55,
            marker="o" if m.status == "measured" else "D",
            zorder=3,
        )
        ax.annotate(
            m.name,
            (b.total_bits_per_kept_token, m.ndcg10),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=8,
        )

    fx = [points[i][0] for i in frontier_idx]
    fy = [points[i][1] for i in frontier_idx]
    ax.plot(fx, fy, color="#16a34a", linewidth=2.0, label="Pareto Frontier", zorder=2)
    ax.axhline(
        config.uncompressed_baseline.ndcg10,
        color="#64748b",
        linestyle="--",
        linewidth=1.2,
        label=config.uncompressed_baseline.name,
    )
    ax.set_xlabel("Compressed Bits / Kept Token (Standalone, Best Codec)")
    ax.set_ylabel("BEIR13 Decontaminated nDCG@10")
    ax.set_title(f"SAE Quality vs. Real Compressed Storage ({config.default_dataset})")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    pareto_path = png_dir / "sae_compression_pareto.png"
    fig.tight_layout()
    fig.savefig(pareto_path, dpi=180)
    plt.close(fig)
    logger.info("Saved static Pareto figure to %s", pareto_path)
    return [pareto_path]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate interactive SAE Quality vs. Compression tradeoff dashboard."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/sae_compression_benchmarks.yaml"),
        help="Path to YAML benchmark config file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(".gemini/wiki/Assets/sae_compression_tradeoff.html"),
        help="Output path for self-contained HTML dashboard.",
    )
    parser.add_argument(
        "--cdn",
        action="store_true",
        help="Reference Plotly from CDN instead of inlining (~3.5MB smaller, requires internet).",
    )
    parser.add_argument(
        "--static-png",
        type=Path,
        default=None,
        help="Optional directory to also export static matplotlib PNG plots.",
    )
    args = parser.parse_args()

    config = load_benchmark_config(args.config)
    logger.info(
        "Loaded %d models and %d BEIR datasets from %s",
        len(config.models),
        len(config.beir_datasets),
        args.config,
    )

    html = build_html_dashboard(config, use_cdn=args.cdn)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding="utf-8")
    logger.info(
        "Wrote interactive dashboard to %s (%.1f KB)",
        args.output,
        args.output.stat().st_size / 1024.0,
    )

    if args.static_png is not None:
        export_static_pngs(config, args.static_png)


if __name__ == "__main__":
    main()
