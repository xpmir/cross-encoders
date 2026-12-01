"""Enhanced local Perspective viewer with a Compare-2-Rows diff drawer.

Wraps ``xpm_mlboard.tables.server.create_app`` without modifying ``xpm-mlboard``:
reuses all native Perspective websocket, saved-view, and table-listing endpoints
while adding:
- ``GET /api/configs``: searchable run index for manual Run A / Run B selection
- ``GET /api/diff``: exact curated + eval-setting + extra parameter diff via ``diff_run_pair``
- ``GET /`` + ``GET /static/compare.js``: top Compare bar (click-to-pin or Shift+Click
  rows/scatter dots in Perspective) and collapsible bottom diff drawer.
"""

from __future__ import annotations

import logging
from pathlib import Path
import socket
import sys
from typing import Any, Sequence

import pandas as pd

from results_db import (
    DB_FILENAME,
    PARQUET_WIDE,
    diff_run_pair,
)

logger = logging.getLogger(__name__)


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Experiment Results Explorer</title>
  <link rel="icon" href="data:,">
  <link rel="stylesheet" href="static/perspective.css">
  <style>
    :root {
      --bg: #ffffff; --fg: #1f2328; --muted: #656d76; --border: #d0d7de;
      --side: #f6f8fa; --active: #ddf4ff; --error: #cf222e; --pending: #9a6700;
      --accent: #0969da; --a-bg: #dbeafe; --a-fg: #1d4ed8; --b-bg: #fce7f3; --b-fg: #be185d;
      --drawer-bg: #fafbfc; --diff-hl: #fff8c5;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #0d1117; --fg: #e6edf3; --muted: #8d96a0; --border: #30363d;
        --side: #161b22; --active: #1f3a5f; --error: #f85149; --pending: #d29922;
        --accent: #58a6ff; --a-bg: #172554; --a-fg: #93c5fd; --b-bg: #500724; --b-fg: #f9a8d4;
        --drawer-bg: #161b22; --diff-hl: #2d2613;
      }
    }
    * { box-sizing: border-box; }
    html, body { margin: 0; height: 100%; background: var(--bg); color: var(--fg);
      font: 13px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif; }
    body { display: flex; }
    aside { width: 250px; flex: none; overflow-y: auto; background: var(--side);
      border-right: 1px solid var(--border); padding: 12px 0; }
    aside h1 { font-size: 12px; font-weight: 600; text-transform: uppercase;
      letter-spacing: .04em; color: var(--muted); margin: 0 16px 8px; }
    .table { padding: 7px 16px; cursor: pointer; border-left: 3px solid transparent; }
    .table:hover { background: var(--active); }
    .table.selected { background: var(--active); border-left-color: var(--accent); }
    .table .name { font-weight: 600; word-break: break-all; }
    .table .meta { color: var(--muted); font-size: 11px; }
    .files { margin: 4px 0 0; padding: 0; list-style: none; font-size: 11px; }
    .files li { color: var(--muted); white-space: nowrap; overflow: hidden;
      text-overflow: ellipsis; }
    .files .pending { color: var(--pending); }
    .files .error { color: var(--error); }

    main { flex: 1; min-width: 0; display: flex; flex-direction: column; height: 100%; }

    /* Compare toolbar */
    #compare-bar {
      flex: none; display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
      padding: 6px 12px; background: var(--side); border-bottom: 1px solid var(--border);
    }
    .cmp-title { font-weight: 600; font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: .03em; }
    .cmp-slot { display: flex; align-items: center; gap: 4px; }
    .cmp-btn {
      border: 1px solid var(--border); background: var(--bg); color: var(--fg);
      border-radius: 5px; padding: 3px 8px; font-size: 12px; cursor: pointer;
    }
    .cmp-btn:hover { border-color: var(--accent); }
    .cmp-btn.armed-a { background: var(--a-bg); color: var(--a-fg); border-color: var(--a-fg); font-weight: 600; }
    .cmp-btn.armed-b { background: var(--b-bg); color: var(--b-fg); border-color: var(--b-fg); font-weight: 600; }
    .cmp-input {
      width: 210px; padding: 3px 7px; border-radius: 5px;
      border: 1px solid var(--border); background: var(--bg); color: var(--fg); font-size: 12px;
    }
    .cmp-hint { font-size: 11px; color: var(--muted); margin-left: auto; }
    .cmp-status { font-size: 11px; color: var(--error); }

    /* Viewer area */
    #viewer-wrap { flex: 1; min-height: 0; position: relative; }
    #viewer { position: absolute; inset: 0; }
    #viewer.PSPContainer { height: 100%; min-height: 0; padding: 0;
      resize: none; overflow: hidden; }
    #viewer perspective-viewer { width: 100%; height: 100%; }
    .empty { padding: 32px; color: var(--muted); }

    /* Bottom Diff Drawer */
    #diff-drawer {
      flex: none; display: none; flex-direction: column;
      max-height: 36vh; min-height: 120px;
      background: var(--drawer-bg); border-top: 2px solid var(--accent);
    }
    #diff-drawer.open { display: flex; }
    #diff-header {
      display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
      padding: 6px 12px; border-bottom: 1px solid var(--border); background: var(--side);
    }
    .pill {
      display: inline-flex; align-items: center; gap: 5px;
      padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600;
    }
    .pill-a { background: var(--a-bg); color: var(--a-fg); }
    .pill-b { background: var(--b-bg); color: var(--b-fg); }
    .diff-metrics { font-size: 12px; color: var(--muted); }
    .diff-controls { margin-left: auto; display: flex; align-items: center; gap: 10px; font-size: 12px; }
    #diff-body { flex: 1; overflow-y: auto; padding: 6px 12px 10px; }
    table.diff-table { width: 100%; border-collapse: collapse; font-size: 12px; }
    table.diff-table th, table.diff-table td {
      text-align: left; padding: 4px 8px; border-bottom: 1px solid var(--border);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    table.diff-table th { font-family: inherit; font-weight: 600; color: var(--muted); position: sticky; top: 0; background: var(--drawer-bg); }
    table.diff-table td.param-col { font-weight: 600; width: 28%; }
    table.diff-table td.val-col { width: 36%; word-break: break-word; color: var(--muted); }
    table.diff-table tr.is-diff td.param-col { border-left: 3px solid #f97316; padding-left: 6px; }
    table.diff-table tr.is-diff td.val-col { background: rgba(249, 115, 22, 0.18); color: var(--fg); font-weight: 500; }
    .tag-group {
      display: inline-block; font-size: 10px; font-family: inherit; font-weight: 600;
      padding: 1px 5px; border-radius: 4px; margin-right: 6px;
      background: var(--side); border: 1px solid var(--border); color: var(--muted);
    }
  </style>
</head>
<body>
  <aside>
    <h1>Tables</h1>
    <div id="tables"><div class="empty">No table registered yet.</div></div>
  </aside>
  <main>
    <div id="compare-bar">
      <span class="cmp-title">Compare</span>
      <div class="cmp-slot">
        <button id="btn-arm-a" class="cmp-btn" title="Click, then click a row or scatter dot">Pick A</button>
        <input id="input-a" class="cmp-input" list="config-options" placeholder="Run A (click row or search...)">
      </div>
      <button id="btn-swap" class="cmp-btn" title="Swap A and B">⇄</button>
      <div class="cmp-slot">
        <button id="btn-arm-b" class="cmp-btn" title="Click, then click a row or scatter dot">Pick B</button>
        <input id="input-b" class="cmp-input" list="config-options" placeholder="Run B (click row or search...)">
      </div>
      <button id="btn-clear" class="cmp-btn" title="Clear comparison">Clear</button>
      <button id="btn-save-view" class="cmp-btn" title="Save current Perspective view to views/">Save View</button>
      <select id="view-select" class="cmp-btn" title="Load a saved Perspective view"><option value="">Load view…</option></select>
      <span id="cmp-status" class="cmp-status"></span>
      <span class="cmp-hint">Tip: Shift+Click any two rows or scatter dots to diff</span>
      <datalist id="config-options"></datalist>
    </div>

    <div id="viewer-wrap">
      <div id="viewer"><div class="empty">Select a table.</div></div>
    </div>

    <section id="diff-drawer">
      <div id="diff-header">
        <span id="diff-pill-a" class="pill pill-a">A</span>
        <span>vs</span>
        <span id="diff-pill-b" class="pill pill-b">B</span>
        <span id="diff-metrics" class="diff-metrics"></span>
        <div class="diff-controls">
          <label><input type="checkbox" id="chk-extra"> Show extra.* fields</label>
          <button id="btn-close-drawer" class="cmp-btn">Hide</button>
        </div>
      </div>
      <div id="diff-body"></div>
    </section>
  </main>
  <script type="module" src="static/app.js"></script>
  <script type="module" src="static/compare.js"></script>
</body>
</html>
"""


COMPARE_JS = r"""// Interactive Compare-2-Rows controller for the Perspective Results Explorer.
// Listens for `perspective-click` events from <perspective-viewer> (works on both
// Datagrid rows and X/Y Scatter dots) and fetches exact diffs from `api/diff`.

const cmp = {
  armed: null, // 'a' | 'b' | null
  slotA: null, // { config_key, eval_key, label, ndcg, sparsity, dataset }
  slotB: null,
  configs: [],
  byInputText: new Map(),
  lastDiff: null,
  shiftToggle: "a",
  lastShiftKey: false,
};

const elArmA = document.getElementById("btn-arm-a");
const elArmB = document.getElementById("btn-arm-b");
const elInputA = document.getElementById("input-a");
const elInputB = document.getElementById("input-b");
const elSwap = document.getElementById("btn-swap");
const elClear = document.getElementById("btn-clear");
const elStatus = document.getElementById("cmp-status");
const elOptions = document.getElementById("config-options");
const elDrawer = document.getElementById("diff-drawer");
const elPillA = document.getElementById("diff-pill-a");
const elPillB = document.getElementById("diff-pill-b");
const elMetrics = document.getElementById("diff-metrics");
const elDiffBody = document.getElementById("diff-body");
const elChkExtra = document.getElementById("chk-extra");
const elCloseDrawer = document.getElementById("btn-close-drawer");

window.addEventListener("pointerdown", (e) => {
  cmp.lastShiftKey = Boolean(e.shiftKey);
}, true);

function setStatus(msg) {
  elStatus.textContent = msg || "";
}

function setArmed(slot) {
  cmp.armed = cmp.armed === slot ? null : slot;
  elArmA.classList.toggle("armed-a", cmp.armed === "a");
  elArmB.classList.toggle("armed-b", cmp.armed === "b");
  if (cmp.armed) {
    setStatus(`Click any row or scatter dot for Run ${cmp.armed.toUpperCase()}...`);
  } else {
    setStatus("");
  }
}

function shortKey(k) {
  if (!k) return "";
  return k.length > 14 ? k.slice(0, 12) : k;
}

function formatSlotLabel(slot) {
  if (!slot) return "";
  const exp = slot.experiment_id || "";
  const ck = shortKey(slot.config_key);
  const base = exp ? `${exp} (${ck})` : ck;
  return slot.row_id != null ? `#${slot.row_id} · ${base}` : base;
}

function fmtNum(v) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return null;
  return Number(v).toFixed(4);
}

function syncInputs() {
  elInputA.value = cmp.slotA ? formatSlotLabel(cmp.slotA) : "";
  elInputB.value = cmp.slotB ? formatSlotLabel(cmp.slotB) : "";
}

async function fetchDiff() {
  if (!cmp.slotA || !cmp.slotB) {
    elDrawer.classList.remove("open");
    return;
  }
  const params = new URLSearchParams({
    a: cmp.slotA.config_key,
    b: cmp.slotB.config_key,
  });
  if (cmp.slotA.eval_key) params.set("eval_a", cmp.slotA.eval_key);
  if (cmp.slotB.eval_key) params.set("eval_b", cmp.slotB.eval_key);

  try {
    const resp = await fetch(`api/diff?${params.toString()}`);
    const payload = await resp.json();
    if (!resp.ok) {
      setStatus(payload.detail || "Diff failed");
      return;
    }
    setStatus("");
    cmp.lastDiff = payload;
    renderDiff();
  } catch (err) {
    setStatus(`Diff error: ${err}`);
  }
}

function escapeHtml(s) {
  if (s === null || s === undefined) return "<em>None</em>";
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function renderDiff() {
  if (!cmp.lastDiff || !cmp.slotA || !cmp.slotB) return;
  cmp.lastInspect = null;
  const d = cmp.lastDiff;
  elPillA.textContent = `A: ${formatSlotLabel(cmp.slotA)}`;
  elPillB.style.display = "";
  elPillB.previousElementSibling.style.display = "";
  elPillB.textContent = `B: ${formatSlotLabel(cmp.slotB)}`;

  const metricParts = [];
  if (cmp.slotA.ndcg != null && cmp.slotB.ndcg != null) {
    const delta = Number(cmp.slotB.ndcg) - Number(cmp.slotA.ndcg);
    const sign = delta >= 0 ? "+" : "";
    metricParts.push(`nDCG@10: ${fmtNum(cmp.slotA.ndcg)} → ${fmtNum(cmp.slotB.ndcg)} (${sign}${delta.toFixed(4)})`);
  }
  if (cmp.slotA.sparsity != null && cmp.slotB.sparsity != null) {
    const delta = Number(cmp.slotB.sparsity) - Number(cmp.slotA.sparsity);
    const sign = delta >= 0 ? "+" : "";
    metricParts.push(`sparsity: ${fmtNum(cmp.slotA.sparsity)} → ${fmtNum(cmp.slotB.sparsity)} (${sign}${delta.toFixed(4)})`);
  }
  const summaryCount = `${d.curated_diffs.length} param diff(s), ${d.eval_diffs.length} eval diff(s), ${d.extra_diffs.length} extra`;
  elMetrics.textContent = metricParts.length ? `${metricParts.join(" · ")} | ${summaryCount}` : summaryCount;

  const diffRows = [
    ...d.curated_diffs,
    ...d.eval_diffs,
    ...(elChkExtra.checked ? d.extra_diffs : []),
  ];
  const sameRows = [
    ...(d.curated_same || []),
    ...(d.eval_same || []),
    ...(elChkExtra.checked ? (d.extra_same || []) : []),
  ];
  const allRows = [
    ...diffRows.map((r) => ({ ...r, isDiff: true })),
    ...sameRows.map((r) => ({ ...r, isDiff: false })),
  ];

  if (allRows.length === 0) {
    const extraHint = !elChkExtra.checked && d.extra_diffs.length > 0
      ? ` (${d.extra_diffs.length} extra.* diff(s) hidden — check "Show extra.* fields")`
      : "";
    elDiffBody.innerHTML = `<div class="empty" style="padding:12px 4px">No parameter differences${extraHint}.</div>`;
  } else {
    const trs = allRows.map((r) => `
      <tr class="${r.isDiff ? "is-diff" : ""}">
        <td class="param-col"><span class="tag-group">${escapeHtml(r.group)}</span>${escapeHtml(r.param)}</td>
        <td class="val-col">${escapeHtml(r.a)}</td>
        <td class="val-col">${escapeHtml(r.b)}</td>
      </tr>
    `).join("");
    elDiffBody.innerHTML = `
      <table class="diff-table">
        <thead>
          <tr>
            <th>Parameter</th>
            <th>Run A (${escapeHtml(shortKey(d.config_key_a))})</th>
            <th>Run B (${escapeHtml(shortKey(d.config_key_b))})</th>
          </tr>
        </thead>
        <tbody>${trs}</tbody>
      </table>
    `;
  }

  elDrawer.classList.add("open");
}

function renderSingleInspect(data) {
  if (!data) return;
  cmp.lastInspect = data;
  const item = {
    row_id: data.row_id ?? null,
    config_key: data.config_key ? String(data.config_key) : "",
    eval_key: data.eval_key ? String(data.eval_key) : null,
    experiment_id: data.experiment_id ? String(data.experiment_id) : "",
    ndcg: data.metrics?.["nDCG@10"] ?? null,
    sparsity: data.metrics?.["sparsity"] ?? null,
    dataset: data.dataset ? String(data.dataset) : null,
  };
  elPillA.textContent = formatSlotLabel(item);
  elPillB.style.display = "none";
  elPillB.previousElementSibling.style.display = "none";

  const metricParts = [];
  if (item.ndcg != null) metricParts.push(`nDCG@10: ${fmtNum(item.ndcg)}`);
  if (item.sparsity != null) metricParts.push(`sparsity: ${fmtNum(item.sparsity)}`);
  elMetrics.innerHTML = "";
  if (metricParts.length) {
    const span = document.createElement("span");
    span.textContent = metricParts.join(" · ") + " ";
    elMetrics.appendChild(span);
  }
  const btnA = document.createElement("button");
  btnA.className = "cmp-btn";
  btnA.textContent = "Set as A";
  btnA.onclick = () => assignSlot("a", item);
  const btnB = document.createElement("button");
  btnB.className = "cmp-btn";
  btnB.textContent = "Set as B";
  btnB.style.marginLeft = "4px";
  btnB.onclick = () => assignSlot("b", item);
  elMetrics.appendChild(btnA);
  elMetrics.appendChild(btnB);

  const rows = [
    ...(data.params?.curated || []),
    ...(data.params?.eval || []),
    ...(data.params?.metrics || []),
    ...(elChkExtra.checked ? (data.params?.extra || []) : []),
  ];
  if (rows.length === 0) {
    elDiffBody.innerHTML = `<div class="empty" style="padding:12px 4px">No parameters available for this row.</div>`;
  } else {
    const trs = rows.map((r) => `
      <tr>
        <td class="param-col"><span class="tag-group">${escapeHtml(r.group)}</span>${escapeHtml(r.param)}</td>
        <td class="val-col" style="color:var(--fg)">${escapeHtml(r.val)}</td>
      </tr>
    `).join("");
    elDiffBody.innerHTML = `
      <table class="diff-table">
        <thead><tr><th>Parameter</th><th>Value</th></tr></thead>
        <tbody>${trs}</tbody>
      </table>
    `;
  }
  elDrawer.classList.add("open");
}

function assignSlot(slotName, item) {
  if (slotName === "a") cmp.slotA = item;
  else cmp.slotB = item;
  syncInputs();
  if (cmp.slotA && cmp.slotB) fetchDiff();
}

async function handlePerspectiveRowClick(row) {
  if (!row || typeof row !== "object") return;
  let targetSlot = cmp.armed;
  if (!targetSlot && cmp.lastShiftKey) {
    targetSlot = !cmp.slotA ? "a" : !cmp.slotB ? "b" : "b";
  }

  let ck = row.config_key;
  let resolved = row;
  if (!ck || !targetSlot) {
    const activeItem = document.querySelector(
      '#tables .active, #tables .selected, #tables [aria-selected="true"]'
    );
    const tableName = activeItem ? activeItem.textContent.trim() : "results_compact";
    try {
      const resp = await fetch("api/resolve_row", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ table: tableName, row }),
      });
      const data = await resp.json();
      if (resp.ok) {
        resolved = data;
        ck = resolved.config_key;
      } else {
        if (targetSlot) {
          setStatus(`Could not resolve dot (${tableName}): ${data.detail || resp.status}`);
        }
        return;
      }
    } catch (err) {
      console.warn("Failed to resolve clicked row", err);
      return;
    }
  }

  if (!targetSlot) {
    renderSingleInspect(resolved);
    return;
  }

  if (!ck) {
    setStatus("Could not resolve clicked dot/row (un-pivot or include row_id/config_key, or use the search box).");
    return;
  }

  const item = {
    row_id: resolved.row_id ?? row.row_id ?? null,
    config_key: String(ck),
    eval_key: resolved.eval_key ? String(resolved.eval_key) : null,
    experiment_id: resolved.experiment_id ? String(resolved.experiment_id) : "",
    ndcg: row["nDCG@10"] ?? row["BEIR13_Decontaminated__nDCG@10"] ?? null,
    sparsity: row["sparsity"] ?? row["BEIR13_Decontaminated__sparsity"] ?? null,
    dataset: resolved.dataset ? String(resolved.dataset) : null,
  };

  // Guard against double-fired perspective-click events overwriting B with A
  if (
    !cmp.armed &&
    targetSlot === "b" &&
    cmp.slotA &&
    item.row_id != null &&
    cmp.slotA.row_id === item.row_id
  ) {
    return;
  }

  assignSlot(targetSlot, item);
  if (cmp.armed === "a" && !cmp.slotB) {
    cmp.armed = null;
    setArmed("b");
  } else {
    cmp.armed = null;
    elArmA.classList.remove("armed-a");
    elArmB.classList.remove("armed-b");
    setStatus("");
  }
}

function resolveManualInput(rawVal) {
  const val = (rawVal || "").trim();
  if (!val) return null;
  if (cmp.byInputText.has(val)) return cmp.byInputText.get(val);
  // Extract key from "experiment (abc123...)" or bare prefix
  const m = val.match(/\(([0-9a-fA-F:._/-]+)\)$/);
  const key = m ? m[1] : val;
  const hit = cmp.configs.find(
    (c) => c.config_key === key || c.config_key.startsWith(key)
  );
  if (hit) return hit;
  return { config_key: key, eval_key: null, experiment_id: "" };
}

elArmA.onclick = () => setArmed("a");
elArmB.onclick = () => setArmed("b");
elSwap.onclick = () => {
  const tmp = cmp.slotA;
  cmp.slotA = cmp.slotB;
  cmp.slotB = tmp;
  syncInputs();
  if (cmp.slotA && cmp.slotB) fetchDiff();
};
elClear.onclick = () => {
  cmp.slotA = null;
  cmp.slotB = null;
  cmp.lastDiff = null;
  cmp.armed = null;
  elArmA.classList.remove("armed-a");
  elArmB.classList.remove("armed-b");
  syncInputs();
  setStatus("");
  elDrawer.classList.remove("open");
};
elCloseDrawer.onclick = () => elDrawer.classList.remove("open");
elChkExtra.onchange = () => {
  if (cmp.lastInspect) renderSingleInspect(cmp.lastInspect);
  else renderDiff();
};

elInputA.onchange = () => {
  const item = resolveManualInput(elInputA.value);
  if (item) assignSlot("a", item);
};
elInputB.onchange = () => {
  const item = resolveManualInput(elInputB.value);
  if (item) assignSlot("b", item);
};

// Attach perspective-click listener whenever app.js mounts a new <perspective-viewer>
function attachViewerListeners() {
  const viewerHost = document.getElementById("viewer");
  if (!viewerHost) return;
  const bind = (el) => {
    if (!el || el.dataset.cmpBound) return;
    el.dataset.cmpBound = "1";
    el.addEventListener("perspective-click", (ev) => {
      if (ev && ev.detail && ev.detail.row) {
        handlePerspectiveRowClick(ev.detail.row);
      }
    });
  };
  viewerHost.querySelectorAll("perspective-viewer").forEach(bind);
  const obs = new MutationObserver(() => {
    viewerHost.querySelectorAll("perspective-viewer").forEach(bind);
  });
  obs.observe(viewerHost, { childList: true, subtree: true });
}

async function loadConfigs() {
  try {
    const resp = await fetch("api/configs");
    if (!resp.ok) return;
    const data = await resp.json();
    cmp.configs = data.configs || [];
    cmp.byInputText.clear();
    elOptions.replaceChildren(
      ...cmp.configs.map((c) => {
        const opt = document.createElement("option");
        opt.value = c.label;
        cmp.byInputText.set(c.label, c);
        return opt;
      })
    );
  } catch (e) {
    console.warn("Could not load configs for compare dropdown", e);
  }
}

const elBtnSaveView = document.getElementById("btn-save-view");
const elViewSelect = document.getElementById("view-select");

async function loadSavedViews() {
  if (!elViewSelect) return;
  try {
    const resp = await fetch("api/views");
    if (!resp.ok) return;
    const data = await resp.json();
    const views = data.views || [];
    const prev = elViewSelect.value;
    elViewSelect.replaceChildren(new Option("Load view…", ""));
    for (const v of views) {
      elViewSelect.appendChild(new Option(v, v));
    }
    if (views.includes(prev)) elViewSelect.value = prev;
  } catch (e) {
    console.warn("Could not load saved views", e);
  }
}

if (elViewSelect) {
  elViewSelect.onchange = async () => {
    const name = elViewSelect.value;
    if (!name) return;
    const viewer = document.querySelector("#viewer perspective-viewer");
    if (!viewer || typeof viewer.restore !== "function") {
      setStatus("Select a table first before loading a view.");
      return;
    }
    try {
      const resp = await fetch(`api/views/${encodeURIComponent(name)}`);
      const config = await resp.json();
      if (!resp.ok) {
        setStatus(config.detail || "Failed to load view");
        return;
      }
      await viewer.restore(config);
      setStatus(`Loaded view: ${name}`);
    } catch (err) {
      setStatus(`Load view error: ${err}`);
    }
  };
}

if (elBtnSaveView) {
  elBtnSaveView.onclick = async () => {
    const viewer = document.querySelector("#viewer perspective-viewer");
    if (!viewer || typeof viewer.save !== "function") {
      setStatus("No active Perspective viewer to save.");
      return;
    }
    const activeItem = document.querySelector("#tables .active");
    const defaultName = activeItem ? activeItem.textContent.trim() : "results_compact";
    const name = window.prompt("Save view as (filename in views/):", defaultName);
    if (!name) return;
    try {
      const config = await viewer.save();
      const resp = await fetch("api/save_view", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, config }),
      });
      const payload = await resp.json();
      if (!resp.ok) {
        setStatus(payload.detail || "Save view failed");
        return;
      }
      setStatus(`Saved view: ${payload.path}`);
      await loadSavedViews();
    } catch (err) {
      setStatus(`Save view error: ${err}`);
    }
  };
}

function setupTableFolding() {
  const tablesEl = document.getElementById("tables");
  if (!tablesEl) return;
  let folding = false;
  const foldXp = () => {
    if (folding) return;
    const xpItems = Array.from(tablesEl.children).filter(
      (el) => !el.classList.contains("xp-folder") && el.textContent.trim().startsWith("xp/")
    );
    if (xpItems.length === 0) return;
    folding = true;
    try {
      let folder = tablesEl.querySelector("details.xp-folder");
      const wasOpen = folder ? folder.open : false;
      if (!folder) {
        folder = document.createElement("details");
        folder.className = "xp-folder";
        folder.open = wasOpen;
        const summary = document.createElement("summary");
        summary.style.cssText = "cursor:pointer;padding:6px 8px;font-weight:600;color:var(--muted);user-select:none;";
        folder.appendChild(summary);
        tablesEl.appendChild(folder);
      }
      for (const item of xpItems) {
        folder.appendChild(item);
      }
      const count = folder.querySelectorAll(":scope > :not(summary)").length;
      folder.querySelector("summary").textContent = `xp/ (${count})`;
    } finally {
      folding = false;
    }
  };
  foldXp();
  new MutationObserver(foldXp).observe(tablesEl, { childList: true });
}

loadSavedViews();
setupTableFolding();
attachViewerListeners();
loadConfigs();
"""


def _load_config_summaries(tables_root: Path) -> list[dict[str, Any]]:
    """Build searchable summary entries for the Compare bar dropdown from results_wide.parquet."""
    wide_path = tables_root / "data" / PARQUET_WIDE
    if not wide_path.is_file():
        return []
    df = pd.read_parquet(wide_path)
    if df.empty or "config_key" not in df.columns:
        return []

    ndcg_col = next(
        (
            c
            for c in (
                "BEIR13_Decontaminated__nDCG@10",
                "BEIR13__nDCG@10",
                "mean__nDCG@10",
            )
            if c in df.columns
        ),
        None,
    )
    sp_col = next(
        (
            c
            for c in ("BEIR13_Decontaminated__sparsity", "mean__sparsity")
            if c in df.columns
        ),
        None,
    )
    if ndcg_col is not None:
        df = df.sort_values(ndcg_col, ascending=False, na_position="last")

    configs: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        ck = str(row["config_key"])
        ek = str(row["eval_key"]) if pd.notna(row.get("eval_key")) else None
        exp = str(row["experiment_id"]) if pd.notna(row.get("experiment_id")) else ""
        ndcg = float(row[ndcg_col]) if ndcg_col and pd.notna(row[ndcg_col]) else None
        sp = float(row[sp_col]) if sp_col and pd.notna(row[sp_col]) else None

        parts = [exp] if exp else []
        if ndcg is not None:
            parts.append(f"nDCG={ndcg:.4f}")
        if sp is not None:
            parts.append(f"sp={sp:.2f}")
        if pd.notna(row.get("plaid_nbits")):
            parts.append(f"plaid={int(row['plaid_nbits'])}b")
        label = f"{' | '.join(parts)} ({ck[:12]})"
        configs.append(
            {
                "config_key": ck,
                "eval_key": ek,
                "experiment_id": exp,
                "ndcg": ndcg,
                "sparsity": sp,
                "label": label,
            }
        )
    return configs


def discover_sqlite_dbs(
    tables_root: Path, explicit_dbs: Sequence[Path] | None = None
) -> list[Path]:
    """Locate ``experiments.sqlite`` files associated with ``tables_root``."""
    if explicit_dbs:
        return [Path(p).resolve() for p in explicit_dbs if Path(p).is_file()]
    parent = Path(tables_root).resolve().parent
    found = sorted(parent.glob(f"*/{DB_FILENAME}"))
    direct = parent / DB_FILENAME
    if direct.is_file() and direct not in found:
        found.append(direct)
    return found


def create_results_app(
    tables_root: Path,
    db_paths: Sequence[Path] | None = None,
    poll_interval: float = 2.0,
):
    """Create the enhanced FastAPI app wrapping ``xpm_mlboard.tables.server.create_app``."""
    from fastapi import HTTPException
    from fastapi.responses import HTMLResponse, JSONResponse, Response
    from xpm_mlboard.tables.server import TablesApp, create_app

    tables_root = Path(tables_root).resolve()
    tables_app = TablesApp(tables_root, poll_interval=poll_interval)
    app = create_app(tables_app)

    # Replace the root `/` HTML handler with our Compare-enabled page
    app.router.routes = [
        r for r in app.router.routes if getattr(r, "path", None) != "/"
    ]

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return HTMLResponse(INDEX_HTML)

    @app.get("/static/compare.js")
    async def compare_js():
        return Response(COMPARE_JS, media_type="text/javascript")

    @app.get("/api/configs")
    async def list_configs():
        return JSONResponse({"configs": _load_config_summaries(tables_root)})

    @app.get("/api/diff")
    async def api_diff(
        a: str,
        b: str,
        eval_a: str | None = None,
        eval_b: str | None = None,
    ):
        dbs = discover_sqlite_dbs(tables_root, db_paths)
        if not dbs:
            raise HTTPException(
                status_code=404,
                detail=f"No {DB_FILENAME} found near {tables_root}",
            )
        try:
            result = diff_run_pair(dbs, a, b, eval_key_a=eval_a, eval_key_b=eval_b)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        return JSONResponse(result)

    @app.post("/api/resolve_row")
    async def api_resolve_row(payload: dict):
        import json
        import numpy as np
        import pandas as pd

        table_name = str(payload.get("table", "")).strip()
        row = payload.get("row") or {}
        if not table_name or not isinstance(row, dict):
            raise HTTPException(status_code=400, detail="Missing 'table' or 'row'")

        pq_path = None
        entries_dir = tables_root / "entries"
        if entries_dir.is_dir():
            best_len = -1
            for entry_file in entries_dir.glob("*.json"):
                entry = json.loads(entry_file.read_text(encoding="utf-8"))
                ename = str(entry.get("name", ""))
                if ename and (table_name == ename or table_name.startswith(ename)):
                    if len(ename) > best_len:
                        best_len = len(ename)
                        pq_path = Path(entry["path"])
        if pq_path is None or not pq_path.is_file():
            raise HTTPException(
                status_code=404, detail=f"Table {table_name!r} not found"
            )

        df = pd.read_parquet(pq_path)
        if "row_id" in row and row["row_id"] is not None and "row_id" in df.columns:
            match = df[df["row_id"] == int(row["row_id"])]
        else:
            mask = pd.Series(True, index=df.index)
            matched_cols = 0
            for col, val in row.items():
                if val is None:
                    continue
                target_col = col
                if target_col not in df.columns and "|" in target_col:
                    _, base_col = target_col.rsplit("|", 1)
                    if base_col in df.columns:
                        target_col = base_col
                if target_col not in df.columns:
                    continue
                matched_cols += 1
                if isinstance(val, (int, float)) and pd.api.types.is_numeric_dtype(
                    df[target_col]
                ):
                    mask &= np.isclose(
                        df[target_col].astype(float),
                        float(val),
                        rtol=1e-5,
                        atol=1e-6,
                        equal_nan=False,
                    )
                else:
                    mask &= df[target_col].astype(str) == str(val)
            if matched_cols == 0:
                raise HTTPException(
                    status_code=400,
                    detail=f"Clicked dot has no matchable columns (got {list(row.keys())})",
                )
            match = df[mask]

        if match.empty:
            raise HTTPException(status_code=404, detail="No matching row found")
        rec = match.iloc[0]
        from results_db import CURATED_PARAM_COLUMNS, WIDE_PIVOT_METRICS

        def _py_val(v):
            if v is None:
                return None
            if pd.api.types.is_scalar(v) and pd.isna(v):
                return None
            if hasattr(v, "item"):
                return v.item()
            if isinstance(v, (pd.Timestamp,)):
                return v.isoformat()
            return v

        metrics_dict = {}
        metrics_list = []
        eval_list = []
        curated_list = []
        extra_list = []
        eval_keys = {
            "dataset",
            "eval_key",
            "seed",
            "n_seeds",
            "first_stage",
            "checkpoint",
            "experiment_id",
            "learner_id",
        }
        for col in rec.index:
            val = _py_val(rec[col])
            if val is None or col in ("row_id", "config_key", "extra_params_json"):
                continue
            if col in WIDE_PIVOT_METRICS or any(
                col == f"{m}_std" or col.endswith(f"__{m}") for m in WIDE_PIVOT_METRICS
            ):
                metrics_dict[col] = val
                metrics_list.append({"group": "metric", "param": col, "val": val})
            elif col in eval_keys:
                eval_list.append({"group": "eval", "param": col, "val": val})
            elif col in CURATED_PARAM_COLUMNS:
                curated_list.append({"group": "curated", "param": col, "val": val})
            elif col.startswith("extra."):
                extra_list.append({"group": "extra", "param": col, "val": val})

        if "extra_params_json" in rec and pd.notna(rec["extra_params_json"]):
            try:
                ep = json.loads(str(rec["extra_params_json"]))
                if isinstance(ep, dict):
                    for k, v in sorted(ep.items()):
                        if v is not None:
                            extra_list.append(
                                {"group": "extra", "param": f"extra.{k}", "val": v}
                            )
            except Exception:
                pass

        return JSONResponse(
            {
                "row_id": int(rec["row_id"])
                if "row_id" in rec and pd.notna(rec["row_id"])
                else None,
                "config_key": str(rec["config_key"])
                if "config_key" in rec and pd.notna(rec["config_key"])
                else None,
                "eval_key": str(rec["eval_key"])
                if "eval_key" in rec and pd.notna(rec["eval_key"])
                else None,
                "experiment_id": str(rec["experiment_id"])
                if "experiment_id" in rec and pd.notna(rec["experiment_id"])
                else "",
                "dataset": str(rec["dataset"])
                if "dataset" in rec and pd.notna(rec["dataset"])
                else None,
                "metrics": metrics_dict,
                "params": {
                    "metrics": metrics_list,
                    "eval": eval_list,
                    "curated": curated_list,
                    "extra": extra_list,
                },
            }
        )

    @app.get("/api/views")
    async def api_list_views():
        views_dir = tables_root / "views"
        if not views_dir.is_dir():
            return JSONResponse({"views": []})
        names = sorted(p.stem for p in views_dir.glob("*.json"))
        return JSONResponse({"views": names})

    @app.get("/api/views/{name}")
    async def api_get_view(name: str):
        import json
        import re

        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._")
        view_path = tables_root / "views" / f"{safe_name}.json"
        if not view_path.is_file():
            raise HTTPException(status_code=404, detail=f"View {name!r} not found")
        return JSONResponse(json.loads(view_path.read_text(encoding="utf-8")))

    @app.post("/api/save_view")
    async def api_save_view(payload: dict):
        import json
        import re

        raw_name = str(payload.get("name", "")).strip()
        config = payload.get("config")
        if not raw_name or config is None:
            raise HTTPException(status_code=400, detail="Missing 'name' or 'config'")
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_name).strip("._")
        if not safe_name:
            raise HTTPException(status_code=400, detail="Invalid view name")
        views_dir = tables_root / "views"
        views_dir.mkdir(parents=True, exist_ok=True)
        out_path = views_dir / f"{safe_name}.json"
        out_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        return JSONResponse({"ok": True, "path": str(out_path)})

    return app, tables_app


def serve_results_ui(
    tables_root: Path,
    *,
    db_paths: Sequence[Path] | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    poll_interval: float = 2.0,
) -> None:
    """Launch the enhanced Perspective + Compare-2-Rows web UI."""
    import uvicorn
    from xpm_mlboard.tables import READY_MESSAGE

    app, _ = create_results_app(
        tables_root, db_paths=db_paths, poll_interval=poll_interval
    )

    sock = socket.create_server((host, port))
    actual_port = sock.getsockname()[1]
    print(
        f"{READY_MESSAGE} http://{host}:{actual_port}/",
        file=sys.stderr,
        flush=True,
    )
    config = uvicorn.Config(app, log_level="warning", ws_max_size=2**30)
    uvicorn.Server(config).run(sockets=[sock])
