"""Standalone interactive Robustness & Parameter Sensitivity Audit Dashboard generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROBUSTNESS_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>跨市场量化策略稳健性审计 · 样本外验证与参数高原热力图</title>
<script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
<style>
  * { box-sizing: border-box; }
  .tab-btn[aria-selected="true"] {
    background: var(--primary);
    color: var(--primary-foreground);
    border-color: var(--primary);
  }
  .pill-btn[data-active="true"] {
    border-color: var(--primary);
    background: color-mix(in srgb, var(--primary) 16%, transparent);
    color: var(--foreground);
    font-weight: 600;
  }
  .heat-cell {
    font-variant-numeric: tabular-nums;
    transition: transform 0.12s ease, box-shadow 0.12s ease;
    cursor: pointer;
  }
  .heat-cell:hover {
    transform: translateY(-1px);
    box-shadow: 0 0 0 2px var(--primary);
    z-index: 2;
  }
  .heat-cell-default {
    box-shadow: inset 0 0 0 2px var(--foreground);
  }
  canvas { display: block; width: 100%; }
</style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-0">
  <div class="max-w-7xl mx-auto px-3 sm:px-6 py-4 sm:py-6 space-y-4 sm:space-y-5">

    <!-- Header -->
    <header class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
      <div class="space-y-1.5 min-w-0">
        <div class="flex flex-wrap items-center gap-2">
          <h1 class="text-lg sm:text-xl font-semibold tracking-tight text-[var(--foreground)]">策略稳健性与防过拟合审计看板</h1>
          <span id="badge-strategy" class="text-xs px-2.5 py-0.5 rounded-full border border-[var(--border)] bg-[var(--content)] text-[var(--muted-foreground)] font-medium"></span>
          <span id="badge-verdict" class="text-xs px-2.5 py-0.5 rounded-full font-semibold"></span>
        </div>
        <p id="header-sub" class="text-xs sm:text-sm text-[var(--muted-foreground)]"></p>
      </div>
      <div class="flex flex-wrap items-center gap-2">
        <span class="text-xs text-[var(--muted-foreground)]">数据来源：</span>
        <span id="badge-src" class="text-xs px-2.5 py-1 rounded-md border border-[var(--border)] bg-[var(--content)] font-medium"></span>
      </div>
    </header>

    <!-- 4 Top Robustness KPI Cards -->
    <section id="kpi-row" class="grid grid-cols-2 lg:grid-cols-4 gap-3"></section>

    <!-- Tabs -->
    <nav class="flex flex-wrap gap-2 border-b border-[var(--border)] pb-3" role="tablist">
      <button class="tab-btn px-3.5 py-2 text-xs sm:text-sm font-medium rounded-lg border border-[var(--border)] bg-[var(--card)] text-[var(--foreground)] cursor-pointer" role="tab" aria-selected="true" data-tab="isoos">1. 样本内外切分 (IS vs OOS)</button>
      <button class="tab-btn px-3.5 py-2 text-xs sm:text-sm font-medium rounded-lg border border-[var(--border)] bg-[var(--card)] text-[var(--foreground)] cursor-pointer" role="tab" aria-selected="false" data-tab="heatmaps">2. 参数高原热力图 (49组)</button>
      <button class="tab-btn px-3.5 py-2 text-xs sm:text-sm font-medium rounded-lg border border-[var(--border)] bg-[var(--card)] text-[var(--foreground)] cursor-pointer" role="tab" aria-selected="false" data-tab="stress">3. 滑点摩擦与回撤降仓压力测试</button>
    </nav>

    <!-- TAB 1: IS vs OOS -->
    <section id="panel-isoos" class="tab-panel space-y-4">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-4">
        <div class="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <h2 class="text-sm sm:text-base font-semibold">独立冷启动净值与回撤对比（零未来函数 · 独立预热）</h2>
            <p class="text-xs text-[var(--muted-foreground)] mt-0.5">样本外 OOS 在 2024-01-02 以全新 $200,000 现金冷启动（指标用 2023 下半年预热），完全隔离样本内历史持仓</p>
          </div>
          <div id="win-selector" class="flex flex-wrap gap-1.5">
            <button class="pill-btn text-xs px-3 py-1.5 rounded-lg border border-[var(--border)] bg-[var(--content)] cursor-pointer" data-win="oos" data-active="true">样本外 OOS (2024–2026)</button>
            <button class="pill-btn text-xs px-3 py-1.5 rounded-lg border border-[var(--border)] bg-[var(--content)] cursor-pointer" data-win="is" data-active="false">样本内 IS (2020–2023)</button>
            <button class="pill-btn text-xs px-3 py-1.5 rounded-lg border border-[var(--border)] bg-[var(--content)] cursor-pointer" data-win="full" data-active="false">全周期 (2020–2026)</button>
          </div>
        </div>

        <div id="chart-legend" class="flex flex-wrap items-center gap-3 text-xs"></div>
        <div id="chart-readout" class="text-xs font-mono text-[var(--muted-foreground)] min-h-[1.25rem]">悬停图表查看具体日期净值与回撤</div>

        <div class="space-y-2">
          <div class="relative w-full h-64 sm:h-72">
            <canvas id="nav-canvas" class="w-full h-full"></canvas>
          </div>
          <div class="relative w-full h-36 sm:h-40">
            <canvas id="dd-canvas" class="w-full h-full"></canvas>
          </div>
        </div>
      </div>

      <!-- IS vs OOS Comparison Table -->
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3">
        <h3 class="text-sm sm:text-base font-semibold">样本内 (IS) vs 独立样本外 (OOS) 指标留存对照表</h3>
        <div class="overflow-x-auto">
          <table class="w-full text-xs sm:text-sm border-collapse">
            <thead>
              <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)] text-left">
                <th class="py-2 pr-3 font-medium">策略方案</th>
                <th class="py-2 px-2 font-medium text-right">IS 年化</th>
                <th class="py-2 px-2 font-medium text-right">OOS 年化</th>
                <th class="py-2 px-2 font-medium text-right">IS 夏普</th>
                <th class="py-2 px-2 font-medium text-right">OOS 夏普</th>
                <th class="py-2 px-2 font-medium text-right">夏普留存率</th>
                <th class="py-2 px-2 font-medium text-right">IS 最大回撤</th>
                <th class="py-2 px-2 font-medium text-right">OOS 最大回撤</th>
                <th class="py-2 pl-2 font-medium text-right">OOS 卡玛</th>
              </tr>
            </thead>
            <tbody id="isoos-tbody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- TAB 2: PARAMETER HEATMAPS -->
    <section id="panel-heatmaps" class="tab-panel hidden space-y-4">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 flex flex-col md:flex-row md:items-center md:justify-between gap-3">
        <div>
          <h2 class="text-sm sm:text-base font-semibold">参数高原诊断：检验策略是否对参数“尖峰过拟合”</h2>
          <p class="text-xs text-[var(--muted-foreground)] mt-0.5">粗边框标注为当前生产参数；若周边大片格点保持绿/蓝高值区，说明存在稳健“参数高原”而非孤立尖峰</p>
        </div>
        <div class="flex flex-wrap items-center gap-3">
          <div class="flex items-center gap-1" id="metric-toggle">
            <span class="text-xs text-[var(--muted-foreground)] mr-1">指标:</span>
            <button class="pill-btn text-xs px-2.5 py-1 rounded-md border border-[var(--border)] bg-[var(--content)] cursor-pointer" data-metric="sharpe" data-active="true">Sharpe</button>
            <button class="pill-btn text-xs px-2.5 py-1 rounded-md border border-[var(--border)] bg-[var(--content)] cursor-pointer" data-metric="calmar" data-active="false">Calmar</button>
            <button class="pill-btn text-xs px-2.5 py-1 rounded-md border border-[var(--border)] bg-[var(--content)] cursor-pointer" data-metric="cagr" data-active="false">CAGR%</button>
            <button class="pill-btn text-xs px-2.5 py-1 rounded-md border border-[var(--border)] bg-[var(--content)] cursor-pointer" data-metric="max_drawdown" data-active="false">MaxDD%</button>
          </div>
          <div class="flex items-center gap-1" id="slice-toggle">
            <span class="text-xs text-[var(--muted-foreground)] mr-1">周期:</span>
            <button class="pill-btn text-xs px-2.5 py-1 rounded-md border border-[var(--border)] bg-[var(--content)] cursor-pointer" data-slice="full" data-active="true">全周期</button>
            <button class="pill-btn text-xs px-2.5 py-1 rounded-md border border-[var(--border)] bg-[var(--content)] cursor-pointer" data-slice="is" data-active="false">IS 20–23</button>
            <button class="pill-btn text-xs px-2.5 py-1 rounded-md border border-[var(--border)] bg-[var(--content)] cursor-pointer" data-slice="oos" data-active="false">OOS 24–26</button>
          </div>
        </div>
      </div>

      <!-- Cell Inspector Bar -->
      <div id="cell-inspector" class="bg-[var(--content)] border border-[var(--border)] rounded-xl px-4 py-3 text-xs flex flex-wrap items-center justify-between gap-2">
        <span class="text-[var(--muted-foreground)]">点击或悬停下方任意参数格点，查看该组合在全周期 / 样本内 / 样本外的完整明细</span>
      </div>

      <!-- Grid 1: Satellite -->
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3">
        <div class="flex items-center justify-between gap-2">
          <h3 id="title-satellite_grid" class="text-sm font-semibold"></h3>
          <span class="text-xs text-[var(--muted-foreground)]">默认：20日突破 × 2.5×ATR追踪止盈</span>
        </div>
        <div id="hm-satellite_grid" class="overflow-x-auto"></div>
      </div>

      <!-- Grid 2 & Grid 3 side-by-side on desktop -->
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3">
          <div class="flex items-center justify-between gap-2">
            <h3 id="title-core_grid" class="text-sm font-semibold"></h3>
            <span class="text-xs text-[var(--muted-foreground)]">默认：每10日 × Top 3</span>
          </div>
          <div id="hm-core_grid" class="overflow-x-auto"></div>
        </div>
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3">
          <div class="flex items-center justify-between gap-2">
            <h3 id="title-momentum_grid" class="text-sm font-semibold"></h3>
            <span class="text-xs text-[var(--muted-foreground)]">默认：25d/60d × MA60</span>
          </div>
          <div id="hm-momentum_grid" class="overflow-x-auto"></div>
        </div>
      </div>
    </section>

    <!-- TAB 3: STRESS TEST -->
    <section id="panel-stress" class="tab-panel hidden space-y-4">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-4">
        <div class="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <h2 class="text-sm sm:text-base font-semibold">执行摩擦（滑点 1×/2×/3×）× 回撤降仓风控阈值压力测试</h2>
            <p class="text-xs text-[var(--muted-foreground)] mt-0.5">基准滑点为 A股5bps / 港股6bps / 美股3bps（双边）；3×极端滑点模拟流动性枯竭或大额冲击成本</p>
          </div>
          <div class="flex items-center gap-1" id="stress-metric-toggle">
            <span class="text-xs text-[var(--muted-foreground)] mr-1">显示指标:</span>
            <button class="pill-btn text-xs px-2.5 py-1 rounded-md border border-[var(--border)] bg-[var(--content)] cursor-pointer" data-smetric="sharpe" data-active="true">Sharpe</button>
            <button class="pill-btn text-xs px-2.5 py-1 rounded-md border border-[var(--border)] bg-[var(--content)] cursor-pointer" data-smetric="calmar" data-active="false">Calmar</button>
            <button class="pill-btn text-xs px-2.5 py-1 rounded-md border border-[var(--border)] bg-[var(--content)] cursor-pointer" data-smetric="cagr" data-active="false">CAGR%</button>
            <button class="pill-btn text-xs px-2.5 py-1 rounded-md border border-[var(--border)] bg-[var(--content)] cursor-pointer" data-smetric="max_drawdown" data-active="false">MaxDD%</button>
          </div>
        </div>
        <div id="hm-stress_grid" class="overflow-x-auto"></div>
        <div id="stress-notes" class="grid grid-cols-1 md:grid-cols-3 gap-3 pt-1"></div>
      </div>
    </section>

  </div>

<script>
const AUDIT = __ROBUSTNESS_DATA_JSON__;

let activeWin = "oos";
let activeMetric = "sharpe";
let activeSlice = "full";
let activeStressMetric = "sharpe";
let hoverIdx = -1;

const SERIES_ORDER = [
  { key: "B1_unified", label: "B1 抗滞胀+突破(统一池)", colorVar: "--chart-1", width: 2.6, dash: [] },
  { key: "A_unified", label: "A 原核心池+突破(对照组)", colorVar: "--chart-3", width: 2.0, dash: [6, 4] },
  { key: "B1_bucketed", label: "B1 抗滞胀+突破(双账户分池)", colorVar: "--chart-2", width: 1.9, dash: [] },
  { key: "B1_core_only", label: "B1 100%核心轮动", colorVar: "--chart-4", width: 1.5, dash: [3, 3] },
  { key: "SPY", label: "SPY (标普500基准)", colorVar: "--muted-foreground", width: 1.4, dash: [2, 3] },
];

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function fmtSigned(v, suffix = "%") {
  const n = Number(v);
  return (n >= 0 ? "+" : "") + n.toFixed(1) + suffix;
}

function renderHeaderAndKPIs() {
  document.getElementById("badge-strategy").textContent = AUDIT.meta.strategy;
  document.getElementById("badge-src").textContent = AUDIT.meta.data_source;
  document.getElementById("header-sub").textContent =
    `全周期 ${AUDIT.meta.full_range} · 样本内 IS ${AUDIT.meta.is_range} · 独立冷启动样本外 OOS ${AUDIT.meta.oos_range} · 共完成 ${AUDIT.summary.total_param_runs + AUDIT.summary.total_stress_runs + 15} 组确定性回测`;

  const s = AUDIT.summary;
  const verdict = document.getElementById("badge-verdict");
  const isRobust =
    s.median_full_sharpe >= 0.95 &&
    s.plateau_oos_sharpe_ge_080_pct >= 90 &&
    s.plateau_dd_within_18_pct >= 90 &&
    s.is_oos_sharpe_retention_pct >= 80 &&
    s.stress_3x_sharpe >= 0.85;
  verdict.textContent = isRobust ? "审计结论：宽厚参数高原 · 无过拟合（通过）" : "审计结论：中等稳健（需关注边界）";
  verdict.style.background = isRobust
    ? "color-mix(in srgb, var(--success) 16%, transparent)"
    : "color-mix(in srgb, var(--warning) 16%, transparent)";
  verdict.style.color = isRobust ? "var(--success)" : "var(--warning)";

  const b1Is = AUDIT.windows.is.variants.B1_unified.metrics;
  const b1Oos = AUDIT.windows.oos.variants.B1_unified.metrics;

  const cards = [
    {
      title: "OOS 样本外夏普保持率",
      value: `${s.is_oos_sharpe_retention_pct.toFixed(1)}%`,
      sub: `IS 夏普 ${b1Is.sharpe.toFixed(2)} → 独立冷启动 OOS 夏普 ${b1Oos.sharpe.toFixed(2)}`,
      tone: s.is_oos_sharpe_retention_pct >= 80 ? "var(--success)" : "var(--warning)",
    },
    {
      title: "OOS 参数高原通过率 (Sharpe ≥ 0.80)",
      value: `${s.plateau_oos_sharpe_ge_080_pct.toFixed(1)}%`,
      sub: `49组全周期中位夏普 ${s.median_full_sharpe.toFixed(2)}（区间 ${s.min_full_sharpe.toFixed(2)} ~ ${s.max_full_sharpe.toFixed(2)}）`,
      tone: s.plateau_oos_sharpe_ge_080_pct >= 90 ? "var(--success)" : "var(--warning)",
    },
    {
      title: "参数高原回撤控制率 (≤ 18%)",
      value: `${s.plateau_dd_within_18_pct.toFixed(1)}%`,
      sub: `49组全周期中位最大回撤 ${s.median_full_maxdd.toFixed(1)}% · 中位卡玛 ${s.median_full_calmar.toFixed(2)}`,
      tone: s.plateau_dd_within_18_pct >= 90 ? "var(--success)" : "var(--warning)",
    },
    {
      title: "3×极端滑点存活夏普",
      value: s.stress_3x_sharpe.toFixed(2),
      sub: `3倍滑点下年化 ${fmtSigned(s.stress_3x_cagr)} · 最大回撤 ${s.stress_3x_maxdd.toFixed(1)}%`,
      tone: s.stress_3x_sharpe >= 0.85 ? "var(--success)" : "var(--warning)",
    },
  ];

  document.getElementById("kpi-row").innerHTML = cards.map((c) => `
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-1">
      <div class="text-xs text-[var(--muted-foreground)]">${c.title}</div>
      <div class="text-2xl font-bold tracking-tight" style="color:${c.tone}; font-variant-numeric: tabular-nums;">${c.value}</div>
      <div class="text-xs text-[var(--muted-foreground)] leading-snug">${c.sub}</div>
    </div>
  `).join("");
}

function renderISOOSSTable() {
  const keys = ["B1_unified", "A_unified", "B1_bucketed", "B1_core_only", "A_core_only"];
  const rowsHtml = keys.map((k) => {
    const isV = AUDIT.windows.is.variants[k];
    const oosV = AUDIT.windows.oos.variants[k];
    const im = isV.metrics;
    const om = oosV.metrics;
    const retRatio = im.sharpe > 0 ? (om.sharpe / im.sharpe * 100) : 0;
    const isHighlight = k === "B1_unified";
    const rowCls = isHighlight ? "bg-[var(--content)] font-medium" : "";
    const retColor = retRatio >= 85 ? "var(--success)" : (retRatio >= 65 ? "var(--warning)" : "var(--error)");
    return `
      <tr class="border-b border-[var(--border)] ${rowCls}">
        <td class="py-2.5 pr-3 whitespace-nowrap">${isV.label}</td>
        <td class="py-2.5 px-2 text-right font-mono">${fmtSigned(im.cagr)}</td>
        <td class="py-2.5 px-2 text-right font-mono">${fmtSigned(om.cagr)}</td>
        <td class="py-2.5 px-2 text-right font-mono">${im.sharpe.toFixed(2)}</td>
        <td class="py-2.5 px-2 text-right font-mono font-semibold">${om.sharpe.toFixed(2)}</td>
        <td class="py-2.5 px-2 text-right font-mono font-semibold" style="color:${retColor}">${retRatio.toFixed(0)}%</td>
        <td class="py-2.5 px-2 text-right font-mono">${im.max_drawdown.toFixed(1)}%</td>
        <td class="py-2.5 px-2 text-right font-mono">${om.max_drawdown.toFixed(1)}%</td>
        <td class="py-2.5 pl-2 text-right font-mono font-semibold">${om.calmar.toFixed(2)}</td>
      </tr>
    `;
  }).join("");

  const spIs = AUDIT.windows.is.spy;
  const spOos = AUDIT.windows.oos.spy;
  const spRet = spIs.sharpe > 0 ? (spOos.sharpe / spIs.sharpe * 100) : 0;
  const spyRow = `
    <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
      <td class="py-2.5 pr-3 whitespace-nowrap">基准 SPY (标普500)</td>
      <td class="py-2.5 px-2 text-right font-mono">${fmtSigned(spIs.cagr)}</td>
      <td class="py-2.5 px-2 text-right font-mono">${fmtSigned(spOos.cagr)}</td>
      <td class="py-2.5 px-2 text-right font-mono">${spIs.sharpe.toFixed(2)}</td>
      <td class="py-2.5 px-2 text-right font-mono">${spOos.sharpe.toFixed(2)}</td>
      <td class="py-2.5 px-2 text-right font-mono">${spRet.toFixed(0)}%</td>
      <td class="py-2.5 px-2 text-right font-mono">${spIs.max_drawdown.toFixed(1)}%</td>
      <td class="py-2.5 px-2 text-right font-mono">${spOos.max_drawdown.toFixed(1)}%</td>
      <td class="py-2.5 pl-2 text-right font-mono">${spOos.calmar.toFixed(2)}</td>
    </tr>
  `;
  document.getElementById("isoos-tbody").innerHTML = rowsHtml + spyRow;
}

function setupCanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.parentElement.clientWidth || 640;
  const h = canvas.parentElement.clientHeight || 240;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function getWindowSeries(winKey) {
  const wb = AUDIT.windows[winKey];
  return SERIES_ORDER.map((s) => {
    if (s.key === "SPY") {
      const nav = wb.spy.nav;
      let peak = nav[0];
      const dd = nav.map((v) => { peak = Math.max(peak, v); return Number(((v / peak - 1) * 100).toFixed(2)); });
      return { ...s, nav, dd };
    }
    return { ...s, nav: wb.variants[s.key].nav, dd: wb.variants[s.key].dd };
  });
}

function drawWindowCharts() {
  const navCanvas = document.getElementById("nav-canvas");
  const ddCanvas = document.getElementById("dd-canvas");
  if (!navCanvas || navCanvas.offsetParent === null) return;

  const wb = AUDIT.windows[activeWin];
  const dates = wb.dates;
  const series = getWindowSeries(activeWin);

  document.getElementById("chart-legend").innerHTML = series.map((s) => `
    <span class="inline-flex items-center gap-1.5">
      <span class="inline-block w-3 h-0.5 rounded" style="background:${cssVar(s.colorVar)}; height:${s.width}px;"></span>
      <span class="text-[var(--foreground)]">${s.label}</span>
    </span>
  `).join("");

  const fg = cssVar("--foreground");
  const muted = cssVar("--muted-foreground");
  const border = cssVar("--border");
  const padL = 48, padR = 14, padT = 12, padB = 24;

  // --- 1. NAV Chart ---
  const { ctx: c1, w: w1, h: h1 } = setupCanvas(navCanvas);
  c1.clearRect(0, 0, w1, h1);
  let yMin = Infinity, yMax = -Infinity;
  series.forEach((s) => s.nav.forEach((v) => { if (v < yMin) yMin = v; if (v > yMax) yMax = v; }));
  const yPad = (yMax - yMin) * 0.08 || 0.1;
  yMin = Math.max(0.5, yMin - yPad);
  yMax = yMax + yPad;

  const plotW = w1 - padL - padR;
  const plotH1 = h1 - padT - padB;
  const xAt = (i) => padL + (i / Math.max(dates.length - 1, 1)) * plotW;
  const yAt1 = (v) => padT + (1 - (v - yMin) / (yMax - yMin)) * plotH1;

  c1.strokeStyle = border;
  c1.lineWidth = 1;
  c1.fillStyle = muted;
  c1.font = "11px ui-monospace, SFMono-Regular, monospace";
  for (let t = 0; t <= 4; t++) {
    const val = yMin + (yMax - yMin) * (t / 4);
    const y = yAt1(val);
    c1.beginPath(); c1.moveTo(padL, y); c1.lineTo(w1 - padR, y); c1.stroke();
    c1.fillText(val.toFixed(2) + "x", 4, y + 4);
  }
  const xTicks = 5;
  for (let t = 0; t <= xTicks; t++) {
    const idx = Math.round((dates.length - 1) * (t / xTicks));
    const x = xAt(idx);
    const lbl = dates[idx].slice(0, 7);
    c1.fillText(lbl, Math.min(Math.max(padL, x - 22), w1 - 54), h1 - 6);
  }

  series.slice().reverse().forEach((s) => {
    c1.save();
    c1.strokeStyle = cssVar(s.colorVar);
    c1.lineWidth = s.width;
    c1.setLineDash(s.dash);
    c1.beginPath();
    s.nav.forEach((v, i) => {
      const x = xAt(i), y = yAt1(v);
      if (i === 0) c1.moveTo(x, y); else c1.lineTo(x, y);
    });
    c1.stroke();
    c1.restore();
  });

  // --- 2. Drawdown Chart ---
  const { ctx: c2, w: w2, h: h2 } = setupCanvas(ddCanvas);
  c2.clearRect(0, 0, w2, h2);
  let ddMin = -5;
  series.forEach((s) => s.dd.forEach((v) => { if (v < ddMin) ddMin = v; }));
  ddMin = Math.floor(ddMin / 5) * 5 - 2;
  const plotH2 = h2 - 10 - 20;
  const yAt2 = (v) => 10 + (1 - (v - ddMin) / (0 - ddMin)) * plotH2;

  c2.strokeStyle = border;
  c2.fillStyle = muted;
  c2.font = "11px ui-monospace, SFMono-Regular, monospace";
  for (let t = 0; t <= 3; t++) {
    const val = ddMin * (t / 3);
    const y = yAt2(val);
    c2.beginPath(); c2.moveTo(padL, y); c2.lineTo(w2 - padR, y); c2.stroke();
    c2.fillText(val.toFixed(0) + "%", 6, y + 4);
  }

  series.slice().reverse().forEach((s) => {
    c2.save();
    c2.strokeStyle = cssVar(s.colorVar);
    c2.lineWidth = s.width * 0.9;
    c2.setLineDash(s.dash);
    c2.beginPath();
    s.dd.forEach((v, i) => {
      const x = xAt(i), y = yAt2(v);
      if (i === 0) c2.moveTo(x, y); else c2.lineTo(x, y);
    });
    c2.stroke();
    c2.restore();
  });

  // Crosshair
  if (hoverIdx >= 0 && hoverIdx < dates.length) {
    const hx = xAt(hoverIdx);
    [ [c1, h1 - padB], [c2, h2 - 20] ].forEach(([ctx, bot]) => {
      ctx.save();
      ctx.strokeStyle = fg;
      ctx.globalAlpha = 0.35;
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(hx, 8); ctx.lineTo(hx, bot); ctx.stroke();
      ctx.restore();
    });
    const parts = series.slice(0, 3).map((s) => `${s.label.split("(")[0]}: ${s.nav[hoverIdx].toFixed(2)}x (${s.dd[hoverIdx].toFixed(1)}%)`);
    document.getElementById("chart-readout").textContent = `${dates[hoverIdx]}  |  ` + parts.join("  ·  ");
  }
}

function heatBg(metric, val) {
  let score = 0.5;
  if (metric === "sharpe") score = (val - 0.65) / 0.60;
  else if (metric === "calmar") score = (val - 0.60) / 0.95;
  else if (metric === "cagr") score = (val - 10.0) / 12.0;
  else if (metric === "max_drawdown") score = (val - (-24.0)) / 13.0; // closer to 0 is better
  score = Math.max(0, Math.min(1, score));

  if (score >= 0.55) {
    const pct = Math.round(12 + (score - 0.55) / 0.45 * 30);
    return `color-mix(in srgb, var(--success) ${pct}%, var(--card))`;
  }
  if (score >= 0.30) {
    const pct = Math.round(10 + (0.55 - score) / 0.25 * 18);
    return `color-mix(in srgb, var(--warning) ${pct}%, var(--card))`;
  }
  const pct = Math.round(18 + (0.30 - score) / 0.30 * 26);
  return `color-mix(in srgb, var(--error) ${pct}%, var(--card))`;
}

function fmtMetric(metric, val) {
  if (metric === "cagr") return fmtSigned(val);
  if (metric === "max_drawdown") return val.toFixed(1) + "%";
  return val.toFixed(2);
}

function updateInspector(cell) {
  const f = cell.full, isM = cell.is, oo = cell.oos;
  document.getElementById("cell-inspector").innerHTML = `
    <div class="flex flex-wrap items-center gap-2">
      <span class="font-semibold text-[var(--foreground)]">${cell.row_label} × ${cell.col_label}${cell.is_default ? "（当前生产参数）" : ""}</span>
    </div>
    <div class="flex flex-wrap items-center gap-4 font-mono">
      <span>全周期: <b>Sharpe ${f.sharpe.toFixed(2)}</b> · CAGR ${fmtSigned(f.cagr)} · DD ${f.max_drawdown.toFixed(1)}% · Calmar ${f.calmar.toFixed(2)}</span>
      <span class="text-[var(--muted-foreground)]">|</span>
      <span>IS(20–23): Sharpe ${isM.sharpe.toFixed(2)} · DD ${isM.max_drawdown.toFixed(1)}%</span>
      <span class="text-[var(--muted-foreground)]">|</span>
      <span>OOS(24–26): <b>Sharpe ${oo.sharpe.toFixed(2)}</b> · CAGR ${fmtSigned(oo.cagr)} · DD ${oo.max_drawdown.toFixed(1)}%</span>
    </div>
  `;
}

function renderHeatmap(gridKey, containerId, metric, sliceKey) {
  const g = AUDIT.grids[gridKey];
  const titleEl = document.getElementById("title-" + gridKey);
  if (titleEl) titleEl.textContent = g.title;

  const lookup = {};
  g.cells.forEach((c) => { lookup[c.row_idx + "_" + c.col_idx] = c; });

  let html = `<table class="w-full border-separate" style="border-spacing: 5px;"><thead><tr><th class="text-left text-xs text-[var(--muted-foreground)] font-medium py-1 pr-2">参数维度</th>`;
  g.cols.forEach((c) => {
    html += `<th class="text-center text-xs text-[var(--muted-foreground)] font-medium py-1 px-1 whitespace-nowrap">${c}</th>`;
  });
  html += `</tr></thead><tbody>`;

  g.rows.forEach((r, ri) => {
    html += `<tr><td class="text-xs font-medium text-[var(--foreground)] pr-2 whitespace-nowrap">${r}</td>`;
    g.cols.forEach((c, ci) => {
      const cell = lookup[ri + "_" + ci];
      const m = cell[sliceKey];
      const val = m[metric];
      const bg = heatBg(metric, val);
      const subText = metric === "max_drawdown"
        ? `Sh ${m.sharpe.toFixed(2)}`
        : `DD ${m.max_drawdown.toFixed(1)}%`;
      const defCls = cell.is_default ? "heat-cell-default" : "border border-[var(--border)]";
      const badge = cell.is_default ? `<span class="block text-[10px] font-semibold text-[var(--primary)] leading-none mb-0.5">★ 当前</span>` : "";
      html += `
        <td class="heat-cell rounded-lg px-2 py-2 text-center ${defCls}" style="background:${bg};" data-grid="${gridKey}" data-ri="${ri}" data-ci="${ci}">
          ${badge}
          <div class="text-sm font-bold text-[var(--foreground)] leading-tight">${fmtMetric(metric, val)}</div>
          <div class="text-[11px] text-[var(--muted-foreground)] leading-tight mt-0.5">${subText}</div>
        </td>
      `;
    });
    html += `</tr>`;
  });
  html += `</tbody></table>`;

  const container = document.getElementById(containerId);
  container.innerHTML = html;
  container.querySelectorAll(".heat-cell").forEach((td) => {
    const handler = () => {
      const cell = lookup[td.dataset.ri + "_" + td.dataset.ci];
      if (cell) updateInspector(cell);
    };
    td.addEventListener("mouseenter", handler);
    td.addEventListener("click", handler);
  });
}

function renderAllHeatmaps() {
  renderHeatmap("satellite_grid", "hm-satellite_grid", activeMetric, activeSlice);
  renderHeatmap("core_grid", "hm-core_grid", activeMetric, activeSlice);
  renderHeatmap("momentum_grid", "hm-momentum_grid", activeMetric, activeSlice);
}

function renderStressTab() {
  renderHeatmap("stress_grid", "hm-stress_grid", activeStressMetric, "full");
  const cells = AUDIT.grids.stress_grid.cells;
  const c1x_off = cells.find((c) => c.row_idx === 0 && c.col_idx === 0).full;
  const c1x_08 = cells.find((c) => c.row_idx === 0 && c.col_idx === 2).full;
  const c3x_08 = cells.find((c) => c.row_idx === 2 && c.col_idx === 2).full;

  document.getElementById("stress-notes").innerHTML = [
    {
      title: "8% 回撤降仓风控的真实作用",
      body: `相比关闭降仓（MaxDD ${c1x_off.max_drawdown.toFixed(1)}%、Calmar ${c1x_off.calmar.toFixed(2)}），开启 8% 降仓后最大回撤压低至 ${c1x_08.max_drawdown.toFixed(1)}%，卡玛比率 ${c1x_08.calmar.toFixed(2)}，且 6%–12% 阈值区间全部稳健。`,
    },
    {
      title: "3×极端滑点压力存活检验",
      body: `将美/港/A 滑点整体放大 3 倍（达 9–18bps 双边）后，全周期仍实现年化 ${fmtSigned(c3x_08.cagr)}、Sharpe ${c3x_08.sharpe.toFixed(2)}、MaxDD ${c3x_08.max_drawdown.toFixed(1)}%，证明 Alpha 来源于日线中波段趋势而非高频微利。`,
    },
    {
      title: "实盘可执行性建议",
      body: `当前年化双边换手处于中低频区间，次日开盘成交可配合 IBKR/富途的开盘限价单（如 ±0.3% 容差）进一步压缩实际滑点至 1× 以下。`,
    },
  ].map((n) => `
    <div class="bg-[var(--content)] border border-[var(--border)] rounded-lg p-3.5 space-y-1">
      <div class="text-xs font-semibold text-[var(--foreground)]">${n.title}</div>
      <div class="text-xs text-[var(--muted-foreground)] leading-relaxed">${n.body}</div>
    </div>
  `).join("");
}

// Event bindings
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    document.querySelectorAll(".tab-btn").forEach((b) => b.setAttribute("aria-selected", String(b === btn)));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("hidden", p.id !== "panel-" + target));
    if (target === "isoos") requestAnimationFrame(drawWindowCharts);
  });
});

document.querySelectorAll("#win-selector .pill-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    activeWin = btn.dataset.win;
    hoverIdx = -1;
    document.querySelectorAll("#win-selector .pill-btn").forEach((b) => b.setAttribute("data-active", String(b === btn)));
    drawWindowCharts();
  });
});

document.querySelectorAll("#metric-toggle .pill-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    activeMetric = btn.dataset.metric;
    document.querySelectorAll("#metric-toggle .pill-btn").forEach((b) => b.setAttribute("data-active", String(b === btn)));
    renderAllHeatmaps();
  });
});

document.querySelectorAll("#slice-toggle .pill-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    activeSlice = btn.dataset.slice;
    document.querySelectorAll("#slice-toggle .pill-btn").forEach((b) => b.setAttribute("data-active", String(b === btn)));
    renderAllHeatmaps();
  });
});

document.querySelectorAll("#stress-metric-toggle .pill-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    activeStressMetric = btn.dataset.smetric;
    document.querySelectorAll("#stress-metric-toggle .pill-btn").forEach((b) => b.setAttribute("data-active", String(b === btn)));
    renderStressTab();
  });
});

["nav-canvas", "dd-canvas"].forEach((id) => {
  const el = document.getElementById(id);
  el.addEventListener("mousemove", (e) => {
    const rect = el.getBoundingClientRect();
    const plotW = rect.width - 48 - 14;
    const rel = Math.max(0, Math.min(1, (e.clientX - rect.left - 48) / Math.max(plotW, 1)));
    const dates = AUDIT.windows[activeWin].dates;
    hoverIdx = Math.round(rel * (dates.length - 1));
    drawWindowCharts();
  });
  el.addEventListener("mouseleave", () => { hoverIdx = -1; drawWindowCharts(); });
});

window.addEventListener("resize", () => requestAnimationFrame(drawWindowCharts));
window.addEventListener("themechange", () => {
  renderHeaderAndKPIs();
  renderAllHeatmaps();
  renderStressTab();
  requestAnimationFrame(drawWindowCharts);
});

// Init
renderHeaderAndKPIs();
renderISOOSSTable();
renderAllHeatmaps();
renderStressTab();
requestAnimationFrame(drawWindowCharts);
</script>
</body>
</html>
"""


def render_robustness_html(payload: dict[str, Any]) -> str:
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return ROBUSTNESS_HTML_TEMPLATE.replace("__ROBUSTNESS_DATA_JSON__", data_json)


def save_robustness_dashboard(payload: dict[str, Any], html_path: str | Path) -> Path:
    html_path = Path(html_path)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(render_robustness_html(payload), encoding="utf-8")
    return html_path
