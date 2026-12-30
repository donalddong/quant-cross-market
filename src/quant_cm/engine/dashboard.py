"""Export rich structured telemetry JSON and build the standalone interactive Quant System Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant_cm.config import StrategyConfig, UniverseConfig
from quant_cm.data.store import MarketDataset
from quant_cm.engine.backtester import BacktestResult, CrossMarketBacktester
from quant_cm.engine.metrics import PerformanceSummary, compute_metrics
from quant_cm.strategies.core_rotation import CoreRotationStrategy
from quant_cm.strategies.satellite_swing import SatelliteSwingStrategy


def _safe_float(val: Any, ndigits: int = 4, default: float | None = None) -> float | None:
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return default
    try:
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return default
        return round(f, ndigits)
    except Exception:
        return default


def _monthly_returns_matrix(equity: pd.Series) -> list[dict[str, Any]]:
    """Compute Year x Month percentage returns from daily equity series."""
    m_end = equity.resample("ME").last()
    m_ret = m_end.pct_change()
    # First month return vs initial equity
    if len(m_end) > 0:
        m_ret.iloc[0] = m_end.iloc[0] / equity.iloc[0] - 1.0

    by_year: dict[int, dict[int, float]] = {}
    for dt, val in m_ret.items():
        if pd.isna(val):
            continue
        by_year.setdefault(dt.year, {})[dt.month] = round(float(val) * 100.0, 2)

    rows = []
    for yr in sorted(by_year.keys()):
        months = [by_year[yr].get(m) for m in range(1, 13)]
        ytd_factor = 1.0
        for r in months:
            if r is not None:
                ytd_factor *= 1.0 + r / 100.0
        rows.append({"year": yr, "months": months, "ytd": round((ytd_factor - 1.0) * 100.0, 2)})
    return rows


def build_dashboard_payload(
    universe: UniverseConfig,
    base_cfg: StrategyConfig,
    dataset: MarketDataset,
    results: list[BacktestResult],
    summaries: list[PerformanceSummary],
    data_source_label: str = "合成验证数据 (Demo)",
) -> dict[str, Any]:
    """Assemble all telemetry needed by the standalone frontend dashboard."""
    last_date = dataset.dates[-1]

    # Keep ~260-310 crisp chart points (always preserving start & end) for instant Canvas rendering
    n_dates = len(dataset.dates)
    stride = max(1, n_dates // 260)
    idx_list = list(range(0, n_dates, stride))
    if idx_list[-1] != n_dates - 1:
        idx_list.append(n_dates - 1)
    sample_dates = [str(dataset.dates[i].date()) for i in idx_list]

    # Benchmarks normalized to 1.0
    benchmarks_payload: dict[str, list[float | None]] = {}
    for mkt, label in [("US", "SPY (美股)"), ("HK", "2800.HK (港股)"), ("CN", "510300.SH (A股)")]:
        sym = universe.benchmarks[mkt].symbol
        if sym in dataset.base_adj_close.columns:
            s = dataset.base_adj_close[sym].ffill().bfill()
            base_v = float(s.iloc[0]) if float(s.iloc[0]) > 0 else 1.0
            benchmarks_payload[label] = [_safe_float(s.iloc[i] / base_v, 3) for i in idx_list]

    # Strategy variants
    variants_payload: list[dict[str, Any]] = []
    for res, summ in zip(results, summaries):
        eq_df = res.equity_curve
        eq = eq_df["equity"].astype(float)
        init_eq = float(eq.iloc[0])
        tot = eq.replace(0, np.nan)

        # Trade analytics by exit reason and market
        trades = res.trades
        exit_breakdown: list[dict[str, Any]] = []
        market_pnl: dict[str, float] = {"US": 0.0, "HK": 0.0, "CN": 0.0}
        market_fees: dict[str, float] = {"US": 0.0, "HK": 0.0, "CN": 0.0}
        recent_trades: list[dict[str, Any]] = []

        if not trades.empty:
            for mkt, grp in trades.groupby("market"):
                market_fees[str(mkt)] = round(float(grp["fee_base"].sum()), 2)
                sells_m = grp[grp["side"] == "SELL"]
                market_pnl[str(mkt)] = round(float(sells_m["realized_pnl_base"].sum()), 2)

            sells = trades[trades["side"] == "SELL"]
            for reason, grp in sells.groupby("reason"):
                wins = (grp["realized_pnl_base"] > 0).sum()
                exit_breakdown.append(
                    {
                        "reason": str(reason),
                        "count": int(len(grp)),
                        "win_rate": round(float(wins / len(grp)) * 100.0, 1),
                        "pnl": round(float(grp["realized_pnl_base"].sum()), 2),
                    }
                )
            exit_breakdown.sort(key=lambda x: x["pnl"], reverse=True)

            # Most recent 50 trades for interactive ledger (full history saved to primary_trades.csv)
            tail_trades = trades.tail(50).iloc[::-1]
            for _, row in tail_trades.iterrows():
                recent_trades.append(
                    {
                        "date": str(pd.Timestamp(row["date"]).date()),
                        "signal_date": str(pd.Timestamp(row["signal_date"]).date()),
                        "symbol": str(row["symbol"]),
                        "name": str(row["name"]),
                        "sleeve": str(row["sleeve"]),
                        "market": str(row["market"]),
                        "side": str(row["side"]),
                        "shares": round(float(row["raw_shares"]), 0),
                        "price": round(float(row["exec_raw_price"]), 2),
                        "currency": str(row["currency"]),
                        "notional": round(float(row["notional_base"]), 0),
                        "fee": round(float(row["fee_base"]), 2),
                        "pnl": round(float(row["realized_pnl_base"]), 2),
                        "reason": str(row["reason"]),
                    }
                )

        # Final positions snapshot
        last_eq = float(eq.iloc[-1])
        pos_rows: list[dict[str, Any]] = []
        for p in sorted(res.final_positions, key=lambda x: (x.sleeve, x.market, x.symbol)):
            inst = dataset.instruments[p.symbol]
            close_adj = float(dataset.adj_close.at[last_date, p.symbol])
            raw_close = float(dataset.raw_close.at[last_date, p.symbol])
            fx = float(dataset.fx_to_base.at[last_date, p.currency])
            val_base = p.adj_units * close_adj * fx
            pos_rows.append(
                {
                    "sleeve": p.sleeve,
                    "market": p.market,
                    "symbol": p.symbol,
                    "name": inst.name,
                    "sector": inst.sector,
                    "currency": p.currency,
                    "weight": round(val_base / max(last_eq, 1.0) * 100.0, 2),
                    "value_base": round(val_base, 0),
                    "raw_price": round(raw_close, 2),
                    "pnl_pct": round((close_adj / p.avg_entry_adj_price - 1.0) * 100.0, 2),
                    "entry_date": str(p.entry_date.date()),
                }
            )

        pending_rows = [
            {
                "side": o.side,
                "sleeve": o.sleeve,
                "market": dataset.instruments[o.symbol].market,
                "symbol": o.symbol,
                "name": dataset.instruments[o.symbol].name,
                "amount": "全部清仓" if o.close_full else f"${o.target_base_notional:,.0f}",
                "reason": o.reason,
            }
            for o in res.pending_next_day
            if o.symbol in dataset.instruments
        ]

        variants_payload.append(
            {
                "id": f"v{len(variants_payload)}",
                "name": res.name,
                "metrics": {
                    "total_return": round(summ.total_return * 100.0, 2),
                    "cagr": round(summ.cagr * 100.0, 2),
                    "annual_vol": round(summ.annual_vol * 100.0, 2),
                    "sharpe": round(summ.sharpe, 2),
                    "sortino": round(summ.sortino, 2),
                    "max_drawdown": round(summ.max_drawdown * 100.0, 2),
                    "calmar": round(summ.calmar, 2),
                    "avg_positions": round(summ.avg_positions, 1),
                    "max_positions": summ.max_positions,
                    "derisk_days_pct": round(summ.derisk_days_pct * 100.0, 1),
                    "num_trades": summ.num_trades,
                    "total_fees": round(summ.total_fees_base, 0),
                    "annual_turnover": round(summ.annual_turnover, 1),
                    "sat_win_rate": round(summ.sat_win_rate * 100.0, 1),
                    "sat_profit_factor": round(min(summ.sat_profit_factor, 99.9), 2),
                    "core_pnl": round(summ.core_realized_pnl, 0),
                    "sat_pnl": round(summ.sat_realized_pnl, 0),
                    "avg_us": round(summ.avg_us_weight * 100.0, 1),
                    "avg_hk": round(summ.avg_hk_weight * 100.0, 1),
                    "avg_cn": round(summ.avg_cn_weight * 100.0, 1),
                    "avg_cash": round(summ.avg_cash_weight * 100.0, 1),
                    "final_equity": round(last_eq, 0),
                    "current_dd": round(float(eq_df["drawdown"].iloc[-1]) * 100.0, 2),
                    "derisk_now": bool(eq_df["derisk_active"].iloc[-1]),
                },
                "nav": [_safe_float(eq.iloc[i] / init_eq, 4) for i in idx_list],
                "drawdown": [_safe_float(eq_df["drawdown"].iloc[i] * 100.0, 2) for i in idx_list],
                "exp_us": [_safe_float(eq_df["us_value"].iloc[i] / tot.iloc[i] * 100.0, 1, 0.0) for i in idx_list],
                "exp_hk": [_safe_float(eq_df["hk_value"].iloc[i] / tot.iloc[i] * 100.0, 1, 0.0) for i in idx_list],
                "exp_cn": [_safe_float(eq_df["cn_value"].iloc[i] / tot.iloc[i] * 100.0, 1, 0.0) for i in idx_list],
                "exp_cash": [_safe_float(eq_df["cash"].iloc[i] / tot.iloc[i] * 100.0, 1, 0.0) for i in idx_list],
                "exp_core": [_safe_float(eq_df["core_value"].iloc[i] / tot.iloc[i] * 100.0, 1, 0.0) for i in idx_list],
                "exp_sat": [_safe_float(eq_df["satellite_value"].iloc[i] / tot.iloc[i] * 100.0, 1, 0.0) for i in idx_list],
                "monthly_returns": _monthly_returns_matrix(eq),
                "exit_breakdown": exit_breakdown,
                "market_pnl": market_pnl,
                "market_fees": market_fees,
                "positions": pos_rows,
                "pending_orders": pending_rows,
                "trades": recent_trades,
            }
        )

    # Latest Core ETF Scanner snapshot
    core_strat = CoreRotationStrategy(universe, base_cfg.core_rotation)
    core_strat.prepare(dataset)
    core_sig = core_strat.generate_target_weights(last_date, sleeve_budget=base_cfg.portfolio.core_target_weight)
    core_scanner: list[dict[str, Any]] = []
    for inst in universe.core_etfs:
        sym = inst.symbol
        if sym not in dataset.adj_close.columns:
            continue
        score = core_sig.scores.get(sym)
        trend_ok = bool(core_strat._trend_ok.at[last_date, sym]) if core_strat._trend_ok is not None else False
        vol = _safe_float(core_strat._vol.at[last_date, sym] * 100.0, 1) if core_strat._vol is not None else None
        raw_p = _safe_float(dataset.raw_close.at[last_date, sym], 2)
        tgt_w = round(core_sig.target_weights.get(sym, 0.0) * 100.0, 1)
        core_scanner.append(
            {
                "symbol": sym,
                "name": inst.name,
                "market": inst.market,
                "sector": inst.sector,
                "currency": inst.currency,
                "price": raw_p,
                "score": _safe_float(score, 3),
                "trend_ok": trend_ok,
                "vol_20d": vol,
                "target_weight": tgt_w,
                "selected": sym in core_sig.selected_risky,
            }
        )
    core_scanner.sort(key=lambda x: (x["score"] if x["score"] is not None else -999.0), reverse=True)

    # Latest Satellite Scanner snapshot
    sat_strat = SatelliteSwingStrategy(universe, base_cfg.satellite_swing)
    sat_strat.prepare(dataset)
    primary_sat_held = {p.symbol for p in results[0].final_positions if p.sleeve == "SATELLITE"}
    sat_scanner: list[dict[str, Any]] = []
    for inst in universe.satellite_pool:
        sym = inst.symbol
        if sym not in dataset.adj_close.columns:
            continue
        c = float(dataset.adj_close.at[last_date, sym])
        raw_c = float(dataset.raw_close.at[last_date, sym])
        ma20 = sat_strat._ma20.at[last_date, sym]
        ma60 = sat_strat._ma60.at[last_date, sym]
        rsi = sat_strat._rsi.at[last_date, sym]
        atr = sat_strat._atr.at[last_date, sym]
        rs = sat_strat._rs.at[last_date, sym]
        fx = float(dataset.fx_to_base.at[last_date, inst.currency])
        uptrend = bool(pd.notna(ma20) and pd.notna(ma60) and c > ma60 and ma20 > ma60)
        lot_cost_usd = round(raw_c * inst.lot_size * fx, 0)
        sat_scanner.append(
            {
                "symbol": sym,
                "name": inst.name,
                "market": inst.market,
                "asset_type": inst.asset_type,
                "sector": inst.sector,
                "currency": inst.currency,
                "price": round(raw_c, 2),
                "lot_size": inst.lot_size,
                "lot_cost_base": lot_cost_usd,
                "uptrend": uptrend,
                "rsi6": _safe_float(rsi, 1),
                "atr_pct": _safe_float((atr / c * 100.0) if (pd.notna(atr) and c > 0) else None, 2),
                "rs_20d": _safe_float(rs * 100.0 if pd.notna(rs) else None, 2),
                "held": sym in primary_sat_held,
            }
        )
    sat_scanner.sort(key=lambda x: (x["held"], x["uptrend"], x["rs_20d"] or -999.0), reverse=True)

    return {
        "meta": {
            "data_source": data_source_label,
            "start_date": str(dataset.dates[0].date()),
            "end_date": str(last_date.date()),
            "trading_days": len(dataset.dates),
            "num_instruments": len(dataset.instruments),
            "base_currency": base_cfg.backtest.base_currency,
            "initial_capital": base_cfg.backtest.initial_capital,
            "core_target_pct": round(base_cfg.portfolio.core_target_weight * 100.0, 0),
            "sat_target_pct": round(base_cfg.portfolio.satellite_target_weight * 100.0, 0),
            "max_positions": base_cfg.portfolio.max_total_positions,
            "defensive_symbol": universe.defensive_assets["global"].symbol,
            "defensive_weight_now": round(core_sig.defensive_weight * 100.0, 1),
            "fx_latest": {
                "CNY_PER_USD": round(1.0 / float(dataset.fx_to_base.at[last_date, "CNY"]), 4),
                "HKD_PER_USD": round(1.0 / float(dataset.fx_to_base.at[last_date, "HKD"]), 4),
            },
        },
        "dates": sample_dates,
        "benchmarks": benchmarks_payload,
        "variants": variants_payload,
        "core_scanner": core_scanner,
        "satellite_scanner": sat_scanner,
    }


STANDALONE_THEME_CSS = r"""
  :root {
    --background: #f8fafc;
    --card: #ffffff;
    --content: #f1f5f9;
    --border: #e2e8f0;
    --foreground: #0f172a;
    --muted-foreground: #64748b;
    --primary: #2563eb;
    --primary-foreground: #ffffff;
    --success: #16a34a;
    --warning: #d97706;
    --error: #dc2626;
    --chart-1: #2563eb;
    --chart-2: #16a34a;
    --chart-3: #ea580c;
    --chart-4: #9333ea;
    --chart-5: #0891b2;
    --chart-6: #e11d48;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --background: #0b1120;
      --card: #111827;
      --content: #1e293b;
      --border: #334155;
      --foreground: #f1f5f9;
      --muted-foreground: #94a3b8;
      --primary: #3b82f6;
      --primary-foreground: #ffffff;
      --success: #22c55e;
      --warning: #f59e0b;
      --error: #f87171;
      --chart-1: #60a5fa;
      --chart-2: #4ade80;
      --chart-3: #fb923c;
      --chart-4: #c084fc;
      --chart-5: #22d3ee;
      --chart-6: #fb7185;
    }
  }
"""


def render_dashboard_html(payload: dict[str, Any], standalone_theme: bool = False) -> str:
    """Render a self-contained interactive HTML dashboard from telemetry payload.

    Set standalone_theme=True when hosting on GitHub Pages or opening directly in a browser
    outside an iframe host that injects semantic theme CSS variables.
    """
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    html = DASHBOARD_HTML_TEMPLATE.replace("__DASHBOARD_DATA_JSON__", data_json)
    if standalone_theme:
        html = html.replace(
            '<script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>',
            '<script src="https://cdn.tailwindcss.com"></script>',
        )
        html = html.replace(
            "<style>\n  * { box-sizing: border-box; }",
            f"<style>{STANDALONE_THEME_CSS}\n  * {{ box-sizing: border-box; }}",
        )
    return html


def save_dashboard(
    payload: dict[str, Any],
    html_path: str | Path,
    json_path: str | Path | None = None,
    standalone_theme: bool = False,
) -> Path:
    html_path = Path(html_path)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    if json_path is not None:
        jp = Path(json_path)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    html = render_dashboard_html(payload, standalone_theme=standalone_theme)
    html_path.write_text(html, encoding="utf-8")
    return html_path


DASHBOARD_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>跨市场量化交易体系可视化看板 (CN + HK + US)</title>
<script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
<style>
  * { box-sizing: border-box; }
  .tab-btn[aria-selected="true"] {
    background: var(--primary);
    color: var(--primary-foreground);
    border-color: var(--primary);
  }
  .arch-node[data-active="true"] {
    border-color: var(--primary);
    box-shadow: 0 0 0 2px color-mix(in srgb, var(--primary) 25%, transparent);
  }
  .pill-toggle[data-active="true"] {
    border-color: var(--primary);
    background: color-mix(in srgb, var(--primary) 14%, transparent);
    color: var(--foreground);
  }
  .heat-cell { font-variant-numeric: tabular-nums; }
  canvas { display: block; width: 100%; }
</style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-0">
  <div class="max-w-7xl mx-auto px-3 sm:px-6 py-4 sm:py-6 space-y-4 sm:space-y-5">

    <!-- Header -->
    <header class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
      <div class="space-y-1.5 min-w-0">
        <div class="flex flex-wrap items-center gap-2">
          <h1 class="text-lg sm:text-xl font-semibold tracking-tight text-[var(--foreground)]">跨市场日线量化体系可视化看板</h1>
          <span id="badge-source" class="text-xs px-2.5 py-0.5 rounded-full border border-[var(--border)] bg-[var(--content)] text-[var(--muted-foreground)] font-medium"></span>
          <span id="badge-derisk" class="text-xs px-2.5 py-0.5 rounded-full font-medium"></span>
        </div>
        <p id="header-meta" class="text-xs text-[var(--muted-foreground)] leading-relaxed"></p>
      </div>
      <div class="flex flex-wrap items-center gap-2 shrink-0">
        <label class="text-xs text-[var(--muted-foreground)] flex items-center gap-2">
          <span>当前视角方案</span>
          <select id="global-variant-select" class="text-xs bg-[var(--content)] text-[var(--foreground)] border border-[var(--border)] rounded-lg px-2.5 py-1.5 focus:outline-none focus:border-[var(--primary)]"></select>
        </label>
      </div>
    </header>

    <!-- Navigation Tabs -->
    <nav class="flex flex-wrap items-center gap-2 pb-1" role="tablist">
      <button class="tab-btn text-xs font-medium px-3.5 py-2 rounded-lg border border-[var(--border)] bg-[var(--card)] text-[var(--foreground)] transition cursor-pointer" data-tab="overview" aria-selected="true">1. 体系架构与总览</button>
      <button class="tab-btn text-xs font-medium px-3.5 py-2 rounded-lg border border-[var(--border)] bg-[var(--card)] text-[var(--foreground)] transition cursor-pointer" data-tab="backtest" aria-selected="false">2. 多方案回测与归因</button>
      <button class="tab-btn text-xs font-medium px-3.5 py-2 rounded-lg border border-[var(--border)] bg-[var(--card)] text-[var(--foreground)] transition cursor-pointer" data-tab="scanner" aria-selected="false">3. 核心轮动与波段扫描</button>
      <button class="tab-btn text-xs font-medium px-3.5 py-2 rounded-lg border border-[var(--border)] bg-[var(--card)] text-[var(--foreground)] transition cursor-pointer" data-tab="trades" aria-selected="false">4. 交易流水与风控审计</button>
      <button class="tab-btn text-xs font-medium px-3.5 py-2 rounded-lg border border-[var(--border)] bg-[var(--card)] text-[var(--foreground)] transition cursor-pointer" data-tab="simulator" aria-selected="false">5. 仓位与港股手数模拟器</button>
      <button class="tab-btn text-xs font-medium px-3.5 py-2 rounded-lg border border-[var(--border)] bg-[var(--card)] text-[var(--foreground)] transition cursor-pointer" data-tab="email" aria-selected="false">6. 每日邮件日报预览</button>
    </nav>

    <!-- KPI Strip (Always visible) -->
    <section id="kpi-strip" class="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 sm:gap-3"></section>

    <!-- ==================== TAB 1: OVERVIEW & ARCHITECTURE ==================== -->
    <section id="panel-overview" class="tab-panel space-y-4">
      <!-- Interactive Pipeline Diagram -->
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-4">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 class="text-sm font-semibold">量化体系端到端数据流与风控架构</h2>
            <p class="text-xs text-[var(--muted-foreground)] mt-0.5">点击任意模块查看该层的设计规则、代码实现与风控约束</p>
          </div>
          <span class="text-xs text-[var(--muted-foreground)] font-mono">T日收盘信号 → T+1日开盘执行（零未来函数）</span>
        </div>

        <div class="grid grid-cols-1 md:grid-cols-5 gap-3 items-stretch">
          <button class="arch-node text-left bg-[var(--content)] border border-[var(--border)] rounded-xl p-3.5 transition cursor-pointer space-y-1.5" data-stage="data" data-active="true">
            <div class="flex items-center justify-between text-xs">
              <span class="font-semibold text-[var(--primary)]">01 数据源层</span>
              <span class="font-mono text-[var(--muted-foreground)]">3 源</span>
            </div>
            <div class="text-xs font-medium">Tushare + 富途/yf</div>
            <div class="text-xs text-[var(--muted-foreground)]">A股/港股/美股日线 + 复权因子 + FX汇率</div>
          </button>

          <button class="arch-node text-left bg-[var(--content)] border border-[var(--border)] rounded-xl p-3.5 transition cursor-pointer space-y-1.5" data-stage="store" data-active="false">
            <div class="flex items-center justify-between text-xs">
              <span class="font-semibold text-[var(--primary)]">02 本地数据仓</span>
              <span class="font-mono text-[var(--muted-foreground)]">Parquet</span>
            </div>
            <div class="text-xs font-medium">单标的单源 + 日历对齐</div>
            <div class="text-xs text-[var(--muted-foreground)]">原生交易日算指标，防假期扭曲ATR/RSI</div>
          </button>

          <button class="arch-node text-left bg-[var(--content)] border border-[var(--border)] rounded-xl p-3.5 transition cursor-pointer space-y-1.5" data-stage="strategy" data-active="false">
            <div class="flex items-center justify-between text-xs">
              <span class="font-semibold text-[var(--primary)]">03 双核策略层</span>
              <span class="font-mono text-[var(--muted-foreground)]">50 / 50</span>
            </div>
            <div class="text-xs font-medium">ETF轮动 + 龙头波段</div>
            <div class="text-xs text-[var(--muted-foreground)]">核心≤4只双周轮动；卫星≤6只回调/突破</div>
          </button>

          <button class="arch-node text-left bg-[var(--content)] border border-[var(--border)] rounded-xl p-3.5 transition cursor-pointer space-y-1.5" data-stage="risk" data-active="false">
            <div class="flex items-center justify-between text-xs">
              <span class="font-semibold text-[var(--primary)]">04 组合风控层</span>
              <span class="font-mono text-[var(--muted-foreground)]">≤10 只</span>
            </div>
            <div class="text-xs font-medium">硬上限 + 回撤降仓</div>
            <div class="text-xs text-[var(--muted-foreground)]">DD&gt;8%卫星半仓，ATR止损，A股涨跌停</div>
          </button>

          <button class="arch-node text-left bg-[var(--content)] border border-[var(--border)] rounded-xl p-3.5 transition cursor-pointer space-y-1.5" data-stage="exec" data-active="false">
            <div class="flex items-center justify-between text-xs">
              <span class="font-semibold text-[var(--primary)]">05 信号与执行</span>
              <span class="font-mono text-[var(--muted-foreground)]">08:30</span>
            </div>
            <div class="text-xs font-medium">清单推送 → IB/富途/A股</div>
            <div class="text-xs text-[var(--muted-foreground)]">支持统一资金池与A股/海外双账户分池</div>
          </button>
        </div>

        <!-- Stage Inspector Box -->
        <div id="arch-detail" class="bg-[var(--content)] border border-[var(--border)] rounded-xl p-4 grid grid-cols-1 md:grid-cols-3 gap-4 text-xs"></div>
      </div>

      <!-- Current Holdings + Market Mix + Next-day Signal -->
      <div class="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div class="lg:col-span-2 bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3 min-w-0">
          <div class="flex items-center justify-between">
            <h2 class="text-sm font-semibold">最新模拟持仓明细（总上限 ≤ 10 只）</h2>
            <span id="holdings-count" class="text-xs font-mono text-[var(--muted-foreground)]"></span>
          </div>
          <div class="overflow-x-auto">
            <table class="w-full text-xs text-left border-collapse">
              <thead>
                <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                  <th class="py-2 pr-3 font-medium">仓位层</th>
                  <th class="py-2 pr-3 font-medium">市场</th>
                  <th class="py-2 pr-3 font-medium">标的</th>
                  <th class="py-2 pr-3 font-medium text-right">占比</th>
                  <th class="py-2 pr-3 font-medium text-right">持仓市值</th>
                  <th class="py-2 pr-3 font-medium text-right">浮盈</th>
                  <th class="py-2 font-medium text-right">建仓日</th>
                </tr>
              </thead>
              <tbody id="holdings-tbody"></tbody>
            </table>
          </div>
        </div>

        <div class="space-y-4">
          <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3">
            <h2 class="text-sm font-semibold">平均三地市场敞口分布</h2>
            <div id="exposure-bars" class="space-y-2.5 text-xs"></div>
          </div>

          <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3">
            <div class="flex items-center justify-between">
              <h2 class="text-sm font-semibold">下一交易日 08:30 调仓队列</h2>
              <span class="text-xs font-mono text-[var(--muted-foreground)]">T+1 开盘</span>
            </div>
            <div id="pending-orders-box" class="text-xs space-y-2"></div>
          </div>
        </div>
      </div>
    </section>

    <!-- ==================== TAB 2: BACKTEST & ATTRIBUTION ==================== -->
    <section id="panel-backtest" class="tab-panel hidden space-y-4">
      <!-- Curve Comparison -->
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3">
        <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h2 class="text-sm font-semibold">多方案累计净值 &amp; 动态回撤对比</h2>
            <p class="text-xs text-[var(--muted-foreground)] mt-0.5">鼠标悬停查看每日精确净值与回撤；点击标签可开关任意曲线或基准</p>
          </div>
          <div id="hover-readout" class="text-xs font-mono text-[var(--muted-foreground)]">移动鼠标至图表查看明细</div>
        </div>
        <div id="series-toggles" class="flex flex-wrap gap-1.5"></div>
        <div class="relative w-full">
          <canvas id="canvas-equity" height="310"></canvas>
        </div>
        <div class="relative w-full pt-1 border-t border-[var(--border)]">
          <canvas id="canvas-dd" height="140"></canvas>
        </div>
      </div>

      <!-- Stacked Exposure + Monthly Heatmap -->
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3 min-w-0">
          <div class="flex items-center justify-between gap-2">
            <h2 class="text-sm font-semibold">仓位结构演变</h2>
            <div class="flex gap-1.5 text-xs">
              <button class="exp-mode-btn pill-toggle px-2.5 py-1 rounded-md border border-[var(--border)] cursor-pointer" data-mode="market" data-active="true">按市场 (US/HK/CN)</button>
              <button class="exp-mode-btn pill-toggle px-2.5 py-1 rounded-md border border-[var(--border)] cursor-pointer" data-mode="sleeve" data-active="false">按仓位层 (核心/卫星)</button>
            </div>
          </div>
          <canvas id="canvas-exposure" height="230"></canvas>
          <div id="exposure-legend" class="flex flex-wrap gap-3 text-xs text-[var(--muted-foreground)]"></div>
        </div>

        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3 min-w-0">
          <div class="flex items-center justify-between">
            <h2 class="text-sm font-semibold">月度收益热力图 (%)</h2>
            <span id="heatmap-variant-name" class="text-xs text-[var(--muted-foreground)]"></span>
          </div>
          <div class="overflow-x-auto">
            <table id="heatmap-table" class="w-full text-xs text-center border-collapse"></table>
          </div>
        </div>
      </div>

      <!-- All 5 Variants Comparison Table -->
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3">
        <div class="flex items-center justify-between">
          <h2 class="text-sm font-semibold">5 套策略方案绩效全对比</h2>
          <span class="text-xs text-[var(--muted-foreground)]">点击任意行切换当前视角方案</span>
        </div>
        <div class="overflow-x-auto">
          <table class="w-full text-xs text-left border-collapse">
            <thead>
              <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                <th class="py-2 pr-3 font-medium">策略方案</th>
                <th class="py-2 pr-3 font-medium text-right">总收益</th>
                <th class="py-2 pr-3 font-medium text-right">年化 CAGR</th>
                <th class="py-2 pr-3 font-medium text-right">年化波动</th>
                <th class="py-2 pr-3 font-medium text-right">夏普</th>
                <th class="py-2 pr-3 font-medium text-right">最大回撤</th>
                <th class="py-2 pr-3 font-medium text-right">卡玛</th>
                <th class="py-2 pr-3 font-medium text-right">均值/最大持仓</th>
                <th class="py-2 pr-3 font-medium text-right">卫星胜率</th>
                <th class="py-2 pr-3 font-medium text-right">盈亏比</th>
                <th class="py-2 font-medium text-right">年换手</th>
              </tr>
            </thead>
            <tbody id="variants-tbody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- ==================== TAB 3: STRATEGY SCANNER ==================== -->
    <section id="panel-scanner" class="tab-panel hidden space-y-4">
      <!-- Core ETF Rotation Leaderboard -->
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 class="text-sm font-semibold">核心仓：全球多资产 ETF 动量排行榜（斜率 × R²）</h2>
            <p class="text-xs text-[var(--muted-foreground)] mt-0.5">取前 3 名且满足 Close &gt; MA60 &amp; Score &gt; 0，按 20 日波动率倒数配权；未达标槽位自动转入避险短债</p>
          </div>
          <span id="defensive-status" class="text-xs px-2.5 py-1 rounded-lg bg-[var(--content)] border border-[var(--border)] font-mono"></span>
        </div>
        <div class="overflow-x-auto">
          <table class="w-full text-xs text-left border-collapse">
            <thead>
              <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                <th class="py-2 pr-3 font-medium">排名</th>
                <th class="py-2 pr-3 font-medium">标的</th>
                <th class="py-2 pr-3 font-medium">市场</th>
                <th class="py-2 pr-3 font-medium text-right">最新价</th>
                <th class="py-2 pr-3 font-medium text-right">综合动量分</th>
                <th class="py-2 pr-3 font-medium text-center">MA60趋势</th>
                <th class="py-2 pr-3 font-medium text-right">20日年化波动</th>
                <th class="py-2 font-medium text-right">目标权重</th>
              </tr>
            </thead>
            <tbody id="core-scanner-tbody"></tbody>
          </table>
        </div>
      </div>

      <!-- Satellite Pool Scanner -->
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3">
        <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h2 class="text-sm font-semibold">卫星仓：44 只跨市场龙头与行业 ETF 状态扫描</h2>
            <p class="text-xs text-[var(--muted-foreground)] mt-0.5">趋势前提：Close &gt; MA60 且 MA20 &gt; MA60；优先按 20 日相对本市场基准超额收益 (RS) 排序</p>
          </div>
          <div class="flex flex-wrap items-center gap-2">
            <select id="sat-filter-market" class="text-xs bg-[var(--content)] text-[var(--foreground)] border border-[var(--border)] rounded-lg px-2.5 py-1.5">
              <option value="ALL">全部市场</option>
              <option value="US">美股 US</option>
              <option value="HK">港股 HK</option>
              <option value="CN">A股 CN</option>
            </select>
            <select id="sat-filter-trend" class="text-xs bg-[var(--content)] text-[var(--foreground)] border border-[var(--border)] rounded-lg px-2.5 py-1.5">
              <option value="ALL">全部趋势</option>
              <option value="UP">仅看上升通道</option>
              <option value="HELD">仅看当前持仓</option>
            </select>
            <input id="sat-search" type="text" placeholder="搜索代码/名称..." class="text-xs bg-[var(--content)] text-[var(--foreground)] border border-[var(--border)] rounded-lg px-2.5 py-1.5 w-36 focus:outline-none focus:border-[var(--primary)]" />
          </div>
        </div>
        <div class="overflow-x-auto">
          <table class="w-full text-xs text-left border-collapse">
            <thead>
              <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                <th class="py-2 pr-3 font-medium">标的</th>
                <th class="py-2 pr-3 font-medium">市场/类型</th>
                <th class="py-2 pr-3 font-medium text-right">最新价</th>
                <th class="py-2 pr-3 font-medium text-right">1手门槛(USD)</th>
                <th class="py-2 pr-3 font-medium text-center">趋势通道</th>
                <th class="py-2 pr-3 font-medium text-right">RSI(6)</th>
                <th class="py-2 pr-3 font-medium text-right">ATR%</th>
                <th class="py-2 pr-3 font-medium text-right">20日相对强弱(RS)</th>
                <th class="py-2 font-medium text-right">状态</th>
              </tr>
            </thead>
            <tbody id="sat-scanner-tbody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- ==================== TAB 4: TRADES & RISK AUDIT ==================== -->
    <section id="panel-trades" class="tab-panel hidden space-y-4">
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3">
          <h2 class="text-sm font-semibold">出场原因盈亏拆解（止损 vs 移动止盈 vs 轮动）</h2>
          <div id="exit-breakdown-box" class="space-y-2.5 text-xs"></div>
        </div>
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3">
          <h2 class="text-sm font-semibold">三地市场已实现盈亏 &amp; 交易成本审计</h2>
          <div id="market-audit-box" class="space-y-2.5 text-xs"></div>
        </div>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3">
        <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <h2 class="text-sm font-semibold">近期逐笔成交明细（最近 50 笔，全量见 CSV）</h2>
          <div class="flex flex-wrap gap-2">
            <select id="trade-filter-sleeve" class="text-xs bg-[var(--content)] text-[var(--foreground)] border border-[var(--border)] rounded-lg px-2 py-1.5">
              <option value="ALL">全部仓位层</option>
              <option value="CORE">核心轮动</option>
              <option value="SATELLITE">卫星波段</option>
            </select>
            <select id="trade-filter-market" class="text-xs bg-[var(--content)] text-[var(--foreground)] border border-[var(--border)] rounded-lg px-2 py-1.5">
              <option value="ALL">全部市场</option>
              <option value="US">US</option>
              <option value="HK">HK</option>
              <option value="CN">CN</option>
            </select>
            <select id="trade-filter-side" class="text-xs bg-[var(--content)] text-[var(--foreground)] border border-[var(--border)] rounded-lg px-2 py-1.5">
              <option value="ALL">买/卖全部</option>
              <option value="BUY">BUY</option>
              <option value="SELL">SELL</option>
            </select>
            <input id="trade-search" type="text" placeholder="筛选代码/原因..." class="text-xs bg-[var(--content)] text-[var(--foreground)] border border-[var(--border)] rounded-lg px-2.5 py-1.5 w-36 focus:outline-none focus:border-[var(--primary)]" />
          </div>
        </div>
        <div class="overflow-x-auto">
          <table class="w-full text-xs text-left border-collapse">
            <thead>
              <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                <th class="py-2 pr-3 font-medium">成交日</th>
                <th class="py-2 pr-3 font-medium">信号日</th>
                <th class="py-2 pr-3 font-medium">方向</th>
                <th class="py-2 pr-3 font-medium">仓位层</th>
                <th class="py-2 pr-3 font-medium">标的</th>
                <th class="py-2 pr-3 font-medium text-right">股数</th>
                <th class="py-2 pr-3 font-medium text-right">成交价</th>
                <th class="py-2 pr-3 font-medium text-right">金额(USD)</th>
                <th class="py-2 pr-3 font-medium text-right">费用</th>
                <th class="py-2 pr-3 font-medium text-right">已实现盈亏</th>
                <th class="py-2 font-medium">原因</th>
              </tr>
            </thead>
            <tbody id="trades-tbody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- ==================== TAB 5: POSITION & LOT SIMULATOR ==================== -->
    <section id="panel-simulator" class="tab-panel hidden space-y-4">
      <div class="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-4">
          <h2 class="text-sm font-semibold">实盘资金与风控参数试算</h2>
          <div class="space-y-3 text-xs">
            <label class="block space-y-1">
              <div class="flex justify-between">
                <span class="text-[var(--muted-foreground)]">总投入资金 (USD)</span>
                <span id="sim-cap-val" class="font-mono font-semibold">$200,000</span>
              </div>
              <input id="sim-cap" type="range" min="30000" max="1000000" step="10000" value="200000" class="w-full accent-[var(--primary)]" />
            </label>

            <label class="block space-y-1">
              <div class="flex justify-between">
                <span class="text-[var(--muted-foreground)]">核心轮动比例 / 卫星波段比例</span>
                <span id="sim-split-val" class="font-mono font-semibold">50% / 50%</span>
              </div>
              <input id="sim-split" type="range" min="20" max="80" step="5" value="50" class="w-full accent-[var(--primary)]" />
            </label>

            <label class="block space-y-1">
              <div class="flex justify-between">
                <span class="text-[var(--muted-foreground)]">单笔波段最大止损预算</span>
                <span id="sim-risk-val" class="font-mono font-semibold">1.2%</span>
              </div>
              <input id="sim-risk" type="range" min="0.5" max="2.5" step="0.1" value="1.2" class="w-full accent-[var(--primary)]" />
            </label>

            <label class="block space-y-1">
              <div class="flex justify-between">
                <span class="text-[var(--muted-foreground)]">双账户分池：境内 A 股资金占比</span>
                <span id="sim-cn-val" class="font-mono font-semibold">35%</span>
              </div>
              <input id="sim-cn" type="range" min="10" max="70" step="5" value="35" class="w-full accent-[var(--primary)]" />
            </label>
          </div>
          <div id="sim-summary" class="pt-3 border-t border-[var(--border)] space-y-2 text-xs"></div>
        </div>

        <div class="lg:col-span-2 bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3 min-w-0">
          <div>
            <h2 class="text-sm font-semibold">港股 &amp; A股 高单价标的“1手门槛”可行性体检</h2>
            <p class="text-xs text-[var(--muted-foreground)] mt-0.5">根据当前总资金与单票 10% 仓位上限，自动检测哪些港股/A股 1 手金额过高容易买超或无法建仓</p>
          </div>
          <div class="overflow-x-auto">
            <table class="w-full text-xs text-left border-collapse">
              <thead>
                <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                  <th class="py-2 pr-3 font-medium">标的</th>
                  <th class="py-2 pr-3 font-medium">市场</th>
                  <th class="py-2 pr-3 font-medium text-right">最新价</th>
                  <th class="py-2 pr-3 font-medium text-right">每手股数</th>
                  <th class="py-2 pr-3 font-medium text-right">1手门槛(USD)</th>
                  <th class="py-2 pr-3 font-medium text-right">可买手数</th>
                  <th class="py-2 font-medium text-right">体检结论</th>
                </tr>
              </thead>
              <tbody id="sim-lot-tbody"></tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

    <!-- ==================== TAB 6: DAILY EMAIL REPORT PREVIEW ==================== -->
    <section id="panel-email" class="tab-panel hidden space-y-4">
      <div class="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <!-- Left: Built-in GitHub Actions Config Summary (Read-only) -->
        <div class="lg:col-span-4 bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-4">
          <div class="flex items-center justify-between gap-2">
            <div>
              <h2 class="text-sm font-semibold">GitHub Actions 自动邮件推送</h2>
              <p class="text-xs text-[var(--muted-foreground)] mt-0.5">配置已内置在仓库中，随代码一键推送即可</p>
            </div>
            <span class="text-[11px] px-2 py-0.5 rounded-full border border-[var(--border)] bg-[var(--content)] text-[var(--muted-foreground)] whitespace-nowrap font-mono">08:30 HKT</span>
          </div>

          <div class="space-y-2 text-xs">
            <div class="flex justify-between gap-2 py-1.5 border-b border-[var(--border)]">
              <span class="text-[var(--muted-foreground)]">收件箱</span>
              <span class="font-mono font-medium">audientxxx@gmail.com</span>
            </div>
            <div class="flex justify-between gap-2 py-1.5 border-b border-[var(--border)]">
              <span class="text-[var(--muted-foreground)]">推送时间</span>
              <span class="font-mono">周一至周五 08:30 (UTC+8)</span>
            </div>
            <div class="flex justify-between gap-2 py-1.5 border-b border-[var(--border)]">
              <span class="text-[var(--muted-foreground)]">发信通道</span>
              <span class="font-mono">Resend HTTPS API</span>
            </div>
            <div class="flex justify-between gap-2 py-1.5 border-b border-[var(--border)]">
              <span class="text-[var(--muted-foreground)]">内置配置</span>
              <span class="font-mono">config/notify.yaml</span>
            </div>
            <div class="flex justify-between gap-2 py-1.5">
              <span class="text-[var(--muted-foreground)]">定时工作流</span>
              <span class="font-mono">.github/workflows/daily_signal.yml</span>
            </div>
          </div>

          <div class="rounded-lg p-3 bg-[var(--content)] border border-[var(--border)] text-[11px] text-[var(--muted-foreground)] space-y-1.5">
            <div class="font-semibold text-[var(--foreground)]">推送到 GitHub 后仅需 2 步</div>
            <div>1. 在仓库 <b>Settings → Secrets → Actions</b> 填入 <code class="font-mono text-[var(--foreground)]">TUSHARE_TOKEN</code> 和 <code class="font-mono text-[var(--foreground)]">RESEND_API_KEY</code>；</div>
            <div>2. 在 <b>Actions</b> 页面点一次 <b>Run workflow</b> 验证收件，之后每工作日 08:30 自动执行。</div>
          </div>
        </div>

        <!-- Right: Live Email Preview -->
        <div class="lg:col-span-8 bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3">
          <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] pb-3">
            <div>
              <h3 class="text-sm font-semibold">每日定时邮件实景预览（所见即所得）</h3>
              <p class="text-xs text-[var(--muted-foreground)] mt-0.5">随顶部方案切换，实时预览自动发往收件箱的日报正文</p>
            </div>
            <span class="text-[11px] font-mono text-[var(--muted-foreground)]">收件人：audientxxx@gmail.com</span>
          </div>

          <div class="rounded-lg border border-[var(--border)] bg-[var(--content)] p-3 text-xs space-y-1">
            <div><span class="text-[var(--muted-foreground)]">发件人：</span><span class="font-mono">Quant Signal &lt;onboarding@resend.dev&gt;</span></div>
            <div><span class="text-[var(--muted-foreground)]">主　题：</span><span id="prev-subject" class="font-semibold text-[var(--foreground)]"></span></div>
          </div>

          <div id="email-preview-body" class="rounded-xl border border-[var(--border)] bg-[var(--background)] p-4 space-y-3 text-xs max-h-[520px] overflow-y-auto"></div>
        </div>
      </div>
    </section>

  </div>

<script>
const DATA = __DASHBOARD_DATA_JSON__;

// State
let activeVariantIdx = 0;
let exposureMode = "market";
const visibleSeries = {};
DATA.variants.forEach((v, i) => {
  visibleSeries["var_" + i] = DATA.variants.length >= 6
    ? (i === 0 || i === 1 || i === 4 || i === 5)
    : (i === 0 || i === 3 || i === 4);
});
Object.keys(DATA.benchmarks).forEach((b, i) => { visibleSeries["bm_" + b] = (i === 0); });

// Theme color helper for Canvas
function cssVar(name, fallback) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}
function getPalette() {
  return {
    fg: cssVar("--foreground", "#0f172a"),
    muted: cssVar("--muted-foreground", "#64748b"),
    border: cssVar("--border", "#e2e8f0"),
    card: cssVar("--card", "#ffffff"),
    bg: cssVar("--background", "#f8fafc"),
    success: cssVar("--success", "#16a34a"),
    warning: cssVar("--warning", "#d97706"),
    error: cssVar("--error", "#dc2626"),
    charts: [
      cssVar("--chart-1", "#2563eb"),
      cssVar("--chart-2", "#16a34a"),
      cssVar("--chart-3", "#ea580c"),
      cssVar("--chart-4", "#9333ea"),
      cssVar("--chart-5", "#0891b2"),
      cssVar("--chart-6", "#e11d48"),
    ],
  };
}

// Architecture stage details
const ARCH_DETAILS = {
  data: [
    { title: "A股主源：Tushare Pro", body: "拉取个股/场内ETF日线、adj_factor/fund_adj 复权因子、daily_basic 估值与流动性，支持 ROE/成交额自动初筛。" },
    { title: "港美主源：富途 OpenD / yfinance", body: "研究期零配置用 yfinance（内置重试与 period 回退）；精测期可一键切换 FutuProvider 拿港股精确 lot_size 与不复权/后复权双序列。" },
    { title: "多币种汇率矩阵", body: "每日采集 CNY/USD 与 HKD/USD 汇率并前向填充，所有净值、跨市场动量评分与仓位严格折算至统一基准币种。" },
  ],
  store: [
    { title: "单标的单源保护", body: "同一只股票的历史与增量严格锁定单一数据源，杜绝跨平台复权口径差异触发假信号。" },
    { title: "除权除息自动全量回补", body: "增量同步重叠 15 天比对 adj_factor，一旦检测到分红/拆股导致复权因子变化，自动重拉全量历史保证连续性。" },
    { title: "原生交易日指标引擎", body: "所有 MA/ATR/RSI/斜率×R² 仅在各标的 is_tradable=True 的原生交易日计算，彻底避免国庆/春节长假拉平 A 股波动率。" },
  ],
  strategy: [
    { title: "核心仓 (50%，≤4只)：全球ETF轮动", body: "覆盖美/港/A 宽基 + 黄金 + 国债共 10 只 ETF；双周调仓，25/60 日对数回归斜率×R² 综合打分 + MA60 绝对趋势过滤 + 波动率倒数配权。" },
    { title: "卫星仓 (50%，≤6只)：龙头波段", body: "44 只三地龙头与行业 ETF；上升通道前提下支持「回调企稳 / 放量突破 / 混合」三模式，按 20 日相对大盘超额收益 (RS) 竞争槽位。" },
    { title: "机械化止损止盈体系", body: "入场 - 2×ATR 硬止损；浮盈 ≥ 1.5×ATR 锁定保本；最高价 - 2.5×ATR 移动跟踪止盈；持仓 15 日涨幅 <2% 触发时间止损。" },
  ],
  risk: [
    { title: "硬性持仓与暴露约束", body: "买入执行层硬性拦截总持仓 ≤ 10 只；卫星单票 ≤ 10% 且单笔风险预算 ≤ 1.2%；单一市场卫星持仓 ≤ 3 只防止同向共振。" },
    { title: "组合回撤降仓保护", body: "总净值自高点回撤超 8% 自动将卫星仓上限减半（50%→25%），待回撤修复至 4% 以内才恢复，平滑尾部风险。" },
    { title: "三地微观交易规则", body: "A股 T+1、10%/20% 涨跌停封板禁止成交、100股整数倍与卖出印花税（ETF免）；港股按真实每手取整与双边印花税（ETF免）；美股 1 股起买。" },
  ],
  exec: [
    { title: "08:30 统一信号节奏", body: "美股收盘后、港A开盘前统一生成全市场信号；港/A 标的当日 09:30 开盘执行，美股标的当晚开盘执行，完全无未来函数。" },
    { title: "统一池 vs 双账户分池", body: "回测引擎内置两种资金结构开关：支持 IBKR 单账户自由调仓，也支持境内 A 股账户 + 海外港美账户按比例分池测算真实摩擦。" },
    { title: "渐进式实盘演进", body: "第一阶段跑 scripts/daily_signal.py 每日人工 2 分钟复核下单；稳定后再平滑对接 IBKR (ib_async) 或富途 OpenD 自动下单。" },
  ],
};

function fmtSigned(v, suffix = "%") {
  const n = Number(v);
  return (n >= 0 ? "+" : "") + n.toFixed(suffix === "%" ? 1 : 2) + suffix;
}

function initHeaderAndControls() {
  const m = DATA.meta;
  document.getElementById("badge-source").textContent = m.data_source;
  document.getElementById("header-meta").textContent =
    `区间 ${m.start_date} ~ ${m.end_date}（${m.trading_days} 个联合交易日） · 覆盖 ${m.num_instruments} 只 CN/HK/US 标的 · 基准币种 ${m.base_currency} · 最新汇率 1 USD = ${m.fx_latest.CNY_PER_USD} CNY / ${m.fx_latest.HKD_PER_USD} HKD`;

  const sel = document.getElementById("global-variant-select");
  DATA.variants.forEach((v, idx) => {
    const opt = document.createElement("option");
    opt.value = idx;
    opt.textContent = v.name;
    sel.appendChild(opt);
  });
  sel.addEventListener("change", (e) => {
    activeVariantIdx = Number(e.target.value);
    renderAll();
  });

  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.setAttribute("aria-selected", "false"));
      btn.setAttribute("aria-selected", "true");
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.add("hidden"));
      document.getElementById("panel-" + target).classList.remove("hidden");
      if (target === "backtest") {
        requestAnimationFrame(() => { drawEquityAndDD(); drawExposureChart(); });
      }
    });
  });

  // Architecture node click
  document.querySelectorAll(".arch-node").forEach((node) => {
    node.addEventListener("click", () => {
      document.querySelectorAll(".arch-node").forEach((n) => n.setAttribute("data-active", "false"));
      node.setAttribute("data-active", "true");
      renderArchDetail(node.dataset.stage);
    });
  });
  renderArchDetail("data");

  // Exposure mode buttons
  document.querySelectorAll(".exp-mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".exp-mode-btn").forEach((b) => b.setAttribute("data-active", "false"));
      btn.setAttribute("data-active", "true");
      exposureMode = btn.dataset.mode;
      drawExposureChart();
    });
  });

  // Filters
  ["sat-filter-market", "sat-filter-trend", "sat-search"].forEach((id) => {
    document.getElementById(id).addEventListener("input", renderSatelliteScanner);
  });
  ["trade-filter-sleeve", "trade-filter-market", "trade-filter-side", "trade-search"].forEach((id) => {
    document.getElementById(id).addEventListener("input", renderTradesTable);
  });
  ["sim-cap", "sim-split", "sim-risk", "sim-cn"].forEach((id) => {
    document.getElementById(id).addEventListener("input", renderSimulator);
  });

  buildSeriesToggles();
}

function renderArchDetail(stage) {
  const items = ARCH_DETAILS[stage] || [];
  document.getElementById("arch-detail").innerHTML = items.map((it) => `
    <div class="space-y-1">
      <div class="font-semibold text-[var(--foreground)]">${it.title}</div>
      <p class="text-[var(--muted-foreground)] leading-relaxed">${it.body}</p>
    </div>
  `).join("");
}

function renderKPIs() {
  const v = DATA.variants[activeVariantIdx];
  const m = v.metrics;
  const deriskBadge = document.getElementById("badge-derisk");
  if (m.derisk_now) {
    deriskBadge.textContent = "回撤保护：已触发（卫星半仓）";
    deriskBadge.className = "text-xs px-2.5 py-0.5 rounded-full font-medium border border-[var(--warning)] text-[var(--warning)]";
  } else {
    deriskBadge.textContent = "回撤保护：正常（满额运行）";
    deriskBadge.className = "text-xs px-2.5 py-0.5 rounded-full font-medium border border-[var(--success)] text-[var(--success)]";
  }

  const cards = [
    { label: "年化收益 (CAGR)", val: fmtSigned(m.cagr), sub: `累计 ${fmtSigned(m.total_return)}`, tone: m.cagr >= 0 ? "text-[var(--success)]" : "text-[var(--error)]" },
    { label: "夏普 / 卡玛比率", val: `${m.sharpe.toFixed(2)} / ${m.calmar.toFixed(2)}`, sub: `年化波动 ${m.annual_vol.toFixed(1)}%`, tone: "text-[var(--foreground)]" },
    { label: "历史最大回撤", val: `${m.max_drawdown.toFixed(1)}%`, sub: `降仓保护天数 ${m.derisk_days_pct}%`, tone: "text-[var(--error)]" },
    { label: "平均 / 最大持仓", val: `${m.avg_positions} / ${m.max_positions} 只`, sub: `硬上限 ≤ ${DATA.meta.max_positions} 只`, tone: "text-[var(--foreground)]" },
    { label: "卫星胜率 / 盈亏比", val: `${m.sat_win_rate}% / ${m.sat_profit_factor}`, sub: `年换手 ${m.annual_turnover}x`, tone: "text-[var(--foreground)]" },
    { label: "期末净值 / 总费用", val: `$${m.final_equity.toLocaleString()}`, sub: `累计费税 $${m.total_fees.toLocaleString()}`, tone: "text-[var(--foreground)]" },
  ];

  document.getElementById("kpi-strip").innerHTML = cards.map((c) => `
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3.5 space-y-1">
      <div class="text-xs text-[var(--muted-foreground)]">${c.label}</div>
      <div class="text-base sm:text-lg font-semibold font-mono tabular-nums ${c.tone}">${c.val}</div>
      <div class="text-xs text-[var(--muted-foreground)] font-mono">${c.sub}</div>
    </div>
  `).join("");
}

function renderOverviewPanels() {
  const v = DATA.variants[activeVariantIdx];
  const m = v.metrics;

  // Holdings table
  document.getElementById("holdings-count").textContent = `当前持仓 ${v.positions.length} 只`;
  const hBody = document.getElementById("holdings-tbody");
  if (!v.positions.length) {
    hBody.innerHTML = `<tr><td colspan="7" class="py-4 text-center text-[var(--muted-foreground)]">当前空仓</td></tr>`;
  } else {
    hBody.innerHTML = v.positions.map((p) => {
      const pnlClass = p.pnl_pct >= 0 ? "text-[var(--success)]" : "text-[var(--error)]";
      const sleeveTag = p.sleeve === "CORE"
        ? `<span class="px-2 py-0.5 rounded bg-[var(--content)] border border-[var(--border)] text-[var(--primary)] font-medium">核心轮动</span>`
        : `<span class="px-2 py-0.5 rounded bg-[var(--content)] border border-[var(--border)] text-[var(--warning)] font-medium">卫星波段</span>`;
      return `
        <tr class="border-b border-[var(--border)] last:border-0">
          <td class="py-2 pr-3">${sleeveTag}</td>
          <td class="py-2 pr-3 font-mono">${p.market}</td>
          <td class="py-2 pr-3"><span class="font-mono font-medium">${p.symbol}</span> <span class="text-[var(--muted-foreground)]">${p.name}</span></td>
          <td class="py-2 pr-3 text-right font-mono tabular-nums">${p.weight.toFixed(1)}%</td>
          <td class="py-2 pr-3 text-right font-mono tabular-nums">$${p.value_base.toLocaleString()}</td>
          <td class="py-2 pr-3 text-right font-mono tabular-nums ${pnlClass}">${fmtSigned(p.pnl_pct)}</td>
          <td class="py-2 text-right font-mono text-[var(--muted-foreground)]">${p.entry_date}</td>
        </tr>
      `;
    }).join("");
  }

  // Average exposure bars
  const pal = getPalette();
  const expItems = [
    { label: "美股 (US)", val: m.avg_us, color: pal.charts[0] },
    { label: "A股 (CN)", val: m.avg_cn, color: pal.charts[2] },
    { label: "港股 (HK)", val: m.avg_hk, color: pal.charts[1] },
    { label: "现金 (Cash)", val: m.avg_cash, color: pal.muted },
  ];
  document.getElementById("exposure-bars").innerHTML = expItems.map((it) => `
    <div class="space-y-1">
      <div class="flex justify-between">
        <span>${it.label}</span>
        <span class="font-mono tabular-nums">${it.val.toFixed(1)}%</span>
      </div>
      <div class="h-2 w-full rounded-full bg-[var(--content)] overflow-hidden">
        <div class="h-full rounded-full" style="width:${Math.min(100, Math.max(0, it.val))}%; background:${it.color}"></div>
      </div>
    </div>
  `).join("");

  // Pending next-day orders
  const poBox = document.getElementById("pending-orders-box");
  if (!v.pending_orders.length) {
    poBox.innerHTML = `<div class="p-3 rounded-lg bg-[var(--content)] border border-[var(--border)] text-[var(--muted-foreground)]">无新增调仓信号，下一交易日维持当前持仓。</div>`;
  } else {
    poBox.innerHTML = v.pending_orders.map((o) => {
      const sideCls = o.side === "BUY" ? "text-[var(--success)]" : "text-[var(--error)]";
      return `
        <div class="p-2.5 rounded-lg bg-[var(--content)] border border-[var(--border)] flex items-center justify-between gap-2">
          <div>
            <span class="font-mono font-semibold ${sideCls}">${o.side}</span>
            <span class="font-mono ml-1.5">${o.symbol}</span>
            <span class="text-[var(--muted-foreground)] ml-1">${o.name}</span>
            <div class="text-[var(--muted-foreground)] mt-0.5">${o.sleeve} · ${o.reason}</div>
          </div>
          <div class="font-mono font-medium shrink-0">${o.amount}</div>
        </div>
      `;
    }).join("");
  }
}

function buildSeriesToggles() {
  const pal = getPalette();
  const box = document.getElementById("series-toggles");
  const buttons = [];
  DATA.variants.forEach((v, i) => {
    const key = "var_" + i;
    const col = pal.charts[i % pal.charts.length];
    buttons.push(`
      <button class="series-toggle pill-toggle text-xs px-2.5 py-1 rounded-md border border-[var(--border)] cursor-pointer flex items-center gap-1.5" data-key="${key}" data-active="${visibleSeries[key]}">
        <span class="w-2.5 h-2.5 rounded-full inline-block" style="background:${col}"></span>
        <span>${v.name}</span>
      </button>
    `);
  });
  Object.keys(DATA.benchmarks).forEach((b) => {
    const key = "bm_" + b;
    buttons.push(`
      <button class="series-toggle pill-toggle text-xs px-2.5 py-1 rounded-md border border-[var(--border)] cursor-pointer flex items-center gap-1.5" data-key="${key}" data-active="${visibleSeries[key]}">
        <span class="w-2.5 h-0.5 inline-block bg-[var(--muted-foreground)]"></span>
        <span>基准 ${b}</span>
      </button>
    `);
  });
  box.innerHTML = buttons.join("");
  box.querySelectorAll(".series-toggle").forEach((btn) => {
    btn.addEventListener("click", () => {
      const k = btn.dataset.key;
      visibleSeries[k] = !visibleSeries[k];
      btn.setAttribute("data-active", String(visibleSeries[k]));
      drawEquityAndDD();
    });
  });
}

// High-DPI responsive canvas helper
function prepCanvas(canvas, cssHeight) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const width = canvas.parentElement.clientWidth || 640;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(cssHeight * dpr);
  canvas.style.height = cssHeight + "px";
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, cssHeight);
  return { ctx, w: width, h: cssHeight };
}

let hoverIndex = -1;

function drawEquityAndDD() {
  const eqCanvas = document.getElementById("canvas-equity");
  const ddCanvas = document.getElementById("canvas-dd");
  if (!eqCanvas || eqCanvas.offsetParent === null) return;

  const pal = getPalette();
  const dates = DATA.dates;
  const n = dates.length;
  const pad = { l: 52, r: 16, t: 14, b: 24 };

  // Collect active equity series
  const activeLines = [];
  DATA.variants.forEach((v, i) => {
    if (visibleSeries["var_" + i]) {
      activeLines.push({
        label: v.name,
        nav: v.nav,
        dd: v.drawdown,
        color: pal.charts[i % pal.charts.length],
        width: i === activeVariantIdx ? 2.5 : 1.6,
        dashed: false,
      });
    }
  });
  Object.entries(DATA.benchmarks).forEach(([bName, arr], idx) => {
    if (visibleSeries["bm_" + bName]) {
      activeLines.push({
        label: "基准 " + bName,
        nav: arr,
        dd: null,
        color: idx === 0 ? pal.muted : (idx === 1 ? pal.charts[4] : pal.warning),
        width: 1.3,
        dashed: true,
      });
    }
  });

  // --- Equity Canvas ---
  const { ctx, w, h } = prepCanvas(eqCanvas, 310);
  const plotW = w - pad.l - pad.r;
  const plotH = h - pad.t - pad.b;

  let minY = 1.0, maxY = 1.0;
  activeLines.forEach((line) => {
    line.nav.forEach((val) => {
      if (val != null) {
        if (val < minY) minY = val;
        if (val > maxY) maxY = val;
      }
    });
  });
  const spanY = Math.max(maxY - minY, 0.1);
  minY -= spanY * 0.06;
  maxY += spanY * 0.06;

  const xOf = (i) => pad.l + (i / Math.max(n - 1, 1)) * plotW;
  const yOf = (val) => pad.t + (1 - (val - minY) / (maxY - minY)) * plotH;

  // Grid lines
  ctx.font = "12px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = pal.muted;
  ctx.strokeStyle = pal.border;
  ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {
    const val = minY + (g / 4) * (maxY - minY);
    const y = yOf(val);
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(w - pad.r, y);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(val.toFixed(2) + "x", pad.l - 6, y + 4);
  }

  // X axis date ticks
  const tickCount = Math.min(6, Math.max(3, Math.floor(plotW / 120)));
  ctx.textAlign = "center";
  for (let t = 0; t < tickCount; t++) {
    const idx = Math.round((t / (tickCount - 1)) * (n - 1));
    ctx.fillText(dates[idx].slice(0, 7), xOf(idx), h - 6);
  }

  // Plot lines
  activeLines.forEach((line) => {
    ctx.save();
    ctx.strokeStyle = line.color;
    ctx.lineWidth = line.width;
    if (line.dashed) ctx.setLineDash([4, 4]);
    ctx.beginPath();
    let started = false;
    line.nav.forEach((val, i) => {
      if (val == null) return;
      const x = xOf(i), y = yOf(val);
      if (!started) { ctx.moveTo(x, y); started = true; }
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();
  });

  // Crosshair on Equity
  if (hoverIndex >= 0 && hoverIndex < n) {
    const hx = xOf(hoverIndex);
    ctx.save();
    ctx.strokeStyle = pal.muted;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(hx, pad.t);
    ctx.lineTo(hx, h - pad.b);
    ctx.stroke();
    ctx.restore();
    activeLines.forEach((line) => {
      const val = line.nav[hoverIndex];
      if (val == null) return;
      ctx.beginPath();
      ctx.fillStyle = line.color;
      ctx.arc(hx, yOf(val), 3.5, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  // --- Drawdown Canvas ---
  const dd = prepCanvas(ddCanvas, 140);
  const ddPad = { l: 52, r: 16, t: 10, b: 22 };
  const ddW = dd.w - ddPad.l - ddPad.r;
  const ddH = dd.h - ddPad.t - ddPad.b;

  let minDD = -10;
  activeLines.forEach((line) => {
    if (!line.dd) return;
    line.dd.forEach((val) => { if (val != null && val < minDD) minDD = val; });
  });
  minDD = Math.floor(minDD / 5) * 5 - 2;
  const xDD = (i) => ddPad.l + (i / Math.max(n - 1, 1)) * ddW;
  const yDD = (val) => ddPad.t + ((0 - val) / (0 - minDD)) * ddH;

  dd.ctx.font = "12px ui-monospace, SFMono-Regular, Menlo, monospace";
  dd.ctx.fillStyle = pal.muted;
  dd.ctx.strokeStyle = pal.border;
  dd.ctx.lineWidth = 1;
  [0, minDD / 2, minDD].forEach((val) => {
    const y = yDD(val);
    dd.ctx.beginPath();
    dd.ctx.moveTo(ddPad.l, y);
    dd.ctx.lineTo(dd.w - ddPad.r, y);
    dd.ctx.stroke();
    dd.ctx.textAlign = "right";
    dd.ctx.fillText(val.toFixed(0) + "%", ddPad.l - 6, y + 4);
  });

  // -8% de-risk threshold reference line
  if (minDD < -8) {
    dd.ctx.save();
    dd.ctx.strokeStyle = pal.warning;
    dd.ctx.setLineDash([4, 3]);
    dd.ctx.beginPath();
    dd.ctx.moveTo(ddPad.l, yDD(-8));
    dd.ctx.lineTo(dd.w - ddPad.r, yDD(-8));
    dd.ctx.stroke();
    dd.ctx.restore();
  }

  activeLines.forEach((line) => {
    if (!line.dd) return;
    dd.ctx.save();
    dd.ctx.strokeStyle = line.color;
    dd.ctx.lineWidth = line.width;
    dd.ctx.beginPath();
    line.dd.forEach((val, i) => {
      if (val == null) return;
      const x = xDD(i), y = yDD(val);
      if (i === 0) dd.ctx.moveTo(x, y);
      else dd.ctx.lineTo(x, y);
    });
    dd.ctx.stroke();
    dd.ctx.restore();
  });

  if (hoverIndex >= 0 && hoverIndex < n) {
    const hx = xDD(hoverIndex);
    dd.ctx.save();
    dd.ctx.strokeStyle = pal.muted;
    dd.ctx.setLineDash([3, 3]);
    dd.ctx.beginPath();
    dd.ctx.moveTo(hx, ddPad.t);
    dd.ctx.lineTo(hx, dd.h - ddPad.b);
    dd.ctx.stroke();
    dd.ctx.restore();
  }

  // Update hover readout text
  const ro = document.getElementById("hover-readout");
  if (hoverIndex >= 0 && hoverIndex < n) {
    const parts = activeLines.slice(0, 4).map((l) => {
      const nv = l.nav[hoverIndex];
      const dv = l.dd ? l.dd[hoverIndex] : null;
      return `${l.label.split("(")[0].trim()}: ${nv != null ? nv.toFixed(2) + "x" : "-"}${dv != null ? " (" + dv.toFixed(1) + "%)" : ""}`;
    });
    ro.textContent = `${dates[hoverIndex]} | ` + parts.join(" · ");
  }

  // Attach hover handlers once
  if (!eqCanvas.dataset.bound) {
    const onMove = (e) => {
      const rect = eqCanvas.getBoundingClientRect();
      const relX = e.clientX - rect.left - pad.l;
      const ratio = Math.max(0, Math.min(1, relX / Math.max(rect.width - pad.l - pad.r, 1)));
      hoverIndex = Math.round(ratio * (n - 1));
      drawEquityAndDD();
    };
    const onLeave = () => {
      hoverIndex = -1;
      document.getElementById("hover-readout").textContent = "移动鼠标至图表查看明细";
      drawEquityAndDD();
    };
    eqCanvas.addEventListener("mousemove", onMove);
    ddCanvas.addEventListener("mousemove", onMove);
    eqCanvas.addEventListener("mouseleave", onLeave);
    ddCanvas.addEventListener("mouseleave", onLeave);
    eqCanvas.dataset.bound = "1";
  }
}

function drawExposureChart() {
  const canvas = document.getElementById("canvas-exposure");
  if (!canvas || canvas.offsetParent === null) return;
  const pal = getPalette();
  const v = DATA.variants[activeVariantIdx];
  const n = DATA.dates.length;
  const { ctx, w, h } = prepCanvas(canvas, 230);
  const pad = { l: 42, r: 12, t: 10, b: 22 };
  const plotW = w - pad.l - pad.r;
  const plotH = h - pad.t - pad.b;

  const layers = exposureMode === "market"
    ? [
        { label: "美股 US", arr: v.exp_us, color: pal.charts[0] },
        { label: "港股 HK", arr: v.exp_hk, color: pal.charts[1] },
        { label: "A股 CN", arr: v.exp_cn, color: pal.charts[2] },
        { label: "现金 Cash", arr: v.exp_cash, color: pal.border },
      ]
    : [
        { label: "核心轮动 Core", arr: v.exp_core, color: pal.charts[0] },
        { label: "卫星波段 Satellite", arr: v.exp_sat, color: pal.charts[2] },
        { label: "现金 Cash", arr: v.exp_cash, color: pal.border },
      ];

  const xOf = (i) => pad.l + (i / Math.max(n - 1, 1)) * plotW;
  const yOf = (pct) => pad.t + (1 - Math.max(0, Math.min(100, pct)) / 100) * plotH;

  const cumPrev = new Array(n).fill(0);
  layers.forEach((layer) => {
    const cumNext = cumPrev.map((p, i) => Math.min(100, p + (layer.arr[i] || 0)));
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = xOf(i), y = yOf(cumNext[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    for (let i = n - 1; i >= 0; i--) {
      ctx.lineTo(xOf(i), yOf(cumPrev[i]));
    }
    ctx.closePath();
    ctx.fillStyle = layer.color;
    ctx.globalAlpha = 0.85;
    ctx.fill();
    ctx.globalAlpha = 1;
    for (let i = 0; i < n; i++) cumPrev[i] = cumNext[i];
  });

  ctx.font = "12px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = pal.muted;
  ctx.textAlign = "right";
  [0, 50, 100].forEach((p) => ctx.fillText(p + "%", pad.l - 5, yOf(p) + 4));
  ctx.textAlign = "center";
  [0, Math.floor(n / 2), n - 1].forEach((idx) => ctx.fillText(DATA.dates[idx].slice(0, 7), xOf(idx), h - 5));

  document.getElementById("exposure-legend").innerHTML = layers.map((l) => `
    <span class="flex items-center gap-1.5"><span class="w-2.5 h-2.5 rounded-sm inline-block" style="background:${l.color}"></span>${l.label}</span>
  `).join("");
}

function renderMonthlyHeatmap() {
  const v = DATA.variants[activeVariantIdx];
  document.getElementById("heatmap-variant-name").textContent = v.name;
  const header = `<thead><tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
    <th class="py-1.5 px-1.5 text-left font-medium">年份</th>
    ${Array.from({ length: 12 }, (_, i) => `<th class="py-1.5 px-1 font-medium">${i + 1}月</th>`).join("")}
    <th class="py-1.5 px-1.5 text-right font-medium">全年</th>
  </tr></thead>`;

  const cellStyle = (val) => {
    if (val == null) return `background: transparent; color: var(--muted-foreground);`;
    const intensity = Math.min(0.45, Math.abs(val) / 14);
    const col = val >= 0 ? `color-mix(in srgb, var(--success) ${Math.round(intensity * 100)}%, transparent)` : `color-mix(in srgb, var(--error) ${Math.round(intensity * 100)}%, transparent)`;
    return `background: ${col};`;
  };

  const body = `<tbody>` + v.monthly_returns.map((row) => `
    <tr class="border-b border-[var(--border)] last:border-0">
      <td class="py-1.5 px-1.5 text-left font-mono font-medium">${row.year}</td>
      ${row.months.map((m) => `<td class="heat-cell py-1.5 px-1 rounded-sm font-mono" style="${cellStyle(m)}">${m == null ? "—" : (m >= 0 ? "+" : "") + m.toFixed(1)}</td>`).join("")}
      <td class="heat-cell py-1.5 px-1.5 text-right font-mono font-semibold ${row.ytd >= 0 ? "text-[var(--success)]" : "text-[var(--error)]"}">${fmtSigned(row.ytd)}</td>
    </tr>
  `).join("") + `</tbody>`;
  document.getElementById("heatmap-table").innerHTML = header + body;
}

function renderVariantsTable() {
  const tbody = document.getElementById("variants-tbody");
  tbody.innerHTML = DATA.variants.map((v, idx) => {
    const m = v.metrics;
    const isSel = idx === activeVariantIdx;
    return `
      <tr class="variant-row border-b border-[var(--border)] last:border-0 cursor-pointer transition ${isSel ? "bg-[var(--content)] font-medium" : "hover:bg-[var(--content)]"}" data-idx="${idx}">
        <td class="py-2.5 pr-3">${isSel ? "● " : ""}${v.name}</td>
        <td class="py-2.5 pr-3 text-right font-mono ${m.total_return >= 0 ? "text-[var(--success)]" : "text-[var(--error)]"}">${fmtSigned(m.total_return)}</td>
        <td class="py-2.5 pr-3 text-right font-mono">${fmtSigned(m.cagr)}</td>
        <td class="py-2.5 pr-3 text-right font-mono">${m.annual_vol.toFixed(1)}%</td>
        <td class="py-2.5 pr-3 text-right font-mono">${m.sharpe.toFixed(2)}</td>
        <td class="py-2.5 pr-3 text-right font-mono text-[var(--error)]">${m.max_drawdown.toFixed(1)}%</td>
        <td class="py-2.5 pr-3 text-right font-mono">${m.calmar.toFixed(2)}</td>
        <td class="py-2.5 pr-3 text-right font-mono">${m.avg_positions} / ${m.max_positions}</td>
        <td class="py-2.5 pr-3 text-right font-mono">${m.sat_win_rate}%</td>
        <td class="py-2.5 pr-3 text-right font-mono">${m.sat_profit_factor}</td>
        <td class="py-2.5 text-right font-mono">${m.annual_turnover}x</td>
      </tr>
    `;
  }).join("");

  tbody.querySelectorAll(".variant-row").forEach((tr) => {
    tr.addEventListener("click", () => {
      activeVariantIdx = Number(tr.dataset.idx);
      document.getElementById("global-variant-select").value = activeVariantIdx;
      renderAll();
    });
  });
}

function renderCoreScanner() {
  document.getElementById("defensive-status").textContent =
    `当前避险仓 (${DATA.meta.defensive_symbol}): ${DATA.meta.defensive_weight_now.toFixed(1)}%`;

  document.getElementById("core-scanner-tbody").innerHTML = DATA.core_scanner.map((row, idx) => {
    const scoreCls = (row.score || 0) >= 0 ? "text-[var(--success)]" : "text-[var(--error)]";
    const trendPill = row.trend_ok
      ? `<span class="px-2 py-0.5 rounded-full text-xs border border-[var(--success)] text-[var(--success)]">多头达标</span>`
      : `<span class="px-2 py-0.5 rounded-full text-xs border border-[var(--border)] text-[var(--muted-foreground)]">过滤回避</span>`;
    return `
      <tr class="border-b border-[var(--border)] last:border-0 ${row.selected ? "bg-[var(--content)]" : ""}">
        <td class="py-2 pr-3 font-mono">#${idx + 1}</td>
        <td class="py-2 pr-3"><span class="font-mono font-medium">${row.symbol}</span> <span class="text-[var(--muted-foreground)]">${row.name}</span></td>
        <td class="py-2 pr-3 font-mono">${row.market}</td>
        <td class="py-2 pr-3 text-right font-mono">${row.price != null ? row.price.toFixed(2) : "-"} <span class="text-[var(--muted-foreground)]">${row.currency}</span></td>
        <td class="py-2 pr-3 text-right font-mono font-medium ${scoreCls}">${row.score != null ? (row.score >= 0 ? "+" : "") + row.score.toFixed(3) : "-"}</td>
        <td class="py-2 pr-3 text-center">${trendPill}</td>
        <td class="py-2 pr-3 text-right font-mono">${row.vol_20d != null ? row.vol_20d.toFixed(1) + "%" : "-"}</td>
        <td class="py-2 text-right font-mono font-semibold">${row.target_weight > 0 ? row.target_weight.toFixed(1) + "%" : "—"}</td>
      </tr>
    `;
  }).join("");
}

function renderSatelliteScanner() {
  const mkt = document.getElementById("sat-filter-market").value;
  const trd = document.getElementById("sat-filter-trend").value;
  const q = document.getElementById("sat-search").value.trim().toLowerCase();

  const rows = DATA.satellite_scanner.filter((r) => {
    if (mkt !== "ALL" && r.market !== mkt) return false;
    if (trd === "UP" && !r.uptrend) return false;
    if (trd === "HELD" && !r.held) return false;
    if (q && !r.symbol.toLowerCase().includes(q) && !r.name.toLowerCase().includes(q)) return false;
    return true;
  });

  document.getElementById("sat-scanner-tbody").innerHTML = rows.map((r) => {
    const rsCls = (r.rs_20d || 0) >= 0 ? "text-[var(--success)]" : "text-[var(--error)]";
    const statusBadge = r.held
      ? `<span class="px-2 py-0.5 rounded bg-[var(--primary)] text-[var(--primary-foreground)] font-medium">持仓中</span>`
      : (r.uptrend && r.rsi6 != null && r.rsi6 < 38
          ? `<span class="px-2 py-0.5 rounded border border-[var(--warning)] text-[var(--warning)]">回调关注</span>`
          : (r.uptrend ? `<span class="text-[var(--success)]">多头观察</span>` : `<span class="text-[var(--muted-foreground)]">趋势外</span>`));
    return `
      <tr class="border-b border-[var(--border)] last:border-0">
        <td class="py-2 pr-3"><span class="font-mono font-medium">${r.symbol}</span> <span class="text-[var(--muted-foreground)]">${r.name}</span></td>
        <td class="py-2 pr-3 font-mono text-[var(--muted-foreground)]">${r.market} · ${r.asset_type}</td>
        <td class="py-2 pr-3 text-right font-mono">${r.price.toFixed(2)} ${r.currency}</td>
        <td class="py-2 pr-3 text-right font-mono">$${r.lot_cost_base.toLocaleString()}</td>
        <td class="py-2 pr-3 text-center">${r.uptrend ? '<span class="text-[var(--success)]">MA20&gt;MA60</span>' : '<span class="text-[var(--muted-foreground)]">非多头</span>'}</td>
        <td class="py-2 pr-3 text-right font-mono">${r.rsi6 != null ? r.rsi6.toFixed(1) : "-"}</td>
        <td class="py-2 pr-3 text-right font-mono">${r.atr_pct != null ? r.atr_pct.toFixed(2) + "%" : "-"}</td>
        <td class="py-2 pr-3 text-right font-mono ${rsCls}">${r.rs_20d != null ? fmtSigned(r.rs_20d) : "-"}</td>
        <td class="py-2 text-right">${statusBadge}</td>
      </tr>
    `;
  }).join("") || `<tr><td colspan="9" class="py-4 text-center text-[var(--muted-foreground)]">无匹配标的</td></tr>`;
}

function renderAuditAndTrades() {
  const v = DATA.variants[activeVariantIdx];
  const exitBox = document.getElementById("exit-breakdown-box");
  if (!v.exit_breakdown.length) {
    exitBox.innerHTML = `<div class="text-[var(--muted-foreground)]">暂无出场记录</div>`;
  } else {
    const maxAbs = Math.max(...v.exit_breakdown.map((x) => Math.abs(x.pnl)), 1);
    exitBox.innerHTML = v.exit_breakdown.map((x) => {
      const pct = Math.min(100, Math.abs(x.pnl) / maxAbs * 100);
      const col = x.pnl >= 0 ? "var(--success)" : "var(--error)";
      return `
        <div class="space-y-1">
          <div class="flex justify-between gap-2">
            <span class="font-mono font-medium">${x.reason} <span class="text-[var(--muted-foreground)]">(${x.count}笔 · 胜率 ${x.win_rate}%)</span></span>
            <span class="font-mono font-semibold" style="color:${col}">${x.pnl >= 0 ? "+" : ""}$${x.pnl.toLocaleString()}</span>
          </div>
          <div class="h-1.5 w-full rounded-full bg-[var(--content)] overflow-hidden">
            <div class="h-full rounded-full" style="width:${pct}%; background:${col}"></div>
          </div>
        </div>
      `;
    }).join("");
  }

  const mktBox = document.getElementById("market-audit-box");
  mktBox.innerHTML = ["US", "HK", "CN"].map((m) => {
    const pnl = v.market_pnl[m] || 0;
    const fee = v.market_fees[m] || 0;
    return `
      <div class="p-3 rounded-lg bg-[var(--content)] border border-[var(--border)] flex items-center justify-between">
        <div>
          <div class="font-semibold">${m === "US" ? "美股市场 (US)" : (m === "HK" ? "港股市场 (HK)" : "A股市场 (CN)")}</div>
          <div class="text-[var(--muted-foreground)] mt-0.5">累计佣金 + 印花税：$${fee.toLocaleString()}</div>
        </div>
        <div class="font-mono font-semibold ${pnl >= 0 ? "text-[var(--success)]" : "text-[var(--error)]"}">${pnl >= 0 ? "+" : ""}$${pnl.toLocaleString()}</div>
      </div>
    `;
  }).join("");

  renderTradesTable();
}

function renderTradesTable() {
  const v = DATA.variants[activeVariantIdx];
  const sl = document.getElementById("trade-filter-sleeve").value;
  const mkt = document.getElementById("trade-filter-market").value;
  const side = document.getElementById("trade-filter-side").value;
  const q = document.getElementById("trade-search").value.trim().toLowerCase();

  const rows = v.trades.filter((t) => {
    if (sl !== "ALL" && t.sleeve !== sl) return false;
    if (mkt !== "ALL" && t.market !== mkt) return false;
    if (side !== "ALL" && t.side !== side) return false;
    if (q && !t.symbol.toLowerCase().includes(q) && !t.name.toLowerCase().includes(q) && !t.reason.toLowerCase().includes(q)) return false;
    return true;
  });

  document.getElementById("trades-tbody").innerHTML = rows.slice(0, 80).map((t) => {
    const sideCls = t.side === "BUY" ? "text-[var(--success)]" : "text-[var(--error)]";
    const pnlText = t.side === "SELL"
      ? `<span class="${t.pnl >= 0 ? "text-[var(--success)]" : "text-[var(--error)]"}">${t.pnl >= 0 ? "+" : ""}$${t.pnl.toLocaleString()}</span>`
      : `<span class="text-[var(--muted-foreground)]">—</span>`;
    return `
      <tr class="border-b border-[var(--border)] last:border-0">
        <td class="py-2 pr-3 font-mono">${t.date}</td>
        <td class="py-2 pr-3 font-mono text-[var(--muted-foreground)]">${t.signal_date}</td>
        <td class="py-2 pr-3 font-mono font-semibold ${sideCls}">${t.side}</td>
        <td class="py-2 pr-3 font-mono text-[var(--muted-foreground)]">${t.sleeve}</td>
        <td class="py-2 pr-3"><span class="font-mono">${t.symbol}</span> <span class="text-[var(--muted-foreground)]">${t.name}</span></td>
        <td class="py-2 pr-3 text-right font-mono">${t.shares.toLocaleString()}</td>
        <td class="py-2 pr-3 text-right font-mono">${t.price.toFixed(2)} ${t.currency}</td>
        <td class="py-2 pr-3 text-right font-mono">$${t.notional.toLocaleString()}</td>
        <td class="py-2 pr-3 text-right font-mono text-[var(--muted-foreground)]">$${t.fee.toFixed(1)}</td>
        <td class="py-2 pr-3 text-right font-mono">${pnlText}</td>
        <td class="py-2 font-mono text-[var(--muted-foreground)]">${t.reason}</td>
      </tr>
    `;
  }).join("") || `<tr><td colspan="11" class="py-4 text-center text-[var(--muted-foreground)]">无匹配交易记录</td></tr>`;
}

function renderSimulator() {
  const cap = Number(document.getElementById("sim-cap").value);
  const corePct = Number(document.getElementById("sim-split").value);
  const satPct = 100 - corePct;
  const riskPct = Number(document.getElementById("sim-risk").value);
  const cnPct = Number(document.getElementById("sim-cn").value);

  document.getElementById("sim-cap-val").textContent = "$" + cap.toLocaleString();
  document.getElementById("sim-split-val").textContent = `${corePct}% / ${satPct}%`;
  document.getElementById("sim-risk-val").textContent = riskPct.toFixed(1) + "%";
  document.getElementById("sim-cn-val").textContent = cnPct + "%";

  const coreBudget = cap * corePct / 100;
  const satBudget = cap * satPct / 100;
  const maxSingleSat = cap * 0.10;
  const maxSingleLoss = cap * riskPct / 100;
  const cnCap = cap * cnPct / 100;
  const osCap = cap - cnCap;

  document.getElementById("sim-summary").innerHTML = `
    <div class="flex justify-between"><span class="text-[var(--muted-foreground)]">核心轮动总预算</span><span class="font-mono font-medium">$${coreBudget.toLocaleString()}</span></div>
    <div class="flex justify-between"><span class="text-[var(--muted-foreground)]">卫星波段总预算</span><span class="font-mono font-medium">$${satBudget.toLocaleString()}</span></div>
    <div class="flex justify-between"><span class="text-[var(--muted-foreground)]">卫星单票上限 (10%)</span><span class="font-mono font-semibold text-[var(--primary)]">$${maxSingleSat.toLocaleString()}</span></div>
    <div class="flex justify-between"><span class="text-[var(--muted-foreground)]">单笔硬止损最大亏损</span><span class="font-mono text-[var(--error)]">-$${maxSingleLoss.toLocaleString()}</span></div>
    <div class="flex justify-between pt-2 border-t border-[var(--border)]"><span class="text-[var(--muted-foreground)]">分池：境内A股 / 海外</span><span class="font-mono">$${cnCap.toLocaleString()} / $${osCap.toLocaleString()}</span></div>
  `;

  // Check highest lot-cost HK & CN stocks against single-position cap
  const highLot = DATA.satellite_scanner
    .filter((x) => x.market === "HK" || x.market === "CN")
    .sort((a, b) => b.lot_cost_base - a.lot_cost_base)
    .slice(0, 14);

  document.getElementById("sim-lot-tbody").innerHTML = highLot.map((r) => {
    const lots = Math.floor(maxSingleSat / Math.max(r.lot_cost_base, 1));
    let verdict = `<span class="text-[var(--success)]">充裕 (${lots}手)</span>`;
    if (lots === 0) verdict = `<span class="text-[var(--error)] font-medium">1手超限，建议换ETF</span>`;
    else if (lots === 1) verdict = `<span class="text-[var(--warning)]">仅够1手，调仓略紧</span>`;
    return `
      <tr class="border-b border-[var(--border)] last:border-0">
        <td class="py-2 pr-3"><span class="font-mono font-medium">${r.symbol}</span> <span class="text-[var(--muted-foreground)]">${r.name}</span></td>
        <td class="py-2 pr-3 font-mono">${r.market}</td>
        <td class="py-2 pr-3 text-right font-mono">${r.price.toFixed(2)} ${r.currency}</td>
        <td class="py-2 pr-3 text-right font-mono">${r.lot_size}</td>
        <td class="py-2 pr-3 text-right font-mono">$${r.lot_cost_base.toLocaleString()}</td>
        <td class="py-2 pr-3 text-right font-mono">${lots}</td>
        <td class="py-2 text-right">${verdict}</td>
      </tr>
    `;
  }).join("");
}

function renderEmailPreview() {
  const subjEl = document.getElementById("prev-subject");
  const bodyEl = document.getElementById("email-preview-body");
  if (!subjEl || !bodyEl) return;

  const v = DATA.variants[activeVariantIdx] || DATA.variants[0];
  const m = v.metrics;
  const orderCnt = (v.pending_orders || []).length;
  const actionTag = orderCnt > 0 ? `⚡${orderCnt}笔调仓信号` : "维持现仓";
  subjEl.textContent = `[跨市场量化日报 ${DATA.meta.end_date}] ${actionTag} · 回撤 ${m.current_dd.toFixed(1)}%`;

  const ordersHtml = orderCnt > 0
    ? `<table class="w-full text-left border-collapse"><thead><tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]"><th class="py-1 pr-2">方向</th><th class="py-1 pr-2">代码</th><th class="py-1 pr-2">名称</th><th class="py-1 pr-2">金额</th><th class="py-1">原因</th></tr></thead><tbody>` +
      v.pending_orders.map((o) => `<tr class="border-b border-[var(--border)] last:border-0"><td class="py-1 pr-2 font-semibold ${o.side === "BUY" ? "text-[var(--success)]" : "text-[var(--error)]"}">${o.side}</td><td class="py-1 pr-2 font-mono">${o.symbol}</td><td class="py-1 pr-2">${o.name}</td><td class="py-1 pr-2 font-mono">${o.amount}</td><td class="py-1 text-[var(--muted-foreground)]">${o.reason}</td></tr>`).join("") +
      `</tbody></table>`
    : `<div class="text-[var(--muted-foreground)]">✅ 无新买卖调仓信号，下一交易日开盘维持当前持仓即可。</div>`;

  const posHtml = (v.positions || []).length > 0
    ? `<table class="w-full text-left border-collapse"><thead><tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]"><th class="py-1 pr-2">层</th><th class="py-1 pr-2">代码</th><th class="py-1 pr-2">名称</th><th class="py-1 pr-2 text-right">最新价</th><th class="py-1 pr-2 text-right">占比</th><th class="py-1 text-right">浮盈</th></tr></thead><tbody>` +
      v.positions.map((p) => `<tr class="border-b border-[var(--border)] last:border-0"><td class="py-1 pr-2">${p.sleeve}</td><td class="py-1 pr-2 font-mono font-medium">${p.symbol}</td><td class="py-1 pr-2">${p.name}</td><td class="py-1 pr-2 text-right font-mono">${p.raw_price.toFixed(2)} ${p.currency}</td><td class="py-1 pr-2 text-right font-mono">${p.weight.toFixed(1)}%</td><td class="py-1 text-right font-mono font-medium ${p.pnl_pct >= 0 ? "text-[var(--success)]" : "text-[var(--error)]"}">${p.pnl_pct >= 0 ? "+" : ""}${p.pnl_pct.toFixed(1)}%</td></tr>`).join("") +
      `</tbody></table>`
    : `<div class="text-[var(--muted-foreground)]">当前空仓。</div>`;

  const topCore = (DATA.core_scanner || []).slice(0, 5).map((c, idx) => `
    <span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded border border-[var(--border)] bg-[var(--card)] text-[11px]">
      <span class="font-mono text-[var(--muted-foreground)]">#${idx + 1}</span>
      <span class="font-mono font-semibold text-[var(--foreground)]">${c.symbol}</span>
      <span class="text-[var(--foreground)]">${c.name || ""}</span>
      <span class="font-mono font-medium ${(c.score || 0) >= 0 ? "text-[var(--success)]" : "text-[var(--error)]"}">${(c.score || 0) >= 0 ? "+" : ""}${(c.score || 0).toFixed(3)}</span>
      <span class="font-mono ${c.trend_ok ? "text-[var(--success)]" : "text-[var(--error)]"}">${c.trend_ok ? "MA60✓" : "跌破"}</span>
    </span>
  `).join("");

  bodyEl.innerHTML = `
    <div class="rounded-lg bg-[var(--card)] border border-[var(--border)] p-3 space-y-2">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div class="font-semibold text-[var(--foreground)]">${v.name}</div>
        <span class="px-2 py-0.5 rounded-full text-[11px] font-medium ${m.derisk_now ? "text-[var(--warning)]" : "text-[var(--success)]"}" style="background:color-mix(in srgb, ${m.derisk_now ? "var(--warning)" : "var(--success)"} 15%, transparent);">
          ${m.derisk_now ? "8%回撤降仓：开启（卫星半仓）" : "8%回撤降仓：关闭（满额）"}
        </span>
      </div>
      <div class="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1 font-mono">
        <div class="p-2 rounded bg-[var(--content)]"><div class="text-[10px] text-[var(--muted-foreground)]">模型净值</div><div class="font-semibold">$${m.final_equity.toLocaleString()}</div></div>
        <div class="p-2 rounded bg-[var(--content)]"><div class="text-[10px] text-[var(--muted-foreground)]">当前回撤</div><div class="font-semibold text-[var(--error)]">${m.current_dd.toFixed(2)}%</div></div>
        <div class="p-2 rounded bg-[var(--content)]"><div class="text-[10px] text-[var(--muted-foreground)]">持仓数量</div><div class="font-semibold">${(v.positions || []).length} / ${DATA.meta.max_positions}</div></div>
        <div class="p-2 rounded bg-[var(--content)]"><div class="text-[10px] text-[var(--muted-foreground)]">年化 / 夏普</div><div class="font-semibold">+${m.cagr.toFixed(1)}% / ${m.sharpe.toFixed(2)}</div></div>
      </div>
    </div>
    <div class="rounded-lg bg-[var(--card)] border border-[var(--border)] p-3 space-y-2">
      <div class="font-semibold text-[var(--foreground)]">明日开盘调仓指令</div>
      ${ordersHtml}
    </div>
    <div class="rounded-lg bg-[var(--card)] border border-[var(--border)] p-3 space-y-2">
      <div class="font-semibold text-[var(--foreground)]">当前模拟持仓</div>
      ${posHtml}
    </div>
    <div class="rounded-lg bg-[var(--card)] border border-[var(--border)] p-3 space-y-2">
      <div class="font-semibold text-[var(--foreground)]">核心抗滞胀 ETF 动量前 5（代码 + 名称 · Top 3 入选）</div>
      <div class="flex flex-wrap gap-1.5">${topCore}</div>
    </div>
  `;
}

function renderAll() {
  renderKPIs();
  renderOverviewPanels();
  renderVariantsTable();
  renderMonthlyHeatmap();
  renderCoreScanner();
  renderSatelliteScanner();
  renderAuditAndTrades();
  renderSimulator();
  renderEmailPreview();
  drawEquityAndDD();
  drawExposureChart();
}

initHeaderAndControls();
renderAll();
window.addEventListener("resize", () => { drawEquityAndDD(); drawExposureChart(); });
window.addEventListener("themechange", () => { renderOverviewPanels(); drawEquityAndDD(); drawExposureChart(); });
</script>
</body>
</html>
"""
