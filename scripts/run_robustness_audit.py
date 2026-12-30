#!/usr/bin/env python3
"""In-Sample / Out-of-Sample Validation & Parameter Sensitivity Robustness Audit.

Tests the B1 Crisis-Alpha + 50/50 Breakout strategy (and Baseline A control) across:
  1. Standalone IS (2020-2023) vs Cold-Start OOS (2024-2026) with clean pre-window warmup
  2. Continuous 7-year equity sliced into IS (2020-2023) vs OOS (2024-2026)
  3. 2D Parameter Sensitivity Grid 1: Core Rotation (rebalance_freq_days x top_k)
  4. 2D Parameter Sensitivity Grid 2: Satellite Breakout (breakout_window x trailing_stop_atr)
  5. 2D Parameter Sensitivity Grid 3: Core Momentum Lookback ((short,long) x trend_ma_window)
  6. Execution Friction & Drawdown Overlay Stress Test (slippage 1x/2x/3x x derisk threshold)

Outputs structured JSON (reports/robustness_audit.json) and a summary printout.
"""

from __future__ import annotations

import copy
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant_cm.config import StrategyConfig, UniverseConfig, load_strategy_config, load_universe
from quant_cm.data.store import LocalDataStore, MarketDataset
from quant_cm.engine.backtester import BacktestResult, CrossMarketBacktester
from quant_cm.engine.metrics import compute_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_robustness_audit")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Globals populated per worker process via initializer for fast multiprocessing
_WORKER_DS: MarketDataset | None = None
_WORKER_UNIVERSE: UniverseConfig | None = None
_WORKER_BASE_CFG: StrategyConfig | None = None


def _init_worker(data_dir: str, universe_path: str, cfg_path: str, start: str, end: str) -> None:
    global _WORKER_DS, _WORKER_UNIVERSE, _WORKER_BASE_CFG
    _WORKER_UNIVERSE = load_universe(universe_path)
    _WORKER_BASE_CFG = load_strategy_config(cfg_path)
    _WORKER_BASE_CFG.satellite_swing.mode = "breakout"
    _WORKER_BASE_CFG.backtest.account_mode = "unified"
    _WORKER_BASE_CFG.backtest.start_date = start
    _WORKER_BASE_CFG.backtest.end_date = end
    store = LocalDataStore(data_dir)
    _WORKER_DS = store.load_aligned_dataset(
        universe=_WORKER_UNIVERSE,
        start_date=start,
        end_date=end,
        base_currency=_WORKER_BASE_CFG.backtest.base_currency,
    )


def _slice_result_after(res: BacktestResult, eval_start: str) -> BacktestResult:
    """Slice equity curve & trades cleanly to [eval_start, end] and recompute drawdown on the slice."""
    eq_df = res.equity_curve.loc[pd.Timestamp(eval_start):].copy()
    eq = eq_df["equity"].astype(float)
    peak = eq.cummax()
    eq_df["drawdown"] = (eq / peak) - 1.0
    trades = res.trades
    if not trades.empty:
        trades = trades[pd.to_datetime(trades["date"]) >= pd.Timestamp(eval_start)].copy()
    return BacktestResult(
        name=res.name,
        config=res.config,
        equity_curve=eq_df,
        trades=trades,
        pending_next_day=res.pending_next_day,
        final_positions=res.final_positions,
    )


def _eval_slice_metrics(res: BacktestResult, start: str, end: str) -> dict[str, Any]:
    eq_df = res.equity_curve.loc[pd.Timestamp(start):pd.Timestamp(end)].copy()
    eq = eq_df["equity"].astype(float)
    peak = eq.cummax()
    eq_df["drawdown"] = (eq / peak) - 1.0
    trades = res.trades
    if not trades.empty:
        dts = pd.to_datetime(trades["date"])
        trades = trades[(dts >= pd.Timestamp(start)) & (dts <= pd.Timestamp(end))].copy()
    sliced = BacktestResult(res.name, res.config, eq_df, trades, [], [])
    s = compute_metrics(sliced)
    return {
        "total_return": round(s.total_return * 100.0, 2),
        "cagr": round(s.cagr * 100.0, 2),
        "annual_vol": round(s.annual_vol * 100.0, 2),
        "sharpe": round(s.sharpe, 2),
        "sortino": round(s.sortino, 2),
        "max_drawdown": round(s.max_drawdown * 100.0, 2),
        "calmar": round(s.calmar, 2),
        "sat_win_rate": round(s.sat_win_rate * 100.0, 1),
        "sat_profit_factor": round(min(s.sat_profit_factor, 99.9), 2),
        "num_trades": s.num_trades,
        "annual_turnover": round(s.annual_turnover, 2),
        "derisk_days_pct": round(s.derisk_days_pct * 100.0, 1),
        "max_positions": s.max_positions,
    }


def _run_grid_task(task: dict[str, Any]) -> dict[str, Any]:
    assert _WORKER_DS is not None and _WORKER_UNIVERSE is not None and _WORKER_BASE_CFG is not None
    cfg = copy.deepcopy(_WORKER_BASE_CFG)
    params = task["params"]

    for section, updates in params.items():
        if section == "slippage_mult":
            mult = float(updates)
            for rule in cfg.market_rules.values():
                rule.slippage_bps = rule.slippage_bps * mult
        elif section == "derisk_threshold":
            val = updates
            if val is None:
                cfg.portfolio.drawdown_derisk_threshold = 0.99
                cfg.portfolio.drawdown_recover_threshold = 0.98
            else:
                cfg.portfolio.drawdown_derisk_threshold = float(val)
                cfg.portfolio.drawdown_recover_threshold = float(val) * 0.5
        else:
            obj = getattr(cfg, section)
            for k, v in updates.items():
                setattr(obj, k, v)

    # Warmup to exact 2020-01-02 index
    warmup_idx = int(_WORKER_DS.dates.searchsorted(pd.Timestamp("2020-01-02")))
    res = CrossMarketBacktester(_WORKER_UNIVERSE, cfg, _WORKER_DS, name=task["label"]).run(warmup_days=warmup_idx)
    res_full = _slice_result_after(res, "2020-01-02")
    full_m = _eval_slice_metrics(res_full, "2020-01-02", "2026-12-29")
    is_m = _eval_slice_metrics(res_full, "2020-01-02", "2023-12-29")
    oos_m = _eval_slice_metrics(res_full, "2024-01-02", "2026-12-29")

    return {
        "grid": task["grid"],
        "row_idx": task["row_idx"],
        "col_idx": task["col_idx"],
        "row_label": task["row_label"],
        "col_label": task["col_label"],
        "is_default": task.get("is_default", False),
        "full": full_m,
        "is": is_m,
        "oos": oos_m,
    }


def _downsample_curve(res: BacktestResult, max_pts: int = 220) -> dict[str, Any]:
    eq_df = res.equity_curve
    eq = eq_df["equity"].astype(float)
    dd = eq_df["drawdown"].astype(float) * 100.0
    n = len(eq)
    stride = max(1, n // max_pts)
    idxs = list(range(0, n, stride))
    if idxs[-1] != n - 1:
        idxs.append(n - 1)
    init = float(eq.iloc[0])
    return {
        "dates": [str(pd.Timestamp(eq.index[i]).date()) for i in idxs],
        "nav": [round(float(eq.iloc[i]) / init, 4) for i in idxs],
        "dd": [round(float(dd.iloc[i]), 2) for i in idxs],
    }


def _benchmark_curve(ds: MarketDataset, sym: str, dates: list[str]) -> list[float]:
    s = ds.base_adj_close[sym].ffill().bfill()
    ts = [pd.Timestamp(d) for d in dates]
    vals = [float(s.asof(t)) for t in ts]
    base = vals[0] if vals[0] > 0 else 1.0
    return [round(v / base, 4) for v in vals]


def run_standalone_window(
    store: LocalDataStore,
    u_b1: UniverseConfig,
    u_a: UniverseConfig,
    base_cfg: StrategyConfig,
    warmup_start: str,
    eval_start: str,
    eval_end: str,
    window_label: str,
) -> dict[str, Any]:
    """Run clean cold-start standalone backtests (fresh $200k cash at eval_start, indicators warmed up prior)."""
    ds = store.load_aligned_dataset(u_b1, warmup_start, eval_end, base_cfg.backtest.base_currency)
    warmup_idx = int(ds.dates.searchsorted(pd.Timestamp(eval_start)))

    specs = [
        ("B1_unified", "B1 抗滞胀+突破(统一池)", u_b1, "breakout", "unified", 0.5, 0.5),
        ("A_unified", "A 原核心池+突破(统一池)", u_a, "breakout", "unified", 0.5, 0.5),
        ("B1_bucketed", "B1 抗滞胀+突破(双账户分池)", u_b1, "breakout", "bucketed", 0.5, 0.5),
        ("B1_core_only", "B1 100%抗滞胀核心轮动", u_b1, "breakout", "unified", 1.0, 0.0),
        ("A_core_only", "A 100%原核心轮动", u_a, "breakout", "unified", 1.0, 0.0),
    ]

    variants: dict[str, Any] = {}
    ref_dates: list[str] = []
    for key, label, u_obj, mode, acct, cw, sw in specs:
        cfg = copy.deepcopy(base_cfg)
        cfg.satellite_swing.mode = mode
        cfg.backtest.account_mode = acct
        cfg.portfolio.core_target_weight = cw
        cfg.portfolio.satellite_target_weight = sw
        if sw == 0.0:
            cfg.core_rotation.max_single_weight = 0.40
        res_raw = CrossMarketBacktester(u_obj, cfg, ds, name=label).run(warmup_days=warmup_idx)
        res = _slice_result_after(res_raw, eval_start)
        curve = _downsample_curve(res)
        if not ref_dates:
            ref_dates = curve["dates"]
        variants[key] = {
            "label": label,
            "metrics": _eval_slice_metrics(res, eval_start, eval_end),
            "nav": curve["nav"],
            "dd": curve["dd"],
        }

    # Add SPY benchmark metrics & curve on the exact same eval window
    spy_s = ds.base_adj_close["SPY"].loc[pd.Timestamp(eval_start):pd.Timestamp(eval_end)].ffill().bfill()
    spy_rets = spy_s.pct_change().dropna()
    years = max((spy_s.index[-1] - spy_s.index[0]).days / 365.25, 1e-6)
    ann_f = len(spy_rets) / years
    spy_cagr = float((spy_s.iloc[-1] / spy_s.iloc[0]) ** (1.0 / years) - 1.0)
    spy_dd = float(((spy_s / spy_s.cummax()) - 1.0).min())
    spy_sharpe = float(((spy_rets - 0.02 / ann_f).mean() / spy_rets.std()) * np.sqrt(ann_f))

    return {
        "label": window_label,
        "eval_start": eval_start,
        "eval_end": eval_end,
        "dates": ref_dates,
        "variants": variants,
        "spy": {
            "nav": _benchmark_curve(ds, "SPY", ref_dates),
            "total_return": round(float(spy_s.iloc[-1] / spy_s.iloc[0] - 1.0) * 100.0, 2),
            "cagr": round(spy_cagr * 100.0, 2),
            "sharpe": round(spy_sharpe, 2),
            "max_drawdown": round(spy_dd * 100.0, 2),
            "calmar": round(spy_cagr / abs(spy_dd), 2),
        },
    }


def main() -> None:
    u_b1_path = str(PROJECT_ROOT / "config" / "universe_crisis_alpha.yaml")
    u_a_path = str(PROJECT_ROOT / "config" / "universe.yaml")
    cfg_path = str(PROJECT_ROOT / "config" / "strategy.yaml")
    data_dir = str(PROJECT_ROOT / "data_store")

    u_b1 = load_universe(u_b1_path)
    u_a = load_universe(u_a_path)
    base_cfg = load_strategy_config(cfg_path)
    store = LocalDataStore(data_dir)

    logger.info("Step 1/2: Running clean cold-start IS (2020-2023) vs OOS (2024-2026) & Full (2020-2026)...")
    is_block = run_standalone_window(store, u_b1, u_a, base_cfg, "2019-08-01", "2020-01-02", "2023-12-29", "样本内 IS (2020–2023)")
    oos_block = run_standalone_window(store, u_b1, u_a, base_cfg, "2023-08-01", "2024-01-02", "2026-12-29", "样本外 OOS (2024–2026)")
    full_block = run_standalone_window(store, u_b1, u_a, base_cfg, "2019-08-01", "2020-01-02", "2026-12-29", "全周期 (2020–2026)")

    # Build 4 parameter sensitivity & stress test grids (all executed on B1 + 50/50 Breakout)
    tasks: list[dict[str, Any]] = []

    # Grid 1: Satellite Breakout Window x Trailing Stop ATR (5 x 5 = 25)
    bo_windows = [10, 15, 20, 30, 40]
    trail_atrs = [1.5, 2.0, 2.5, 3.0, 3.5]
    for r_i, bw in enumerate(bo_windows):
        for c_i, tr in enumerate(trail_atrs):
            tasks.append({
                "grid": "satellite_grid",
                "row_idx": r_i,
                "col_idx": c_i,
                "row_label": f"{bw}日突破",
                "col_label": f"{tr:.1f}×ATR追踪",
                "label": f"BO{bw}_TR{tr}",
                "is_default": (bw == 20 and tr == 2.5),
                "params": {"satellite_swing": {"breakout_window": bw, "trailing_stop_atr": tr}},
            })

    # Grid 2: Core Rotation Rebalance Freq x Top-K (4 x 3 = 12)
    reb_freqs = [5, 10, 15, 20]
    top_ks = [2, 3, 4]
    for r_i, rf in enumerate(reb_freqs):
        for c_i, tk in enumerate(top_ks):
            tasks.append({
                "grid": "core_grid",
                "row_idx": r_i,
                "col_idx": c_i,
                "row_label": f"每{rf}日调仓",
                "col_label": f"Top {tk}",
                "label": f"RF{rf}_TK{tk}",
                "is_default": (rf == 10 and tk == 3),
                "params": {"core_rotation": {"rebalance_freq_days": rf, "top_k": tk}},
            })

    # Grid 3: Core Momentum Lookback x Trend MA (4 x 3 = 12)
    mom_pairs = [(15, 40), (20, 50), (25, 60), (30, 90)]
    ma_wins = [40, 60, 90]
    for r_i, (ms, ml) in enumerate(mom_pairs):
        for c_i, ma in enumerate(ma_wins):
            tasks.append({
                "grid": "momentum_grid",
                "row_idx": r_i,
                "col_idx": c_i,
                "row_label": f"{ms}d/{ml}d动量",
                "col_label": f"MA{ma}过滤",
                "label": f"M{ms}_{ml}_MA{ma}",
                "is_default": (ms == 25 and ml == 60 and ma == 60),
                "params": {"core_rotation": {"momentum_short_window": ms, "momentum_long_window": ml, "trend_ma_window": ma}},
            })

    # Grid 4: Stress Test — Slippage Multiplier x Drawdown De-risk Threshold (3 x 5 = 15)
    slip_mults = [(1.0, "1×基准滑点"), (2.0, "2×双倍滑点"), (3.0, "3×极端滑点")]
    derisk_vals = [(None, "关闭降仓"), (0.06, "6%触发"), (0.08, "8%触发(当前)"), (0.10, "10%触发"), (0.12, "12%触发")]
    for r_i, (sm, slbl) in enumerate(slip_mults):
        for c_i, (dv, dlbl) in enumerate(derisk_vals):
            tasks.append({
                "grid": "stress_grid",
                "row_idx": r_i,
                "col_idx": c_i,
                "row_label": slbl,
                "col_label": dlbl,
                "label": f"SLIP{sm}_DD{dv}",
                "is_default": (sm == 1.0 and dv == 0.08),
                "params": {"slippage_mult": sm, "derisk_threshold": dv},
            })

    n_workers = min(os.cpu_count() or 4, 8)
    logger.info("Step 2/2: Running %d parameter & stress backtests across %d workers...", len(tasks), n_workers)
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(data_dir, u_b1_path, cfg_path, "2019-08-01", "2026-12-29"),
    ) as pool:
        grid_results = list(pool.map(_run_grid_task, tasks))

    # Organize grids
    grids: dict[str, dict[str, Any]] = {}
    grid_meta = {
        "satellite_grid": {
            "title": "卫星波段参数敏感性 (突破窗口 × 移动止盈ATR)",
            "rows": [f"{x}日突破" for x in bo_windows],
            "cols": [f"{x:.1f}×ATR追踪" for x in trail_atrs],
        },
        "core_grid": {
            "title": "核心轮动频率与持仓数敏感性 (调仓周期 × Top-K)",
            "rows": [f"每{x}日调仓" for x in reb_freqs],
            "cols": [f"Top {x}" for x in top_ks],
        },
        "momentum_grid": {
            "title": "核心动量周期与趋势过滤敏感性 (短/长动量 × 均线过滤)",
            "rows": [f"{s}d/{l}d动量" for s, l in mom_pairs],
            "cols": [f"MA{x}过滤" for x in ma_wins],
        },
        "stress_grid": {
            "title": "执行摩擦与回撤风控压力测试 (滑点倍率 × 降仓阈值)",
            "rows": [lbl for _, lbl in slip_mults],
            "cols": [lbl for _, lbl in derisk_vals],
        },
    }
    for gname, meta in grid_meta.items():
        cells = [x for x in grid_results if x["grid"] == gname]
        grids[gname] = {**meta, "cells": cells}

    # Compute overall plateau robustness summary across all 49 strategy parameter combinations (excluding 2x/3x stress)
    param_cells = [x for x in grid_results if x["grid"] in ("satellite_grid", "core_grid", "momentum_grid")]
    sharpes_full = [c["full"]["sharpe"] for c in param_cells]
    sharpes_oos = [c["oos"]["sharpe"] for c in param_cells]
    dds_full = [c["full"]["max_drawdown"] for c in param_cells]
    calmars_full = [c["full"]["calmar"] for c in param_cells]

    pass_sharpe_09 = sum(1 for v in sharpes_full if v >= 0.90) / len(param_cells) * 100.0
    pass_oos_08 = sum(1 for v in sharpes_oos if v >= 0.80) / len(param_cells) * 100.0
    pass_dd_18 = sum(1 for v in dds_full if v >= -18.0) / len(param_cells) * 100.0

    b1_is = is_block["variants"]["B1_unified"]["metrics"]
    b1_oos = oos_block["variants"]["B1_unified"]["metrics"]
    retention = (b1_oos["sharpe"] / b1_is["sharpe"] * 100.0) if b1_is["sharpe"] > 0 else 0.0

    stress_3x = next(
        c for c in grid_results
        if c["grid"] == "stress_grid" and c["row_idx"] == 2 and c["col_idx"] == 2
    )

    summary_stats = {
        "total_param_runs": len(param_cells),
        "total_stress_runs": len(grid_results) - len(param_cells),
        "plateau_sharpe_ge_090_pct": round(pass_sharpe_09, 1),
        "plateau_oos_sharpe_ge_080_pct": round(pass_oos_08, 1),
        "plateau_dd_within_18_pct": round(pass_dd_18, 1),
        "median_full_sharpe": round(float(np.median(sharpes_full)), 2),
        "min_full_sharpe": round(float(np.min(sharpes_full)), 2),
        "max_full_sharpe": round(float(np.max(sharpes_full)), 2),
        "median_full_calmar": round(float(np.median(calmars_full)), 2),
        "median_full_maxdd": round(float(np.median(dds_full)), 2),
        "is_oos_sharpe_retention_pct": round(retention, 1),
        "stress_3x_sharpe": stress_3x["full"]["sharpe"],
        "stress_3x_cagr": stress_3x["full"]["cagr"],
        "stress_3x_maxdd": stress_3x["full"]["max_drawdown"],
    }

    payload = {
        "meta": {
            "strategy": "B1 抗滞胀核心池(13只) + 50%突破波段",
            "baseline": "A 原核心池(10只) + 50%突破波段",
            "full_range": "2020-01-02 ~ 2026-12-29",
            "is_range": "2020-01-02 ~ 2023-12-29",
            "oos_range": "2024-01-02 ~ 2026-12-29",
            "base_currency": "USD",
            "data_source": "真实行情数据 (akshare + tushare)",
        },
        "summary": summary_stats,
        "windows": {
            "is": is_block,
            "oos": oos_block,
            "full": full_block,
        },
        "grids": grids,
    }

    out_json = PROJECT_ROOT / "reports" / "robustness_audit.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    from quant_cm.engine.robustness_dashboard import save_robustness_dashboard

    out_html = PROJECT_ROOT / "reports" / "robustness_audit.html"
    save_robustness_dashboard(payload, out_html)

    # Print crisp audit summary to stdout
    print("\n" + "=" * 115)
    print("样本内 (IS: 2020–2023) vs 独立冷启动样本外 (OOS: 2024–2026) 严格切分验证")
    print("=" * 115)
    rows = []
    for win_k, win_lbl in [("is", "IS 2020-2023"), ("oos", "OOS 2024-2026"), ("full", "全周期 2020-2026")]:
        wb = payload["windows"][win_k]
        for vk, vdata in wb["variants"].items():
            m = vdata["metrics"]
            rows.append({
                "窗口": win_lbl,
                "方案": vdata["label"],
                "总收益": f"{m['total_return']:+.1f}%",
                "CAGR": f"{m['cagr']:+.1f}%",
                "Sharpe": f"{m['sharpe']:.2f}",
                "MaxDD": f"{m['max_drawdown']:.1f}%",
                "Calmar": f"{m['calmar']:.2f}",
                "胜率": f"{m['sat_win_rate']:.1f}%",
                "盈亏比": f"{m['sat_profit_factor']:.2f}",
                "换手": f"{m['annual_turnover']:.1f}x",
            })
        sp = wb["spy"]
        rows.append({
            "窗口": win_lbl,
            "方案": "基准 SPY (标普500)",
            "总收益": f"{sp['total_return']:+.1f}%",
            "CAGR": f"{sp['cagr']:+.1f}%",
            "Sharpe": f"{sp['sharpe']:.2f}",
            "MaxDD": f"{sp['max_drawdown']:.1f}%",
            "Calmar": f"{sp['calmar']:.2f}",
            "胜率": "-",
            "盈亏比": "-",
            "换手": "0.0x",
        })
    pd.set_option("display.max_columns", 15)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n--- 参数高原稳健性总览 (49组策略参数 + 15组摩擦压力测试) ---")
    print(json.dumps(summary_stats, ensure_ascii=False, indent=2))
    print(f"\n完整稳健性审计 JSON 已保存: {out_json}")


if __name__ == "__main__":
    main()
