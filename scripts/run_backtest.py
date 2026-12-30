#!/usr/bin/env python3
"""Run and compare cross-market strategy variants (Hybrid vs Pullback vs Breakout vs Core-Only vs Bucketed)."""

from __future__ import annotations

import argparse
import copy
import logging
from pathlib import Path

import pandas as pd

from quant_cm.config import load_strategy_config, load_universe
from quant_cm.data.store import LocalDataStore
from quant_cm.engine.backtester import CrossMarketBacktester
from quant_cm.engine.dashboard import build_dashboard_payload, save_dashboard
from quant_cm.engine.metrics import compute_metrics
from quant_cm.engine.report import generate_html_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_backtest")

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _detect_source_label(store: LocalDataStore, universe) -> str:
    sources: set[str] = set()
    for sym in list(universe.all_instruments.keys())[:10]:
        df = store.load_symbol(sym)
        if not df.empty and "source" in df.columns:
            sources.add(str(df["source"].iloc[0]))
    if not sources or sources == {"synthetic"}:
        return "合成验证数据 (Demo)"
    return "真实行情数据 (" + " + ".join(sorted(sources)) + ")"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cross-market strategy backtest comparisons.")
    parser.add_argument("--universe", default=str(PROJECT_ROOT / "config" / "universe.yaml"))
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "strategy.yaml"))
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data_store"))
    parser.add_argument("--report", default=str(PROJECT_ROOT / "reports" / "quant_dashboard.html"))
    parser.add_argument("--start", default=None, help="Override backtest start date (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="Override backtest end date (YYYY-MM-DD)")
    args = parser.parse_args()

    universe = load_universe(args.universe)
    base_cfg = load_strategy_config(args.config)
    if args.start:
        base_cfg.backtest.start_date = args.start
    if args.end:
        base_cfg.backtest.end_date = args.end

    store = LocalDataStore(args.data_dir)
    dataset = store.load_aligned_dataset(
        universe=universe,
        start_date=base_cfg.backtest.start_date,
        end_date=base_cfg.backtest.end_date,
        base_currency=base_cfg.backtest.base_currency,
    )
    logger.info(
        "Loaded aligned dataset: %d trading dates (%s ~ %s), %d instruments, base=%s",
        len(dataset.dates),
        dataset.dates[0].date(),
        dataset.dates[-1].date(),
        len(dataset.instruments),
        dataset.base_currency,
    )

    # Define comparison variants
    variants: list[tuple[str, object]] = []

    # 1. Hybrid 50/50 (Unified)
    cfg_hybrid = copy.deepcopy(base_cfg)
    cfg_hybrid.satellite_swing.mode = "hybrid"
    cfg_hybrid.backtest.account_mode = "unified"
    variants.append(("50%轮动 + 50%混合波段(统一池)", cfg_hybrid))

    # 2. Pullback-only 50/50 (Unified)
    cfg_pullback = copy.deepcopy(base_cfg)
    cfg_pullback.satellite_swing.mode = "pullback"
    cfg_pullback.backtest.account_mode = "unified"
    variants.append(("50%轮动 + 50%回调波段(统一池)", cfg_pullback))

    # 3. Breakout-only 50/50 (Unified)
    cfg_breakout = copy.deepcopy(base_cfg)
    cfg_breakout.satellite_swing.mode = "breakout"
    cfg_breakout.backtest.account_mode = "unified"
    variants.append(("50%轮动 + 50%突破波段(统一池)", cfg_breakout))

    # 4. Hybrid 50/50 (Bucketed: 35% CN onshore + 65% Overseas)
    cfg_bucketed = copy.deepcopy(base_cfg)
    cfg_bucketed.satellite_swing.mode = "hybrid"
    cfg_bucketed.backtest.account_mode = "bucketed"
    variants.append(("50%轮动 + 50%混合波段(双账户分池)", cfg_bucketed))

    # 5. Core-Only 100% (Conservative baseline)
    cfg_core_only = copy.deepcopy(base_cfg)
    cfg_core_only.portfolio.core_target_weight = 1.0
    cfg_core_only.portfolio.satellite_target_weight = 0.0
    cfg_core_only.core_rotation.max_single_weight = 0.40
    variants.append(("100%核心ETF轮动(保守基准)", cfg_core_only))

    results = []
    summaries = []
    for name, cfg in variants:
        bt = CrossMarketBacktester(universe=universe, config=cfg, dataset=dataset, name=name)
        res = bt.run()
        summary = compute_metrics(res)
        results.append(res)
        summaries.append(summary)

    # Print comparison table
    comp_df = pd.DataFrame([s.to_row() for s in summaries])
    print("\n" + "=" * 120)
    print(f"跨市场量化回测对比 ({dataset.dates[0].date()} ~ {dataset.dates[-1].date()}, 基准币种={base_cfg.backtest.base_currency})")
    print("=" * 120)
    print(comp_df.to_string(index=False))

    primary_sum = summaries[0]
    print("\n--- 主方案平均敞口分布 ---")
    print(
        f"美股(US): {primary_sum.avg_us_weight:.1%} | "
        f"港股(HK): {primary_sum.avg_hk_weight:.1%} | "
        f"A股(CN): {primary_sum.avg_cn_weight:.1%} | "
        f"现金(Cash): {primary_sum.avg_cash_weight:.1%} | "
        f"回撤降仓天数占比: {primary_sum.derisk_days_pct:.1%}"
    )

    # Build standalone interactive frontend dashboard + telemetry JSON
    report_path = Path(args.report)
    source_label = _detect_source_label(store, universe)
    payload = build_dashboard_payload(
        universe=universe,
        base_cfg=base_cfg,
        dataset=dataset,
        results=results,
        summaries=summaries,
        data_source_label=source_label,
    )
    json_path = report_path.parent / "dashboard_data.json"
    out_path = save_dashboard(payload, html_path=report_path, json_path=json_path)
    print(f"\n前端交互式看板已生成: {out_path}")
    print(f"结构化看板数据已导出: {json_path}")

    # Save primary trades CSV for inspection
    trades_csv = report_path.parent / "primary_trades.csv"
    results[0].trades.to_csv(trades_csv, index=False)
    print(f"主方案逐笔成交明细已保存: {trades_csv}\n")


if __name__ == "__main__":
    main()
