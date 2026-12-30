#!/usr/bin/env python3
"""Controlled A/B Experiment: Baseline Core Pool vs Crisis-Alpha Enhanced Core Pool.

Evaluates adding uncorrelated macro/inflation-hedge ETFs (DBMF, KMLM, DBC, UUP, XLE)
to the Core Rotation sleeve under identical calendar, FX, cost, lot-size, T+1, and
<=10 position guardrails, and generates a side-by-side interactive A/B dashboard.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path

import pandas as pd

from quant_cm.config import Instrument, load_strategy_config, load_universe
from quant_cm.data.store import LocalDataStore
from quant_cm.engine.backtester import BacktestResult, CrossMarketBacktester
from quant_cm.engine.dashboard import build_dashboard_payload, save_dashboard
from quant_cm.engine.metrics import PerformanceSummary, compute_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_ab_crisis_alpha")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXTRA_CRISIS_ALPHA: dict[str, Instrument] = {
    "DBMF": Instrument("DBMF", "DBi管理期货CTA ETF", "US", "USD", "ETF", 1, "CTA", "DBMF", None, "US.DBMF"),
    "KMLM": Instrument("KMLM", "Mount Lucas趋势CTA ETF", "US", "USD", "ETF", 1, "CTA", "KMLM", None, "US.KMLM"),
    "DBC": Instrument("DBC", "大宗商品综合ETF", "US", "USD", "ETF", 1, "COMMODITY", "DBC", None, "US.DBC"),
    "UUP": Instrument("UUP", "美元指数做多ETF", "US", "USD", "ETF", 1, "USD_FX", "UUP", None, "US.UUP"),
}


def yearly_returns(res: BacktestResult, initial_capital: float) -> dict[int, float]:
    eq = res.equity_curve["equity"].astype(float)
    df = pd.DataFrame({"equity": eq, "year": pd.to_datetime(eq.index).year})
    out: dict[int, float] = {}
    prev_val = float(initial_capital)
    for yr, grp in df.groupby("year"):
        end_val = float(grp["equity"].iloc[-1])
        out[int(yr)] = end_val / prev_val - 1.0
        prev_val = end_val
    return out


def make_treatment_universe(base_u, add_symbols: list[str]):
    u = copy.deepcopy(base_u)
    existing = set(u.core_symbols)
    for sym in add_symbols:
        if sym in existing:
            continue
        if sym in EXTRA_CRISIS_ALPHA:
            u.core_etfs.append(EXTRA_CRISIS_ALPHA[sym])
        else:
            u.core_etfs.append(base_u.get(sym))
    return u


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Crisis-Alpha A/B control group experiment.")
    parser.add_argument("--universe", default=str(PROJECT_ROOT / "config" / "universe.yaml"))
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "strategy.yaml"))
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data_store"))
    parser.add_argument("--start", default="2020-01-02")
    parser.add_argument("--end", default="2026-12-29")
    parser.add_argument("--report", default=str(PROJECT_ROOT / "reports" / "quant_dashboard.html"))
    parser.add_argument(
        "--featured-only",
        action="store_true",
        help="Run only the 6 featured dashboard variants (3x faster for CI / GitHub Actions)",
    )
    parser.add_argument(
        "--standalone-pages",
        action="store_true",
        help="Inject standalone Light/Dark CSS theme and global Tailwind CDN for GitHub Pages hosting",
    )
    args = parser.parse_args()

    base_u = load_universe(args.universe)
    base_cfg = load_strategy_config(args.config)
    base_cfg.backtest.start_date = args.start
    base_cfg.backtest.end_date = args.end

    # Load unified superset dataset (include UUP only if present locally)
    store = LocalDataStore(args.data_dir)
    extra_syms = ["DBMF", "KMLM", "DBC"]
    has_uup = not store.load_symbol("UUP").empty
    if has_uup:
        extra_syms.append("UUP")
    super_u = make_treatment_universe(base_u, extra_syms)
    ds = store.load_aligned_dataset(
        universe=super_u,
        start_date=args.start,
        end_date=args.end,
        base_currency=base_cfg.backtest.base_currency,
    )
    logger.info(
        "Aligned superset dataset ready: %d trading days (%s ~ %s), %d instruments.",
        len(ds.dates),
        ds.dates[0].date(),
        ds.dates[-1].date(),
        len(ds.instruments),
    )

    groups: list[tuple[str, list[str]]] = [
        ("A_原核心池(10只)", []),
        ("B1_CTA+商品(+DBMF/KMLM/DBC)", ["DBMF", "KMLM", "DBC"]),
        ("B2_CTA+商品+能源(+XLE)", ["DBMF", "KMLM", "DBC", "XLE"]),
    ]
    if has_uup:
        groups.append(("B3_CTA+商品+美元(+UUP)", ["DBMF", "KMLM", "DBC", "UUP"]))

    def _cfg_core_only(c):
        c.portfolio.core_target_weight = 1.0
        c.portfolio.satellite_target_weight = 0.0
        c.core_rotation.max_single_weight = 0.40

    def _cfg_breakout(c):
        c.satellite_swing.mode = "breakout"
        c.backtest.account_mode = "unified"

    def _cfg_hybrid(c):
        c.satellite_swing.mode = "hybrid"
        c.backtest.account_mode = "unified"

    def _cfg_bucketed_breakout(c):
        c.satellite_swing.mode = "breakout"
        c.backtest.account_mode = "bucketed"

    modes = [
        ("100%核心轮动", _cfg_core_only),
        ("50/50突破波段", _cfg_breakout),
        ("50/50混合波段", _cfg_hybrid),
        ("50/50突破(分池)", _cfg_bucketed_breakout),
    ]

    third_spec = (
        ("50/50突破波段", "B3_CTA+商品+美元(+UUP)", "[实验组B3] 50%抗滞胀(+美元) + 50%突破波段")
        if has_uup
        else ("50/50混合波段", "B1_CTA+商品(+DBMF/KMLM/DBC)", "[实验组B1-混合] 50%抗滞胀轮动 + 50%混合波段")
    )
    featured_specs = [
        ("50/50突破波段", "B1_CTA+商品(+DBMF/KMLM/DBC)", "[实验组B1] 50%抗滞胀轮动 + 50%突破波段"),
        ("50/50突破波段", "A_原核心池(10只)", "[对照组A] 50%原核心轮动 + 50%突破波段"),
        third_spec,
        ("50/50突破(分池)", "B1_CTA+商品(+DBMF/KMLM/DBC)", "[实验组B1-分池] 双账户 50%抗滞胀 + 50%突破"),
        ("100%核心轮动", "B1_CTA+商品(+DBMF/KMLM/DBC)", "[实验组B1] 100%抗滞胀核心ETF轮动"),
        ("100%核心轮动", "A_原核心池(10只)", "[对照组A] 100%原核心ETF轮动"),
    ]
    featured_keys = {(m_k, g_k) for m_k, g_k, _ in featured_specs}

    matrix_rows: list[dict] = []
    run_map: dict[tuple[str, str], tuple[BacktestResult, PerformanceSummary]] = {}

    for m_label, mutator in modes:
        for g_label, add_syms in groups:
            if args.featured_only and (m_label, g_label) not in featured_keys:
                continue
            u = make_treatment_universe(base_u, add_syms)
            cfg = copy.deepcopy(base_cfg)
            mutator(cfg)
            res = CrossMarketBacktester(u, cfg, ds, name=f"{m_label} | {g_label}").run()
            summ = compute_metrics(res)
            run_map[(m_label, g_label)] = (res, summ)
            yr = yearly_returns(res, cfg.backtest.initial_capital)
            matrix_rows.append(
                {
                    "策略": m_label,
                    "核心池": g_label,
                    "总收益": f"{summ.total_return:+.1%}",
                    "CAGR": f"{summ.cagr:+.1%}",
                    "Sharpe": f"{summ.sharpe:.2f}",
                    "MaxDD": f"{summ.max_drawdown:.1%}",
                    "Calmar": f"{summ.calmar:.2f}",
                    "2020": f"{yr.get(2020, 0.0):+.1%}",
                    "2021": f"{yr.get(2021, 0.0):+.1%}",
                    "2022": f"{yr.get(2022, 0.0):+.1%}",
                    "2023": f"{yr.get(2023, 0.0):+.1%}",
                    "2024": f"{yr.get(2024, 0.0):+.1%}",
                    "2025": f"{yr.get(2025, 0.0):+.1%}",
                    "2026": f"{yr.get(2026, 0.0):+.1%}",
                    "降仓%": f"{summ.derisk_days_pct:.1%}",
                    "最大持仓": summ.max_positions,
                }
            )

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 240)
    comp_df = pd.DataFrame(matrix_rows)
    print("\n" + "=" * 150)
    print(f"危机 Alpha 增强核心池 A/B 对照实验 ({ds.dates[0].date()} ~ {ds.dates[-1].date()}, 基准币种={base_cfg.backtest.base_currency})")
    print("=" * 150)
    print(comp_df.to_string(index=False))

    # Save structured comparison table CSV for audit
    out_csv = Path(args.report).parent / "ab_crisis_alpha_comparison.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(out_csv, index=False)
    print(f"\n完整 A/B 对照表已保存: {out_csv}")

    dash_results: list[BacktestResult] = []
    dash_summaries: list[PerformanceSummary] = []
    for m_key, g_key, display_name in featured_specs:
        res_orig, summ_orig = run_map[(m_key, g_key)]
        res_copy = copy.copy(res_orig)
        res_copy.name = display_name
        summ_copy = copy.copy(summ_orig)
        summ_copy.name = display_name
        dash_results.append(res_copy)
        dash_summaries.append(summ_copy)

    # Use B1 enhanced universe for the live Core ETF scanner so DBMF/KMLM/DBC scores show up!
    b1_universe = make_treatment_universe(base_u, ["DBMF", "KMLM", "DBC"])
    b1_cfg = copy.deepcopy(base_cfg)
    b1_cfg.satellite_swing.mode = "breakout"

    payload = build_dashboard_payload(
        universe=b1_universe,
        base_cfg=b1_cfg,
        dataset=ds,
        results=dash_results,
        summaries=dash_summaries,
        data_source_label="真实行情数据 (akshare + tushare) · 危机Alpha A/B对照",
    )
    report_path = Path(args.report)
    json_path = report_path.parent / "dashboard_data.json"
    save_dashboard(
        payload,
        html_path=report_path,
        json_path=json_path,
        standalone_theme=args.standalone_pages,
    )
    print(f"A/B 对照可视化看板已更新: {report_path} (standalone_pages={args.standalone_pages})")


if __name__ == "__main__":
    main()
