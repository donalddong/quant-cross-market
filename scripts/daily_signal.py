#!/usr/bin/env python3
"""Generate next-day 08:30 Beijing Time cross-market signal & actionable order checklist.

Defaults to the audited production setup:
  - Universe: config/universe_crisis_alpha.yaml (B1 Crisis-Alpha Core Pool + 44 Satellite Leaders)
  - Strategy: config/strategy.yaml (50% Core ETF Rotation + 50% Satellite Breakout Swing)
"""

from __future__ import annotations

import argparse
import copy
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from quant_cm.config import load_strategy_config, load_universe
from quant_cm.data.store import LocalDataStore
from quant_cm.engine.backtester import CrossMarketBacktester
from quant_cm.strategies.core_rotation import CoreRotationStrategy
from quant_cm.strategies.satellite_swing import SatelliteSwingStrategy

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _est_raw_shares(notional_base: float, raw_price: float, fx_to_base: float, lot_size: int) -> int:
    if raw_price <= 0 or fx_to_base <= 0 or lot_size <= 0:
        return 0
    local_amt = notional_base / fx_to_base
    lots = int(local_amt // (raw_price * lot_size))
    return max(0, lots * lot_size)


def build_signal_report(
    universe,
    cfg,
    dataset,
    account_mode: str,
    title: str,
) -> tuple[str, dict]:
    cfg_run = copy.deepcopy(cfg)
    cfg_run.backtest.account_mode = account_mode

    # Use exact pre-2020 warmup so production state is consistent with full audit
    warmup_idx = int(dataset.dates.searchsorted(pd.Timestamp("2020-01-02")))
    bt = CrossMarketBacktester(universe=universe, config=cfg_run, dataset=dataset, name=title)
    res = bt.run(warmup_days=max(warmup_idx, 70))

    last_date = dataset.dates[-1]
    last_eq = float(res.equity_curve["equity"].iloc[-1])
    last_cash = float(res.equity_curve["cash"].iloc[-1])
    last_dd = float(res.equity_curve["drawdown"].iloc[-1])
    derisk = bool(res.equity_curve["derisk_active"].iloc[-1])
    us_w = float(res.equity_curve["us_value"].iloc[-1]) / max(last_eq, 1.0)
    hk_w = float(res.equity_curve["hk_value"].iloc[-1]) / max(last_eq, 1.0)
    cn_w = float(res.equity_curve["cn_value"].iloc[-1]) / max(last_eq, 1.0)
    cash_w = last_cash / max(last_eq, 1.0)

    # Prepare strategies for latest indicator readouts (ATR stops, Core rankings, Breakout watchlist)
    core_strat = CoreRotationStrategy(universe, cfg_run.core_rotation)
    core_strat.prepare(dataset)
    core_sig = core_strat.generate_target_weights(last_date, sleeve_budget=cfg_run.portfolio.core_target_weight)

    sat_strat = SatelliteSwingStrategy(universe, cfg_run.satellite_swing)
    sat_strat.prepare(dataset)

    lines: list[str] = []
    lines.append("=" * 102)
    lines.append(f"{title} | 数据截至: {last_date.date()} | 基准币种: {cfg_run.backtest.base_currency} | 模式: {account_mode}")
    lines.append(
        f"模型净值: {last_eq:,.2f} {cfg_run.backtest.base_currency} (起始 {cfg_run.backtest.initial_capital:,.0f}) | "
        f"当前回撤: {last_dd:.2%} | 回撤降仓保护: {'开启(卫星半仓)' if derisk else '关闭(满额)'}"
    )
    lines.append(
        f"当前敞口: 美股 {us_w:.1%} | 港股 {hk_w:.1%} | A股 {cn_w:.1%} | 现金 {cash_w:.1%} | "
        f"持仓数: {len({p.symbol for p in res.final_positions})}/{cfg_run.portfolio.max_total_positions}"
    )
    lines.append("=" * 102)

    # 1. Current Positions Table
    lines.append("\n[1. 当前模拟持仓与止损参考]")
    pos_rows = []
    for p in sorted(res.final_positions, key=lambda x: (x.sleeve, x.market, x.symbol)):
        inst = dataset.instruments[p.symbol]
        raw_p = float(dataset.raw_close.at[last_date, p.symbol])
        adj_p = float(dataset.adj_close.at[last_date, p.symbol])
        fx = float(dataset.fx_to_base.at[last_date, p.currency])
        val_base = p.adj_units * adj_p * fx
        est_shares = _est_raw_shares(val_base, raw_p, fx, inst.lot_size)
        pnl_pct = adj_p / p.avg_entry_adj_price - 1.0

        stop_hint = "双周轮动/MA60过滤"
        if p.sleeve == "SATELLITE" and sat_strat._atr is not None and p.symbol in sat_strat._atr.columns:
            atr_adj = float(sat_strat._atr.at[last_date, p.symbol])
            if np.isfinite(atr_adj) and adj_p > 0:
                atr_raw = atr_adj * (raw_p / adj_p)
                trail_ref = max(0.0, raw_p - cfg_run.satellite_swing.trailing_stop_atr * atr_raw)
                stop_hint = f"追踪止损≈{trail_ref:.2f} {p.currency} (-{cfg_run.satellite_swing.trailing_stop_atr:.1f}ATR)"

        pos_rows.append(
            {
                "仓位层": "核心CORE" if p.sleeve == "CORE" else "卫星SAT",
                "市场": p.market,
                "代码": p.symbol,
                "名称": inst.name,
                "最新价": f"{raw_p:.2f} {p.currency}",
                "参考股数": f"{est_shares:,}",
                "占比": f"{val_base / last_eq:.1%}",
                "浮盈": f"{pnl_pct:+.1%}",
                "建仓日": str(p.entry_date.date()),
                "风控/止损参考": stop_hint,
            }
        )
    if pos_rows:
        lines.append(pd.DataFrame(pos_rows).to_string(index=False))
    else:
        lines.append("  (当前空仓)")

    # 2. Next-Day Open Orders
    lines.append("\n[2. 下一交易日开盘建议调仓订单 (T+1 开盘执行)]")
    order_rows = []
    for o in res.pending_next_day:
        inst = dataset.instruments[o.symbol]
        raw_p = float(dataset.raw_close.at[last_date, o.symbol])
        fx = float(dataset.fx_to_base.at[last_date, inst.currency])
        if o.close_full:
            amt_str = "全部清仓"
            sh_str = "全部"
        else:
            amt_str = f"{o.target_base_notional:,.0f} {cfg_run.backtest.base_currency}"
            sh = _est_raw_shares(o.target_base_notional, raw_p, fx, inst.lot_size)
            sh_str = f"≈{sh:,} 股(每手{inst.lot_size})"
        order_rows.append(
            {
                "方向": "买入 BUY" if o.side == "BUY" else "卖出 SELL",
                "仓位层": "核心CORE" if o.sleeve == "CORE" else "卫星SAT",
                "市场": inst.market,
                "代码": o.symbol,
                "名称": inst.name,
                "参考现价": f"{raw_p:.2f} {inst.currency}",
                "目标金额": amt_str,
                "整手参考": sh_str,
                "触发原因": o.reason,
            }
        )
    if order_rows:
        lines.append(pd.DataFrame(order_rows).to_string(index=False))
    else:
        lines.append("  无新调仓信号，下一交易日维持当前持仓即可。")

    # 3. Core ETF Momentum Ranking (Top 10)
    lines.append("\n[3. 核心抗滞胀 ETF 池动量前 10 排名 (Slope×R² · Top 3 入选)]")
    core_rows = []
    for sym, sc in sorted(core_sig.scores.items(), key=lambda kv: kv[1], reverse=True)[:10]:
        inst = universe.get(sym)
        raw_p = float(dataset.raw_close.at[last_date, sym])
        t_ok = bool(core_strat._trend_ok.at[last_date, sym]) if core_strat._trend_ok is not None else False
        vol = float(core_strat._vol.at[last_date, sym]) if core_strat._vol is not None else float("nan")
        tgt_w = core_sig.target_weights.get(sym, 0.0)
        core_rows.append(
            {
                "代码": sym,
                "名称": inst.name,
                "类别": inst.sector,
                "最新价": f"{raw_p:.2f} {inst.currency}",
                "动量分": f"{sc:+.3f}",
                "MA60趋势": "通过" if t_ok else "跌破",
                "20日波动": f"{vol:.1%}" if np.isfinite(vol) else "-",
                "目标权重": f"{tgt_w:.1%}" if tgt_w > 0 else "-",
            }
        )
    lines.append(pd.DataFrame(core_rows).to_string(index=False))

    # 4. Satellite Breakout Watchlist (closest to 20d high with uptrend + positive RS)
    lines.append("\n[4. 卫星池右侧突破雷达 (多头排列 + RS>0，按距20日高点由近到远 Top 6)]")
    held_sat = {p.symbol for p in res.final_positions if p.sleeve == "SATELLITE"}
    watch_rows = []
    for inst in universe.satellite_pool:
        sym = inst.symbol
        if sym not in dataset.adj_close.columns or sym in held_sat:
            continue
        c = float(dataset.adj_close.at[last_date, sym])
        raw_c = float(dataset.raw_close.at[last_date, sym])
        ma20 = sat_strat._ma20.at[last_date, sym]
        ma60 = sat_strat._ma60.at[last_date, sym]
        prev_h = sat_strat._prev_high.at[last_date, sym]
        rs = sat_strat._rs.at[last_date, sym]
        if any(pd.isna(x) for x in (ma20, ma60, prev_h, rs)):
            continue
        if not (c > ma60 and ma20 > ma60 and rs > 0 and prev_h > 0):
            continue
        dist_pct = (c / float(prev_h) - 1.0) * 100.0
        watch_rows.append(
            {
                "dist": dist_pct,
                "市场": inst.market,
                "代码": sym,
                "名称": inst.name,
                "现价": f"{raw_c:.2f} {inst.currency}",
                "距20日新高": f"{dist_pct:+.2f}%",
                "20日RS": f"{float(rs) * 100.0:+.1f}%",
                "状态": "已突破(待放量)" if dist_pct >= 0 else "临近突破",
            }
        )
    watch_rows.sort(key=lambda x: abs(x["dist"]) if x["dist"] < 0 else -100.0 - x["dist"])
    watch_rows_clean = [{k: v for k, v in r.items() if k != "dist"} for r in watch_rows[:6]]
    if watch_rows_clean:
        df_w = pd.DataFrame(watch_rows_clean)
        lines.append(df_w.to_string(index=False))
    else:
        lines.append("  (暂无满足多头+RS>0的临近突破候选)")

    report_text = "\n".join(lines)
    return report_text, {
        "title": title,
        "account_mode": account_mode,
        "base_currency": cfg_run.backtest.base_currency,
        "last_date": str(last_date.date()),
        "equity": last_eq,
        "drawdown": last_dd,
        "derisk": derisk,
        "n_positions": len({p.symbol for p in res.final_positions}),
        "max_positions": cfg_run.portfolio.max_total_positions,
        "us_weight": us_w,
        "hk_weight": hk_w,
        "cn_weight": cn_w,
        "cash_weight": cash_w,
        "positions": pos_rows,
        "orders": order_rows,
        "core_ranking": core_rows,
        "watchlist": watch_rows_clean,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate next-day cross-market trading checklist.")
    parser.add_argument(
        "--universe",
        default=str(PROJECT_ROOT / "config" / "universe_crisis_alpha.yaml"),
        help="Universe YAML (defaults to audited B1 Crisis-Alpha production pool)",
    )
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "strategy.yaml"))
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data_store"))
    parser.add_argument(
        "--account-mode",
        choices=["unified", "bucketed", "both"],
        default="both",
        help="Print unified pool, bucketed (35% CN / 65% Overseas), or both views",
    )
    parser.add_argument(
        "--end",
        default=(date.today() + timedelta(days=1)).strftime("%Y-%m-%d"),
        help="End date upper bound (YYYY-MM-DD, defaults to latest synced data)",
    )
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "reports" / "daily_signal_latest.txt"),
        help="Optional path to save the generated daily checklist",
    )
    parser.add_argument(
        "--send-email",
        action="store_true",
        help="Send HTML + text checklist using saved backend config (config/notify.yaml + RESEND_API_KEY / .env.notify)",
    )
    parser.add_argument(
        "--notify-config",
        default=str(PROJECT_ROOT / "config" / "notify.yaml"),
        help="Path to backend notify.yaml config",
    )
    parser.add_argument(
        "--email-to",
        default=None,
        help="Override recipient email address (also enables email sending)",
    )
    parser.add_argument(
        "--email-from",
        default=None,
        help="Optional sender email override",
    )
    parser.add_argument(
        "--email-api-url",
        default=None,
        help="Optional Resend-compatible HTTPS endpoint override",
    )
    parser.add_argument(
        "--sync-note",
        default=None,
        help="Optional data sync summary shown in email header",
    )
    args = parser.parse_args()

    from quant_cm.notify.emailer import (
        build_signal_email_html,
        load_notify_config,
        load_saved_api_key,
        send_signal_email_resend,
    )

    notify_cfg = load_notify_config(args.notify_config)
    effective_mode = args.account_mode
    if args.send_email and args.account_mode == "both" and notify_cfg.get("account_mode") in ("unified", "bucketed", "both"):
        effective_mode = str(notify_cfg["account_mode"])

    universe = load_universe(args.universe)
    cfg = load_strategy_config(args.config)
    cfg.backtest.end_date = args.end
    store = LocalDataStore(args.data_dir)

    # Load from 2019-08-01 so indicators are warmed up before 2020-01-02
    dataset = store.load_aligned_dataset(
        universe=universe,
        start_date="2019-08-01",
        end_date=args.end,
        base_currency=cfg.backtest.base_currency,
    )

    sections: list[str] = []
    structured_reports: list[dict] = []
    if effective_mode in ("unified", "both"):
        txt, rep = build_signal_report(
            universe, cfg, dataset, "unified", "B1抗滞胀+突破波段 · 统一资金池"
        )
        sections.append(txt)
        structured_reports.append(rep)
    if effective_mode in ("bucketed", "both"):
        txt, rep = build_signal_report(
            universe, cfg, dataset, "bucketed", "B1抗滞胀+突破波段 · 双账户分池(35%A股+65%海外)"
        )
        sections.append(txt)
        structured_reports.append(rep)

    full_output = "\n\n".join(sections) + "\n"
    print(full_output)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(full_output, encoding="utf-8")
        print(f"每日调仓清单已保存: {out_path}")

    should_send = bool(args.email_to) or (bool(args.send_email) and bool(notify_cfg.get("enabled", True)))
    if should_send:
        import os

        to_email = (
            args.email_to
            or os.environ.get("NOTIFY_EMAIL_TO", "").strip()
            or str(notify_cfg.get("to_email", "")).strip()
        )
        from_email = (
            args.email_from
            or os.environ.get("NOTIFY_FROM_EMAIL", "").strip()
            or str(notify_cfg.get("from_email", "")).strip()
            or None
        )
        api_url = (
            args.email_api_url
            or os.environ.get("NOTIFY_API_URL", "").strip()
            or str(notify_cfg.get("api_url", "")).strip()
            or None
        )
        api_key = load_saved_api_key(PROJECT_ROOT / ".env.notify")

        subject, html_body = build_signal_email_html(structured_reports, sync_note=args.sync_note)
        resp = send_signal_email_resend(
            to_email=to_email,
            subject=subject,
            html_body=html_body,
            text_body=full_output,
            from_email=from_email,
            api_key=api_key,
            api_url=api_url,
        )
        print(f"邮件推送成功 -> {to_email} (Resend ID: {resp.get('id', 'ok')})")


if __name__ == "__main__":
    main()
