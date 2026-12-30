"""Performance metrics, trade statistics, and cross-market attribution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_cm.engine.backtester import BacktestResult


@dataclass
class PerformanceSummary:
    name: str
    start_date: str
    end_date: str
    total_return: float
    cagr: float
    annual_vol: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    avg_positions: float
    max_positions: int
    derisk_days_pct: float
    num_trades: int
    total_fees_base: float
    annual_turnover: float
    sat_win_rate: float
    sat_profit_factor: float
    sat_avg_win: float
    sat_avg_loss: float
    core_realized_pnl: float
    sat_realized_pnl: float
    avg_cn_weight: float
    avg_hk_weight: float
    avg_us_weight: float
    avg_cash_weight: float

    def to_row(self) -> dict[str, str]:
        return {
            "策略方案": self.name,
            "总收益": f"{self.total_return:+.1%}",
            "年化(CAGR)": f"{self.cagr:+.1%}",
            "年化波动": f"{self.annual_vol:.1%}",
            "夏普": f"{self.sharpe:.2f}",
            "最大回撤": f"{self.max_drawdown:.1%}",
            "卡玛(Calmar)": f"{self.calmar:.2f}",
            "均值/最大持仓": f"{self.avg_positions:.1f} / {self.max_positions}",
            "卫星胜率": f"{self.sat_win_rate:.1%}",
            "卫星盈亏比": f"{self.sat_profit_factor:.2f}",
            "年换手": f"{self.annual_turnover:.1f}x",
            "总交易费": f"${self.total_fees_base:,.0f}",
        }


def compute_metrics(result: BacktestResult, rf_annual: float = 0.02) -> PerformanceSummary:
    eq_df = result.equity_curve
    eq = eq_df["equity"].astype(float)
    rets = eq.pct_change().dropna()

    n_days = len(eq)
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-6)
    total_return = float(eq.iloc[-1] / eq.iloc[0] - 1.0)
    cagr = float((eq.iloc[-1] / eq.iloc[0]) ** (1.0 / years) - 1.0) if eq.iloc[-1] > 0 else -1.0

    # Union calendar has ~260 trading days/yr
    ann_factor = len(rets) / years if years > 0 else 252.0
    annual_vol = float(rets.std() * np.sqrt(ann_factor)) if len(rets) > 1 else 0.0
    rf_daily = rf_annual / ann_factor
    excess = rets - rf_daily
    sharpe = float((excess.mean() / rets.std()) * np.sqrt(ann_factor)) if rets.std() > 1e-12 else 0.0

    downside = rets[rets < 0]
    down_vol = float(downside.std() * np.sqrt(ann_factor)) if len(downside) > 1 else 0.0
    sortino = float((cagr - rf_annual) / down_vol) if down_vol > 1e-12 else 0.0

    max_dd = float(eq_df["drawdown"].min())
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

    trades = result.trades
    if trades.empty:
        num_trades = 0
        total_fees = 0.0
        annual_turnover = 0.0
        sat_win_rate = 0.0
        sat_pf = 0.0
        sat_avg_win = 0.0
        sat_avg_loss = 0.0
        core_pnl = 0.0
        sat_pnl = 0.0
    else:
        num_trades = len(trades)
        total_fees = float(trades["fee_base"].sum())
        avg_eq = float(eq.mean())
        annual_turnover = float(trades["notional_base"].sum() / (2.0 * avg_eq * years)) if avg_eq > 0 else 0.0

        sells = trades[trades["side"] == "SELL"]
        core_pnl = float(sells[sells["sleeve"] == "CORE"]["realized_pnl_base"].sum())
        sat_sells = sells[sells["sleeve"] == "SATELLITE"]
        sat_pnl = float(sat_sells["realized_pnl_base"].sum())

        if not sat_sells.empty:
            wins = sat_sells[sat_sells["realized_pnl_base"] > 0]["realized_pnl_base"]
            losses = sat_sells[sat_sells["realized_pnl_base"] <= 0]["realized_pnl_base"]
            sat_win_rate = float(len(wins) / len(sat_sells))
            gross_win = float(wins.sum())
            gross_loss = abs(float(losses.sum()))
            sat_pf = float(gross_win / gross_loss) if gross_loss > 1e-9 else (float("inf") if gross_win > 0 else 0.0)
            sat_avg_win = float(wins.mean()) if not wins.empty else 0.0
            sat_avg_loss = float(losses.mean()) if not losses.empty else 0.0
        else:
            sat_win_rate = 0.0
            sat_pf = 0.0
            sat_avg_win = 0.0
            sat_avg_loss = 0.0

    # Active period (exclude initial warmup where equity is flat cash)
    active = eq_df[eq_df["n_positions"] > 0]
    if active.empty:
        active = eq_df

    return PerformanceSummary(
        name=result.name,
        start_date=str(eq.index[0].date()),
        end_date=str(eq.index[-1].date()),
        total_return=total_return,
        cagr=cagr,
        annual_vol=annual_vol,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=max_dd,
        calmar=calmar,
        avg_positions=float(active["n_positions"].mean()),
        max_positions=int(eq_df["n_positions"].max()),
        derisk_days_pct=float(active["derisk_active"].mean()),
        num_trades=num_trades,
        total_fees_base=total_fees,
        annual_turnover=annual_turnover,
        sat_win_rate=sat_win_rate,
        sat_profit_factor=sat_pf,
        sat_avg_win=sat_avg_win,
        sat_avg_loss=sat_avg_loss,
        core_realized_pnl=core_pnl,
        sat_realized_pnl=sat_pnl,
        avg_cn_weight=float((active["cn_value"] / active["equity"]).mean()),
        avg_hk_weight=float((active["hk_value"] / active["equity"]).mean()),
        avg_us_weight=float((active["us_value"] / active["equity"]).mean()),
        avg_cash_weight=float((active["cash"] / active["equity"]).mean()),
    )
