"""Satellite Sleeve (50%): Cross-Market Leader & Sector ETF Swing Strategy.

Supports three comparable entry modes:
  - "pullback": Uptrend (Close > MA60 & MA20 > MA60) + short-term oversold/MA20 dip + bullish bounce
  - "breakout": Uptrend + 20-day high breakout with volume confirmation + positive RS vs home benchmark
  - "hybrid":   Triggers on either pullback or breakout (prioritized by 20-day Relative Strength)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_cm.config import SatelliteSwingConfig, UniverseConfig
from quant_cm.data.store import MarketDataset
from quant_cm.strategies.indicators import (
    native_atr,
    native_rolling_high,
    native_rolling_min,
    native_rsi,
    native_sma,
    relative_strength_vs_benchmark,
)


@dataclass
class SwingPositionState:
    symbol: str
    market: str
    entry_date: pd.Timestamp
    entry_price: float          # Adjusted entry price
    entry_atr: float
    hard_stop: float
    peak_close: float
    breakeven_armed: bool = False
    holding_days: int = 0
    entry_reason: str = ""


@dataclass
class SwingExitOrder:
    symbol: str
    reason: str
    active_stop: float


@dataclass
class SwingEntryOrder:
    symbol: str
    market: str
    target_weight: float        # Fraction of total portfolio equity
    entry_atr: float
    rs_score: float
    reason: str


class SatelliteSwingStrategy:
    """Daily swing strategy with ATR-based hard stop, breakeven lock, trailing stop, and time stop."""

    def __init__(self, universe: UniverseConfig, cfg: SatelliteSwingConfig) -> None:
        self.universe = universe
        self.cfg = cfg
        self._ma5: pd.DataFrame | None = None
        self._ma20: pd.DataFrame | None = None
        self._ma60: pd.DataFrame | None = None
        self._atr: pd.DataFrame | None = None
        self._rsi: pd.DataFrame | None = None
        self._rsi_recent_min: pd.DataFrame | None = None
        self._low_recent_min: pd.DataFrame | None = None
        self._prev_high: pd.DataFrame | None = None
        self._vol_ma20: pd.DataFrame | None = None
        self._vol_ma3_prev: pd.DataFrame | None = None
        self._rs: pd.DataFrame | None = None
        self._sat_symbols: list[str] = []

    def prepare(self, dataset: MarketDataset) -> None:
        sat_syms = [s for s in self.universe.satellite_symbols if s in dataset.adj_close.columns]
        bench_syms = [
            b.symbol for b in self.universe.benchmarks.values() if b.symbol in dataset.adj_close.columns
        ]
        all_syms = sorted(set(sat_syms + bench_syms))
        self._sat_symbols = sat_syms

        close = dataset.adj_close[all_syms]
        high = dataset.adj_high[all_syms]
        low = dataset.adj_low[all_syms]
        vol = dataset.volume[all_syms]
        tradable = dataset.is_tradable[all_syms]

        self._ma5 = native_sma(close, tradable, 5)
        self._ma20 = native_sma(close, tradable, self.cfg.trend_fast_ma)
        self._ma60 = native_sma(close, tradable, self.cfg.trend_slow_ma)
        self._atr = native_atr(high, low, close, tradable, self.cfg.atr_window)
        self._rsi = native_rsi(close, tradable, self.cfg.rsi_window)
        self._rsi_recent_min = native_rolling_min(self._rsi, tradable, self.cfg.pullback_lookback)
        self._low_recent_min = native_rolling_min(low, tradable, self.cfg.pullback_lookback)
        self._prev_high = native_rolling_high(high, tradable, self.cfg.breakout_window, shift=1)
        self._vol_ma20 = native_sma(vol, tradable, 20)
        # Prior 3-day average volume (shifted by 1 on native days)
        vol_ma3 = native_sma(vol, tradable, 3)
        self._vol_ma3_prev = vol_ma3.shift(1)

        market_map = {s: dataset.instruments[s].market for s in all_syms}
        bench_map = {m: inst.symbol for m, inst in self.universe.benchmarks.items()}
        self._rs = relative_strength_vs_benchmark(
            close, tradable, market_map, bench_map, window=self.cfg.rs_window
        )

    def evaluate_exits(
        self,
        date: pd.Timestamp,
        dataset: MarketDataset,
        positions: dict[str, SwingPositionState],
    ) -> list[SwingExitOrder]:
        """Update stop states at day-t close and return exit orders to execute at day-(t+1) open."""
        assert self._atr is not None
        exits: list[SwingExitOrder] = []

        for sym, pos in positions.items():
            if not bool(dataset.is_tradable.at[date, sym]):
                continue
            pos.holding_days += 1
            close_p = float(dataset.adj_close.at[date, sym])
            atr_val = float(self._atr.at[date, sym]) if pd.notna(self._atr.at[date, sym]) else pos.entry_atr

            if close_p > pos.peak_close:
                pos.peak_close = close_p

            # Arm breakeven stop once open profit >= breakeven_trigger_atr * entry_atr
            if not pos.breakeven_armed and (pos.peak_close - pos.entry_price) >= (
                self.cfg.breakeven_trigger_atr * pos.entry_atr
            ):
                pos.breakeven_armed = True

            breakeven_floor = pos.entry_price if pos.breakeven_armed else 0.0
            trailing_level = pos.peak_close - self.cfg.trailing_stop_atr * atr_val
            active_stop = max(pos.hard_stop, breakeven_floor, trailing_level)

            if close_p <= active_stop:
                reason = "TRAILING_STOP" if active_stop > pos.hard_stop else "HARD_STOP"
                exits.append(SwingExitOrder(symbol=sym, reason=reason, active_stop=active_stop))
                continue

            # Time stop: free up stagnant capital
            ret_since_entry = close_p / pos.entry_price - 1.0
            if pos.holding_days >= self.cfg.time_stop_days and ret_since_entry < self.cfg.time_stop_min_return:
                exits.append(SwingExitOrder(symbol=sym, reason="TIME_STOP", active_stop=active_stop))

        return exits

    def scan_entries(
        self,
        date: pd.Timestamp,
        dataset: MarketDataset,
        current_positions: dict[str, SwingPositionState],
        exiting_symbols: set[str],
        available_slots: int,
        remaining_sleeve_budget: float,
        derisk_scale: float = 1.0,
        allowed_markets: set[str] | None = None,
    ) -> list[SwingEntryOrder]:
        """Scan satellite universe at day-t close for new entries to execute at day-(t+1) open."""
        assert (
            self._ma5 is not None
            and self._ma20 is not None
            and self._ma60 is not None
            and self._atr is not None
            and self._rsi_recent_min is not None
            and self._low_recent_min is not None
            and self._prev_high is not None
            and self._vol_ma20 is not None
            and self._vol_ma3_prev is not None
            and self._rs is not None
        )

        if available_slots <= 0 or remaining_sleeve_budget <= 0.02:
            return []

        # Count current per-market positions (excluding those exiting tomorrow)
        market_counts: dict[str, int] = {"CN": 0, "HK": 0, "US": 0}
        for sym, pos in current_positions.items():
            if sym not in exiting_symbols:
                market_counts[pos.market] = market_counts.get(pos.market, 0) + 1

        candidates: list[tuple[float, str, str, float, float]] = []

        for sym in self._sat_symbols:
            if sym in current_positions:
                continue
            if not bool(dataset.is_tradable.at[date, sym]):
                continue
            mkt = dataset.instruments[sym].market
            if allowed_markets is not None and mkt not in allowed_markets:
                continue

            close_p = float(dataset.adj_close.at[date, sym])
            open_p = float(dataset.adj_open.at[date, sym])
            vol_v = float(dataset.volume.at[date, sym])
            ma5 = self._ma5.at[date, sym]
            ma20 = self._ma20.at[date, sym]
            ma60 = self._ma60.at[date, sym]
            atr_v = self._atr.at[date, sym]
            rs_v = self._rs.at[date, sym]

            if any(pd.isna(x) for x in [ma5, ma20, ma60, atr_v, rs_v]) or atr_v <= 0 or close_p <= 0:
                continue

            # Common uptrend precondition: trade only in established uptrends
            if not (close_p > ma60 and ma20 > ma60):
                continue

            mode = self.cfg.mode.lower()
            reason = ""

            # Style 1: Pullback stabilization in uptrend
            if mode in ("pullback", "hybrid"):
                rsi_min = self._rsi_recent_min.at[date, sym]
                low_min = self._low_recent_min.at[date, sym]
                vol_ma3_prev = self._vol_ma3_prev.at[date, sym]
                recent_dip = (pd.notna(rsi_min) and rsi_min < self.cfg.rsi_oversold) or (
                    pd.notna(low_min) and low_min <= ma20 + self.cfg.pullback_atr_band * atr_v
                )
                bullish_bounce = (
                    close_p > open_p
                    and close_p > ma5
                    and (pd.isna(vol_ma3_prev) or vol_v > vol_ma3_prev)
                )
                if recent_dip and bullish_bounce:
                    reason = "PULLBACK"

            # Style 2: High-volume 20d breakout with positive relative strength
            if not reason and mode in ("breakout", "hybrid"):
                prev_hi = self._prev_high.at[date, sym]
                vol_ma20 = self._vol_ma20.at[date, sym]
                if (
                    pd.notna(prev_hi)
                    and pd.notna(vol_ma20)
                    and vol_ma20 > 0
                    and close_p > prev_hi
                    and vol_v >= self.cfg.breakout_vol_mult * vol_ma20
                    and rs_v > 0.0
                ):
                    reason = "BREAKOUT"

            if reason:
                candidates.append((float(rs_v), sym, reason, float(atr_v), close_p))

        # Rank candidates by relative strength descending
        candidates.sort(key=lambda x: x[0], reverse=True)

        orders: list[SwingEntryOrder] = []
        budget_left = remaining_sleeve_budget
        max_w = self.cfg.max_single_weight * derisk_scale
        risk_budget = self.cfg.risk_per_trade * derisk_scale

        for rs_v, sym, reason, atr_v, close_p in candidates:
            if len(orders) >= available_slots or budget_left < 0.02:
                break
            mkt = dataset.instruments[sym].market
            if market_counts.get(mkt, 0) >= self.cfg.max_positions_per_market:
                continue

            # Risk-budget position sizing: stop distance = hard_stop_atr * ATR / price
            stop_dist_pct = max((self.cfg.hard_stop_atr * atr_v) / close_p, 0.03)
            raw_weight = risk_budget / stop_dist_pct
            target_w = min(max_w, raw_weight, budget_left)
            if target_w < 0.02:
                continue

            orders.append(
                SwingEntryOrder(
                    symbol=sym,
                    market=mkt,
                    target_weight=target_w,
                    entry_atr=atr_v,
                    rs_score=rs_v,
                    reason=reason,
                )
            )
            market_counts[mkt] = market_counts.get(mkt, 0) + 1
            budget_left -= target_w

        return orders
