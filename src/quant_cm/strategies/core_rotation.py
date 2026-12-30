"""Core Sleeve (50%): Bi-weekly Global Multi-Asset ETF Momentum Rotation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_cm.config import CoreRotationConfig, UniverseConfig
from quant_cm.data.store import MarketDataset
from quant_cm.strategies.indicators import (
    native_momentum_score,
    native_realized_vol,
    native_sma,
)


@dataclass
class CoreSignal:
    date: pd.Timestamp
    target_weights: dict[str, float]  # Weights as fraction of TOTAL portfolio equity
    scores: dict[str, float]
    selected_risky: list[str]
    defensive_weight: float


class CoreRotationStrategy:
    """Bi-weekly global ETF rotation with Slope*R^2 ranking, MA60 filter, and inverse-vol sizing."""

    def __init__(self, universe: UniverseConfig, cfg: CoreRotationConfig) -> None:
        self.universe = universe
        self.cfg = cfg
        self._scores: pd.DataFrame | None = None
        self._trend_ok: pd.DataFrame | None = None
        self._vol: pd.DataFrame | None = None
        self._price_panel: pd.DataFrame | None = None

    def prepare(self, dataset: MarketDataset) -> None:
        core_syms = [s for s in self.universe.core_symbols if s in dataset.adj_close.columns]
        price_src = dataset.base_adj_close if self.cfg.use_base_currency_returns else dataset.adj_close
        price = price_src[core_syms]
        tradable = dataset.is_tradable[core_syms]

        score_short = native_momentum_score(price, tradable, self.cfg.momentum_short_window)
        score_long = native_momentum_score(price, tradable, self.cfg.momentum_long_window)
        self._scores = 0.5 * score_short + 0.5 * score_long

        ma = native_sma(price, tradable, self.cfg.trend_ma_window)
        self._trend_ok = (price > ma) & (self._scores > 0.0)
        self._vol = native_realized_vol(price, tradable, self.cfg.vol_window)
        self._price_panel = price

    def generate_target_weights(
        self,
        date: pd.Timestamp,
        sleeve_budget: float,
        allowed_markets: set[str] | None = None,
        defensive_symbol: str | None = None,
        top_k_override: int | None = None,
    ) -> CoreSignal:
        """Compute target portfolio weights for the core sleeve using data strictly up to `date`."""
        if self._scores is None or self._trend_ok is None or self._vol is None:
            raise RuntimeError("CoreRotationStrategy.prepare(dataset) must be called first.")

        scores_row = self._scores.loc[date].dropna()
        vol_row = self._vol.loc[date].dropna()
        trend_row = self._trend_ok.loc[date]

        if defensive_symbol is None:
            defensive_symbol = self.universe.defensive_assets["global"].symbol

        # Filter by allowed markets (used in bucketed account mode if needed)
        candidates: list[str] = []
        for sym in scores_row.index:
            if sym not in vol_row.index or vol_row[sym] <= 1e-6:
                continue
            if allowed_markets is not None:
                if self.universe.get(sym).market not in allowed_markets:
                    continue
            candidates.append(sym)

        ranked = sorted(candidates, key=lambda s: float(scores_row[s]), reverse=True)
        k = top_k_override if top_k_override is not None else self.cfg.top_k
        top_candidates = ranked[:k]

        if not top_candidates or sleeve_budget <= 0:
            return CoreSignal(
                date=date,
                target_weights={defensive_symbol: max(0.0, sleeve_budget)} if sleeve_budget > 0 else {},
                scores={s: float(scores_row[s]) for s in ranked},
                selected_risky=[],
                defensive_weight=max(0.0, sleeve_budget),
            )

        # Compute Risk Parity (inverse-vol) weights across the top_k candidate slots first,
        # so failing slots cleanly redirect their share to the defensive asset rather than
        # over-concentrating the remaining risky assets.
        inv_vols = {s: 1.0 / max(float(vol_row[s]), 0.05) for s in top_candidates}
        inv_vol_sum = sum(inv_vols.values())

        raw_slot_weights: dict[str, float] = {}
        for s in top_candidates:
            w = sleeve_budget * (inv_vols[s] / inv_vol_sum)
            raw_slot_weights[s] = min(w, self.cfg.max_single_weight)

        target_weights: dict[str, float] = {}
        selected_risky: list[str] = []
        used_weight = 0.0

        for s in top_candidates:
            if bool(trend_row.get(s, False)):
                target_weights[s] = raw_slot_weights[s]
                selected_risky.append(s)
                used_weight += raw_slot_weights[s]

        # Any unallocated sleeve budget (from trend filter fails or single-asset caps) goes to defensive ETF
        defensive_weight = max(0.0, sleeve_budget - used_weight)
        if defensive_weight > 0.01:
            target_weights[defensive_symbol] = target_weights.get(defensive_symbol, 0.0) + defensive_weight

        return CoreSignal(
            date=date,
            target_weights=target_weights,
            scores={s: float(scores_row[s]) for s in ranked},
            selected_risky=selected_risky,
            defensive_weight=defensive_weight,
        )
