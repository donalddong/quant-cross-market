"""Deterministic synthetic multi-market data generator for offline unit tests and CI."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from quant_cm.config import Instrument
from quant_cm.data.providers.base import MarketDataProvider
from quant_cm.data.schema import FX_COLUMNS, normalize_ohlcv


class SyntheticProvider(MarketDataProvider):
    """Generates correlated multi-regime daily OHLCV & FX series for unit testing."""

    name = "synthetic"

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def supports(self, instrument: Instrument) -> bool:
        return True

    def fetch_ohlcv(
        self,
        instrument: Instrument,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        dates = pd.bdate_range(start_date, end_date)
        n = len(dates)
        h = int(hashlib.md5(instrument.symbol.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(self.seed + h % 100000)

        # Market-level common factor so assets in the same market share realistic correlation
        m_seed = {"US": 101, "HK": 202, "CN": 303}.get(instrument.market, 404)
        m_rng = np.random.default_rng(self.seed + m_seed)
        t = np.linspace(0, 6 * np.pi, n)
        regime = 0.00035 * np.sin(t + m_seed) + 0.00025
        m_shock = m_rng.normal(0.0, 0.009, size=n)

        if instrument.sector in ("GOLD", "US_BOND", "CN_BOND") or instrument.symbol in ("SGOV", "511010.SH"):
            drift = 0.00018 if instrument.symbol == "SGOV" else 0.00022
            vol = 0.001 if instrument.symbol == "SGOV" else 0.007
            rets = drift + rng.normal(0.0, vol, size=n) - 0.15 * m_shock
        else:
            beta = 1.0 if instrument.asset_type == "ETF" else rng.uniform(0.9, 1.4)
            idio_vol = 0.006 if instrument.asset_type == "ETF" else 0.015
            rets = regime + beta * m_shock + rng.normal(0.0001, idio_vol, size=n)

        rets = np.clip(rets, -0.095, 0.095)
        base_price = 100.0 if instrument.currency == "USD" else (50.0 if instrument.currency == "HKD" else 20.0)
        close = base_price * np.exp(np.cumsum(rets))
        open_p = np.roll(close, 1) * (1.0 + rng.normal(0.0, 0.003, size=n))
        open_p[0] = base_price
        high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.0, 0.006, size=n)))
        low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.0, 0.006, size=n)))
        vol = rng.lognormal(mean=15.0, sigma=0.4, size=n)

        df = pd.DataFrame(
            {
                "date": dates,
                "open": open_p,
                "high": high,
                "low": low,
                "close": close,
                "volume": vol,
                "adj_factor": 1.0,
            }
        )
        return normalize_ohlcv(df, instrument.symbol, instrument.market, instrument.currency, self.name)

    def fetch_fx(
        self,
        currencies: list[str],
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        dates = pd.bdate_range(start_date, end_date)
        n = len(dates)
        rng = np.random.default_rng(self.seed + 999)
        frames = [
            pd.DataFrame({"date": dates, "currency": "USD", "rate_to_usd": 1.0, "source": self.name})
        ]
        if "CNY" in currencies:
            cny = 7.1 * np.exp(np.cumsum(rng.normal(0.0, 0.002, size=n)))
            frames.append(
                pd.DataFrame({"date": dates, "currency": "CNY", "rate_to_usd": 1.0 / cny, "source": self.name})
            )
        if "HKD" in currencies:
            hkd = np.clip(7.80 + np.cumsum(rng.normal(0.0, 0.001, size=n)), 7.75, 7.85)
            frames.append(
                pd.DataFrame({"date": dates, "currency": "HKD", "rate_to_usd": 1.0 / hkd, "source": self.name})
            )
        return pd.concat(frames, ignore_index=True)[FX_COLUMNS]
