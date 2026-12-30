"""Abstract interface for market data providers."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from quant_cm.config import Instrument


class MarketDataProvider(ABC):
    """Base class for all daily market data providers (Tushare, yfinance, Futu, etc.)."""

    name: str = "base"

    @abstractmethod
    def supports(self, instrument: Instrument) -> bool:
        """Return True if this provider can fetch daily OHLCV for the given instrument."""

    @abstractmethod
    def fetch_ohlcv(
        self,
        instrument: Instrument,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        """Return normalized OHLCV dataframe conforming to quant_cm.data.schema.OHLCV_COLUMNS."""

    def fetch_fx(
        self,
        currencies: list[str],
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        """Optionally fetch daily FX rates (1 unit of currency -> USD)."""
        raise NotImplementedError(f"{self.name} does not implement fetch_fx")
