"""Yahoo Finance provider for US/HK/ETF daily OHLCV and FX rates (plus optional CN fallback).

Uses Yahoo Finance's public v8 chart endpoint via standard `requests.Session` for fast,
reliable daily OHLCV + `adjclose` retrieval (avoiding curl_cffi crumb/DNS timeouts),
with exchange-local timezone normalization and retry backoff.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
import requests

from quant_cm.config import Instrument
from quant_cm.data.providers.base import MarketDataProvider
from quant_cm.data.schema import FX_COLUMNS, normalize_ohlcv

logger = logging.getLogger(__name__)

# Yahoo FX tickers represent units of quote currency per 1 USD (e.g. CNY=X ~ 7.2)
_FX_TICKERS = {
    "CNY": "CNY=X",
    "HKD": "HKD=X",
}

_CHART_HOSTS = (
    "https://query1.finance.yahoo.com/v8/finance/chart",
    "https://query2.finance.yahoo.com/v8/finance/chart",
)


def _select_range(start_date: str) -> str:
    days = (pd.Timestamp.today().normalize() - pd.Timestamp(start_date)).days
    if days <= 360:
        return "1y"
    if days <= 720:
        return "2y"
    if days <= 1800:
        return "5y"
    if days <= 3600:
        return "10y"
    return "max"


class YFinanceProvider(MarketDataProvider):
    """Fetches raw OHLCV + implied adjustment factor from Yahoo Finance with retry resilience."""

    name = "yfinance"

    def __init__(
        self,
        allow_cn_fallback: bool = True,
        max_retries: int = 3,
        retry_delay_sec: float = 0.8,
        timeout_sec: float = 10.0,
    ) -> None:
        self.allow_cn_fallback = allow_cn_fallback
        self.max_retries = max_retries
        self.retry_delay_sec = retry_delay_sec
        self.timeout_sec = timeout_sec
        self._session = requests.Session()
        self._session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                )
            }
        )

    def supports(self, instrument: Instrument) -> bool:
        if not instrument.yf_symbol:
            return False
        if instrument.market == "CN" and not self.allow_cn_fallback:
            return False
        return True

    def _fetch_chart_df(self, ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
        rng = _select_range(start_date)
        params = {"range": rng, "interval": "1d", "includeAdjustedClose": "true"}

        for attempt in range(1, self.max_retries + 1):
            host = _CHART_HOSTS[(attempt - 1) % len(_CHART_HOSTS)]
            url = f"{host}/{ticker}"
            try:
                resp = self._session.get(url, params=params, timeout=self.timeout_sec)
                if resp.status_code != 200:
                    logger.warning("Yahoo chart HTTP %d for %s (attempt %d)", resp.status_code, ticker, attempt)
                    time.sleep(self.retry_delay_sec * attempt)
                    continue
                payload = resp.json()
                results = payload.get("chart", {}).get("result")
                if not results:
                    time.sleep(self.retry_delay_sec * attempt)
                    continue
                res = results[0]
                ts = res.get("timestamp") or []
                if not ts:
                    return pd.DataFrame()

                tz_name = res.get("meta", {}).get("exchangeTimezoneName") or "UTC"
                dt_idx = pd.to_datetime(ts, unit="s", utc=True)
                try:
                    dt_local = dt_idx.tz_convert(tz_name).tz_localize(None).normalize()
                except Exception:
                    dt_local = dt_idx.tz_localize(None).normalize()

                quote = res.get("indicators", {}).get("quote", [{}])[0]
                adj_list = res.get("indicators", {}).get("adjclose", [{}])
                adj_close = adj_list[0].get("adjclose") if adj_list else None

                df = pd.DataFrame(
                    {
                        "date": dt_local,
                        "open": quote.get("open"),
                        "high": quote.get("high"),
                        "low": quote.get("low"),
                        "close": quote.get("close"),
                        "volume": quote.get("volume"),
                    }
                )
                if adj_close is not None and len(adj_close) == len(df):
                    df["adj_close"] = pd.to_numeric(adj_close, errors="coerce")
                else:
                    df["adj_close"] = pd.to_numeric(df["close"], errors="coerce")

                df = df[(df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))]
                if not df.empty:
                    return df.reset_index(drop=True)
            except Exception as exc:
                logger.warning("Yahoo chart attempt %d/%d failed for %s: %s", attempt, self.max_retries, ticker, exc)
            if attempt < self.max_retries:
                time.sleep(self.retry_delay_sec * attempt)
        return pd.DataFrame()

    def fetch_ohlcv(
        self,
        instrument: Instrument,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        ticker = instrument.yf_symbol or instrument.symbol
        df = self._fetch_chart_df(ticker, start_date, end_date)
        if df.empty:
            logger.warning("yfinance returned no data for %s (%s)", instrument.symbol, ticker)
            return normalize_ohlcv(pd.DataFrame(), instrument.symbol, instrument.market, instrument.currency, self.name)

        close_num = pd.to_numeric(df["close"], errors="coerce")
        adj_num = pd.to_numeric(df["adj_close"], errors="coerce")
        ratio = adj_num / close_num.replace(0.0, np.nan)
        df["adj_factor"] = ratio.replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(1.0)

        return normalize_ohlcv(
            df[["date", "open", "high", "low", "close", "volume", "adj_factor"]],
            symbol=instrument.symbol,
            market=instrument.market,
            currency=instrument.currency,
            source=self.name,
        )

    def fetch_fx(
        self,
        currencies: list[str],
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        dates = pd.date_range(start_date, end_date, freq="D")
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "currency": "USD",
                    "rate_to_usd": 1.0,
                    "source": self.name,
                }
            )
        )

        for ccy in sorted({c.upper() for c in currencies if c.upper() != "USD"}):
            ticker = _FX_TICKERS.get(ccy)
            if not ticker:
                logger.warning("Unsupported FX currency %s for yfinance", ccy)
                continue
            df = self._fetch_chart_df(ticker, start_date, end_date)
            if df.empty:
                logger.warning("yfinance returned empty FX for %s (%s)", ccy, ticker)
                continue
            fx_df = pd.DataFrame(
                {
                    "date": pd.to_datetime(df["date"]).dt.normalize(),
                    "currency": ccy,
                    "rate_to_usd": 1.0 / pd.to_numeric(df["close"], errors="coerce"),
                    "source": self.name,
                }
            ).dropna(subset=["date", "rate_to_usd"])
            frames.append(fx_df[FX_COLUMNS])

        out = pd.concat(frames, ignore_index=True)
        return (
            out.drop_duplicates(subset=["date", "currency"], keep="last")
            .sort_values(["currency", "date"])
            .reset_index(drop=True)
        )
