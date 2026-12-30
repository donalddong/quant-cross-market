"""Tushare Pro provider for China A-share stocks, onshore ETFs, and adjustment factors."""

from __future__ import annotations

import logging
import os
import time

import pandas as pd

from quant_cm.config import Instrument
from quant_cm.data.providers.base import MarketDataProvider
from quant_cm.data.schema import FX_COLUMNS, normalize_ohlcv

logger = logging.getLogger(__name__)

_TS_FX_CODES = {
    "CNY": "USDCNH.FXCM",
    "HKD": "USDHKD.FXCM",
}


class TushareProvider(MarketDataProvider):
    """Fetches CN A-share stocks & onshore ETFs with explicit adj_factor + FX from Tushare Pro.

    Requires TUSHARE_TOKEN environment variable (or explicit token argument).
    """

    name = "tushare"

    def __init__(self, token: str | None = None, request_pause_sec: float = 0.25) -> None:
        self.token = token or os.environ.get("TUSHARE_TOKEN", "")
        self.request_pause_sec = request_pause_sec
        self._pro = None

    @property
    def is_configured(self) -> bool:
        return bool(self.token.strip())

    def _get_api(self):
        if self._pro is None:
            if not self.is_configured:
                raise RuntimeError(
                    "TUSHARE_TOKEN is not set. Export TUSHARE_TOKEN in your environment "
                    "or pass --token to use TushareProvider."
                )
            import tushare as ts

            ts.set_token(self.token)
            self._pro = ts.pro_api(self.token)
        return self._pro

    def supports(self, instrument: Instrument) -> bool:
        return self.is_configured and instrument.market == "CN" and bool(instrument.ts_code)

    def fetch_ohlcv(
        self,
        instrument: Instrument,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        pro = self._get_api()
        ts_code = instrument.ts_code or instrument.symbol
        s_dt = pd.Timestamp(start_date).strftime("%Y%m%d")
        e_dt = pd.Timestamp(end_date).strftime("%Y%m%d")

        if instrument.asset_type == "ETF":
            price_df = pro.fund_daily(ts_code=ts_code, start_date=s_dt, end_date=e_dt)
            time.sleep(self.request_pause_sec)
            try:
                adj_df = pro.fund_adj(ts_code=ts_code, start_date=s_dt, end_date=e_dt)
            except Exception as exc:
                logger.warning("fund_adj unavailable for %s (%s); defaulting adj_factor=1.0", ts_code, exc)
                adj_df = pd.DataFrame()
        else:
            price_df = pro.daily(ts_code=ts_code, start_date=s_dt, end_date=e_dt)
            time.sleep(self.request_pause_sec)
            adj_df = pro.adj_factor(ts_code=ts_code, start_date=s_dt, end_date=e_dt)

        time.sleep(self.request_pause_sec)

        if price_df is None or price_df.empty:
            logger.warning("Tushare returned no data for %s", ts_code)
            return normalize_ohlcv(pd.DataFrame(), instrument.symbol, instrument.market, instrument.currency, self.name)

        df = price_df.copy()
        if adj_df is not None and not adj_df.empty and "adj_factor" in adj_df.columns:
            df = df.merge(adj_df[["trade_date", "adj_factor"]], on="trade_date", how="left")
        else:
            df["adj_factor"] = 1.0

        # Tushare daily volume is in 100-share lots ("手"); convert to shares for consistency
        df["volume"] = pd.to_numeric(df["vol"], errors="coerce") * 100.0
        df = df.rename(columns={"trade_date": "date"})
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")

        # Normalize adj_factor so the latest value is 1.0 (consistent ratio scale)
        df = df.sort_values("date")
        latest_adj = df["adj_factor"].dropna().iloc[-1] if not df["adj_factor"].dropna().empty else 1.0
        if latest_adj and latest_adj > 0:
            df["adj_factor"] = df["adj_factor"] / latest_adj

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
        """Fetch daily FX mid-rates (1 unit of currency -> USD) from Tushare fx_daily."""
        pro = self._get_api()
        frames: list[pd.DataFrame] = [
            pd.DataFrame(
                {
                    "date": pd.date_range(start_date, end_date, freq="D"),
                    "currency": "USD",
                    "rate_to_usd": 1.0,
                    "source": self.name,
                }
            )
        ]

        # Paginate in 2-year windows to stay safely under Tushare's 1000-row cap per call
        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date)

        for ccy in sorted({c.upper() for c in currencies if c.upper() != "USD"}):
            fx_code = _TS_FX_CODES.get(ccy)
            if not fx_code:
                continue
            cur = start_ts
            parts: list[pd.DataFrame] = []
            while cur <= end_ts:
                nxt = min(cur + pd.Timedelta(days=700), end_ts)
                chunk = pro.fx_daily(
                    ts_code=fx_code,
                    start_date=cur.strftime("%Y%m%d"),
                    end_date=nxt.strftime("%Y%m%d"),
                )
                time.sleep(self.request_pause_sec)
                if chunk is not None and not chunk.empty:
                    parts.append(chunk)
                cur = nxt + pd.Timedelta(days=1)

            if not parts:
                logger.warning("Tushare fx_daily returned no rows for %s (%s)", ccy, fx_code)
                continue
            merged = pd.concat(parts, ignore_index=True)
            mid = 0.5 * (
                pd.to_numeric(merged["bid_close"], errors="coerce")
                + pd.to_numeric(merged["ask_close"], errors="coerce")
            )
            fx_df = pd.DataFrame(
                {
                    "date": pd.to_datetime(merged["trade_date"], format="%Y%m%d"),
                    "currency": ccy,
                    "rate_to_usd": 1.0 / mid,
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

    def screen_a_share_leaders(
        self,
        trade_date: str,
        min_avg_amount_cny: float = 3e8,
        min_market_cap_cny: float = 3e10,
        limit: int = 30,
    ) -> pd.DataFrame:
        """Helper to screen liquid A-share leaders from Tushare daily_basic."""
        pro = self._get_api()
        dt = pd.Timestamp(trade_date).strftime("%Y%m%d")
        basic = pro.daily_basic(
            trade_date=dt,
            fields="ts_code,close,turnover_rate,pe_ttm,pb,total_mv,circ_mv",
        )
        daily = pro.daily(trade_date=dt, fields="ts_code,amount")
        merged = basic.merge(daily, on="ts_code", how="inner")
        # Tushare total_mv is in 10,000 CNY; amount is in 1,000 CNY
        merged["total_mv_cny"] = merged["total_mv"] * 1e4
        merged["amount_cny"] = merged["amount"] * 1e3
        filtered = merged[
            (merged["total_mv_cny"] >= min_market_cap_cny)
            & (merged["amount_cny"] >= min_avg_amount_cny)
            & (merged["pe_ttm"] > 0)
            & (merged["pe_ttm"] < 60)
        ].sort_values("amount_cny", ascending=False)
        return filtered.head(limit).reset_index(drop=True)
