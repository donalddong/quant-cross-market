"""AkShare (Sina Finance) provider for HK & US stocks/ETFs daily OHLCV with adjustment factors.

Provides a fast, zero-API-key, rate-limit-friendly source for Hong Kong and US daily bars
when Yahoo Finance rate-limits cloud IPs or Futu OpenD is not running locally.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from quant_cm.config import Instrument
from quant_cm.data.providers.base import MarketDataProvider
from quant_cm.data.schema import normalize_ohlcv

logger = logging.getLogger(__name__)


def _to_hk_5digit(symbol: str) -> str:
    """Convert '0700.HK' or '2800.HK' -> '00700' or '02800'."""
    code = symbol.split(".")[0]
    return code.zfill(5)


def _compute_us_multiplicative_adj_factor(
    df: pd.DataFrame,
    fac_df: pd.DataFrame | None,
) -> pd.Series:
    """Build exact multiplicative CRSP-style split+dividend adj_factor from Sina `qfq-factor`.

    Sina's `qfq` prices subtract cumulative cash dividends additively, which distorts
    deep-history returns near market lows (e.g. XLE/AVGO in March 2020). Using `qfq-factor`:
      - `qfq_factor` gives the exact cumulative multiplicative split ratio (latest = 1.0)
      - `delta(adjust)` gives each cash dividend in latest-share units, converted on each
        ex-date into a multiplicative return factor `(P_prev - div) / P_prev`.
    """
    if fac_df is None or fac_df.empty or "qfq_factor" not in fac_df.columns:
        return pd.Series(1.0, index=df.index, dtype=float)

    f = fac_df.copy()
    f["date"] = pd.to_datetime(f["date"], errors="coerce").dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    f["qfq_factor"] = pd.to_numeric(f["qfq_factor"], errors="coerce")
    f["adjust"] = pd.to_numeric(f["adjust"], errors="coerce")
    f = f.dropna(subset=["date", "qfq_factor"]).sort_values("date").reset_index(drop=True)
    if f.empty:
        return pd.Series(1.0, index=df.index, dtype=float)

    # Map split factor onto every trading bar using backward-asof (each row applies from its date onward)
    df_sorted = df[["date", "close"]].copy()
    df_sorted["date"] = pd.to_datetime(df_sorted["date"]).dt.normalize().astype("datetime64[ns]")
    df_sorted = df_sorted.sort_values("date").reset_index()
    merged = pd.merge_asof(
        df_sorted,
        f[["date", "qfq_factor"]],
        on="date",
        direction="backward",
    )
    split_fac = merged["qfq_factor"].bfill().ffill().fillna(1.0)
    latest_split = float(split_fac.iloc[-1]) if float(split_fac.iloc[-1]) > 0 else 1.0
    split_fac = split_fac / latest_split

    # Split-adjusted price series (in latest-share coordinates)
    split_adj_close = pd.to_numeric(merged["close"], errors="coerce") * split_fac

    # Extract per-event cash dividends from ascending `adjust` diffs
    div_mult = pd.Series(1.0, index=merged.index, dtype=float)
    if "adjust" in f.columns and len(f) >= 2:
        # In ascending date order, `adjust` rises toward 0 on each ex-dividend date:
        # div paid on f.loc[i, "date"] = f.loc[i, "adjust"] - f.loc[i-1, "adjust"]
        f_asc = f.sort_values("date").reset_index(drop=True)
        for i in range(1, len(f_asc)):
            ex_date = f_asc.loc[i, "date"]
            div_amt = float(f_asc.loc[i, "adjust"] - f_asc.loc[i - 1, "adjust"])
            if not np.isfinite(div_amt) or div_amt <= 1e-6:
                continue
            # Find the last trading bar strictly before ex_date
            prior_mask = merged["date"] < ex_date
            if not prior_mask.any():
                continue
            prev_idx = int(merged.index[prior_mask][-1])
            prev_p = float(split_adj_close.iloc[prev_idx])
            if prev_p > div_amt and prev_p > 0:
                # Multiplicative dividend reinvestment factor applied to all bars prior to ex_date
                factor = np.clip((prev_p - div_amt) / prev_p, 0.70, 1.0)
                div_mult.iloc[: prev_idx + 1] *= factor

    total_fac = (split_fac * div_mult).to_numpy()
    out = pd.Series(total_fac, index=merged["index"]).reindex(df.index)
    latest = float(out.dropna().iloc[-1]) if not out.dropna().empty else 1.0
    return (out / latest) if latest > 0 else out


class AkShareHKUSProvider(MarketDataProvider):
    """Fetches HK and US daily OHLCV + multiplicative adjustment factor via akshare Sina endpoints."""

    name = "akshare"

    def __init__(self, request_pause_sec: float = 0.15) -> None:
        self.request_pause_sec = request_pause_sec

    def supports(self, instrument: Instrument) -> bool:
        return instrument.market in ("HK", "US")

    def fetch_ohlcv(
        self,
        instrument: Instrument,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        import akshare as ak

        if instrument.market == "HK":
            code = _to_hk_5digit(instrument.symbol)
            raw_df = ak.stock_hk_hist_sina(symbol=code, adjust="")
            time.sleep(self.request_pause_sec)
            try:
                adj_df = ak.stock_hk_hist_sina(symbol=code, adjust="hfq")
            except Exception as exc:
                logger.warning("AkShare HK hfq failed for %s (%s); using raw close", instrument.symbol, exc)
                adj_df = None
            fac_df = None
        elif instrument.market == "US":
            code = instrument.yf_symbol or instrument.symbol
            raw_df = ak.stock_us_hist_sina(symbol=code, adjust="")
            time.sleep(self.request_pause_sec)
            adj_df = None
            try:
                fac_df = ak.stock_us_hist_sina(symbol=code, adjust="qfq-factor")
            except Exception as exc:
                logger.warning("AkShare US qfq-factor failed for %s (%s); using raw close", instrument.symbol, exc)
                fac_df = None
        else:
            return normalize_ohlcv(pd.DataFrame(), instrument.symbol, instrument.market, instrument.currency, self.name)

        time.sleep(self.request_pause_sec)

        if raw_df is None or raw_df.empty:
            logger.warning("AkShare returned no data for %s", instrument.symbol)
            return normalize_ohlcv(pd.DataFrame(), instrument.symbol, instrument.market, instrument.currency, self.name)

        df = raw_df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
        df = df[(df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))].copy()
        if df.empty:
            return normalize_ohlcv(pd.DataFrame(), instrument.symbol, instrument.market, instrument.currency, self.name)

        if instrument.market == "US":
            df["adj_factor"] = _compute_us_multiplicative_adj_factor(df, fac_df)
        elif adj_df is not None and not adj_df.empty and "close" in adj_df.columns:
            a = adj_df[["date", "close"]].copy()
            a["date"] = pd.to_datetime(a["date"]).dt.tz_localize(None).dt.normalize()
            a = a.rename(columns={"close": "adj_close"})
            df = df.merge(a, on="date", how="left")
            raw_c = pd.to_numeric(df["close"], errors="coerce")
            adj_c = pd.to_numeric(df["adj_close"], errors="coerce")
            valid = (raw_c > 0) & (adj_c > 0)
            ratio = pd.Series(np.nan, index=df.index, dtype=float)
            ratio.loc[valid] = adj_c.loc[valid] / raw_c.loc[valid]
            ratio = ratio.ffill().bfill().fillna(1.0)
            latest = float(ratio.iloc[-1]) if float(ratio.iloc[-1]) > 0 else 1.0
            df["adj_factor"] = ratio / latest
        else:
            df["adj_factor"] = 1.0

        return normalize_ohlcv(
            df[["date", "open", "high", "low", "close", "volume", "adj_factor"]],
            symbol=instrument.symbol,
            market=instrument.market,
            currency=instrument.currency,
            source=self.name,
        )
