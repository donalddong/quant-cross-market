"""Standardized cross-market OHLCV and FX schemas & quality validation."""

from __future__ import annotations

import pandas as pd

OHLCV_COLUMNS = [
    "date",
    "symbol",
    "market",
    "currency",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "adj_factor",
    "source",
]

FX_COLUMNS = [
    "date",
    "currency",
    "rate_to_usd",
    "source",
]


def normalize_ohlcv(
    df: pd.DataFrame,
    symbol: str,
    market: str,
    currency: str,
    source: str,
) -> pd.DataFrame:
    """Normalize provider output into the standard daily OHLCV schema.

    Convention:
    - open/high/low/close store UNADJUSTED (raw) traded prices whenever available,
      while adj_factor converts raw prices to backward-adjusted prices:
          adj_close = close * adj_factor
      If a provider only supplies adjusted prices, adj_factor is set to 1.0
      and prices are consistent across the whole series for that single source.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=OHLCV_COLUMNS)

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    out["symbol"] = symbol
    out["market"] = market.upper()
    out["currency"] = currency.upper()
    out["source"] = source

    if "adj_factor" not in out.columns:
        out["adj_factor"] = 1.0

    for col in ["open", "high", "low", "close", "volume", "adj_factor"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out[OHLCV_COLUMNS]
    out = out.dropna(subset=["date", "open", "high", "low", "close"])
    out = out[(out["close"] > 0) & (out["open"] > 0)]
    out["volume"] = out["volume"].fillna(0.0).clip(lower=0.0)
    out["adj_factor"] = out["adj_factor"].ffill().bfill().fillna(1.0)
    out = out.drop_duplicates(subset=["date", "symbol"], keep="last")
    out = out.sort_values("date").reset_index(drop=True)
    return out


def validate_ohlcv_quality(df: pd.DataFrame) -> dict[str, list[str]]:
    """Run sanity checks on normalized OHLCV data and return warnings per symbol."""
    warnings: dict[str, list[str]] = {}
    if df.empty:
        return {"_global": ["Empty OHLCV dataframe"]}

    for symbol, grp in df.groupby("symbol"):
        msgs: list[str] = []
        grp = grp.sort_values("date")
        if (grp["high"] < grp["low"]).any():
            msgs.append(f"Found {(grp['high'] < grp['low']).sum()} bars with high < low")
        adj_c = grp["close"] * grp["adj_factor"]
        rets = adj_c.pct_change().dropna()
        extreme = rets[rets.abs() > 0.60]
        if not extreme.empty:
            msgs.append(
                f"Detected {len(extreme)} extreme >60% single-day adjusted jumps "
                f"(first on {grp.loc[extreme.index[0], 'date'].date()}): check split/dividend adjustment"
            )
        zero_vol_ratio = (grp["volume"] == 0).mean()
        if zero_vol_ratio > 0.05:
            msgs.append(f"{zero_vol_ratio:.1%} of bars have zero volume")
        if msgs:
            warnings[str(symbol)] = msgs
    return warnings
