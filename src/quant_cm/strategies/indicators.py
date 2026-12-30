"""Cross-market technical indicators computed strictly on native trading days.

Computing indicators on each symbol's own active trading days (before forward-filling onto
the union CN/HK/US calendar) prevents long market holidays (e.g. Golden Week / Lunar New Year)
from artificially collapsing ATR, volatility, or distorting RSI and moving averages.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _apply_native(
    series: pd.Series,
    tradable: pd.Series,
    fn,
) -> pd.Series:
    """Compute `fn` on active trading days only, then forward-fill onto union index."""
    mask = tradable.fillna(False).astype(bool) & series.notna()
    if mask.sum() == 0:
        return pd.Series(np.nan, index=series.index, dtype=float)
    native = series.loc[mask]
    res = fn(native)
    return res.reindex(series.index).ffill()


def native_sma(df: pd.DataFrame, is_tradable: pd.DataFrame, window: int) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
    for col in df.columns:
        out[col] = _apply_native(df[col], is_tradable[col], lambda s: s.rolling(window, min_periods=window).mean())
    return out


def native_rolling_high(
    df: pd.DataFrame,
    is_tradable: pd.DataFrame,
    window: int,
    shift: int = 1,
) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
    for col in df.columns:
        out[col] = _apply_native(
            df[col],
            is_tradable[col],
            lambda s: s.rolling(window, min_periods=window).max().shift(shift),
        )
    return out


def native_rolling_min(df: pd.DataFrame, is_tradable: pd.DataFrame, window: int) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
    for col in df.columns:
        out[col] = _apply_native(df[col], is_tradable[col], lambda s: s.rolling(window, min_periods=1).min())
    return out


def native_rsi(close: pd.DataFrame, is_tradable: pd.DataFrame, window: int = 6) -> pd.DataFrame:
    def _calc_rsi(s: pd.Series) -> pd.Series:
        delta = s.diff()
        gain = delta.clip(lower=0.0)
        loss = (-delta).clip(lower=0.0)
        avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0.0, np.nan)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        return rsi.where(avg_loss > 0, 100.0).where((avg_gain > 0) | (avg_loss > 0), 50.0)

    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    for col in close.columns:
        out[col] = _apply_native(close[col], is_tradable[col], _calc_rsi)
    return out


def native_atr(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    is_tradable: pd.DataFrame,
    window: int = 14,
) -> pd.DataFrame:
    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    for col in close.columns:
        mask = is_tradable[col].fillna(False).astype(bool) & close[col].notna()
        if mask.sum() < window:
            continue
        h = high[col].loc[mask]
        l = low[col].loc[mask]
        c = close[col].loc[mask]
        prev_c = c.shift(1)
        tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
        out[col] = atr.reindex(close.index).ffill()
    return out


def native_realized_vol(close: pd.DataFrame, is_tradable: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    def _calc_vol(s: pd.Series) -> pd.Series:
        log_ret = np.log(s / s.shift(1))
        return log_ret.rolling(window, min_periods=window).std() * np.sqrt(252.0)

    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    for col in close.columns:
        out[col] = _apply_native(close[col], is_tradable[col], _calc_vol)
    return out


def _rolling_log_regression_score(series: pd.Series, window: int) -> pd.Series:
    """Vectorized rolling OLS on log(price): returns Annualized Return * R^2."""
    vals = np.log(series.to_numpy(dtype=float))
    n = len(vals)
    scores = np.full(n, np.nan, dtype=float)
    if n < window:
        return pd.Series(scores, index=series.index)

    x = np.arange(window, dtype=float)
    x_mean = x.mean()
    x_demean = x - x_mean
    sxx = np.dot(x_demean, x_demean)

    for i in range(window - 1, n):
        y = vals[i - window + 1 : i + 1]
        if not np.all(np.isfinite(y)):
            continue
        y_mean = y.mean()
        y_demean = y - y_mean
        syy = np.dot(y_demean, y_demean)
        if syy <= 1e-12:
            scores[i] = 0.0
            continue
        sxy = np.dot(x_demean, y_demean)
        slope = sxy / sxx
        r2 = (sxy * sxy) / (sxx * syy)
        # Annualized compounded return clipped safely for numerical stability
        ann_ret = np.expm1(np.clip(slope * 252.0, -3.0, 3.0))
        scores[i] = ann_ret * r2
    return pd.Series(scores, index=series.index)


def native_momentum_score(
    price: pd.DataFrame,
    is_tradable: pd.DataFrame,
    window: int,
) -> pd.DataFrame:
    out = pd.DataFrame(index=price.index, columns=price.columns, dtype=float)
    for col in price.columns:
        out[col] = _apply_native(
            price[col],
            is_tradable[col],
            lambda s: _rolling_log_regression_score(s, window),
        )
    return out


def relative_strength_vs_benchmark(
    close: pd.DataFrame,
    is_tradable: pd.DataFrame,
    market_map: dict[str, str],
    benchmark_by_market: dict[str, str],
    window: int = 20,
) -> pd.DataFrame:
    """Compute window-day return minus home-market benchmark return."""
    ret = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    for col in close.columns:
        ret[col] = _apply_native(close[col], is_tradable[col], lambda s: s.pct_change(window))

    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    for col in close.columns:
        mkt = market_map.get(col, "US")
        bench_sym = benchmark_by_market.get(mkt)
        if bench_sym and bench_sym in ret.columns:
            out[col] = ret[col] - ret[bench_sym]
        else:
            out[col] = ret[col]
    return out
