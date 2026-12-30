"""Local Parquet warehouse and cross-market calendar/FX alignment."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from quant_cm.config import Instrument, UniverseConfig
from quant_cm.data.providers.base import MarketDataProvider
from quant_cm.data.schema import FX_COLUMNS, OHLCV_COLUMNS, validate_ohlcv_quality

logger = logging.getLogger(__name__)


@dataclass
class MarketDataset:
    """Aligned cross-market daily panels ready for indicator calculation and backtesting."""

    dates: pd.DatetimeIndex
    base_currency: str
    instruments: dict[str, Instrument]
    # Unadjusted (raw) prices, forward-filled for reference / lot-size notional calculation
    raw_open: pd.DataFrame
    raw_close: pd.DataFrame
    # Adjusted prices (raw * adj_factor), forward-filled for continuous indicators & total return
    adj_open: pd.DataFrame
    adj_high: pd.DataFrame
    adj_low: pd.DataFrame
    adj_close: pd.DataFrame
    volume: pd.DataFrame
    adj_factor: pd.DataFrame
    # True ONLY on days when the symbol actually traded (not a market holiday or suspension)
    is_tradable: pd.DataFrame
    # Daily FX matrix: columns = currencies ("USD", "HKD", "CNY"), value = 1 ccy in base_currency
    fx_to_base: pd.DataFrame
    # Adjusted close converted to base_currency for apples-to-apples cross-market momentum
    base_adj_close: pd.DataFrame


class LocalDataStore:
    """Parquet-backed local warehouse enforcing single-source consistency per symbol."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)
        self.ohlcv_dir = self.root_dir / "ohlcv"
        self.fx_path = self.root_dir / "fx.parquet"
        self.ohlcv_dir.mkdir(parents=True, exist_ok=True)

    def _symbol_path(self, symbol: str) -> Path:
        safe = symbol.replace("/", "_")
        return self.ohlcv_dir / f"{safe}.parquet"

    def save_symbol(self, df: pd.DataFrame, merge_existing: bool = True) -> Path:
        if df.empty:
            raise ValueError("Cannot save empty OHLCV dataframe")
        symbol = str(df["symbol"].iloc[0])
        new_source = str(df["source"].iloc[0])
        path = self._symbol_path(symbol)

        if merge_existing and path.exists():
            existing = pd.read_parquet(path)
            if not existing.empty:
                old_source = str(existing["source"].iloc[0])
                if old_source != new_source:
                    logger.warning(
                        "Replacing %s history from source '%s' with '%s' to avoid mixed-source adjustment drift.",
                        symbol,
                        old_source,
                        new_source,
                    )
                else:
                    combined = pd.concat([existing, df], ignore_index=True)
                    combined = (
                        combined.drop_duplicates(subset=["date", "symbol"], keep="last")
                        .sort_values("date")
                        .reset_index(drop=True)
                    )
                    df = combined[OHLCV_COLUMNS]

        df.to_parquet(path, index=False)
        return path

    def load_symbol(self, symbol: str) -> pd.DataFrame:
        path = self._symbol_path(symbol)
        if not path.exists():
            return pd.DataFrame(columns=OHLCV_COLUMNS)
        df = pd.read_parquet(path)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        return df.sort_values("date").reset_index(drop=True)

    def save_fx(self, fx_df: pd.DataFrame) -> Path:
        if fx_df.empty:
            raise ValueError("Cannot save empty FX dataframe")
        fx_df = fx_df[FX_COLUMNS].copy()
        fx_df["date"] = pd.to_datetime(fx_df["date"]).dt.normalize()
        if self.fx_path.exists():
            existing = pd.read_parquet(self.fx_path)
            existing["date"] = pd.to_datetime(existing["date"]).dt.normalize()
            fx_df = pd.concat([existing, fx_df], ignore_index=True)
        fx_df = (
            fx_df.drop_duplicates(subset=["date", "currency"], keep="last")
            .sort_values(["currency", "date"])
            .reset_index(drop=True)
        )
        fx_df.to_parquet(self.fx_path, index=False)
        return self.fx_path

    def load_fx(self) -> pd.DataFrame:
        if not self.fx_path.exists():
            return pd.DataFrame(columns=FX_COLUMNS)
        df = pd.read_parquet(self.fx_path)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        return df

    def sync_universe(
        self,
        universe: UniverseConfig,
        providers: list[MarketDataProvider],
        fx_provider: MarketDataProvider,
        start_date: str,
        end_date: str,
        force_full: bool = False,
    ) -> dict[str, str]:
        """Fetch and persist all instruments in the universe using the first supporting provider."""
        status: dict[str, str] = {}
        all_insts = universe.all_instruments

        for symbol, inst in all_insts.items():
            supporting = [p for p in providers if p.supports(inst)]
            if not supporting:
                status[symbol] = "SKIPPED (no provider)"
                logger.warning("No provider supports %s (%s)", symbol, inst.market)
                continue

            existing_path = self._symbol_path(symbol)
            existing_df = self.load_symbol(symbol) if (not force_full and existing_path.exists()) else pd.DataFrame()
            existing_src = str(existing_df["source"].iloc[0]) if not existing_df.empty else None

            # Keep single-source consistency when an existing series is already cached;
            # on first-time sync, allow fallback across supporting providers if primary fails.
            candidates = (
                [p for p in supporting if p.name == existing_src] or supporting[:1]
                if existing_src
                else supporting
            )

            last_msg = "EMPTY"
            for chosen in candidates:
                fetch_start = start_date
                if not force_full and not existing_df.empty and existing_src == chosen.name:
                    last_dt = existing_df["date"].max()
                    if existing_df["date"].min() <= pd.Timestamp(start_date) + pd.Timedelta(days=14):
                        fetch_start = (last_dt - pd.Timedelta(days=15)).strftime("%Y-%m-%d")

                try:
                    df = chosen.fetch_ohlcv(inst, fetch_start, end_date)
                    if df.empty:
                        last_msg = f"EMPTY ({chosen.name})"
                        continue

                    if fetch_start != start_date and not existing_df.empty:
                        overlap = existing_df.merge(df[["date", "adj_factor"]], on="date", suffixes=("_old", "_new"))
                        if not overlap.empty:
                            max_diff = (overlap["adj_factor_old"] - overlap["adj_factor_new"]).abs().max()
                            if max_diff > 1e-4:
                                logger.info("Adjustment factor changed for %s; re-fetching full history.", symbol)
                                df = chosen.fetch_ohlcv(inst, start_date, end_date)
                                self.save_symbol(df, merge_existing=False)
                                last_msg = f"REFRESHED ({chosen.name}, {len(df)} rows)"
                                break
                    self.save_symbol(df, merge_existing=(fetch_start != start_date))
                    last_msg = f"OK ({chosen.name}, {len(df)} rows)"
                    break
                except Exception as exc:
                    last_msg = f"ERROR ({chosen.name}: {exc})"
                    logger.warning("Failed fetching %s via %s: %s", symbol, chosen.name, exc)

            status[symbol] = last_msg

        currencies = sorted({i.currency for i in all_insts.values()})
        fx_df = fx_provider.fetch_fx(currencies, start_date, end_date)
        if not fx_df.empty:
            self.save_fx(fx_df)

        return status

    def load_aligned_dataset(
        self,
        universe: UniverseConfig,
        start_date: str,
        end_date: str,
        base_currency: str = "USD",
    ) -> MarketDataset:
        """Build aligned cross-market daily panels with FX conversion and tradability masks."""
        base_currency = base_currency.upper()
        all_insts = universe.all_instruments

        frames: list[pd.DataFrame] = []
        loaded_insts: dict[str, Instrument] = {}
        for symbol, inst in all_insts.items():
            df = self.load_symbol(symbol)
            if df.empty:
                logger.warning("Missing local data for %s; excluding from dataset", symbol)
                continue
            df = df[(df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))]
            if df.empty:
                continue
            frames.append(df)
            loaded_insts[symbol] = inst

        if not frames:
            raise RuntimeError(f"No OHLCV data found in {self.ohlcv_dir}. Run sync_data.py first.")

        combined = pd.concat(frames, ignore_index=True)
        warnings = validate_ohlcv_quality(combined)
        for sym, msgs in warnings.items():
            for m in msgs:
                logger.warning("Data quality [%s]: %s", sym, m)

        # Union of all observed trading dates across CN/HK/US
        all_dates = pd.DatetimeIndex(sorted(combined["date"].unique()))
        symbols = sorted(loaded_insts.keys())

        def _pivot(col: str) -> pd.DataFrame:
            p = combined.pivot(index="date", columns="symbol", values=col)
            return p.reindex(index=all_dates, columns=symbols)

        raw_open_raw = _pivot("open")
        raw_high_raw = _pivot("high")
        raw_low_raw = _pivot("low")
        raw_close_raw = _pivot("close")
        vol_raw = _pivot("volume")
        adj_factor_raw = _pivot("adj_factor")

        # Tradable mask MUST be computed BEFORE forward-filling prices
        is_tradable = raw_close_raw.notna() & raw_open_raw.notna() & (vol_raw.fillna(0.0) > 0)

        # Forward-fill prices for mark-to-market & continuous indicators across cross-market holidays
        adj_factor = adj_factor_raw.ffill()
        raw_open = raw_open_raw.ffill()
        raw_high = raw_high_raw.ffill()
        raw_low = raw_low_raw.ffill()
        raw_close = raw_close_raw.ffill()
        volume = vol_raw.fillna(0.0)

        adj_open = raw_open * adj_factor
        adj_high = raw_high * adj_factor
        adj_low = raw_low * adj_factor
        adj_close = raw_close * adj_factor

        # Build FX matrix (1 unit of currency -> base_currency)
        fx_raw = self.load_fx()
        currencies = sorted({inst.currency for inst in loaded_insts.values()} | {"USD", base_currency})
        if fx_raw.empty:
            logger.warning("No FX file found; falling back to static reference FX rates.")
            fx_to_usd = pd.DataFrame(
                {"USD": 1.0, "HKD": 1.0 / 7.80, "CNY": 1.0 / 7.20},
                index=all_dates,
            )
        else:
            fx_to_usd = (
                fx_raw.pivot(index="date", columns="currency", values="rate_to_usd")
                .reindex(all_dates)
                .ffill()
                .bfill()
            )
            fx_to_usd["USD"] = 1.0
            for ccy, fallback in [("HKD", 1.0 / 7.80), ("CNY", 1.0 / 7.20)]:
                if ccy not in fx_to_usd.columns:
                    fx_to_usd[ccy] = fallback
                else:
                    fx_to_usd[ccy] = fx_to_usd[ccy].fillna(fallback)

        base_in_usd = fx_to_usd[base_currency]
        fx_to_base = fx_to_usd[currencies].div(base_in_usd, axis=0)

        # Convert adjusted close to base currency for cross-market momentum scoring
        base_adj_close = pd.DataFrame(index=all_dates, columns=symbols, dtype=float)
        for sym in symbols:
            ccy = loaded_insts[sym].currency
            base_adj_close[sym] = adj_close[sym] * fx_to_base[ccy]

        return MarketDataset(
            dates=all_dates,
            base_currency=base_currency,
            instruments=loaded_insts,
            raw_open=raw_open,
            raw_close=raw_close,
            adj_open=adj_open,
            adj_high=adj_high,
            adj_low=adj_low,
            adj_close=adj_close,
            volume=volume,
            adj_factor=adj_factor,
            is_tradable=is_tradable,
            fx_to_base=fx_to_base,
            base_adj_close=base_adj_close,
        )
