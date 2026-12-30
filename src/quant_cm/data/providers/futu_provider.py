"""Futu OpenD provider adapter (pluggable for HK/US/CN daily bars and exact lot_size).

Requires:
    pip install futu-api
    Local Futu OpenD gateway running at host:port (default 127.0.0.1:11111).
"""

from __future__ import annotations

import logging

import pandas as pd

from quant_cm.config import Instrument
from quant_cm.data.providers.base import MarketDataProvider
from quant_cm.data.schema import normalize_ohlcv

logger = logging.getLogger(__name__)


class FutuProvider(MarketDataProvider):
    """Fetches daily OHLCV and lot sizes via Futu OpenD API."""

    name = "futu"

    def __init__(self, host: str = "127.0.0.1", port: int = 11111) -> None:
        self.host = host
        self.port = port
        self._ctx = None

    def _get_ctx(self):
        if self._ctx is None:
            try:
                from futu import OpenQuoteContext
            except ImportError as exc:
                raise RuntimeError(
                    "futu-api is not installed. Run `pip install futu-api` to use FutuProvider."
                ) from exc
            self._ctx = OpenQuoteContext(host=self.host, port=self.port)
        return self._ctx

    def close(self) -> None:
        if self._ctx is not None:
            self._ctx.close()
            self._ctx = None

    def supports(self, instrument: Instrument) -> bool:
        return bool(instrument.futu_code)

    def fetch_ohlcv(
        self,
        instrument: Instrument,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        from futu import AuType, KLType, RET_OK

        ctx = self._get_ctx()
        code = instrument.futu_code
        if not code:
            raise ValueError(f"Instrument {instrument.symbol} has no futu_code configured")

        def _pull(autype):
            pages: list[pd.DataFrame] = []
            ret, data, page_req_key = ctx.request_history_kline(
                code,
                start=start_date,
                end=end_date,
                ktype=KLType.K_DAY,
                autype=autype,
                max_count=1000,
            )
            if ret != RET_OK:
                raise RuntimeError(f"Futu request_history_kline failed for {code}: {data}")
            pages.append(data)
            while page_req_key is not None:
                ret, data, page_req_key = ctx.request_history_kline(
                    code,
                    start=start_date,
                    end=end_date,
                    ktype=KLType.K_DAY,
                    autype=autype,
                    max_count=1000,
                    page_req_key=page_req_key,
                )
                if ret != RET_OK:
                    raise RuntimeError(f"Futu pagination failed for {code}: {data}")
                pages.append(data)
            return pd.concat(pages, ignore_index=True)

        # Pull raw (NONE) + backward-adjusted (HFQ) so we compute an immutable adj_factor
        raw_df = _pull(AuType.NONE)
        hfq_df = _pull(AuType.HFQ)
        if raw_df.empty:
            return normalize_ohlcv(pd.DataFrame(), instrument.symbol, instrument.market, instrument.currency, self.name)

        merged = raw_df[["time_key", "open", "high", "low", "close", "volume"]].merge(
            hfq_df[["time_key", "close"]].rename(columns={"close": "hfq_close"}),
            on="time_key",
            how="left",
        )
        merged["date"] = pd.to_datetime(merged["time_key"]).dt.normalize()
        raw_ratio = merged["hfq_close"] / merged["close"].replace(0, pd.NA)
        latest = raw_ratio.dropna().iloc[-1] if not raw_ratio.dropna().empty else 1.0
        merged["adj_factor"] = (raw_ratio / latest).ffill().bfill().fillna(1.0)

        return normalize_ohlcv(
            merged[["date", "open", "high", "low", "close", "volume", "adj_factor"]],
            symbol=instrument.symbol,
            market=instrument.market,
            currency=instrument.currency,
            source=self.name,
        )

    def fetch_lot_sizes(self, instruments: list[Instrument]) -> dict[str, int]:
        """Fetch live lot_size metadata from Futu OpenD for HK/US/CN symbols."""
        from futu import RET_OK

        ctx = self._get_ctx()
        codes = [i.futu_code for i in instruments if i.futu_code]
        if not codes:
            return {}
        ret, snap = ctx.get_market_snapshot(codes)
        if ret != RET_OK:
            raise RuntimeError(f"Futu get_market_snapshot failed: {snap}")
        code_to_sym = {i.futu_code: i.symbol for i in instruments if i.futu_code}
        return {
            code_to_sym[row["code"]]: int(row["lot_size"])
            for _, row in snap.iterrows()
            if row["code"] in code_to_sym and pd.notna(row["lot_size"])
        }
