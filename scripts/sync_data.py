#!/usr/bin/env python3
"""Sync cross-market daily OHLCV and FX data into the local Parquet warehouse.

Examples:
    # Auto mode: uses Tushare Pro for CN (if TUSHARE_TOKEN is set) + yfinance for HK/US/FX
    python scripts/sync_data.py --start 2020-01-01

    # Use Futu OpenD for HK/US + Tushare Pro for CN
    python scripts/sync_data.py --hk-us-source futu --start 2020-01-01

    # Generate offline synthetic data (for fast testing without internet)
    python scripts/sync_data.py --synthetic
"""

from __future__ import annotations

import argparse
import logging
from datetime import date
from pathlib import Path

from quant_cm.config import load_universe
from quant_cm.data.providers.akshare_provider import AkShareHKUSProvider
from quant_cm.data.providers.futu_provider import FutuProvider
from quant_cm.data.providers.synthetic_provider import SyntheticProvider
from quant_cm.data.providers.tushare_provider import TushareProvider
from quant_cm.data.providers.yfinance_provider import YFinanceProvider
from quant_cm.data.store import LocalDataStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("sync_data")

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync CN/HK/US daily data to local Parquet store.")
    parser.add_argument("--universe", default=str(PROJECT_ROOT / "config" / "universe.yaml"))
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data_store"))
    parser.add_argument("--start", default="2019-06-01", help="Start date (YYYY-MM-DD, include warmup)")
    parser.add_argument("--end", default=date.today().strftime("%Y-%m-%d"), help="End date (YYYY-MM-DD)")
    parser.add_argument("--hk-us-source", choices=["yfinance", "akshare", "futu"], default="yfinance")
    parser.add_argument("--futu-host", default="127.0.0.1")
    parser.add_argument("--futu-port", type=int, default=11111)
    parser.add_argument("--synthetic", action="store_true", help="Generate offline synthetic dataset")
    parser.add_argument("--force-full", action="store_true", help="Force full history re-download")
    args = parser.parse_args()

    universe = load_universe(args.universe)
    store = LocalDataStore(args.data_dir)

    if args.synthetic:
        synth = SyntheticProvider(seed=42)
        providers = [synth]
        fx_provider = synth
        logger.info("Using SyntheticProvider for all markets.")
    else:
        providers = []
        ts_prov = TushareProvider()
        if ts_prov.is_configured:
            providers.append(ts_prov)
            logger.info("TushareProvider enabled for CN A-shares, onshore ETFs, and FX.")
        else:
            logger.info("TUSHARE_TOKEN not set; falling back to yfinance (.SS/.SZ) for CN symbols.")

        if args.hk_us_source == "futu":
            providers.append(FutuProvider(host=args.futu_host, port=args.futu_port))
            logger.info("FutuProvider enabled for HK/US symbols.")
        elif args.hk_us_source == "akshare":
            providers.append(AkShareHKUSProvider())
            logger.info("AkShareHKUSProvider enabled for HK/US symbols.")

        yf_prov = YFinanceProvider(allow_cn_fallback=not ts_prov.is_configured)
        providers.append(yf_prov)
        fx_provider = ts_prov if ts_prov.is_configured else yf_prov

    logger.info("Syncing %d instruments from %s to %s ...", len(universe.all_instruments), args.start, args.end)
    status = store.sync_universe(
        universe=universe,
        providers=providers,
        fx_provider=fx_provider,
        start_date=args.start,
        end_date=args.end,
        force_full=args.force_full,
    )

    ok_cnt = sum(1 for v in status.values() if v.startswith(("OK", "REFRESHED")))
    logger.info("Sync complete: %d/%d succeeded.", ok_cnt, len(status))
    for sym, msg in sorted(status.items()):
        if not msg.startswith(("OK", "REFRESHED")):
            logger.warning("  %-12s -> %s", sym, msg)


if __name__ == "__main__":
    main()
