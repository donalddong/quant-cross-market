"""Typed configuration loaders for universe.yaml and strategy.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Instrument:
    symbol: str
    name: str
    market: str          # "CN" | "HK" | "US"
    currency: str        # "CNY" | "HKD" | "USD"
    asset_type: str      # "ETF" | "STOCK"
    lot_size: int = 1
    sector: str = "BROAD"
    yf_symbol: str | None = None
    ts_code: str | None = None
    futu_code: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Instrument":
        return cls(
            symbol=str(data["symbol"]),
            name=str(data.get("name", data["symbol"])),
            market=str(data["market"]).upper(),
            currency=str(data["currency"]).upper(),
            asset_type=str(data.get("asset_type", "STOCK")).upper(),
            lot_size=int(data.get("lot_size", 1)),
            sector=str(data.get("sector", "BROAD")),
            yf_symbol=data.get("yf_symbol"),
            ts_code=data.get("ts_code"),
            futu_code=data.get("futu_code"),
        )


@dataclass
class UniverseConfig:
    benchmarks: dict[str, Instrument]
    defensive_assets: dict[str, Instrument]
    core_etfs: list[Instrument]
    satellite_pool: list[Instrument]

    @property
    def all_instruments(self) -> dict[str, Instrument]:
        """Deduplicated map of symbol -> Instrument across all sleeves."""
        out: dict[str, Instrument] = {}
        for inst in (
            list(self.benchmarks.values())
            + list(self.defensive_assets.values())
            + self.core_etfs
            + self.satellite_pool
        ):
            out[inst.symbol] = inst
        return out

    @property
    def core_symbols(self) -> list[str]:
        return [i.symbol for i in self.core_etfs]

    @property
    def satellite_symbols(self) -> list[str]:
        return [i.symbol for i in self.satellite_pool]

    def get(self, symbol: str) -> Instrument:
        return self.all_instruments[symbol]


@dataclass
class BacktestConfig:
    start_date: str = "2020-01-02"
    end_date: str = "2026-12-25"
    initial_capital: float = 200000.0
    base_currency: str = "USD"
    account_mode: str = "unified"  # "unified" | "bucketed"
    cn_bucket_ratio: float = 0.35


@dataclass
class PortfolioConfig:
    core_target_weight: float = 0.50
    satellite_target_weight: float = 0.50
    max_total_positions: int = 10
    drawdown_derisk_threshold: float = 0.08
    drawdown_recover_threshold: float = 0.04
    derisk_satellite_scale: float = 0.50


@dataclass
class CoreRotationConfig:
    rebalance_freq_days: int = 10
    top_k: int = 3
    max_positions: int = 4
    momentum_short_window: int = 25
    momentum_long_window: int = 60
    trend_ma_window: int = 60
    vol_window: int = 20
    max_single_weight: float = 0.20
    min_rebalance_diff: float = 0.02
    use_base_currency_returns: bool = True


@dataclass
class SatelliteSwingConfig:
    mode: str = "hybrid"  # "pullback" | "breakout" | "hybrid"
    max_positions: int = 6
    max_positions_per_market: int = 3
    max_single_weight: float = 0.10
    risk_per_trade: float = 0.012
    trend_fast_ma: int = 20
    trend_slow_ma: int = 60
    rsi_window: int = 6
    rsi_oversold: float = 35.0
    pullback_lookback: int = 5
    pullback_atr_band: float = 1.0
    breakout_window: int = 20
    breakout_vol_mult: float = 1.3
    rs_window: int = 20
    atr_window: int = 14
    hard_stop_atr: float = 2.0
    breakeven_trigger_atr: float = 1.5
    trailing_stop_atr: float = 2.5
    time_stop_days: int = 15
    time_stop_min_return: float = 0.02


@dataclass
class MarketRuleConfig:
    commission_rate: float = 0.00025
    min_commission: float = 5.0
    stamp_duty_sell: float = 0.0
    stamp_duty_both: float = 0.0
    slippage_bps: float = 5.0
    t_plus_one: bool = False
    enforce_price_limits: bool = False
    stock_limit_pct: float = 0.098
    chinext_limit_pct: float = 0.198


@dataclass
class StrategyConfig:
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    core_rotation: CoreRotationConfig = field(default_factory=CoreRotationConfig)
    satellite_swing: SatelliteSwingConfig = field(default_factory=SatelliteSwingConfig)
    market_rules: dict[str, MarketRuleConfig] = field(default_factory=dict)


def load_universe(path: str | Path) -> UniverseConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return UniverseConfig(
        benchmarks={k.upper(): Instrument.from_dict(v) for k, v in raw["benchmarks"].items()},
        defensive_assets={k: Instrument.from_dict(v) for k, v in raw["defensive_assets"].items()},
        core_etfs=[Instrument.from_dict(x) for x in raw["core_etfs"]],
        satellite_pool=[Instrument.from_dict(x) for x in raw["satellite_pool"]],
    )


def load_strategy_config(path: str | Path) -> StrategyConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    market_rules = {
        k.upper(): MarketRuleConfig(**v) for k, v in raw.get("market_rules", {}).items()
    }
    return StrategyConfig(
        backtest=BacktestConfig(**raw.get("backtest", {})),
        portfolio=PortfolioConfig(**raw.get("portfolio", {})),
        core_rotation=CoreRotationConfig(**raw.get("core_rotation", {})),
        satellite_swing=SatelliteSwingConfig(**raw.get("satellite_swing", {})),
        market_rules=market_rules,
    )
