"""Multi-currency, multi-calendar T->T+1 daily cross-market backtest engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from quant_cm.config import Instrument, MarketRuleConfig, StrategyConfig, UniverseConfig
from quant_cm.data.store import MarketDataset
from quant_cm.engine.market_rules import (
    apply_slippage,
    compute_local_fee,
    is_price_limit_blocked,
    size_buy_in_lots,
)
from quant_cm.strategies.core_rotation import CoreRotationStrategy
from quant_cm.strategies.satellite_swing import SatelliteSwingStrategy, SwingPositionState

SleeveName = Literal["CORE", "SATELLITE"]


@dataclass
class Position:
    symbol: str
    sleeve: SleeveName
    market: str
    currency: str
    adj_units: float
    avg_entry_adj_price: float
    entry_date: pd.Timestamp
    last_buy_date: pd.Timestamp
    cost_basis_base: float = 0.0


@dataclass
class PendingOrder:
    symbol: str
    sleeve: SleeveName
    side: Literal["BUY", "SELL"]
    signal_date: pd.Timestamp
    target_base_notional: float = 0.0   # Used for BUY or partial SELL
    close_full: bool = False            # Used for full SELL
    reason: str = ""
    entry_atr: float = 0.0
    age_days: int = 0
    max_age_days: int = 3               # Buy orders expire if market closed > 3 days; exits never expire


@dataclass
class TradeRecord:
    date: pd.Timestamp
    signal_date: pd.Timestamp
    symbol: str
    name: str
    sleeve: SleeveName
    market: str
    currency: str
    side: Literal["BUY", "SELL"]
    raw_shares: float
    adj_units: float
    exec_raw_price: float
    exec_adj_price: float
    fx_to_base: float
    notional_base: float
    fee_base: float
    realized_pnl_base: float
    reason: str


@dataclass
class BacktestResult:
    name: str
    config: StrategyConfig
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    pending_next_day: list[PendingOrder]
    final_positions: list[Position]


class CrossMarketBacktester:
    """Event-driven daily backtester with zero look-ahead (T-close signal -> T+1 open fill)."""

    def __init__(
        self,
        universe: UniverseConfig,
        config: StrategyConfig,
        dataset: MarketDataset,
        name: str = "CrossMarket_50Core_50Sat",
    ) -> None:
        self.universe = universe
        self.config = config
        self.dataset = dataset
        self.name = name

        self.core_strategy = CoreRotationStrategy(universe, config.core_rotation)
        self.sat_strategy = SatelliteSwingStrategy(universe, config.satellite_swing)

    def _rule_for(self, market: str) -> MarketRuleConfig:
        return self.config.market_rules.get(market, MarketRuleConfig())

    def _bucket_for(self, market: str) -> str:
        if self.config.backtest.account_mode == "bucketed":
            return "CN" if market == "CN" else "OVERSEAS"
        return "GLOBAL"

    def run(self, warmup_days: int = 70) -> BacktestResult:
        ds = self.dataset
        cfg = self.config
        dates = ds.dates

        self.core_strategy.prepare(ds)
        self.sat_strategy.prepare(ds)

        # Initialize cash buckets in base_currency
        init_cap = cfg.backtest.initial_capital
        if cfg.backtest.account_mode == "bucketed":
            cn_ratio = cfg.backtest.cn_bucket_ratio
            cash_buckets = {
                "CN": init_cap * cn_ratio,
                "OVERSEAS": init_cap * (1.0 - cn_ratio),
            }
        else:
            cash_buckets = {"GLOBAL": init_cap}

        # Keyed by (sleeve, symbol)
        positions: dict[tuple[SleeveName, str], Position] = {}
        swing_states: dict[str, SwingPositionState] = {}
        pending_orders: list[PendingOrder] = []
        trades: list[TradeRecord] = []
        daily_rows: list[dict] = []

        peak_equity = init_cap
        derisk_active = False
        rebalance_counter = 0

        for idx, date in enumerate(dates):
            prev_date = dates[idx - 1] if idx > 0 else None

            # ==================================================================
            # 1. MORNING OPEN EXECUTION (orders generated at prior close)
            # ==================================================================
            next_pending: list[PendingOrder] = []
            # Execute SELL orders first to free up cash before BUY orders
            ordered_queue = sorted(pending_orders, key=lambda o: 0 if o.side == "SELL" else 1)

            for order in ordered_queue:
                sym = order.symbol
                if sym not in ds.instruments:
                    continue
                inst = ds.instruments[sym]
                rule = self._rule_for(inst.market)
                bucket = self._bucket_for(inst.market)

                # If market is closed / suspended today, carry order forward
                if not bool(ds.is_tradable.at[date, sym]):
                    order.age_days += 1
                    if order.side == "SELL" or order.age_days <= order.max_age_days:
                        next_pending.append(order)
                    continue

                raw_open = float(ds.raw_open.at[date, sym])
                adj_open = float(ds.adj_open.at[date, sym])
                fx = float(ds.fx_to_base.at[date, inst.currency])
                prev_raw_close = (
                    float(ds.raw_close.at[prev_date, sym])
                    if prev_date is not None and pd.notna(ds.raw_close.at[prev_date, sym])
                    else None
                )

                # Enforce CN price limit lockouts
                if is_price_limit_blocked(order.side, sym, raw_open, prev_raw_close, rule):
                    order.age_days += 1
                    if order.side == "SELL" or order.age_days <= order.max_age_days:
                        next_pending.append(order)
                    continue

                key = (order.sleeve, sym)

                if order.side == "SELL":
                    pos = positions.get(key)
                    if pos is None or pos.adj_units <= 1e-9:
                        continue
                    # Enforce T+1 rule
                    if rule.t_plus_one and pos.last_buy_date == date:
                        next_pending.append(order)
                        continue

                    exec_raw = apply_slippage(raw_open, "SELL", rule)
                    exec_adj = apply_slippage(adj_open, "SELL", rule)

                    if order.close_full:
                        sell_adj_units = pos.adj_units
                    else:
                        target_local = order.target_base_notional / fx
                        raw_shares, actual_local, sell_adj_units = size_buy_in_lots(
                            target_local, exec_raw, exec_adj, inst.lot_size
                        )
                        if sell_adj_units <= 0:
                            continue
                        sell_adj_units = min(sell_adj_units, pos.adj_units)

                    local_notional = sell_adj_units * exec_adj
                    fee_local = compute_local_fee(local_notional, "SELL", inst, rule)
                    notional_base = local_notional * fx
                    fee_base = fee_local * fx

                    frac = sell_adj_units / pos.adj_units
                    released_cost = pos.cost_basis_base * frac
                    realized_pnl = notional_base - fee_base - released_cost

                    cash_buckets[bucket] += notional_base - fee_base
                    raw_shares_est = local_notional / exec_raw if exec_raw > 0 else 0.0

                    trades.append(
                        TradeRecord(
                            date=date,
                            signal_date=order.signal_date,
                            symbol=sym,
                            name=inst.name,
                            sleeve=order.sleeve,
                            market=inst.market,
                            currency=inst.currency,
                            side="SELL",
                            raw_shares=raw_shares_est,
                            adj_units=sell_adj_units,
                            exec_raw_price=exec_raw,
                            exec_adj_price=exec_adj,
                            fx_to_base=fx,
                            notional_base=notional_base,
                            fee_base=fee_base,
                            realized_pnl_base=realized_pnl,
                            reason=order.reason,
                        )
                    )

                    remaining_units = pos.adj_units - sell_adj_units
                    if order.close_full or remaining_units <= 1e-8:
                        del positions[key]
                        if order.sleeve == "SATELLITE" and sym in swing_states:
                            del swing_states[sym]
                    else:
                        pos.adj_units = remaining_units
                        pos.cost_basis_base -= released_cost

                elif order.side == "BUY":
                    held_unique = {p.symbol for p in positions.values()}
                    if sym not in held_unique and len(held_unique) >= cfg.portfolio.max_total_positions:
                        order.age_days += 1
                        if order.age_days <= order.max_age_days:
                            next_pending.append(order)
                        continue
                    avail_cash = cash_buckets[bucket]
                    # Reserve a small buffer for fees
                    max_affordable_base = max(0.0, avail_cash * 0.995)
                    spend_base = min(order.target_base_notional, max_affordable_base)
                    if spend_base <= 10.0:
                        continue

                    exec_raw = apply_slippage(raw_open, "BUY", rule)
                    exec_adj = apply_slippage(adj_open, "BUY", rule)
                    target_local = spend_base / fx
                    raw_shares, local_notional, buy_adj_units = size_buy_in_lots(
                        target_local, exec_raw, exec_adj, inst.lot_size
                    )
                    if raw_shares <= 0 or buy_adj_units <= 0:
                        continue

                    fee_local = compute_local_fee(local_notional, "BUY", inst, rule)
                    total_cost_base = (local_notional + fee_local) * fx
                    if total_cost_base > cash_buckets[bucket]:
                        # Step down by one lot if fee pushed slightly over cash
                        reduced_local = max(0.0, local_notional - exec_raw * inst.lot_size)
                        raw_shares, local_notional, buy_adj_units = size_buy_in_lots(
                            reduced_local, exec_raw, exec_adj, inst.lot_size
                        )
                        if raw_shares <= 0:
                            continue
                        fee_local = compute_local_fee(local_notional, "BUY", inst, rule)
                        total_cost_base = (local_notional + fee_local) * fx
                        if total_cost_base > cash_buckets[bucket]:
                            continue

                    notional_base = local_notional * fx
                    fee_base = fee_local * fx
                    cash_buckets[bucket] -= total_cost_base

                    if key in positions:
                        pos = positions[key]
                        new_units = pos.adj_units + buy_adj_units
                        pos.avg_entry_adj_price = (
                            pos.adj_units * pos.avg_entry_adj_price + buy_adj_units * exec_adj
                        ) / new_units
                        pos.adj_units = new_units
                        pos.last_buy_date = date
                        pos.cost_basis_base += total_cost_base
                    else:
                        positions[key] = Position(
                            symbol=sym,
                            sleeve=order.sleeve,
                            market=inst.market,
                            currency=inst.currency,
                            adj_units=buy_adj_units,
                            avg_entry_adj_price=exec_adj,
                            entry_date=date,
                            last_buy_date=date,
                            cost_basis_base=total_cost_base,
                        )
                        if order.sleeve == "SATELLITE":
                            atr_val = order.entry_atr if order.entry_atr > 0 else exec_adj * 0.03
                            swing_states[sym] = SwingPositionState(
                                symbol=sym,
                                market=inst.market,
                                entry_date=date,
                                entry_price=exec_adj,
                                entry_atr=atr_val,
                                hard_stop=exec_adj - cfg.satellite_swing.hard_stop_atr * atr_val,
                                peak_close=exec_adj,
                                breakeven_armed=False,
                                holding_days=0,
                                entry_reason=order.reason,
                            )

                    trades.append(
                        TradeRecord(
                            date=date,
                            signal_date=order.signal_date,
                            symbol=sym,
                            name=inst.name,
                            sleeve=order.sleeve,
                            market=inst.market,
                            currency=inst.currency,
                            side="BUY",
                            raw_shares=float(raw_shares),
                            adj_units=buy_adj_units,
                            exec_raw_price=exec_raw,
                            exec_adj_price=exec_adj,
                            fx_to_base=fx,
                            notional_base=notional_base,
                            fee_base=fee_base,
                            realized_pnl_base=0.0,
                            reason=order.reason,
                        )
                    )

            pending_orders = next_pending

            # ==================================================================
            # 2. END-OF-DAY MARK-TO-MARKET & DRAWDOWN RISK OVERLAY
            # ==================================================================
            core_val = 0.0
            sat_val = 0.0
            mkt_vals = {"CN": 0.0, "HK": 0.0, "US": 0.0}
            bucket_equity = dict(cash_buckets)
            pos_val_by_key: dict[tuple[SleeveName, str], float] = {}

            for key, pos in positions.items():
                close_adj = float(ds.adj_close.at[date, pos.symbol])
                fx = float(ds.fx_to_base.at[date, pos.currency])
                val_base = pos.adj_units * close_adj * fx
                pos_val_by_key[key] = val_base
                if pos.sleeve == "CORE":
                    core_val += val_base
                else:
                    sat_val += val_base
                mkt_vals[pos.market] = mkt_vals.get(pos.market, 0.0) + val_base
                b = self._bucket_for(pos.market)
                bucket_equity[b] = bucket_equity.get(b, 0.0) + val_base

            total_cash = sum(cash_buckets.values())
            total_equity = total_cash + core_val + sat_val
            if total_equity > peak_equity:
                peak_equity = total_equity
            drawdown = total_equity / peak_equity - 1.0 if peak_equity > 0 else 0.0

            # Drawdown de-risking hysteresis: halve satellite target if DD <= -8%, restore if DD >= -4%
            if not derisk_active and drawdown <= -cfg.portfolio.drawdown_derisk_threshold:
                derisk_active = True
            elif derisk_active and drawdown >= -cfg.portfolio.drawdown_recover_threshold:
                derisk_active = False

            unique_held_symbols = {pos.symbol for pos in positions.values()}
            n_core = sum(1 for (sl, _) in positions if sl == "CORE")
            n_sat = sum(1 for (sl, _) in positions if sl == "SATELLITE")

            daily_rows.append(
                {
                    "date": date,
                    "equity": total_equity,
                    "cash": total_cash,
                    "core_value": core_val,
                    "satellite_value": sat_val,
                    "cn_value": mkt_vals["CN"],
                    "hk_value": mkt_vals["HK"],
                    "us_value": mkt_vals["US"],
                    "n_positions": len(unique_held_symbols),
                    "n_core": n_core,
                    "n_satellite": n_sat,
                    "drawdown": drawdown,
                    "derisk_active": derisk_active,
                }
            )

            # Skip signal generation during indicator warmup
            if idx < warmup_days:
                continue

            # ==================================================================
            # 3. AFTER-CLOSE SIGNAL GENERATION (queued for T+1 open)
            # ==================================================================
            # Avoid duplicating orders already pending for a (sleeve, symbol)
            pending_keys = {(o.sleeve, o.symbol) for o in pending_orders}

            # --- 3A. Core Sleeve Rebalance (every rebalance_freq_days) ---
            if cfg.portfolio.core_target_weight > 0 and (rebalance_counter % cfg.core_rotation.rebalance_freq_days == 0):
                target_core_weights: dict[str, float] = {}
                if cfg.backtest.account_mode == "bucketed":
                    cn_share = bucket_equity.get("CN", 0.0) / max(total_equity, 1.0)
                    os_share = bucket_equity.get("OVERSEAS", 0.0) / max(total_equity, 1.0)
                    cn_sig = self.core_strategy.generate_target_weights(
                        date=date,
                        sleeve_budget=cfg.portfolio.core_target_weight * cn_share,
                        allowed_markets={"CN"},
                        defensive_symbol=self.universe.defensive_assets["CN"].symbol,
                        top_k_override=1,
                    )
                    os_sig = self.core_strategy.generate_target_weights(
                        date=date,
                        sleeve_budget=cfg.portfolio.core_target_weight * os_share,
                        allowed_markets={"US", "HK"},
                        defensive_symbol=self.universe.defensive_assets["global"].symbol,
                        top_k_override=2,
                    )
                    for sym, w in {**cn_sig.target_weights, **os_sig.target_weights}.items():
                        target_core_weights[sym] = target_core_weights.get(sym, 0.0) + w
                else:
                    sig = self.core_strategy.generate_target_weights(
                        date=date,
                        sleeve_budget=cfg.portfolio.core_target_weight,
                    )
                    target_core_weights = sig.target_weights

                current_core_syms = {sym for (sl, sym) in positions if sl == "CORE"}
                all_core_syms = sorted(
                    current_core_syms | set(target_core_weights.keys()),
                    key=lambda s: (-target_core_weights.get(s, 0.0), s),
                )

                for sym in all_core_syms:
                    if ("CORE", sym) in pending_keys:
                        continue
                    curr_w = pos_val_by_key.get(("CORE", sym), 0.0) / max(total_equity, 1.0)
                    tgt_w = target_core_weights.get(sym, 0.0)
                    diff_w = tgt_w - curr_w

                    if tgt_w <= 1e-6 and curr_w > 0:
                        pending_orders.append(
                            PendingOrder(
                                symbol=sym,
                                sleeve="CORE",
                                side="SELL",
                                signal_date=date,
                                close_full=True,
                                reason="CORE_ROTATE_OUT",
                            )
                        )
                        pending_keys.add(("CORE", sym))
                    elif abs(diff_w) >= cfg.core_rotation.min_rebalance_diff:
                        if diff_w < 0:
                            pending_orders.append(
                                PendingOrder(
                                    symbol=sym,
                                    sleeve="CORE",
                                    side="SELL",
                                    signal_date=date,
                                    target_base_notional=abs(diff_w) * total_equity,
                                    close_full=False,
                                    reason="CORE_REBALANCE_TRIM",
                                )
                            )
                        else:
                            pending_orders.append(
                                PendingOrder(
                                    symbol=sym,
                                    sleeve="CORE",
                                    side="BUY",
                                    signal_date=date,
                                    target_base_notional=diff_w * total_equity,
                                    reason="CORE_ROTATE_IN",
                                )
                            )
                        pending_keys.add(("CORE", sym))

            rebalance_counter += 1

            # --- 3B. Satellite Sleeve Daily Exits & Entries ---
            if cfg.portfolio.satellite_target_weight > 0:
                exit_orders = self.sat_strategy.evaluate_exits(date, ds, swing_states)
                exiting_syms: set[str] = set()
                for ex in exit_orders:
                    exiting_syms.add(ex.symbol)
                    if ("SATELLITE", ex.symbol) not in pending_keys:
                        pending_orders.append(
                            PendingOrder(
                                symbol=ex.symbol,
                                sleeve="SATELLITE",
                                side="SELL",
                                signal_date=date,
                                close_full=True,
                                reason=ex.reason,
                            )
                        )
                        pending_keys.add(("SATELLITE", ex.symbol))

                # Also count any already-pending satellite sells/buys
                pending_sat_buys = {
                    o.symbol for o in pending_orders if o.sleeve == "SATELLITE" and o.side == "BUY"
                }
                pending_sat_sells = {
                    o.symbol for o in pending_orders if o.sleeve == "SATELLITE" and o.side == "SELL"
                }
                exiting_syms |= pending_sat_sells

                # Expected core count after pending core orders
                active_core_syms = {sym for (sl, sym) in positions if sl == "CORE"}
                for o in pending_orders:
                    if o.sleeve == "CORE":
                        if o.side == "BUY":
                            active_core_syms.add(o.symbol)
                        elif o.side == "SELL" and o.close_full:
                            active_core_syms.discard(o.symbol)

                active_sat_count = len(swing_states) - len(exiting_syms & set(swing_states.keys())) + len(pending_sat_buys)
                max_sat_by_total = max(0, cfg.portfolio.max_total_positions - len(active_core_syms))
                max_sat_allowed = min(cfg.satellite_swing.max_positions, max_sat_by_total)
                available_slots = max(0, max_sat_allowed - active_sat_count)

                derisk_scale = cfg.portfolio.derisk_satellite_scale if derisk_active else 1.0
                target_sat_budget = cfg.portfolio.satellite_target_weight * derisk_scale

                # Current satellite weight minus exiting positions plus pending buys
                retained_sat_val = sum(
                    val
                    for (sl, sym), val in pos_val_by_key.items()
                    if sl == "SATELLITE" and sym not in exiting_syms
                )
                pending_sat_buy_val = sum(
                    o.target_base_notional
                    for o in pending_orders
                    if o.sleeve == "SATELLITE" and o.side == "BUY"
                )
                remaining_sat_budget = max(
                    0.0,
                    target_sat_budget - (retained_sat_val + pending_sat_buy_val) / max(total_equity, 1.0),
                )

                if available_slots > 0 and remaining_sat_budget >= 0.02:
                    # Exclude symbols already pending buy
                    effective_states = dict(swing_states)
                    for sym in sorted(pending_sat_buys):
                        effective_states[sym] = SwingPositionState(
                            symbol=sym,
                            market=ds.instruments[sym].market,
                            entry_date=date,
                            entry_price=1.0,
                            entry_atr=0.01,
                            hard_stop=0.0,
                            peak_close=1.0,
                        )
                    entries = self.sat_strategy.scan_entries(
                        date=date,
                        dataset=ds,
                        current_positions=effective_states,
                        exiting_symbols=exiting_syms,
                        available_slots=available_slots,
                        remaining_sleeve_budget=remaining_sat_budget,
                        derisk_scale=derisk_scale,
                    )
                    for ent in entries:
                        if ("SATELLITE", ent.symbol) in pending_keys:
                            continue
                        pending_orders.append(
                            PendingOrder(
                                symbol=ent.symbol,
                                sleeve="SATELLITE",
                                side="BUY",
                                signal_date=date,
                                target_base_notional=ent.target_weight * total_equity,
                                reason=ent.reason,
                                entry_atr=ent.entry_atr,
                            )
                        )
                        pending_keys.add(("SATELLITE", ent.symbol))

        equity_df = pd.DataFrame(daily_rows).set_index("date")
        trades_df = pd.DataFrame([t.__dict__ for t in trades])
        return BacktestResult(
            name=self.name,
            config=cfg,
            equity_curve=equity_df,
            trades=trades_df,
            pending_next_day=pending_orders,
            final_positions=list(positions.values()),
        )
