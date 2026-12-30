"""Market-specific execution rules: slippage, commissions, stamp duty, lot sizes, and CN price limits."""

from __future__ import annotations

import math

from quant_cm.config import Instrument, MarketRuleConfig


def get_cn_limit_pct(symbol: str, rule: MarketRuleConfig) -> float:
    """Return approximate daily price-limit threshold for A-shares (10% main board, 20% 300/688)."""
    code = symbol.split(".")[0]
    if code.startswith(("300", "301", "688", "689")):
        return rule.chinext_limit_pct
    return rule.stock_limit_pct


def is_price_limit_blocked(
    side: str,
    symbol: str,
    raw_open: float,
    prev_raw_close: float | None,
    rule: MarketRuleConfig,
) -> bool:
    """Return True if an A-share open gaps to limit-up (blocking buys) or limit-down (blocking sells)."""
    if not rule.enforce_price_limits or prev_raw_close is None or prev_raw_close <= 0:
        return False
    limit_pct = get_cn_limit_pct(symbol, rule)
    open_ret = raw_open / prev_raw_close - 1.0
    if side == "BUY" and open_ret >= limit_pct:
        return True
    if side == "SELL" and open_ret <= -limit_pct:
        return True
    return False


def apply_slippage(price: float, side: str, rule: MarketRuleConfig) -> float:
    slip = rule.slippage_bps / 10000.0
    return price * (1.0 + slip) if side == "BUY" else price * (1.0 - slip)


def compute_local_fee(
    local_notional: float,
    side: str,
    inst: Instrument,
    rule: MarketRuleConfig,
) -> float:
    """Compute commission + stamp duty in the instrument's local currency."""
    if local_notional <= 0:
        return 0.0
    commission = max(rule.min_commission, local_notional * rule.commission_rate)
    stamp_duty = 0.0
    # ETFs are exempt from stamp duty in both CN and HK
    if inst.asset_type == "STOCK":
        if inst.market == "CN" and side == "SELL":
            stamp_duty = local_notional * rule.stamp_duty_sell
        elif inst.market == "HK":
            stamp_duty = local_notional * rule.stamp_duty_both
    return commission + stamp_duty


def size_buy_in_lots(
    target_local_notional: float,
    raw_open_exec: float,
    adj_open_exec: float,
    lot_size: int,
) -> tuple[int, float, float]:
    """Round a target local notional down to whole exchange lots.

    Returns:
        (raw_shares, actual_local_notional, adj_units)
    """
    if target_local_notional <= 0 or raw_open_exec <= 0 or adj_open_exec <= 0 or lot_size <= 0:
        return 0, 0.0, 0.0
    cost_per_lot = raw_open_exec * lot_size
    lots = int(math.floor(target_local_notional / cost_per_lot))
    if lots <= 0:
        return 0, 0.0, 0.0
    raw_shares = lots * lot_size
    actual_local_notional = raw_shares * raw_open_exec
    adj_units = actual_local_notional / adj_open_exec
    return raw_shares, actual_local_notional, adj_units
