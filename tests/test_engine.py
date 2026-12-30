"""Unit tests verifying zero look-ahead, market rules, FX alignment, and position caps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from quant_cm.config import Instrument, MarketRuleConfig, load_strategy_config, load_universe
from quant_cm.data.providers.synthetic_provider import SyntheticProvider
from quant_cm.data.store import LocalDataStore
from quant_cm.engine.backtester import CrossMarketBacktester
from quant_cm.engine.market_rules import compute_local_fee, is_price_limit_blocked, size_buy_in_lots
from quant_cm.engine.metrics import compute_metrics

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_market_rules_lot_size_and_fees():
    # HK stock: 100 shares/lot, price 350 HKD -> 1 lot = 35,000 HKD
    raw_shares, notional, adj_units = size_buy_in_lots(
        target_local_notional=80000.0,
        raw_open_exec=350.0,
        adj_open_exec=350.0,
        lot_size=100,
    )
    assert raw_shares == 200
    assert notional == 70000.0
    assert adj_units == 200.0

    # Too small for 1 lot -> returns 0
    raw_shares0, _, _ = size_buy_in_lots(20000.0, 350.0, 350.0, 100)
    assert raw_shares0 == 0

    # ETFs exempt from CN/HK stamp duty, Stocks pay stamp duty
    cn_rule = MarketRuleConfig(commission_rate=0.00025, min_commission=5.0, stamp_duty_sell=0.0005)
    cn_stock = Instrument("600519.SH", "茅台", "CN", "CNY", "STOCK", 100)
    cn_etf = Instrument("510300.SH", "沪深300ETF", "CN", "CNY", "ETF", 100)
    fee_stock_sell = compute_local_fee(100000.0, "SELL", cn_stock, cn_rule)
    fee_etf_sell = compute_local_fee(100000.0, "SELL", cn_etf, cn_rule)
    assert np.isclose(fee_stock_sell, 25.0 + 50.0)
    assert np.isclose(fee_etf_sell, 25.0)

    # CN price limits: 10% main board vs 20% ChiNext (300xxx)
    lim_rule = MarketRuleConfig(enforce_price_limits=True, stock_limit_pct=0.098, chinext_limit_pct=0.198)
    assert is_price_limit_blocked("BUY", "600519.SH", 110.0, 100.0, lim_rule)
    assert not is_price_limit_blocked("BUY", "300750.SZ", 110.0, 100.0, lim_rule)
    assert is_price_limit_blocked("BUY", "300750.SZ", 120.0, 100.0, lim_rule)
    assert is_price_limit_blocked("SELL", "600519.SH", 90.0, 100.0, lim_rule)


def test_end_to_end_synthetic_backtest_respects_invariants(tmp_path: Path):
    universe = load_universe(PROJECT_ROOT / "config" / "universe.yaml")
    cfg = load_strategy_config(PROJECT_ROOT / "config" / "strategy.yaml")
    cfg.backtest.start_date = "2022-01-03"
    cfg.backtest.end_date = "2024-12-31"

    store = LocalDataStore(tmp_path / "store")
    synth = SyntheticProvider(seed=7)
    store.sync_universe(
        universe=universe,
        providers=[synth],
        fx_provider=synth,
        start_date="2022-01-03",
        end_date="2024-12-31",
        force_full=True,
    )
    dataset = store.load_aligned_dataset(
        universe=universe,
        start_date="2022-01-03",
        end_date="2024-12-31",
        base_currency="USD",
    )

    bt = CrossMarketBacktester(universe=universe, config=cfg, dataset=dataset, name="TestHybrid")
    res = bt.run()
    summary = compute_metrics(res)

    assert not res.equity_curve.empty
    assert not res.trades.empty
    # Hard position cap <= 10 at every single day
    assert int(res.equity_curve["n_positions"].max()) <= cfg.portfolio.max_total_positions
    # Strict zero look-ahead: execution date is strictly after signal date
    assert (res.trades["date"] > res.trades["signal_date"]).all()
    # Positive equity and valid Sharpe
    assert float(res.equity_curve["equity"].min()) > 0
    assert np.isfinite(summary.sharpe)

    # Bit-for-bit determinism check
    res_repeat = CrossMarketBacktester(universe=universe, config=cfg, dataset=dataset, name="TestHybrid").run()
    pd.testing.assert_series_equal(res.equity_curve["equity"], res_repeat.equity_curve["equity"])


def test_bucketed_and_strategy_modes(tmp_path: Path):
    universe = load_universe(PROJECT_ROOT / "config" / "universe.yaml")
    store = LocalDataStore(tmp_path / "store2")
    synth = SyntheticProvider(seed=19)
    store.sync_universe(
        universe=universe,
        providers=[synth],
        fx_provider=synth,
        start_date="2023-01-03",
        end_date="2024-12-31",
        force_full=True,
    )
    dataset = store.load_aligned_dataset(
        universe=universe,
        start_date="2023-01-03",
        end_date="2024-12-31",
        base_currency="CNY",
    )

    for mode, acct in [("pullback", "unified"), ("breakout", "unified"), ("hybrid", "bucketed")]:
        cfg = load_strategy_config(PROJECT_ROOT / "config" / "strategy.yaml")
        cfg.backtest.base_currency = "CNY"
        cfg.backtest.account_mode = acct
        cfg.satellite_swing.mode = mode
        bt = CrossMarketBacktester(universe=universe, config=cfg, dataset=dataset, name=f"{mode}_{acct}")
        res = bt.run()
        assert int(res.equity_curve["n_positions"].max()) <= cfg.portfolio.max_total_positions
        assert float(res.equity_curve["equity"].min()) > 0
        if not res.trades.empty:
            assert (res.trades["date"] > res.trades["signal_date"]).all()


def test_dashboard_payload_and_html_render(tmp_path: Path):
    from quant_cm.engine.dashboard import build_dashboard_payload, render_dashboard_html

    universe = load_universe(PROJECT_ROOT / "config" / "universe.yaml")
    cfg = load_strategy_config(PROJECT_ROOT / "config" / "strategy.yaml")
    store = LocalDataStore(tmp_path / "store3")
    synth = SyntheticProvider(seed=11)
    store.sync_universe(
        universe=universe,
        providers=[synth],
        fx_provider=synth,
        start_date="2023-01-03",
        end_date="2024-06-28",
        force_full=True,
    )
    dataset = store.load_aligned_dataset(
        universe=universe,
        start_date="2023-01-03",
        end_date="2024-06-28",
        base_currency="USD",
    )
    bt = CrossMarketBacktester(universe=universe, config=cfg, dataset=dataset, name="DashTest")
    res = bt.run()
    summ = compute_metrics(res)

    payload = build_dashboard_payload(universe, cfg, dataset, [res], [summ], data_source_label="Test")
    assert len(payload["variants"]) == 1
    assert len(payload["core_scanner"]) > 0
    assert len(payload["satellite_scanner"]) > 0

    html = render_dashboard_html(payload)
    assert "__DASHBOARD_DATA_JSON__" not in html
    assert "DashTest" in html
    assert "tailwindcss.min.js" in html


def test_signal_email_html_render():
    from quant_cm.notify.emailer import build_signal_email_html

    sample = {
        "title": "B1抗滞胀+突破波段 · 统一资金池",
        "account_mode": "unified",
        "base_currency": "USD",
        "last_date": "2026-12-30",
        "equity": 616658.87,
        "drawdown": -0.1103,
        "derisk": True,
        "n_positions": 4,
        "max_positions": 10,
        "us_weight": 0.36,
        "hk_weight": 0.0,
        "cn_weight": 0.164,
        "cash_weight": 0.476,
        "positions": [
            {
                "仓位层": "卫星SAT",
                "市场": "CN",
                "代码": "600519.SH",
                "名称": "贵州茅台",
                "最新价": "1568.00 CNY",
                "参考股数": "100",
                "占比": "3.9%",
                "浮盈": "+8.1%",
                "建仓日": "2026-11-23",
                "风控/止损参考": "追踪止损≈1494.52 CNY (-2.5ATR)",
            }
        ],
        "orders": [],
        "core_ranking": [],
        "watchlist": [],
    }
    subject, body = build_signal_email_html([sample], sync_note="58/58 成功")
    assert "2026-12-30" in subject
    assert "维持现仓" in subject
    assert "贵州茅台" in body
    assert "1494.52" in body


def test_notify_config_persistence(tmp_path: Path, monkeypatch):
    from quant_cm.notify.emailer import load_notify_config, load_saved_api_key, save_notify_config

    monkeypatch.delenv("RESEND_API_KEY", raising=False)
    cfg_p = tmp_path / "notify.yaml"
    sec_p = tmp_path / ".env.notify"
    saved = save_notify_config(
        config_path=cfg_p,
        secret_path=sec_p,
        to_email="test@example.com",
        api_url="https://api.resend.com/emails",
        account_mode="bucketed",
        api_key="re_dummy_local_key",
    )
    assert saved["has_api_key"] is True
    loaded = load_notify_config(cfg_p)
    assert loaded["to_email"] == "test@example.com"
    assert loaded["account_mode"] == "bucketed"
    assert load_saved_api_key(sec_p) == "re_dummy_local_key"




