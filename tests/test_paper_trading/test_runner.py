"""Tests for run_weekly_rebalance (pipeline mocked via _pipeline_fn)."""
from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.paper_trading.config import PaperTradingConfig, RiskConfig
from src.paper_trading.runner import (
    AlreadyRebalancedError,
    _compute_realized_return,
    _most_recent_friday,
    run_weekly_rebalance,
)
from src.paper_trading.store import PaperTradeStore

_SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
_ZERO_RETURNS = {sym: 0.0 for sym in _SYMBOLS}


@pytest.fixture
def cfg() -> PaperTradingConfig:
    return PaperTradingConfig(
        starting_nav=20000.0,
        symbols=_SYMBOLS,
        risk=RiskConfig(
            kill_switch_max_dd=-0.25,
            alert_rolling_sharpe_below=0.0,
            alert_weekly_loss_threshold=-0.1174,
            alert_drawdown_warn=-0.15,
        ),
    )


@pytest.fixture
def paper_store(tmp_path) -> PaperTradeStore:
    return PaperTradeStore(tmp_path / "pt_test.db")


def _fake_pipeline(symbols, nav):
    weights = pd.Series({"BTC": 0.12, "ETH": 0.08, "SOL": 0.04, "AVAX": 0.0, "LINK": 0.02})
    forecasts = pd.Series({"BTC": 0.30, "ETH": 0.20, "SOL": 0.10, "AVAX": 0.0, "LINK": 0.05})
    regime_weights = pd.Series(
        {"tfl": 0.15, "tfs": 0.08, "ctl": 0.45, "cts": 0.32, "exposure_scalar": 0.80}
    )
    close_prices = pd.Series(
        {"BTC": 85000.0, "ETH": 3800.0, "SOL": 130.0, "AVAX": 28.0, "LINK": 14.0}
    )
    return weights, forecasts, regime_weights, "Choppy", 0.80, close_prices


# ------------------------------------------------------------------
# _most_recent_friday
# ------------------------------------------------------------------

def test_most_recent_friday_on_friday():
    # 2026-01-09 is a Friday
    assert _most_recent_friday(date(2026, 1, 9)) == date(2026, 1, 9)


def test_most_recent_friday_on_saturday():
    # 2026-01-10 is Saturday → last Friday was Jan 9
    assert _most_recent_friday(date(2026, 1, 10)) == date(2026, 1, 9)


def test_most_recent_friday_on_tuesday():
    # 2026-01-13 is Tuesday → last Friday was Jan 9
    assert _most_recent_friday(date(2026, 1, 13)) == date(2026, 1, 9)


# ------------------------------------------------------------------
# _compute_realized_return
# ------------------------------------------------------------------

def test_compute_realized_return_basic():
    weights = {"btc_w": 0.12, "eth_w": 0.08, "sol_w": 0.04, "avax_w": 0.0, "link_w": 0.02}
    period_rets = {"BTC": 0.05, "ETH": 0.03, "SOL": 0.07, "AVAX": 0.0, "LINK": 0.02}
    result = _compute_realized_return(weights, period_rets, _SYMBOLS)
    # 0.12*0.05 + 0.08*0.03 + 0.04*0.07 + 0.0*0.0 + 0.02*0.02
    # = 0.006 + 0.0024 + 0.0028 + 0.0 + 0.0004 = 0.0116
    assert result == pytest.approx(0.0116, abs=1e-6)


def test_compute_realized_return_short():
    weights = {"btc_w": -0.10, "eth_w": 0.0, "sol_w": 0.0, "avax_w": 0.0, "link_w": 0.0}
    period_rets = {"BTC": 0.05, "ETH": 0.0, "SOL": 0.0, "AVAX": 0.0, "LINK": 0.0}
    result = _compute_realized_return(weights, period_rets, _SYMBOLS)
    assert result == pytest.approx(-0.005, abs=1e-6)


# ------------------------------------------------------------------
# run_weekly_rebalance
# ------------------------------------------------------------------

def test_run_creates_entry(cfg, paper_store):
    summary = run_weekly_rebalance(
        cfg, paper_store,
        rebalance_date="2026-01-09",
        _pipeline_fn=_fake_pipeline,
        _fake_period_returns=_ZERO_RETURNS,
    )
    assert paper_store.has_entry("2026-01-09")
    assert summary["rebalance_date"] == "2026-01-09"
    assert summary["regime_state"] == "Choppy"
    assert summary["gross_exposure"] == pytest.approx(0.26, abs=1e-4)


def test_run_idempotent_raises(cfg, paper_store):
    run_weekly_rebalance(
        cfg, paper_store,
        rebalance_date="2026-01-09",
        _pipeline_fn=_fake_pipeline,
        _fake_period_returns=_ZERO_RETURNS,
    )
    with pytest.raises(AlreadyRebalancedError):
        run_weekly_rebalance(
            cfg, paper_store,
            rebalance_date="2026-01-09",
            _pipeline_fn=_fake_pipeline,
            _fake_period_returns=_ZERO_RETURNS,
        )


def test_run_force_overwrites(cfg, paper_store):
    run_weekly_rebalance(cfg, paper_store, rebalance_date="2026-01-09",
                         _pipeline_fn=_fake_pipeline, _fake_period_returns=_ZERO_RETURNS)
    run_weekly_rebalance(cfg, paper_store, rebalance_date="2026-01-09",
                         _pipeline_fn=_fake_pipeline, _fake_period_returns=_ZERO_RETURNS,
                         force=True)
    df = paper_store.get_all()
    assert len(df) == 1  # still only one row


def test_implied_trades_first_run(cfg, paper_store):
    """First run: no previous weights, so all trades equal new weights."""
    summary = run_weekly_rebalance(
        cfg, paper_store,
        rebalance_date="2026-01-02",
        _pipeline_fn=_fake_pipeline,
        _fake_period_returns=_ZERO_RETURNS,
    )
    assert summary["btc_trade"] == pytest.approx(0.12, abs=1e-6)
    assert summary["eth_trade"] == pytest.approx(0.08, abs=1e-6)


def test_implied_trades_second_run_same_weights(cfg, paper_store):
    """Second run with same pipeline: delta = 0 for all assets."""
    run_weekly_rebalance(cfg, paper_store, rebalance_date="2026-01-02",
                         _pipeline_fn=_fake_pipeline, _fake_period_returns=_ZERO_RETURNS)
    summary2 = run_weekly_rebalance(cfg, paper_store, rebalance_date="2026-01-09",
                                    _pipeline_fn=_fake_pipeline,
                                    _fake_period_returns=_ZERO_RETURNS)
    assert summary2["btc_trade"] == pytest.approx(0.0, abs=1e-6)
    assert summary2["eth_trade"] == pytest.approx(0.0, abs=1e-6)


def test_realized_return_backfilled_on_second_run(cfg, paper_store):
    """Second run fills in week 1's realized_return from injected period returns."""
    run_weekly_rebalance(
        cfg, paper_store,
        rebalance_date="2026-01-02",
        _pipeline_fn=_fake_pipeline,
        _fake_period_returns=_ZERO_RETURNS,  # not used on first run (no prev entry)
    )
    run_weekly_rebalance(
        cfg, paper_store,
        rebalance_date="2026-01-09",
        _pipeline_fn=_fake_pipeline,
        _fake_period_returns={"BTC": 0.05, "ETH": 0.03, "SOL": 0.07, "AVAX": 0.0, "LINK": 0.02},
    )
    df = paper_store.get_all()
    entry1 = df[df["rebalance_date"] == "2026-01-02"].iloc[0]
    # weights: BTC=0.12, ETH=0.08, SOL=0.04, AVAX=0, LINK=0.02
    # returns: BTC=0.05, ETH=0.03, SOL=0.07, AVAX=0, LINK=0.02
    # realized = 0.12*0.05 + 0.08*0.03 + 0.04*0.07 + 0 + 0.02*0.02 = 0.0116
    assert entry1["realized_return"] == pytest.approx(0.0116, abs=1e-4)


def test_nav_updated_from_realized_return(cfg, paper_store):
    """NAV is compounded from realized return on second run."""
    run_weekly_rebalance(cfg, paper_store, rebalance_date="2026-01-02",
                         _pipeline_fn=_fake_pipeline, _fake_period_returns=_ZERO_RETURNS)
    summary2 = run_weekly_rebalance(
        cfg, paper_store,
        rebalance_date="2026-01-09",
        _pipeline_fn=_fake_pipeline,
        _fake_period_returns={"BTC": 0.10, "ETH": 0.0, "SOL": 0.0, "AVAX": 0.0, "LINK": 0.0},
    )
    # BTC weight=0.12, return=0.10 → realized=0.012
    # new_nav = 20000 * 1.012 = 20240
    assert summary2["nav"] == pytest.approx(20240.0, abs=1.0)
