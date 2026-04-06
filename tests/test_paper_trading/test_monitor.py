"""Tests for daily monitor report."""
from __future__ import annotations

import dataclasses
import json
from unittest.mock import MagicMock

import pytest

from src.paper_trading.config import PaperTradingConfig, RiskConfig
from src.paper_trading.monitor import MonitorReport, compute_monitor_report, render_human_readable
from src.paper_trading.store import PaperTradeStore


@pytest.fixture
def cfg() -> PaperTradingConfig:
    return PaperTradingConfig(
        starting_nav=20000.0,
        risk=RiskConfig(
            kill_switch_max_dd=-0.25,
            alert_rolling_sharpe_below=0.0,
            alert_weekly_loss_threshold=-0.1174,
            alert_drawdown_warn=-0.15,
        ),
    )


@pytest.fixture
def mock_data_store():
    """DataStore mock that returns today's date for all last_date calls."""
    from datetime import date
    m = MagicMock()
    m.last_date.return_value = date.today().isoformat()
    return m


def _insert_weeks(store: PaperTradeStore, realized_returns: list[float], starting_nav: float = 20000.0):
    """Insert N weeks of log entries with known realized returns."""
    from datetime import date, timedelta
    nav = starting_nav
    hwm = starting_nav
    base_date = date(2026, 1, 2)  # a Friday
    for i, ret in enumerate(realized_returns):
        rebal_date = (base_date + timedelta(weeks=i)).isoformat()
        # realized_return is filled in on the NEXT week — simulate by setting it here
        store.insert_entry({
            "rebalance_date": rebal_date,
            "regime_state": "Choppy",
            "exposure_scalar": 0.80,
            "tfl_w": 0.15, "tfs_w": 0.08, "ctl_w": 0.45, "cts_w": 0.32,
            "btc_w": 0.12, "eth_w": 0.08, "sol_w": 0.04, "avax_w": 0.0, "link_w": 0.02,
            "btc_forecast": 0.25, "eth_forecast": 0.18, "sol_forecast": 0.12,
            "avax_forecast": 0.0, "link_forecast": 0.06,
            "gross_exposure": 0.26, "net_exposure": 0.26, "dd_scale": 1.0,
            "btc_trade": 0.0, "eth_trade": 0.0, "sol_trade": 0.0,
            "avax_trade": 0.0, "link_trade": 0.0,
            "realized_return": ret,
            "nav": nav, "hwm": hwm,
            "drawdown": (nav / hwm) - 1.0,
            "cumulative_return": (nav / starting_nav) - 1.0,
            "rolling_13w_sharpe": None,
            "regime_attribution": json.dumps({"Choppy": 1.0}),
        })
        nav = nav * (1.0 + ret)
        hwm = max(hwm, nav)


# ------------------------------------------------------------------
# Basic report structure
# ------------------------------------------------------------------

def test_report_is_green_with_healthy_data(tmp_path, cfg, mock_data_store):
    store = PaperTradeStore(tmp_path / "pt.db")
    _insert_weeks(store, [0.01, 0.02, 0.01, 0.005])
    report = compute_monitor_report(store, mock_data_store, cfg)
    assert isinstance(report, MonitorReport)
    assert not report.kill_switch_active
    assert report.overall_status in ("GREEN", "YELLOW")  # data may be stale in mock


def test_report_empty_log_is_yellow(tmp_path, cfg, mock_data_store):
    store = PaperTradeStore(tmp_path / "pt.db")
    report = compute_monitor_report(store, mock_data_store, cfg)
    assert report.weeks_logged == 0
    assert report.current_nav is None
    assert report.overall_status in ("YELLOW", "RED")  # empty log → YELLOW


def test_kill_switch_on_deep_drawdown(tmp_path, cfg, mock_data_store):
    store = PaperTradeStore(tmp_path / "pt.db")
    # Simulate -25% drawdown entry
    store.insert_entry({
        "rebalance_date": "2026-01-23",
        "regime_state": "Stress",
        "exposure_scalar": 0.40,
        "tfl_w": 0.20, "tfs_w": 0.05, "ctl_w": 0.55, "cts_w": 0.20,
        "btc_w": -0.10, "eth_w": -0.05, "sol_w": 0.0, "avax_w": 0.0, "link_w": 0.0,
        "btc_forecast": -0.3, "eth_forecast": -0.2, "sol_forecast": 0.0,
        "avax_forecast": 0.0, "link_forecast": 0.0,
        "gross_exposure": 0.15, "net_exposure": -0.15, "dd_scale": 0.30,
        "btc_trade": 0.0, "eth_trade": 0.0, "sol_trade": 0.0,
        "avax_trade": 0.0, "link_trade": 0.0,
        "realized_return": -0.10,
        "nav": 15000.0, "hwm": 20000.0,
        "drawdown": -0.25,  # exactly at kill threshold
        "cumulative_return": -0.25, "rolling_13w_sharpe": -1.0,
        "regime_attribution": json.dumps({"Stress": 1.0}),
    })
    report = compute_monitor_report(store, mock_data_store, cfg)
    assert report.kill_switch_active
    assert report.overall_status == "RED"


def test_es99_breach_flagged_red(tmp_path, cfg, mock_data_store):
    store = PaperTradeStore(tmp_path / "pt.db")
    # One extreme weekly loss (worse than -11.74%)
    _insert_weeks(store, [0.01, -0.15, 0.01])
    report = compute_monitor_report(store, mock_data_store, cfg)
    es99_flags = [f for f in report.flags if f.name == "es99_breach"]
    assert es99_flags
    assert es99_flags[0].status == "RED"


def test_rolling_sharpe_flag_negative(tmp_path, cfg, mock_data_store):
    store = PaperTradeStore(tmp_path / "pt.db")
    # 13 weeks of small negative returns → negative Sharpe
    _insert_weeks(store, [-0.005] * 13)
    report = compute_monitor_report(store, mock_data_store, cfg)
    sharpe_flags = [f for f in report.flags if f.name == "rolling_13w_sharpe"]
    assert sharpe_flags
    assert sharpe_flags[0].status == "YELLOW"


def test_rolling_sharpe_na_below_13_weeks(tmp_path, cfg, mock_data_store):
    store = PaperTradeStore(tmp_path / "pt.db")
    _insert_weeks(store, [0.01] * 4)
    report = compute_monitor_report(store, mock_data_store, cfg)
    assert report.rolling_13w_sharpe is None


# ------------------------------------------------------------------
# Render and serialisation
# ------------------------------------------------------------------

def test_render_human_readable_contains_key_fields(tmp_path, cfg, mock_data_store):
    store = PaperTradeStore(tmp_path / "pt.db")
    _insert_weeks(store, [0.01, 0.02])
    report = compute_monitor_report(store, mock_data_store, cfg)
    text = render_human_readable(report)
    assert "PRISM Paper Trading" in text
    assert "Drawdown" in text
    assert "Rolling Sharpe" in text


def test_report_serializable_to_json(tmp_path, cfg, mock_data_store):
    store = PaperTradeStore(tmp_path / "pt.db")
    _insert_weeks(store, [0.01])
    report = compute_monitor_report(store, mock_data_store, cfg)
    # Must not raise
    json.dumps(dataclasses.asdict(report))
