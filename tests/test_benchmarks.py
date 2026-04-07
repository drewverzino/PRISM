"""Tests for src/validation/benchmarks.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.validation.benchmarks import compute_strategy_metrics


@pytest.fixture
def known_returns() -> pd.Series:
    """52-week return series with known properties.

    Weekly returns: +1% for 40 weeks, -2% for 12 weeks.
    Total: 0.01*40 + (-0.02)*12 = 0.16 (simple sum).
    """
    rets = [0.01] * 40 + [-0.02] * 12
    idx = pd.date_range("2024-01-05", periods=52, freq="7D")
    return pd.Series(rets, index=idx, name="test")


def test_strategy_metrics_keys(known_returns):
    """compute_strategy_metrics returns all 27 expected keys."""
    m = compute_strategy_metrics(known_returns)
    expected_keys = {
        "N Weeks", "Total Return", "CAGR", "Ann Vol",
        "Sharpe Ratio", "Sortino Ratio", "Calmar Ratio",
        "Max Drawdown", "Max DD Duration (wks)", "Time to Recovery (wks)",
        "% Positive Weeks", "% Positive Months",
        "Best Week", "Worst Week", "Best Month", "Worst Month",
        "Skewness", "Excess Kurtosis",
        "VaR 95% (weekly)", "VaR 99% (weekly)",
        "CVaR 95% (weekly)", "CVaR 99% (weekly)",
        "Omega Ratio", "Tail Ratio",
        "Ulcer Index", "Pain Index", "Gain-to-Pain Ratio",
    }
    assert set(m.keys()) == expected_keys


def test_strategy_metrics_n_weeks(known_returns):
    m = compute_strategy_metrics(known_returns)
    assert m["N Weeks"] == 52


def test_strategy_metrics_positive_weeks(known_returns):
    m = compute_strategy_metrics(known_returns)
    assert abs(m["% Positive Weeks"] - 40 / 52) < 1e-6


def test_strategy_metrics_best_worst(known_returns):
    m = compute_strategy_metrics(known_returns)
    assert abs(m["Best Week"] - 0.01) < 1e-9
    assert abs(m["Worst Week"] - (-0.02)) < 1e-9


def test_strategy_metrics_total_return(known_returns):
    m = compute_strategy_metrics(known_returns)
    expected = float(np.prod(1 + known_returns.values) - 1)
    assert abs(m["Total Return"] - expected) < 1e-6


def test_strategy_metrics_sharpe_positive(known_returns):
    """With 40 up weeks and 12 down weeks, Sharpe should be positive."""
    m = compute_strategy_metrics(known_returns, rf_annual=0.0)
    assert m["Sharpe Ratio"] > 0


def test_strategy_metrics_omega_gt_one(known_returns):
    """Omega > 1 means gains exceed losses (net positive returns)."""
    m = compute_strategy_metrics(known_returns)
    assert m["Omega Ratio"] > 1.0


def test_strategy_metrics_empty():
    """Empty series returns empty dict."""
    empty = pd.Series(dtype=float)
    m = compute_strategy_metrics(empty)
    assert m == {}


def test_strategy_metrics_short_series():
    """Series with < 4 obs returns empty dict."""
    short = pd.Series([0.01, 0.02, -0.01], index=pd.date_range("2024-01-01", periods=3, freq="7D"))
    m = compute_strategy_metrics(short)
    assert m == {}
