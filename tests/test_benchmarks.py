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


# ---------------------------------------------------------------------------
# Task 2: Active management metrics (CAPM, IR, capture ratios)
# ---------------------------------------------------------------------------

from src.validation.benchmarks import compute_active_metrics


@pytest.fixture
def benchmark_returns() -> pd.Series:
    """Benchmark with known beta relationship to known_returns."""
    rets = [0.02] * 52
    idx = pd.date_range("2024-01-05", periods=52, freq="7D")
    return pd.Series(rets, index=idx, name="bench")


def test_active_metrics_keys(known_returns, benchmark_returns):
    m = compute_active_metrics(known_returns, benchmark_returns, "BTC")
    expected_keys = {
        "IR vs BTC", "Tracking Error vs BTC",
        "Jensen Alpha vs BTC (ann)", "Beta to BTC",
        "R-squared vs BTC", "Alpha t-stat vs BTC", "Alpha p-value vs BTC",
        "Treynor Ratio vs BTC",
        "Up Capture vs BTC", "Down Capture vs BTC", "Capture Ratio vs BTC",
    }
    assert set(m.keys()) == expected_keys


def test_active_metrics_ir_sign(known_returns, benchmark_returns):
    m = compute_active_metrics(known_returns, benchmark_returns, "BTC", rf_annual=0.0)
    assert m["IR vs BTC"] < 0


def test_active_metrics_beta_finite(known_returns, benchmark_returns):
    m = compute_active_metrics(known_returns, benchmark_returns, "BTC")
    assert np.isfinite(m["Beta to BTC"])


def test_active_metrics_capture_finite(known_returns, benchmark_returns):
    m = compute_active_metrics(known_returns, benchmark_returns, "BTC")
    assert np.isfinite(m["Up Capture vs BTC"])


def test_active_metrics_short_series():
    short_r = pd.Series([0.01, 0.02], index=pd.date_range("2024-01-01", periods=2, freq="7D"))
    short_b = pd.Series([0.02, 0.01], index=pd.date_range("2024-01-01", periods=2, freq="7D"))
    m = compute_active_metrics(short_r, short_b, "X")
    assert m == {}


# ---------------------------------------------------------------------------
# Task 3: Benchmark data loaders and full report
# ---------------------------------------------------------------------------

from src.validation.benchmarks import (
    load_btc_benchmark,
    compute_full_benchmark_report,
    compute_drawdown_episodes,
)
from src.config import DB_PATH


def test_load_btc_benchmark():
    dates = pd.date_range("2023-01-06", periods=53, freq="7D")
    btc = load_btc_benchmark(dates, db_path=DB_PATH)
    assert isinstance(btc, pd.Series)
    assert len(btc) == 52
    assert btc.name == "BTC B&H"


def test_full_benchmark_report_structure(known_returns, benchmark_returns):
    spy = benchmark_returns.copy()
    spy.name = "SPY"
    report = compute_full_benchmark_report(
        known_returns, benchmark_returns, spy, rf_annual=0.0,
    )
    assert "PRISM" in report
    assert "BTC B&H" in report
    assert "SPY B&H" in report
    assert "Sharpe Ratio" in report["PRISM"]
    assert "IR vs BTC" in report["PRISM"]
    assert "IR vs SPY" in report["PRISM"]
    assert "Sharpe Ratio" in report["BTC B&H"]
    assert "IR vs BTC" not in report["BTC B&H"]


def test_drawdown_episodes(known_returns):
    eps = compute_drawdown_episodes(known_returns, "TEST")
    assert isinstance(eps, pd.DataFrame)
    assert "Max Depth" in eps.columns
    assert len(eps) >= 1
    assert eps["Max Depth"].min() < 0


# ---------------------------------------------------------------------------
# Task 4: Report formatting functions
# ---------------------------------------------------------------------------

from src.validation.benchmarks import format_benchmark_table, format_compact_summary


def test_format_benchmark_table(known_returns, benchmark_returns):
    spy = benchmark_returns.copy()
    spy.name = "SPY"
    report = compute_full_benchmark_report(known_returns, benchmark_returns, spy, rf_annual=0.0)
    table = format_benchmark_table(report)
    assert isinstance(table, str)
    assert "PRISM" in table
    assert "BTC B&H" in table
    assert "SPY B&H" in table
    assert "Sharpe Ratio" in table
    assert "Information Ratio" in table
    assert "Jensen Alpha" in table


def test_format_compact_summary(known_returns, benchmark_returns):
    spy = benchmark_returns.copy()
    spy.name = "SPY"
    report = compute_full_benchmark_report(known_returns, benchmark_returns, spy, rf_annual=0.0)
    summary = format_compact_summary(report)
    assert isinstance(summary, str)
    assert "btc_sharpe:" in summary
    assert "spy_sharpe:" in summary
    assert "alpha_vs_btc:" in summary
    assert "ir_vs_btc:" in summary
