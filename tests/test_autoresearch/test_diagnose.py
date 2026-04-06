"""Tests for autoresearch/diagnose.py — 7 analysis functions."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Helpers to build synthetic data
# ---------------------------------------------------------------------------

def _make_weekly_returns(n: int = 60, seed: int = 42) -> pd.Series:
    """Synthetic weekly log-returns."""
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.003, 0.025, n)
    idx = pd.date_range("2022-01-07", periods=n, freq="7D")
    return pd.Series(rets, index=idx, name="portfolio_return")


def _make_regime_labels(n: int = 60, seed: int = 42) -> pd.Series:
    """Synthetic daily regime labels (book names as used by blender)."""
    rng = np.random.default_rng(seed)
    books = ["tfl", "tfl", "ctl", "ctl", "ctl", "cts"]  # weighted toward choppy
    choices = rng.choice(books, size=n)
    idx = pd.date_range("2022-01-07", periods=n, freq="D")
    return pd.Series(choices, index=idx, name="regime_label")


def _make_book_scores(n_dates: int = 100, symbols: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Synthetic book score DataFrames (dates x symbols)."""
    if symbols is None:
        symbols = ["BTC", "ETH"]
    rng = np.random.default_rng(7)
    idx = pd.date_range("2022-01-01", periods=n_dates, freq="D")
    result = {}
    for book in ["tfl", "tfs", "ctl", "cts"]:
        df = pd.DataFrame(
            rng.uniform(-0.5, 0.5, (n_dates, len(symbols))),
            index=idx,
            columns=symbols,
        )
        result[book] = df
    return result


def _make_close_panel(n_dates: int = 100, symbols: list[str] | None = None) -> pd.DataFrame:
    """Synthetic close price panel."""
    if symbols is None:
        symbols = ["BTC", "ETH"]
    rng = np.random.default_rng(13)
    idx = pd.date_range("2022-01-01", periods=n_dates, freq="D")
    prices = np.cumprod(1 + rng.normal(0.001, 0.03, (n_dates, len(symbols))), axis=0) * 30_000
    return pd.DataFrame(prices, index=idx, columns=symbols)


# ---------------------------------------------------------------------------
# Test 1: vol_utilization_analysis
# ---------------------------------------------------------------------------

def test_vol_utilization_analysis():
    """Verify structure and values of vol utilization output."""
    from autoresearch.diagnose import vol_utilization_analysis, VOL_TARGET, REGIME_NAMES

    weekly_returns = _make_weekly_returns(80)
    regime_labels = _make_regime_labels(80)

    result = vol_utilization_analysis(
        realized_vol=0.12,
        target_vol=VOL_TARGET,
        regime_labels=regime_labels,
        weekly_returns=weekly_returns,
        mean_abs_forecast=0.20,
        mean_conviction=0.65,
        mean_exposure_scalar=0.75,
        mean_abs_weight=0.45,
        pct_granularity_killed=0.30,
        pct_cusum_zeroed=0.60,
    )

    # Top-level structure
    assert "target_vol" in result
    assert "realized_vol" in result
    assert "utilization" in result
    assert "by_regime" in result
    assert "sizing_chain" in result

    # Values
    assert result["target_vol"] == VOL_TARGET
    assert result["realized_vol"] == pytest.approx(0.12)
    assert result["utilization"] == pytest.approx(0.12 / VOL_TARGET)

    # by_regime has an entry for each regime
    assert set(result["by_regime"].keys()) == set(REGIME_NAMES.values())

    # sizing_chain has all expected keys
    sc = result["sizing_chain"]
    assert sc["mean_abs_forecast"] == pytest.approx(0.20)
    assert sc["mean_conviction"] == pytest.approx(0.65)
    assert sc["mean_exposure_scalar"] == pytest.approx(0.75)
    assert sc["mean_abs_weight"] == pytest.approx(0.45)
    assert sc["pct_granularity_killed"] == pytest.approx(0.30)
    assert sc["pct_cusum_zeroed"] == pytest.approx(0.60)


# ---------------------------------------------------------------------------
# Test 2: drawdown_attribution
# ---------------------------------------------------------------------------

def test_drawdown_attribution():
    """Verify drawdown attribution finds episodes exceeding the threshold."""
    from autoresearch.diagnose import drawdown_attribution

    # Construct a series with a clear drawdown
    rets = [0.01, 0.02, -0.08, -0.05, -0.04, 0.03, 0.04, 0.05, 0.03, 0.02]
    idx = pd.date_range("2022-01-07", periods=len(rets), freq="7D")
    weekly = pd.Series(rets, index=idx)

    # Regime labels aligned to weekly index for simplicity
    regime_labels = pd.Series(["tfl"] * len(rets), index=idx)

    result = drawdown_attribution(weekly, regime_labels, threshold=0.05)

    # Should find at least one drawdown
    assert len(result) >= 1, f"Expected at least 1 drawdown, got {len(result)}"

    for dd in result:
        assert "start" in dd
        assert "end" in dd
        assert "depth" in dd
        assert "duration_weeks" in dd
        assert "primary_regime" in dd
        assert "total_return" in dd
        # Depth should be negative and exceed threshold in absolute value
        assert dd["depth"] < -0.05, f"depth {dd['depth']} should exceed 5% threshold"
        assert dd["duration_weeks"] >= 1


def test_drawdown_attribution_empty_returns():
    """Empty returns series should return empty list."""
    from autoresearch.diagnose import drawdown_attribution

    result = drawdown_attribution(pd.Series(dtype=float), pd.Series(dtype=str))
    assert result == []


# ---------------------------------------------------------------------------
# Test 3: regime_pnl_decomposition
# ---------------------------------------------------------------------------

def test_regime_pnl_decomposition():
    """Verify per-regime PnL metrics structure."""
    from autoresearch.diagnose import regime_pnl_decomposition, REGIME_NAMES

    weekly_returns = _make_weekly_returns(100)
    regime_labels = _make_regime_labels(100)

    result = regime_pnl_decomposition(weekly_returns, regime_labels)

    # Must have entries for all 3 regime names
    assert set(result.keys()) == set(REGIME_NAMES.values())

    for regime_name, metrics in result.items():
        assert "sharpe" in metrics, f"Missing sharpe for {regime_name}"
        assert "cagr" in metrics, f"Missing cagr for {regime_name}"
        assert "max_dd" in metrics, f"Missing max_dd for {regime_name}"
        assert "pct_time" in metrics, f"Missing pct_time for {regime_name}"
        assert "pct_pnl" in metrics, f"Missing pct_pnl for {regime_name}"
        assert isinstance(metrics["sharpe"], float)
        assert isinstance(metrics["pct_time"], float)
        assert 0.0 <= metrics["pct_time"] <= 1.0

    # pct_time across all regimes should sum to approximately 1 (some might be unknown)
    total_time = sum(m["pct_time"] for m in result.values())
    assert total_time <= 1.0 + 1e-6, f"pct_time sum {total_time} exceeds 1.0"


# ---------------------------------------------------------------------------
# Test 4: signal_contribution_per_book
# ---------------------------------------------------------------------------

def test_signal_contribution_per_book():
    """Verify marginal_sharpe = baseline - ablated and ranking is correct."""
    from autoresearch.diagnose import signal_contribution_per_book

    baseline = 0.80
    ablated = {
        "tfl": 0.50,   # removed tfl → marginal 0.30 (best)
        "tfs": 0.70,   # removed tfs → marginal 0.10
        "ctl": 0.65,   # removed ctl → marginal 0.15
        "cts": 0.75,   # removed cts → marginal 0.05 (worst)
    }

    result = signal_contribution_per_book(baseline, ablated)

    # Marginal sharpe formula: baseline - ablated
    assert result["tfl"]["marginal_sharpe"] == pytest.approx(0.30)
    assert result["tfs"]["marginal_sharpe"] == pytest.approx(0.10)
    assert result["ctl"]["marginal_sharpe"] == pytest.approx(0.15)
    assert result["cts"]["marginal_sharpe"] == pytest.approx(0.05)

    # Ablated sharpe preserved
    assert result["tfl"]["ablated_sharpe"] == pytest.approx(0.50)

    # Ranks: tfl=1 (best), ctl=2, tfs=3, cts=4 (worst)
    assert result["tfl"]["rank"] == 1
    assert result["cts"]["rank"] == 4

    # All books present
    for book in ["tfl", "tfs", "ctl", "cts"]:
        assert book in result
        assert "marginal_sharpe" in result[book]
        assert "ablated_sharpe" in result[book]
        assert "rank" in result[book]


# ---------------------------------------------------------------------------
# Test 5: ic_natural_horizons
# ---------------------------------------------------------------------------

def test_ic_natural_horizons():
    """Verify returns peak_horizon and ic_by_horizon structure."""
    from autoresearch.diagnose import ic_natural_horizons, IC_HORIZONS, BOOK_IC_HORIZONS

    book_scores = _make_book_scores(n_dates=150)
    close_panel = _make_close_panel(n_dates=150)

    result = ic_natural_horizons(book_scores, close_panel)

    for book in ["tfl", "tfs", "ctl", "cts"]:
        assert book in result, f"Missing book {book} in result"
        d = result[book]

        # Required keys
        assert "ic_by_horizon" in d
        assert "peak_horizon" in d
        assert "peak_ic" in d
        assert "natural_horizon_ic" in d

        # ic_by_horizon has entry for every horizon
        assert set(d["ic_by_horizon"].keys()) == set(IC_HORIZONS), (
            f"Expected horizons {IC_HORIZONS}, got {list(d['ic_by_horizon'].keys())}"
        )

        # peak_horizon is one of the IC_HORIZONS
        assert d["peak_horizon"] in IC_HORIZONS

        # peak_ic has max |IC| at peak_horizon
        ih = d["ic_by_horizon"]
        assert abs(ih[d["peak_horizon"]]) == pytest.approx(
            max(abs(ih[h]) for h in IC_HORIZONS), abs=1e-6
        )

        # natural_horizon_ic matches the ic at the book's designated horizon
        natural_h = BOOK_IC_HORIZONS.get(book, 7)
        assert d["natural_horizon_ic"] == pytest.approx(d["ic_by_horizon"][natural_h])


# ---------------------------------------------------------------------------
# Test 6: dead_weight_detection
# ---------------------------------------------------------------------------

def test_dead_weight_detection():
    """Verify flagging of signals with marginal <= 0 AND IC < 0.01."""
    from autoresearch.diagnose import dead_weight_detection

    contributions = {
        "tfl": {"marginal_sharpe": 0.25, "ablated_sharpe": 0.55, "rank": 1},
        "tfs": {"marginal_sharpe": -0.05, "ablated_sharpe": 0.85, "rank": 4},  # negative marginal
        "ctl": {"marginal_sharpe": 0.0, "ablated_sharpe": 0.80, "rank": 3},    # zero marginal
        "cts": {"marginal_sharpe": -0.10, "ablated_sharpe": 0.90, "rank": 5},  # negative marginal
    }

    # IC data
    ic_data = {
        "tfl": {"natural_horizon_ic": 0.05, "ic_by_horizon": {}, "peak_horizon": 7, "peak_ic": 0.05},
        "tfs": {"natural_horizon_ic": 0.005, "ic_by_horizon": {}, "peak_horizon": 3, "peak_ic": 0.005},  # low IC
        "ctl": {"natural_horizon_ic": 0.02, "ic_by_horizon": {}, "peak_horizon": 7, "peak_ic": 0.02},   # marginal = 0, IC ok
        "cts": {"natural_horizon_ic": 0.008, "ic_by_horizon": {}, "peak_horizon": 28, "peak_ic": 0.008}, # low IC
    }

    result = dead_weight_detection(contributions, ic_data)

    # tfl should NOT be flagged (positive marginal)
    assert not any(item["book"] == "tfl" for item in result), "tfl should not be flagged"

    # tfs: marginal <= 0 AND ic < 0.01 → REMOVE_CANDIDATE
    tfs_flag = next((item for item in result if item["book"] == "tfs"), None)
    assert tfs_flag is not None, "tfs should be flagged"
    assert tfs_flag["recommendation"] == "REMOVE_CANDIDATE"

    # ctl: marginal = 0 but ic >= 0.01 → INVESTIGATE
    ctl_flag = next((item for item in result if item["book"] == "ctl"), None)
    assert ctl_flag is not None, "ctl should be flagged"
    assert ctl_flag["recommendation"] == "INVESTIGATE"

    # cts: marginal <= 0 AND ic < 0.01 → REMOVE_CANDIDATE
    cts_flag = next((item for item in result if item["book"] == "cts"), None)
    assert cts_flag is not None, "cts should be flagged"
    assert cts_flag["recommendation"] == "REMOVE_CANDIDATE"


def test_dead_weight_detection_no_flags():
    """When all books contribute positively, no flags should be emitted."""
    from autoresearch.diagnose import dead_weight_detection

    contributions = {
        "tfl": {"marginal_sharpe": 0.10, "rank": 1},
        "tfs": {"marginal_sharpe": 0.05, "rank": 2},
        "ctl": {"marginal_sharpe": 0.08, "rank": 3},
        "cts": {"marginal_sharpe": 0.02, "rank": 4},
    }
    ic_data = {
        "tfl": {"natural_horizon_ic": 0.04},
        "tfs": {"natural_horizon_ic": 0.03},
        "ctl": {"natural_horizon_ic": 0.05},
        "cts": {"natural_horizon_ic": 0.02},
    }
    result = dead_weight_detection(contributions, ic_data)
    assert result == [], f"Expected no flags, got {result}"


# ---------------------------------------------------------------------------
# Test 7: cross_book_correlation
# ---------------------------------------------------------------------------

def test_cross_book_correlation():
    """Verify full_sample and by_regime structure are correct."""
    from autoresearch.diagnose import cross_book_correlation, REGIME_NAMES

    book_scores = _make_book_scores(n_dates=200)
    regime_labels = _make_regime_labels(n=200)

    result = cross_book_correlation(book_scores, regime_labels)

    # Top-level keys
    assert "full_sample" in result
    assert "by_regime" in result
    assert "flags" in result

    # full_sample has an entry for every pair
    books = ["tfl", "tfs", "ctl", "cts"]
    expected_pairs = {
        f"{books[i]}|{books[j]}"
        for i in range(len(books))
        for j in range(i + 1, len(books))
    }
    assert set(result["full_sample"].keys()) == expected_pairs, (
        f"Expected pairs {expected_pairs}, got {set(result['full_sample'].keys())}"
    )

    # All correlation values are non-negative (absolute values)
    for key, val in result["full_sample"].items():
        assert val >= 0.0, f"Correlation {key} = {val} should be non-negative"

    # by_regime has an entry for each regime
    assert set(result["by_regime"].keys()) == set(REGIME_NAMES.values()), (
        f"Expected regimes {set(REGIME_NAMES.values())}, got {set(result['by_regime'].keys())}"
    )

    # Each regime has all pair keys
    for regime_name, pairs_dict in result["by_regime"].items():
        assert set(pairs_dict.keys()) == expected_pairs, (
            f"Regime {regime_name}: expected pairs {expected_pairs}, got {set(pairs_dict.keys())}"
        )
        for key, val in pairs_dict.items():
            assert val >= 0.0, f"Regime {regime_name} corr {key} = {val} should be non-negative"

    # flags is a list
    assert isinstance(result["flags"], list)
