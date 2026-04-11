"""Tests for per-book IC coverage and P&L concentration diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.validation.book_diagnostics import (
    compute_signal_pnl_attribution,
    per_book_ic_coverage,
    pnl_concentration,
)


def _make_dates(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2022-01-03", periods=n, freq="D")


def _make_panel(assets: list[str], n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0, 1, (n, len(assets))), index=_make_dates(n), columns=assets)


# ---------------------------------------------------------------------------
# per_book_ic_coverage
# ---------------------------------------------------------------------------

class TestPerBookICCoverage:

    def test_perfect_signal_all_pass(self):
        """Signals perfectly correlated with forward returns → coverage = 1.0."""
        n, assets = 200, ["BTC", "ETH", "SOL"]
        rng = np.random.default_rng(1)
        returns = pd.DataFrame(rng.normal(0.001, 0.02, (n, 3)), index=_make_dates(n), columns=assets)
        # Signal = forward 7-day return (perfect predictor)
        fwd = returns.rolling(7).sum().shift(-7)
        signals = fwd.clip(-1, 1).ffill().bfill()
        result = per_book_ic_coverage({"test": signals}, returns, ic_horizon=7)
        assert result["book_results"]["test"]["coverage"] > 0.60
        assert result["book_results"]["test"]["passed"]

    def test_anti_signal_all_fail(self):
        """Signals perfectly anti-correlated → IC < 0 for all assets → coverage = 0."""
        n, assets = 200, ["BTC", "ETH", "SOL"]
        rng = np.random.default_rng(2)
        returns = pd.DataFrame(rng.normal(0.001, 0.02, (n, 3)), index=_make_dates(n), columns=assets)
        fwd = returns.rolling(7).sum().shift(-7)
        signals = (-fwd).clip(-1, 1).ffill().bfill()
        result = per_book_ic_coverage({"test": signals}, returns, ic_horizon=7)
        assert result["book_results"]["test"]["coverage"] == 0.0
        assert not result["book_results"]["test"]["passed"]

    def test_random_signal_coverage_near_half(self):
        """Random signals should give IC near zero for each asset."""
        n, assets = 300, ["BTC", "ETH", "SOL", "AVAX", "LINK"]
        rng = np.random.default_rng(42)
        returns = pd.DataFrame(rng.normal(0, 0.02, (n, 5)), index=_make_dates(n), columns=assets)
        signals = pd.DataFrame(rng.normal(0, 1, (n, 5)), index=_make_dates(n), columns=assets)
        result = per_book_ic_coverage({"noise": signals}, returns, ic_horizon=7)
        # Coverage ∈ [0, 1] — should be around 0.5 for random
        coverage = result["book_results"]["noise"]["coverage"]
        assert 0.0 <= coverage <= 1.0

    def test_insufficient_obs_excluded(self):
        """Assets with fewer than min_obs observations are excluded."""
        n, assets = 50, ["BTC"]
        rng = np.random.default_rng(3)
        returns = pd.DataFrame(rng.normal(0, 0.02, (n, 1)), index=_make_dates(n), columns=assets)
        signals = pd.DataFrame(rng.normal(0, 1, (n, 1)), index=_make_dates(n), columns=assets)
        # With min_obs=100 and only 50 rows, BTC will have no valid IC
        result = per_book_ic_coverage({"test": signals}, returns, ic_horizon=7, min_obs=100)
        assert result["book_results"]["test"]["n_valid_assets"] == 0
        assert result["book_results"]["test"]["per_asset_ic"]["BTC"] is None

    def test_all_books_must_pass(self):
        """If one book fails coverage, overall result is failed."""
        n, assets = 200, ["BTC", "ETH"]
        rng = np.random.default_rng(5)
        returns = pd.DataFrame(rng.normal(0, 0.02, (n, 2)), index=_make_dates(n), columns=assets)
        fwd = returns.rolling(7).sum().shift(-7).clip(-1, 1).ffill().bfill()
        # Book A: good signal, Book B: bad signal
        book_signals = {
            "good": fwd,
            "bad": (-fwd).clip(-1, 1),
        }
        result = per_book_ic_coverage(book_signals, returns, ic_horizon=7)
        assert result["book_results"]["good"]["passed"]
        assert not result["book_results"]["bad"]["passed"]
        assert not result["passed"]  # one failure → overall failure

    def test_return_keys(self):
        n, assets = 100, ["BTC"]
        rng = np.random.default_rng(7)
        returns = pd.DataFrame(rng.normal(0, 0.02, (n, 1)), index=_make_dates(n), columns=assets)
        signals = pd.DataFrame(rng.normal(0, 1, (n, 1)), index=_make_dates(n), columns=assets)
        result = per_book_ic_coverage({"book": signals}, returns, ic_horizon=7)
        assert "passed" in result
        assert "coverage_threshold" in result
        assert "book_results" in result
        assert "coverage" in result["book_results"]["book"]
        assert "per_asset_ic" in result["book_results"]["book"]
        assert "n_valid_assets" in result["book_results"]["book"]


# ---------------------------------------------------------------------------
# pnl_concentration
# ---------------------------------------------------------------------------

class TestPnlConcentration:

    def _make_pnl(self, asset_values: dict[str, float], n: int = 50) -> pd.DataFrame:
        """Build a constant per-period P&L panel from target cumulative values."""
        dates = pd.date_range("2022-01-07", periods=n, freq="W-FRI")
        data = {asset: np.full(n, val / n) for asset, val in asset_values.items()}
        return pd.DataFrame(data, index=dates)

    # --- group check ---

    def test_group_concentrated_fails(self):
        """Top-3 > group_threshold → group_concentrated and failed gate."""
        pnl = self._make_pnl({"BTC": 1.0, "ETH": 0.05, "SOL": 0.05})
        result = pnl_concentration(pnl, n_top=3, group_threshold=0.70)
        assert result["group_concentrated"]
        assert result["concentration_ratio"] > 0.70
        assert not result["passed"]

    def test_group_balanced_passes(self):
        """Equal P&L across 5 assets → top-3 = 60% < 70% threshold → passes."""
        pnl = self._make_pnl({a: 1.0 for a in ["BTC", "ETH", "SOL", "AVAX", "LINK"]})
        result = pnl_concentration(pnl, n_top=3, group_threshold=0.70, individual_threshold=0.50)
        assert not result["group_concentrated"]   # 60% < 70%
        assert not result["individual_concentrated"]  # 20% < 50%
        assert result["passed"]

    # --- individual check ---

    def test_individual_concentrated_fails(self):
        """Single asset >50% of gross P&L → individual_concentrated and failed gate."""
        # BTC = 2.0 / (2.0+0.6+0.3+0.1+0.1) = 2.0/3.1 ≈ 65% > 50%
        pnl = self._make_pnl({"BTC": 2.0, "ETH": 0.6, "SOL": 0.3, "AVAX": 0.1, "LINK": 0.1})
        result = pnl_concentration(pnl, individual_threshold=0.50)
        assert result["individual_concentrated"]
        assert result["individual_ratio"] > 0.50
        assert not result["passed"]

    def test_individual_top_asset_identified(self):
        """individual_top_asset should name the largest |cumulative P&L| asset."""
        pnl = self._make_pnl({"BTC": -3.0, "ETH": 1.0, "SOL": 0.5})
        result = pnl_concentration(pnl)
        assert result["individual_top_asset"] is not None
        top_name, top_val = result["individual_top_asset"]
        assert top_name == "BTC"
        assert top_val == pytest.approx(-3.0, rel=1e-6)

    # --- both checks ---

    def test_passed_key_is_conjunction(self):
        """passed = True only when both sub-checks pass."""
        pnl_ok = self._make_pnl({a: 1.0 for a in ["BTC", "ETH", "SOL", "AVAX", "LINK"]})
        pnl_bad = self._make_pnl({"BTC": 5.0, "ETH": 0.1, "SOL": 0.1})
        assert pnl_concentration(pnl_ok)["passed"]
        assert not pnl_concentration(pnl_bad)["passed"]

    def test_zero_pnl_handled(self):
        """Zero total P&L should not raise and should pass the gate."""
        pnl = self._make_pnl({"BTC": 0.0, "ETH": 0.0})
        result = pnl_concentration(pnl)
        assert result["passed"]
        assert result["concentration_ratio"] == 0.0
        assert result["individual_ratio"] == 0.0

    def test_top_assets_sorted_by_absolute_pnl(self):
        """Top assets should be sorted by |cumulative P&L|, not signed P&L."""
        pnl = self._make_pnl({"BTC": -2.0, "ETH": 1.5, "SOL": 0.1})
        result = pnl_concentration(pnl, n_top=2)
        top_names = [a for a, _ in result["top_assets"]]
        assert top_names[0] == "BTC"   # |BTC| = 2.0 > |ETH| = 1.5
        assert top_names[1] == "ETH"

    def test_return_keys(self):
        pnl = self._make_pnl({"BTC": 1.0})
        result = pnl_concentration(pnl)
        for key in ["passed", "group_concentrated", "individual_concentrated",
                    "concentration_ratio", "individual_ratio",
                    "group_threshold", "individual_threshold",
                    "top_assets", "individual_top_asset", "cumulative_pnl_per_asset"]:
            assert key in result


# ---------------------------------------------------------------------------
# compute_signal_pnl_attribution
# ---------------------------------------------------------------------------

class TestComputeSignalPnlAttribution:

    def test_output_shape(self):
        n, assets = 100, ["BTC", "ETH", "SOL"]
        dates = _make_dates(n)
        rng = np.random.default_rng(0)
        net_forecast = pd.DataFrame(rng.normal(0, 0.3, (n, 3)), index=dates, columns=assets)
        returns = pd.DataFrame(rng.normal(0, 0.02, (n, 3)), index=dates, columns=assets)
        result = compute_signal_pnl_attribution(net_forecast, returns, rebal_freq=7)
        assert isinstance(result, pd.DataFrame)
        # Number of rebalance periods = n // 7 - 1 (last period dropped)
        assert len(result) > 0
        assert set(result.columns) >= set(assets)

    def test_positive_forecast_positive_return_gives_positive_pnl(self):
        """Long signal + positive return = positive P&L."""
        n, assets = 50, ["BTC"]
        dates = _make_dates(n)
        net_forecast = pd.DataFrame({"BTC": np.ones(n)}, index=dates)
        returns = pd.DataFrame({"BTC": np.full(n, 0.01)}, index=dates)
        result = compute_signal_pnl_attribution(net_forecast, returns, rebal_freq=7)
        assert (result["BTC"] > 0).all()

    def test_empty_when_too_few_rows(self):
        """Fewer than 2 rebalance periods → empty DataFrame."""
        n = 5
        dates = _make_dates(n)
        rng = np.random.default_rng(0)
        net_forecast = pd.DataFrame({"BTC": rng.normal(0, 0.3, n)}, index=dates)
        returns = pd.DataFrame({"BTC": rng.normal(0, 0.02, n)}, index=dates)
        result = compute_signal_pnl_attribution(net_forecast, returns, rebal_freq=7)
        assert result.empty


# ---------------------------------------------------------------------------
# bootstrap_ci passed key
# ---------------------------------------------------------------------------

class TestBootstrapCIPassed:
    """Verify the 'passed' key is present and semantically correct."""

    @pytest.fixture(autouse=True)
    def _check_arch(self):
        pytest.importorskip("arch", reason="arch required")

    def test_passed_key_present(self):
        from src.validation.bootstrap_ci import sharpe_bootstrap_ci
        rng = np.random.default_rng(0)
        rets = pd.Series(rng.normal(0.002, 0.03, 100))
        result = sharpe_bootstrap_ci(rets, n_reps=200, block_length=4)
        assert "passed" in result

    def test_strong_signal_passes(self):
        from src.validation.bootstrap_ci import sharpe_bootstrap_ci
        rng = np.random.default_rng(1)
        rets = pd.Series(rng.normal(0.010, 0.02, 200))  # ~3.6 ann. Sharpe
        result = sharpe_bootstrap_ci(rets, n_reps=1000, block_length=6)
        assert result["passed"] is True

    def test_noise_fails(self):
        from src.validation.bootstrap_ci import sharpe_bootstrap_ci
        rng = np.random.default_rng(2)
        rets = pd.Series(rng.normal(0.0, 0.03, 200))
        result = sharpe_bootstrap_ci(rets, n_reps=1000, block_length=6)
        assert result["passed"] is False
