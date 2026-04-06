"""Tests for stationary bootstrap Sharpe ratio confidence interval."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


class TestBootstrapCI:
    """Test the sharpe_bootstrap_ci function.

    Uses n_reps=500 and short series for test speed.
    Production uses n_reps=10,000.
    """

    @pytest.fixture(autouse=True)
    def _check_arch(self):
        """Skip all tests if arch is not installed."""
        pytest.importorskip("arch", reason="arch package required for bootstrap CI tests")

    def _make_returns(self, mean: float, std: float, n: int, seed: int) -> pd.Series:
        rng = np.random.default_rng(seed)
        dates = pd.date_range("2022-01-07", periods=n, freq="W-FRI").strftime("%Y-%m-%d")
        return pd.Series(rng.normal(mean, std, n), index=dates, name="portfolio_return")

    def test_returns_required_keys(self):
        from src.validation.bootstrap_ci import sharpe_bootstrap_ci
        rets = self._make_returns(0.002, 0.03, 100, seed=11)
        result = sharpe_bootstrap_ci(rets, n_reps=500, block_length=4)
        for key in ["point_sharpe", "ci_lower", "ci_upper", "ci_level", "n_reps", "block_length"]:
            assert key in result, f"Missing key: {key}"

    def test_ci_contains_point_estimate(self):
        from src.validation.bootstrap_ci import sharpe_bootstrap_ci
        rets = self._make_returns(0.002, 0.03, 100, seed=22)
        result = sharpe_bootstrap_ci(rets, n_reps=500, block_length=4)
        assert result["ci_lower"] <= result["point_sharpe"] <= result["ci_upper"]

    def test_strong_signal_positive_ci(self):
        """High-Sharpe returns should have ci_lower > 0."""
        from src.validation.bootstrap_ci import sharpe_bootstrap_ci
        rets = self._make_returns(0.010, 0.03, 200, seed=33)  # ~2.4 ann. Sharpe
        result = sharpe_bootstrap_ci(rets, n_reps=1000, block_length=6)
        assert result["ci_lower"] > 0

    def test_noise_ci_contains_zero(self):
        """Pure noise returns should have CI containing zero."""
        from src.validation.bootstrap_ci import sharpe_bootstrap_ci
        rets = self._make_returns(0.0, 0.03, 200, seed=44)
        result = sharpe_bootstrap_ci(rets, n_reps=1000, block_length=6)
        assert result["ci_lower"] <= 0 <= result["ci_upper"]

    def test_ci_width_reasonable(self):
        """CI should be wider than zero but not absurdly wide."""
        from src.validation.bootstrap_ci import sharpe_bootstrap_ci
        rets = self._make_returns(0.002, 0.03, 200, seed=55)
        result = sharpe_bootstrap_ci(rets, n_reps=500, block_length=6)
        width = result["ci_upper"] - result["ci_lower"]
        assert 0 < width < 5.0  # reasonable range for ann. Sharpe CI

    def test_reproducibility_with_seed(self):
        """Same seed → same CI."""
        from src.validation.bootstrap_ci import sharpe_bootstrap_ci
        rets = self._make_returns(0.002, 0.03, 100, seed=66)
        r1 = sharpe_bootstrap_ci(rets, n_reps=200, block_length=4, seed=42)
        r2 = sharpe_bootstrap_ci(rets, n_reps=200, block_length=4, seed=42)
        assert r1["ci_lower"] == r2["ci_lower"]
        assert r1["ci_upper"] == r2["ci_upper"]

    def test_n_reps_and_block_stored(self):
        """Output should echo the input parameters."""
        from src.validation.bootstrap_ci import sharpe_bootstrap_ci
        rets = self._make_returns(0.002, 0.03, 100, seed=77)
        result = sharpe_bootstrap_ci(rets, n_reps=300, block_length=8)
        assert result["n_reps"] == 300
        assert result["block_length"] == 8
        assert result["ci_level"] == 0.95
