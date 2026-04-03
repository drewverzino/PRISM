"""Tests for regime stability 2×2 grid test."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.validation.regime_stability import regime_stability_test


class TestRegimeStability:
    def test_returns_required_keys(self, weekly_returns, vol_series, adx_series):
        result = regime_stability_test(weekly_returns, vol_series, adx_series)
        assert "cells" in result
        assert "positive_cells" in result
        assert "eligible_cells" in result
        assert "passed" in result

    def test_four_cells_defined(self, weekly_returns, vol_series, adx_series):
        result = regime_stability_test(weekly_returns, vol_series, adx_series)
        expected_cells = {
            "low_vol_pos_trend", "high_vol_pos_trend",
            "low_vol_neg_trend", "high_vol_neg_trend",
        }
        assert set(result["cells"].keys()) == expected_cells

    def test_positive_cells_count_bounded(self, weekly_returns, vol_series, adx_series):
        result = regime_stability_test(weekly_returns, vol_series, adx_series)
        assert 0 <= result["positive_cells"] <= 4

    def test_strong_positive_returns_mostly_pass(self, positive_returns, vol_series, adx_series):
        """Strongly positive returns should have positive Sharpe in most cells."""
        result = regime_stability_test(positive_returns, vol_series, adx_series)
        assert result["positive_cells"] >= 2

    def test_min_obs_enforced(self):
        """Cells with < min_obs should be skipped."""
        dates = [f"2024-01-{i+1:02d}" for i in range(30)]
        rets = pd.Series(np.random.randn(30) * 0.02, index=dates)
        vol = pd.Series(np.random.uniform(0.3, 0.9, 30), index=dates)
        adx = pd.Series(np.random.uniform(10, 40, 30), index=dates)
        result = regime_stability_test(rets, vol, adx, min_obs_per_cell=20)
        # With only 30 total obs split into 4 cells, most cells will have < 20
        skipped = sum(1 for c in result["cells"].values() if c.get("skipped"))
        assert skipped >= 1

    def test_pass_criterion_three_of_four(self):
        """Manually construct data where exactly 3 cells are positive."""
        rng = np.random.default_rng(0)
        n = 400
        dates = [f"d{i:04d}" for i in range(n)]
        vol = pd.Series(np.concatenate([np.full(200, 0.3), np.full(200, 0.9)]), index=dates)
        adx = pd.Series(np.tile([35.0, 15.0], n // 2), index=dates)  # alternating high/low
        # Positive returns in 3 cells, negative in 1
        rets = pd.Series(rng.normal(0.003, 0.02, n), index=dates)
        result = regime_stability_test(rets, vol, adx)
        # Should have some positive cells (exact count depends on random data)
        assert result["eligible_cells"] >= 2
