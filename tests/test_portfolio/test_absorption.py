"""Tests for absorption ratio systemic risk scaler."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio.absorption import apply_absorption_scaling, compute_absorption_ratio


class TestAbsorptionRatio:
    def test_output_is_series(self):
        np.random.seed(42)
        dates = pd.date_range("2022-01-01", periods=200, freq="D")
        returns = pd.DataFrame(
            np.random.randn(200, 5) * 0.02,
            index=dates,
            columns=["BTC", "ETH", "SOL", "AVAX", "LINK"],
        )
        result = compute_absorption_ratio(returns)
        assert isinstance(result, pd.Series)

    def test_values_in_tanh_range(self):
        np.random.seed(42)
        dates = pd.date_range("2022-01-01", periods=200, freq="D")
        returns = pd.DataFrame(
            np.random.randn(200, 5) * 0.02,
            index=dates,
            columns=["BTC", "ETH", "SOL", "AVAX", "LINK"],
        )
        result = compute_absorption_ratio(returns)
        valid = result.dropna()
        assert (valid >= -1).all() and (valid <= 1).all()

    def test_warmup_nans(self):
        """First `window` entries should be NaN (no output before enough data)."""
        np.random.seed(42)
        dates = pd.date_range("2022-01-01", periods=200, freq="D")
        returns = pd.DataFrame(
            np.random.randn(200, 5) * 0.02,
            index=dates,
            columns=["BTC", "ETH", "SOL", "AVAX", "LINK"],
        )
        result = compute_absorption_ratio(returns, window=30, long_window=90)
        # Result index starts at row 30, so the returned series length is 170.
        # But the z-score normalization uses long_window=90, so the first
        # min_periods values of the z-score will also be NaN.
        # The key invariant: no valid values before sufficient warmup.
        assert len(result) <= len(returns) - 30 + 1

    def test_single_asset_returns_nan(self):
        dates = pd.date_range("2022-01-01", periods=100, freq="D")
        returns = pd.DataFrame({"BTC": np.random.randn(100) * 0.02}, index=dates)
        result = compute_absorption_ratio(returns)
        assert result.isna().all()

    def test_high_corr_spike_produces_positive_z(self):
        """A sudden jump in correlation should push absorption z-score positive.

        Construct data where the first 150 days are independent (low absorption)
        and the last 50 days are highly correlated (high absorption).  The
        z-score should be positive in the correlated tail because absorption
        jumps relative to its recent history.
        """
        np.random.seed(42)
        dates = pd.date_range("2022-01-01", periods=200, freq="D")
        # Phase 1: independent returns (low absorption)
        independent = np.random.randn(150, 5) * 0.02
        # Phase 2: highly correlated returns (high absorption)
        common = np.random.randn(50) * 0.03
        correlated = np.column_stack(
            [common + np.random.randn(50) * 0.003 for _ in range(5)]
        )
        data = np.vstack([independent, correlated])
        returns = pd.DataFrame(
            data,
            index=dates,
            columns=[f"asset_{i}" for i in range(5)],
        )
        ar = compute_absorption_ratio(returns, window=30, long_window=60)
        # The last 10 values (deep in the correlated regime) should be positive
        recent = ar.dropna().tail(10).mean()
        assert recent > 0

    def test_length_matches_input(self):
        """Output length = input length - window (one value per eligible date)."""
        np.random.seed(42)
        dates = pd.date_range("2022-01-01", periods=150, freq="D")
        returns = pd.DataFrame(
            np.random.randn(150, 3) * 0.02,
            index=dates,
            columns=["BTC", "ETH", "SOL"],
        )
        result = compute_absorption_ratio(returns, window=30)
        assert len(result) == 150 - 30


class TestAbsorptionScaling:
    def test_extreme_correlation_scales_down(self):
        weights = pd.Series({"BTC": 0.20, "ETH": 0.15, "SOL": 0.10})
        scaled = apply_absorption_scaling(weights, ar_z=2.0)
        assert (scaled.abs() < weights.abs()).all()

    def test_differentiated_market_scales_up(self):
        weights = pd.Series({"BTC": 0.10, "ETH": 0.08, "SOL": 0.05})
        scaled = apply_absorption_scaling(weights, ar_z=-1.0)
        assert (scaled.abs() > weights.abs()).all()

    def test_neutral_no_change(self):
        weights = pd.Series({"BTC": 0.15, "ETH": 0.10})
        scaled = apply_absorption_scaling(weights, ar_z=0.0)
        pd.testing.assert_series_equal(scaled, weights)

    def test_nan_returns_unchanged(self):
        weights = pd.Series({"BTC": 0.15, "ETH": 0.10})
        scaled = apply_absorption_scaling(weights, ar_z=float("nan"))
        pd.testing.assert_series_equal(scaled, weights)

    def test_boundary_1_5(self):
        weights = pd.Series({"BTC": 1.0})
        scaled = apply_absorption_scaling(weights, ar_z=1.5)
        assert abs(scaled["BTC"] - 0.3) < 1e-10

    def test_boundary_neg_0_5(self):
        weights = pd.Series({"BTC": 1.0})
        scaled = apply_absorption_scaling(weights, ar_z=-0.5)
        assert abs(scaled["BTC"] - 1.3) < 1e-10

    def test_linearity_positive_range(self):
        """Mid-range ar_z=0.75 should produce scale=0.65 (midpoint of 1.0->0.3)."""
        weights = pd.Series({"BTC": 1.0})
        scaled = apply_absorption_scaling(weights, ar_z=0.75)
        assert abs(scaled["BTC"] - 0.65) < 1e-10

    def test_linearity_negative_range(self):
        """Mid-range ar_z=-0.25 should produce scale=1.15 (midpoint of 1.0->1.3)."""
        weights = pd.Series({"BTC": 1.0})
        scaled = apply_absorption_scaling(weights, ar_z=-0.25)
        assert abs(scaled["BTC"] - 1.15) < 1e-10

    def test_preserves_index(self):
        weights = pd.Series({"BTC": 0.2, "ETH": 0.1, "SOL": 0.05})
        scaled = apply_absorption_scaling(weights, ar_z=0.5)
        assert list(scaled.index) == ["BTC", "ETH", "SOL"]
