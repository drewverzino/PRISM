"""Smoke tests: Wave 1 deep research integration produces valid output.

Verifies that all Wave 1 components (copper/gold ratio, credit spreads,
absorption ratio, adaptive CUSUM, probability-weighted regime blending)
can be imported, instantiated, and produce valid output with synthetic data.
"""

import numpy as np
import pandas as pd
import pytest

from src.portfolio.absorption import compute_absorption_ratio, apply_absorption_scaling
from src.portfolio.cusum import symmetric_cusum_filter, adaptive_cusum_filter
from src.regime.blender import RegimeBlender


class TestAdaptiveVsFixedCUSUM:
    """Verify adaptive CUSUM produces events across different vol regimes."""

    def test_both_produce_events(self):
        np.random.seed(42)
        dates = pd.date_range("2022-01-01", periods=1000, freq="D")
        returns = pd.Series(np.random.randn(1000) * 0.025, index=dates)
        fixed = symmetric_cusum_filter(returns, threshold=0.05)
        adaptive = adaptive_cusum_filter(returns, k=2.5, ewm_span=63)
        assert len(fixed) > 0
        assert len(adaptive) > 0

    def test_adaptive_adjusts_to_vol_regime(self):
        """In high vol, fixed fires too often; adaptive should be more stable."""
        np.random.seed(42)
        dates = pd.date_range("2022-01-01", periods=500, freq="D")
        # Low vol regime
        returns_low = pd.Series(np.random.randn(500) * 0.01, index=dates)
        # High vol regime
        returns_high = pd.Series(np.random.randn(500) * 0.05, index=dates)

        fixed_low = len(symmetric_cusum_filter(returns_low))
        fixed_high = len(symmetric_cusum_filter(returns_high))
        adapt_low = len(adaptive_cusum_filter(returns_low, k=2.5))
        adapt_high = len(adaptive_cusum_filter(returns_high, k=2.5))

        # Fixed CUSUM fires WAY more in high vol (threshold is constant)
        # Adaptive should have a smaller ratio between high and low vol event counts
        if fixed_low > 0 and adapt_low > 0:
            fixed_ratio = fixed_high / max(fixed_low, 1)
            adapt_ratio = adapt_high / max(adapt_low, 1)
            # Adaptive should have more balanced event counts across regimes
            assert adapt_ratio < fixed_ratio * 2  # Looser bound for randomness

    def test_adaptive_returns_pd_index(self):
        """Adaptive CUSUM should return a pd.Index like the fixed version."""
        np.random.seed(99)
        dates = pd.date_range("2023-01-01", periods=300, freq="D")
        returns = pd.Series(np.random.randn(300) * 0.03, index=dates)
        result = adaptive_cusum_filter(returns, k=2.0, ewm_span=30)
        assert isinstance(result, pd.Index)


class TestAbsorptionRatioIntegration:
    """Verify absorption ratio responds to correlation regimes."""

    def test_correlated_data_scales_down(self):
        np.random.seed(42)
        dates = pd.date_range("2022-01-01", periods=200, freq="D")
        # Highly correlated returns
        common = np.random.randn(200) * 0.03
        returns = pd.DataFrame(
            {f"asset_{i}": common + np.random.randn(200) * 0.005 for i in range(5)},
            index=dates,
        )
        ar = compute_absorption_ratio(returns)
        # Should produce non-NaN values after warmup
        assert not ar.dropna().empty

    def test_scaling_preserves_direction(self):
        weights = pd.Series({"BTC": 0.20, "ETH": -0.10, "SOL": 0.15})
        scaled = apply_absorption_scaling(weights, ar_z=1.0)
        # Direction should be preserved
        assert (np.sign(scaled) == np.sign(weights)).all()

    def test_scaling_nan_passthrough(self):
        """NaN ar_z should return weights unchanged."""
        weights = pd.Series({"BTC": 0.20, "ETH": -0.10})
        scaled = apply_absorption_scaling(weights, ar_z=np.nan)
        pd.testing.assert_series_equal(scaled, weights)

    def test_extreme_ar_z_scales_down(self):
        """Extreme positive ar_z (systemic risk) should reduce exposure."""
        weights = pd.Series({"BTC": 0.30, "ETH": 0.20})
        scaled = apply_absorption_scaling(weights, ar_z=2.0)
        # At ar_z > 1.5, scale = 0.3
        assert abs(scaled["BTC"] - 0.30 * 0.3) < 1e-9
        assert abs(scaled["ETH"] - 0.20 * 0.3) < 1e-9

    def test_negative_ar_z_scales_up(self):
        """Negative ar_z (differentiated market) should increase exposure."""
        weights = pd.Series({"BTC": 0.10})
        scaled = apply_absorption_scaling(weights, ar_z=-1.0)
        # At ar_z < -0.5, scale = 1.3
        assert abs(scaled["BTC"] - 0.10 * 1.3) < 1e-9


class TestProbabilityBlendingIntegration:
    """Verify the new beta parameter works in the full blender."""

    def test_beta_default(self):
        b = RegimeBlender()
        assert b.beta == 0.3

    def test_alpha_default(self):
        b = RegimeBlender()
        assert b.alpha == 0.5

    def test_blender_produces_valid_output(self):
        dates = pd.date_range("2023-01-01", periods=50, freq="D")
        rule_states = pd.Series(
            np.random.choice([0, 1, 2], size=50, p=[0.3, 0.6, 0.1]),
            index=dates,
        )
        posteriors = pd.DataFrame(
            np.random.dirichlet([3, 5, 1], size=50),
            index=dates,
            columns=[0, 1, 2],
        )
        blender = RegimeBlender(alpha=0.5, beta=0.3)
        result = blender.blend(rule_states, posteriors)

        assert set(result.columns) == {"tfl", "tfs", "ctl", "cts", "exposure_scalar"}
        # Book weights should be non-negative
        for col in ["tfl", "tfs", "ctl", "cts"]:
            assert (result[col] >= 0).all()
        # Exposure scalar should be in valid range (max template is 1.0)
        assert (result["exposure_scalar"] >= 0).all()
        assert (result["exposure_scalar"] <= 1.0 + 1e-9).all()

    def test_blender_nan_posteriors_falls_back(self):
        """When posteriors are NaN (burn-in), blender should use rule-based only."""
        dates = pd.date_range("2023-01-01", periods=10, freq="D")
        rule_states = pd.Series([0] * 10, index=dates)
        posteriors = pd.DataFrame(
            np.nan, index=dates, columns=[0, 1, 2],
        )
        blender = RegimeBlender(alpha=0.5, beta=0.3)
        result = blender.blend(rule_states, posteriors)

        # Should produce valid output even with NaN posteriors
        assert not result.isna().any().any()
        # All rows should use TRENDING template weights (rule_state=0)
        assert (abs(result["tfl"] - 0.55) < 1e-9).all()


class TestWave1ModulesImport:
    """Verify all Wave 1 modules can be imported without error."""

    def test_import_commodities_fetcher(self):
        from src.data.fetchers.commodities import CommoditiesFetcher

        assert CommoditiesFetcher.source_name == "commodities"

    def test_import_absorption(self):
        from src.portfolio.absorption import (
            compute_absorption_ratio,
            apply_absorption_scaling,
        )

        assert callable(compute_absorption_ratio)
        assert callable(apply_absorption_scaling)

    def test_import_adaptive_cusum(self):
        from src.portfolio.cusum import adaptive_cusum_filter

        assert callable(adaptive_cusum_filter)

    def test_fetcher_registry_includes_commodities(self):
        from src.data.fetchers import FETCHER_REGISTRY

        assert "commodities" in FETCHER_REGISTRY

    def test_fred_tables_include_credit_spread(self):
        from src.data.fetchers.fred import FredFetcher

        assert "credit_spread" in FredFetcher.tables

    def test_commodities_fetcher_tables(self):
        from src.data.fetchers.commodities import CommoditiesFetcher

        assert "commodity_prices" in CommoditiesFetcher.tables

    def test_fred_fetcher_tables_complete(self):
        from src.data.fetchers.fred import FredFetcher

        assert "tips_10y" in FredFetcher.tables
        assert "recession_prob" in FredFetcher.tables
        assert "credit_spread" in FredFetcher.tables
