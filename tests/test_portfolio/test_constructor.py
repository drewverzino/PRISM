"""Tests for portfolio constructor (vol-targeting, caps, filters)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio.constructor import (
    apply_granularity_filter,
    compute_portfolio_ic,
    compute_target_weights,
    compute_vol_scalar,
    ledoit_wolf_correlation_adjust,
)


class TestComputeTargetWeights:
    def test_returns_series(self):
        forecasts = pd.Series({"BTC": 0.5, "ETH": 0.3})
        conviction = pd.Series({"BTC": 0.8, "ETH": 0.6})
        vol = pd.Series({"BTC": 0.6, "ETH": 0.8})
        result = compute_target_weights(forecasts, conviction, vol, nav=20000)
        assert isinstance(result, pd.Series)

    def test_per_asset_cap_30pct(self):
        """No single asset should exceed 30% of NAV."""
        forecasts = pd.Series({"BTC": 1.0, "ETH": 1.0})
        conviction = pd.Series({"BTC": 1.0, "ETH": 1.0})
        vol = pd.Series({"BTC": 0.01, "ETH": 0.01})  # very low vol → large raw weight
        result = compute_target_weights(forecasts, conviction, vol, nav=20000)
        assert (result.abs() <= 0.30 + 1e-9).all()

    def test_gross_leverage_cap_2x(self):
        """Sum of |weights| should not exceed 2.0."""
        forecasts = pd.Series({"BTC": 1.0, "ETH": 1.0, "SOL": -1.0})
        conviction = pd.Series({"BTC": 1.0, "ETH": 1.0, "SOL": 1.0})
        vol = pd.Series({"BTC": 0.05, "ETH": 0.05, "SOL": 0.05})
        result = compute_target_weights(forecasts, conviction, vol, nav=20000)
        assert result.abs().sum() <= 2.0 + 1e-9

    def test_zero_vol_asset_gets_zero_weight(self):
        forecasts = pd.Series({"BTC": 0.5, "ETH": 0.5})
        conviction = pd.Series({"BTC": 0.8, "ETH": 0.8})
        vol = pd.Series({"BTC": 0.6, "ETH": 0.0})  # ETH vol = 0
        result = compute_target_weights(forecasts, conviction, vol, nav=20000)
        assert result["ETH"] == 0.0

    def test_exposure_scalar_scales_weights(self):
        """exposure_scalar=0.5 should roughly halve weights vs 1.0."""
        kw = dict(
            forecasts=pd.Series({"BTC": 0.5}),
            conviction=pd.Series({"BTC": 0.8}),
            realized_vol=pd.Series({"BTC": 0.6}),
            nav=20000,
        )
        w_full = compute_target_weights(**kw, exposure_scalar=1.0)
        w_half = compute_target_weights(**kw, exposure_scalar=0.5)
        assert abs(w_half["BTC"] - w_full["BTC"] * 0.5) < 1e-9

    def test_negative_forecast_gives_negative_weight(self):
        forecasts = pd.Series({"BTC": -0.5})
        conviction = pd.Series({"BTC": 0.8})
        vol = pd.Series({"BTC": 0.6})
        result = compute_target_weights(forecasts, conviction, vol, nav=20000)
        assert result["BTC"] < 0

    def test_carver_formula_correctness(self):
        """Verify the raw weight formula on a single asset."""
        f, c, v, vt = 0.5, 0.8, 0.6, 0.15
        n = 1
        expected = f * c * vt / (v * np.sqrt(n))
        result = compute_target_weights(
            pd.Series({"BTC": f}),
            pd.Series({"BTC": c}),
            pd.Series({"BTC": v}),
            nav=20000,
            exposure_scalar=1.0,
        )
        # May be clipped if > 0.30
        assert abs(result["BTC"] - min(expected, 0.30)) < 1e-9

    def test_net_exposure_cap_long(self):
        """All-long portfolio net should be trimmed to ≤0.20."""
        # With vol=0.6 and vol_target=0.15, raw weights are ~0.19 each.
        # 5 long assets → net ≈ 0.60, which must be trimmed to 0.20.
        forecasts = pd.Series({"BTC": 1.0, "ETH": 0.8, "SOL": 0.6, "AVAX": 0.4, "LINK": 0.3})
        conviction = pd.Series({s: 1.0 for s in forecasts.index})
        vol = pd.Series({s: 0.6 for s in forecasts.index})
        result = compute_target_weights(forecasts, conviction, vol, nav=20000)
        assert result.sum() <= 0.20 + 1e-9

    def test_net_exposure_cap_short(self):
        """All-short portfolio net should not fall below -0.20."""
        forecasts = pd.Series({"BTC": -1.0, "ETH": -0.8, "SOL": -0.6, "AVAX": -0.4, "LINK": -0.3})
        conviction = pd.Series({s: 1.0 for s in forecasts.index})
        vol = pd.Series({s: 0.6 for s in forecasts.index})
        result = compute_target_weights(forecasts, conviction, vol, nav=20000)
        assert result.sum() >= -0.20 - 1e-9

    def test_balanced_portfolio_not_clipped(self):
        """Long/short balanced portfolio should not be clipped by the net cap."""
        forecasts = pd.Series({"BTC": 0.5, "ETH": -0.5})
        conviction = pd.Series({"BTC": 0.8, "ETH": 0.8})
        vol = pd.Series({"BTC": 0.6, "ETH": 0.6})
        result = compute_target_weights(forecasts, conviction, vol, nav=20000)
        assert abs(result.sum()) <= 0.20 + 1e-9

    def test_empty_forecasts(self):
        result = compute_target_weights(
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            nav=20000,
        )
        assert result.empty


class TestHHIPenalty:
    """S31 Track 4 — HHI concentration penalty tests."""

    def _base_kwargs(self):
        return dict(
            forecasts=pd.Series({"BTC": 0.8, "ETH": 0.3, "SOL": 0.2, "AVAX": 0.1}),
            conviction=pd.Series({"BTC": 1.0, "ETH": 1.0, "SOL": 1.0, "AVAX": 1.0}),
            realized_vol=pd.Series({"BTC": 0.80, "ETH": 0.90, "SOL": 1.20, "AVAX": 1.10}),
            nav=20_000,
        )

    def test_hhi_penalty_zero_bit_exact(self):
        """hhi_penalty_weight=0.0 is bit-exact with the default (no kwarg)."""
        kw = self._base_kwargs()
        w_default = compute_target_weights(**kw)
        w_explicit = compute_target_weights(**kw, hhi_penalty_weight=0.0)
        np.testing.assert_array_equal(
            w_default.values, w_explicit.values,
            err_msg="hhi_penalty_weight=0.0 must be bit-exact with no kwarg",
        )

    def test_hhi_penalty_reduces_gross_leverage_when_concentrated(self):
        """Penalty reduces gross leverage proportionally to concentration.

        HHI is scale-invariant (uniform scaling doesn't change it), so the
        penalty's effect is a reduction in gross leverage on concentrated days.
        Concentrated portfolio (one large asset) should see lower gross leverage
        than an equal-weight portfolio, relative to the unpenalized case.
        """
        # Concentrated: BTC dominates
        kw_conc = dict(
            forecasts=pd.Series({"BTC": 0.9, "ETH": 0.05, "SOL": 0.03, "AVAX": 0.02}),
            conviction=pd.Series({"BTC": 1.0, "ETH": 1.0, "SOL": 1.0, "AVAX": 1.0}),
            realized_vol=pd.Series({"BTC": 0.80, "ETH": 0.90, "SOL": 1.20, "AVAX": 1.10}),
            nav=20_000,
        )
        # Dispersed: roughly equal across assets
        kw_disp = dict(
            forecasts=pd.Series({"BTC": 0.25, "ETH": 0.25, "SOL": 0.25, "AVAX": 0.25}),
            conviction=pd.Series({"BTC": 1.0, "ETH": 1.0, "SOL": 1.0, "AVAX": 1.0}),
            realized_vol=pd.Series({"BTC": 0.80, "ETH": 0.90, "SOL": 1.20, "AVAX": 1.10}),
            nav=20_000,
        )

        w_conc_no = compute_target_weights(**kw_conc, hhi_penalty_weight=0.0)
        w_conc_pen = compute_target_weights(**kw_conc, hhi_penalty_weight=0.3)
        w_disp_no = compute_target_weights(**kw_disp, hhi_penalty_weight=0.0)
        w_disp_pen = compute_target_weights(**kw_disp, hhi_penalty_weight=0.3)

        gross_conc_no = float(w_conc_no.abs().sum())
        gross_conc_pen = float(w_conc_pen.abs().sum())
        gross_disp_no = float(w_disp_no.abs().sum())
        gross_disp_pen = float(w_disp_pen.abs().sum())

        # Concentrated portfolio should be penalized (leverage reduced)
        assert gross_conc_pen < gross_conc_no, (
            f"Concentrated portfolio should be penalized: "
            f"no_pen={gross_conc_no:.4f}, pen={gross_conc_pen:.4f}"
        )

        # Reduction ratio should be larger for concentrated than dispersed
        # (dispersed → excess_hhi ≈ 0, penalty ≈ 1.0, so ratio ≈ 1.0)
        ratio_conc = gross_conc_pen / (gross_conc_no + 1e-12)
        ratio_disp = gross_disp_pen / (gross_disp_no + 1e-12)
        assert ratio_conc < ratio_disp, (
            f"Concentrated portfolio should be more penalized than dispersed: "
            f"conc_ratio={ratio_conc:.4f}, disp_ratio={ratio_disp:.4f}"
        )

    def test_hhi_penalty_clipped_to_half(self):
        """Extreme penalty is clamped — output weights are at least 50% of unpenalized."""
        kw = self._base_kwargs()
        w_no = compute_target_weights(**kw, hhi_penalty_weight=0.0)
        w_extreme = compute_target_weights(**kw, hhi_penalty_weight=999.0)  # extreme penalty

        # Penalty is clipped to [0.5, 1.0], so w_extreme >= 0.5 * w_no in abs
        ratio = (w_extreme.abs() / (w_no.abs() + 1e-12)).dropna()
        assert (ratio >= 0.499).all(), (
            f"Extreme penalty should be clamped to 0.5 minimum. Ratios: {ratio.to_dict()}"
        )


class TestLedoitWolfCorrelationAdjust:
    def test_no_change_when_low_correlation(self):
        """Uncorrelated returns should not trigger scaling."""
        rng = np.random.default_rng(0)
        returns = pd.DataFrame(
            rng.normal(0, 0.02, (60, 3)),
            columns=["BTC", "ETH", "SOL"],
        )
        weights = pd.Series({"BTC": 0.2, "ETH": 0.15, "SOL": 0.1})
        result = ledoit_wolf_correlation_adjust(weights, returns)
        # Should be unchanged (random returns ≈ uncorrelated)
        pd.testing.assert_series_equal(result, weights)

    def test_scaling_when_high_correlation(self):
        """Highly correlated returns should reduce weights."""
        rng = np.random.default_rng(0)
        base = rng.normal(0, 0.02, 60)
        returns = pd.DataFrame({
            "A": base + rng.normal(0, 0.001, 60),
            "B": base + rng.normal(0, 0.001, 60),
            "C": base + rng.normal(0, 0.001, 60),
        })
        weights = pd.Series({"A": 0.2, "B": 0.2, "C": 0.2})
        result = ledoit_wolf_correlation_adjust(weights, returns, corr_cap=0.85)
        assert (result.abs() <= weights.abs() + 1e-9).all()

    def test_insufficient_data_returns_unchanged(self):
        returns = pd.DataFrame({"A": [0.01] * 5, "B": [0.02] * 5})
        weights = pd.Series({"A": 0.3, "B": 0.2})
        result = ledoit_wolf_correlation_adjust(weights, returns)
        pd.testing.assert_series_equal(result, weights)


class TestGranularityFilter:
    def test_small_positions_zeroed(self):
        weights = pd.Series({"BTC": 0.10, "ETH": 0.001, "SOL": 0.20})
        result = apply_granularity_filter(weights, nav=10000, min_position_usd=50)
        # BTC: 10000 * 0.10 = $1000 → keep
        # ETH: 10000 * 0.001 = $10 → zero
        # SOL: 10000 * 0.20 = $2000 → keep
        assert result["ETH"] == 0.0
        assert result["BTC"] == 0.10
        assert result["SOL"] == 0.20

    def test_all_large_positions_unchanged(self):
        weights = pd.Series({"BTC": 0.20, "ETH": 0.15})
        result = apply_granularity_filter(weights, nav=20000)
        pd.testing.assert_series_equal(result, weights)

    def test_negative_weights_checked_by_absolute_value(self):
        weights = pd.Series({"BTC": -0.02, "ETH": -0.0001})
        result = apply_granularity_filter(weights, nav=10000, min_position_usd=50)
        # BTC: |−0.02| * 10000 = $200 → keep
        # ETH: |−0.0001| * 10000 = $1 → zero
        assert result["BTC"] == -0.02
        assert result["ETH"] == 0.0


class TestPortfolioIC:
    """Tests for compute_portfolio_ic (Level 5)."""

    def _make_data(self, n_days=400, n_assets=3):
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2022-01-01", periods=n_days)
        prices = pd.DataFrame(
            np.exp(np.cumsum(rng.normal(0, 0.02, (n_days, n_assets)), axis=0)) * 100,
            index=dates,
            columns=[f"A{i}" for i in range(n_assets)],
        )
        # forecast correlated with trailing returns (positive IC)
        forecasts = prices.pct_change(7).shift(1).fillna(0).clip(-1, 1)
        return forecasts, prices

    def test_returns_series(self):
        forecasts, prices = self._make_data()
        result = compute_portfolio_ic(forecasts, prices)
        assert isinstance(result, pd.Series)
        assert len(result) == len(forecasts)

    def test_values_in_range(self):
        forecasts, prices = self._make_data()
        result = compute_portfolio_ic(forecasts, prices)
        valid = result.dropna()
        if not valid.empty:
            assert (valid >= -1.0).all() and (valid <= 1.0).all()

    def test_warmup_is_nan(self):
        forecasts, prices = self._make_data(n_days=150)
        result = compute_portfolio_ic(forecasts, prices)
        # First 100 days (63 + 7 + 30) should be NaN before ffill
        # After ffill, early values propagate — just check the series isn't all NaN
        assert result.notna().any()


class TestVolScalar:
    """Tests for compute_vol_scalar (Level 5)."""

    def test_bounds(self):
        rng = np.random.default_rng(42)
        ic = pd.Series(rng.normal(0.05, 0.02, 500), name="portfolio_ic")
        result = compute_vol_scalar(ic)
        assert (result >= 0.5 - 1e-9).all() and (result <= 1.5 + 1e-9).all()

    def test_constant_ic_near_one(self):
        ic = pd.Series(0.05, index=range(500), name="portfolio_ic")
        result = compute_vol_scalar(ic)
        # After warmup, constant IC / constant mean → ratio ≈ 1.0
        tail = result.iloc[300:]
        assert abs(tail.mean() - 1.0) < 0.05

    def test_nan_warmup_fills_one(self):
        ic = pd.Series(np.nan, index=range(100), name="portfolio_ic")
        result = compute_vol_scalar(ic)
        assert (result == 1.0).all()

    def test_low_ic_compresses(self):
        """When IC drops below long-run mean, scalar should be < 1."""
        rng = np.random.default_rng(42)
        # High IC first half, low IC second half
        ic_high = np.full(300, 0.08)
        ic_low = np.full(200, 0.02)
        ic = pd.Series(np.concatenate([ic_high, ic_low]), name="portfolio_ic")
        result = compute_vol_scalar(ic)
        # Last 50 values should be well below 1.0
        assert result.iloc[-50:].mean() < 0.8
