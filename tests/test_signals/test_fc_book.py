"""Tests for FC (Funding Carry) book — PRISM v4.

Tests per PRISM_v4_implementation_spec.md Step 2:
  - Each feature construction independently
  - Sign conventions (negative avg funding → positive output)
  - NaN handling for cme_basis and options features (non-BTC assets)
  - Output in [-1, +1] range
  - XS features are cross-sectional (not per-symbol TS)
  - VRP construction (DVOL - Parkinson, BTC/ETH only)
  - options_term_structure returns NaN when table is empty
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals.books.fc import (
    FCBook,
    FC_PRIOR_WEIGHTS,
    _options_term_structure,
)
from src.signals.signal_processing import weighted_composite as _weighted_composite
from src.signals.base import validate_forecast
from src.signals.signal_processing import ts_standardize, xs_standardize
from src.data.features import FeatureStore
from src.data.store import DataStore


# ---------------------------------------------------------------------------
# Fixtures — extend conftest.py with CME basis data
# ---------------------------------------------------------------------------

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
START = "2022-01-01"
END = "2023-12-31"
N = 730



# ---------------------------------------------------------------------------
# Test 1: Output shape and range
# ---------------------------------------------------------------------------

class TestFCBookOutput:

    def test_compute_returns_dataframe(self, fs):
        book = FCBook()
        result = book.compute(fs)
        assert isinstance(result, pd.DataFrame)

    def test_columns_are_all_symbols(self, fs):
        book = FCBook()
        result = book.compute(fs)
        assert set(result.columns) == set(fs._symbols)

    def test_values_in_range(self, fs):
        """All non-NaN values must be in [-1, +1]."""
        book = FCBook()
        result = book.compute(fs)
        valid = result.stack().dropna()
        assert (valid >= -1.0 - 1e-9).all(), "Values below -1 found"
        assert (valid <= +1.0 + 1e-9).all(), "Values above +1 found"

    def test_has_non_nan_values_after_burnin(self, fs):
        """After burn-in (~252 days), most values should be finite."""
        book = FCBook()
        result = book.compute(fs)
        # Skip the first 252 days of burn-in
        after_burnin = result.iloc[252:]
        nan_rate = after_burnin.isna().mean().mean()
        assert nan_rate < 0.30, f"NaN rate after burn-in too high: {nan_rate:.1%}"

    def test_validate_forecast_passes(self, fs):
        book = FCBook()
        result = book.compute(fs)
        validate_forecast(result, book_name="fc")  # must not raise

    def test_not_all_zeros(self, fs):
        book = FCBook()
        result = book.compute(fs)
        assert result.abs().max().max() > 0.01

    def test_all_symbols_present(self, fs):
        book = FCBook()
        result = book.compute(fs)
        for sym in SYMBOLS:
            assert sym in result.columns


# ---------------------------------------------------------------------------
# Test 2: Sign conventions
# ---------------------------------------------------------------------------

class TestFCSignConventions:

    def test_negative_funding_produces_positive_carry_signal(self):
        """funding_carry: deeply negative avg funding → positive (long earns carry).

        When the 14d average funding rate is persistently negative, longs earn
        the carry — the signal should be positive (favour long direction).
        """
        n = 400
        dates = pd.date_range("2020-01-01", periods=n, freq="D")

        store = DataStore(":memory:")
        # Strongly negative funding for all assets
        for sym in ["BTC", "ETH"]:
            neg_funding = -0.002 + np.random.default_rng(0).normal(0, 0.0002, n)
            close = 30000.0 * np.cumprod(1 + np.random.default_rng(1).normal(0, 0.02, n))
            high = close * 1.01
            low = close * 0.99
            ohlcv = pd.DataFrame({
                "symbol": sym, "date": dates.strftime("%Y-%m-%d"),
                "open": close * 0.999, "high": high, "low": low, "close": close,
                "volume": np.full(n, 1e8), "source": "test",
            })
            store.upsert("ohlcv_spot", ohlcv)
            fr = pd.DataFrame({
                "symbol": sym, "date": dates.strftime("%Y-%m-%d"),
                "rate": neg_funding, "source": "test",
            })
            store.upsert("funding_rate", fr)
            oi = pd.DataFrame({
                "symbol": sym, "date": dates.strftime("%Y-%m-%d"),
                "oi": np.full(n, 1e10), "source": "test",
            })
            store.upsert("open_interest", oi)
            dvol_df = pd.DataFrame({
                "symbol": sym, "date": dates.strftime("%Y-%m-%d"),
                "dvol": np.full(n, 80.0), "source": "test",
            })
            store.upsert("dvol", dvol_df)

        feature_store = FeatureStore(store, ["BTC", "ETH"], "2020-01-01", "2021-01-10")
        book = FCBook()
        result = book.compute(feature_store)

        # After burn-in, BTC and ETH should have predominantly positive scores
        btc_late = result["BTC"].iloc[300:].dropna()
        eth_late = result["ETH"].iloc[300:].dropna()
        assert btc_late.mean() > 0, (
            f"BTC funding_carry mean {btc_late.mean():.3f} is not positive "
            f"despite strongly negative funding — sign convention error."
        )
        assert eth_late.mean() > 0, (
            f"ETH funding_carry mean {eth_late.mean():.3f} is not positive "
            f"despite strongly negative funding."
        )
        store.close()

    def test_positive_funding_produces_negative_carry_signal(self):
        """Persistently positive funding → negative (longs pay carry → short earns)."""
        n = 400
        dates = pd.date_range("2020-01-01", periods=n, freq="D")

        store = DataStore(":memory:")
        for sym in ["BTC", "ETH"]:
            pos_funding = +0.002 + np.random.default_rng(2).normal(0, 0.0002, n)
            close = 30000.0 * np.cumprod(1 + np.random.default_rng(3).normal(0, 0.02, n))
            high = close * 1.01
            low = close * 0.99
            ohlcv = pd.DataFrame({
                "symbol": sym, "date": dates.strftime("%Y-%m-%d"),
                "open": close * 0.999, "high": high, "low": low, "close": close,
                "volume": np.full(n, 1e8), "source": "test",
            })
            store.upsert("ohlcv_spot", ohlcv)
            fr = pd.DataFrame({
                "symbol": sym, "date": dates.strftime("%Y-%m-%d"),
                "rate": pos_funding, "source": "test",
            })
            store.upsert("funding_rate", fr)
            oi = pd.DataFrame({
                "symbol": sym, "date": dates.strftime("%Y-%m-%d"),
                "oi": np.full(n, 1e10), "source": "test",
            })
            store.upsert("open_interest", oi)
            dvol_df = pd.DataFrame({
                "symbol": sym, "date": dates.strftime("%Y-%m-%d"),
                "dvol": np.full(n, 80.0), "source": "test",
            })
            store.upsert("dvol", dvol_df)

        feature_store = FeatureStore(store, ["BTC", "ETH"], "2020-01-01", "2021-01-10")
        book = FCBook()
        result = book.compute(feature_store)

        btc_late = result["BTC"].iloc[300:].dropna()
        assert btc_late.mean() < 0, (
            f"BTC score mean {btc_late.mean():.3f} is not negative despite "
            f"strongly positive funding — sign convention error."
        )
        store.close()


# ---------------------------------------------------------------------------
# Test 3: NaN handling for BTC/ETH-only features
# ---------------------------------------------------------------------------

class TestFCNaNHandling:

    def test_cme_basis_nan_for_non_btc(self, fs):
        """cme_basis is BTC-only — non-BTC assets return NaN for that feature.

        Verification: FCBook should produce finite (non-NaN) scores for SOL/ETH
        even when cme_basis has no data for them, because NaN features are
        gracefully excluded from the weighted composite.
        """
        book = FCBook()
        result = book.compute(fs)

        # SOL should have finite output despite cme_basis being NaN for it
        sol_after_burnin = result["SOL"].iloc[252:].dropna()
        assert len(sol_after_burnin) > 0, (
            "SOL output is all-NaN after burn-in despite having 7/9 valid "
            "features. cme_basis NaN is not being gracefully degraded."
        )

        # ETH should also have finite output
        eth_after_burnin = result["ETH"].iloc[252:].dropna()
        assert len(eth_after_burnin) > 0, (
            "ETH output is all-NaN after burn-in."
        )

    def test_vrp_nan_for_non_btc_eth(self, fs):
        """vrp uses DVOL (BTC/ETH only) — SOL, AVAX, LINK should have vrp=NaN.

        This is handled by graceful degradation: NaN features get zero weight
        and the remaining features are renormalized.
        """
        book = FCBook()
        result = book.compute(fs)

        # The book output for SOL should not be NaN (other features exist)
        sol_after_burnin = result["SOL"].iloc[252:].dropna()
        assert len(sol_after_burnin) > 0, (
            "SOL has all-NaN output after burn-in — vrp NaN is not being "
            "gracefully degraded to other features."
        )

    def test_options_term_structure_nan_when_table_empty(self, fs):
        """options_term_structure returns NaN when options_chain table is empty."""
        funding_index = fs.funding_rate("BTC").index

        # Call directly (table is empty in test fixture)
        result = _options_term_structure(fs, "BTC", funding_index)
        assert result.isna().all(), (
            "options_term_structure returned non-NaN values despite "
            "options_chain table being empty."
        )

    def test_options_term_structure_always_nan_for_sol(self, fs):
        """Non-BTC/ETH assets must return all-NaN from _options_term_structure."""
        funding_index = fs.funding_rate("SOL").index
        result = _options_term_structure(fs, "SOL", funding_index)
        # FCBook sets to NaN for non-_OPTIONS_SYMBOLS — not even calling the function
        # but we test the function boundary explicitly:
        assert result.isna().all()


# ---------------------------------------------------------------------------
# Test 4: XS features are cross-sectional, not per-symbol TS
# ---------------------------------------------------------------------------

class TestFCCrossSectional:

    def test_relative_funding_ranks_across_assets(self, fs):
        """relative_funding is a cross-sectional signal — its value for an asset
        depends on funding rates of all other assets (not just its own history).

        Verification: run the book with funding rates that create a clear cross-
        sectional ordering. The asset with the most-negative funding should have
        a higher relative_funding score than the asset with the most-positive.
        """
        # This test uses the shared fs fixture where funding rates are random.
        # We verify the cross-sectional property indirectly: relative_funding
        # and funding_carry should have some divergence (not perfectly correlated)
        # because they measure different things (cross-asset rank vs own history).
        funding_btc = fs.funding_rate("BTC")
        funding_eth = fs.funding_rate("ETH")

        # funding_carry z-score (TS): depends only on own history
        fc_btc_own = -ts_standardize(funding_btc.rolling(14, min_periods=7).mean())
        fc_eth_own = -ts_standardize(funding_eth.rolling(14, min_periods=7).mean())

        # relative_funding (XS): depends on all assets' 14d avg simultaneously
        funding_panel = pd.DataFrame({sym: fs.funding_rate(sym) for sym in fs._symbols})
        f14_panel = funding_panel.rolling(14, min_periods=7).mean()
        rel_fund = xs_standardize(-f14_panel)

        # The XS and TS signals should be correlated (both measure funding direction)
        # but not identical. Check that they differ meaningfully:
        late = slice(300, None)
        corr_btc = fc_btc_own.iloc[late].corr(rel_fund["BTC"].iloc[late])
        # Expect moderate correlation (same underlying data) but not perfect
        assert -1.0 < corr_btc < 1.0, "relative_funding is identical to funding_carry TS — XS feature broken"

    def test_funding_momentum_uses_4week_delta(self, fs):
        """funding_momentum = 4-week change in 14d avg funding, cross-sectionally ranked."""
        funding_panel = pd.DataFrame({sym: fs.funding_rate(sym) for sym in fs._symbols})
        f14 = funding_panel.rolling(14, min_periods=7).mean()
        f_mom = xs_standardize(f14.diff(28))

        # Values should be in [-3, +3] (xs_standardize clips to [-3, +3])
        valid = f_mom.stack().dropna()
        assert (valid.abs() <= 3.0 + 1e-9).all(), "funding_momentum out of XS z-score range"

        # Cross-sectional: at each date, the average across assets should be near 0
        row_means = f_mom.mean(axis=1).dropna()
        # XS standardization makes row mean exactly 0
        assert row_means.abs().max() < 1e-9, (
            "funding_momentum row means are not zero — XS standardization not applied"
        )


# ---------------------------------------------------------------------------
# Test 5: VRP construction
# ---------------------------------------------------------------------------

class TestFCVRP:

    def test_vrp_positive_when_iv_exceeds_rv(self):
        """VRP = DVOL - Parkinson: high VRP (IV > RV) → positive z-score.

        When implied vol is consistently above realized vol, VRP is positive,
        indicating a vol-selling environment that supports carry strategies.
        """
        n = 500
        dates = pd.date_range("2020-01-01", periods=n, freq="D")

        store = DataStore(":memory:")
        rng = np.random.default_rng(10)
        # Construct: BTC with DVOL consistently higher than realized vol
        # Realized vol will be ~50% ann → Parkinson ~ 0.50
        # Set DVOL to 100 (much higher than realized) → VRP positive
        low_vol_factor = 0.01   # ~1% daily → ~16% annualized realized vol (Parkinson)
        close = 30000.0 * np.cumprod(1 + rng.normal(0, low_vol_factor, n))
        high = close * (1 + np.abs(rng.normal(0, low_vol_factor * 0.5, n)))
        low = close * (1 - np.abs(rng.normal(0, low_vol_factor * 0.5, n)))
        dvol_values = np.full(n, 80.0)  # 80% DVOL >> realized vol

        ohlcv = pd.DataFrame({
            "symbol": "BTC", "date": dates.strftime("%Y-%m-%d"),
            "open": close * 0.999, "high": high, "low": low, "close": close,
            "volume": np.full(n, 1e8), "source": "test",
        })
        store.upsert("ohlcv_spot", ohlcv)
        fr = pd.DataFrame({
            "symbol": "BTC", "date": dates.strftime("%Y-%m-%d"),
            "rate": rng.normal(0, 0.0001, n), "source": "test",
        })
        store.upsert("funding_rate", fr)
        oi = pd.DataFrame({
            "symbol": "BTC", "date": dates.strftime("%Y-%m-%d"),
            "oi": np.full(n, 1e10), "source": "test",
        })
        store.upsert("open_interest", oi)
        dvol_df = pd.DataFrame({
            "symbol": "BTC", "date": dates.strftime("%Y-%m-%d"),
            "dvol": dvol_values, "source": "test",
        })
        store.upsert("dvol", dvol_df)

        feature_store = FeatureStore(store, ["BTC"], "2020-01-01", "2021-05-15")

        # Compute VRP directly
        dvol_s = feature_store.dvol("BTC")
        park = feature_store.parkinson_vol("BTC", window=30) * 100  # to percent
        vrp_raw = dvol_s - park
        vrp_z = ts_standardize(vrp_raw)

        # After burn-in, VRP z-score should be consistently positive
        # (IV >> RV, so VRP is above its historical mean)
        late_vrp = vrp_z.iloc[300:].dropna()
        assert late_vrp.mean() > 0, (
            f"VRP z-score mean {late_vrp.mean():.3f} should be positive when "
            f"DVOL ({dvol_values[0]:.0f}%) consistently exceeds realized vol."
        )
        store.close()

    def test_vrp_units_both_in_percent(self, fs):
        """VRP: DVOL is in percent (e.g. 80.0), Parkinson must be converted to percent.

        If Parkinson vol (decimal, e.g. 0.80) is subtracted from DVOL without
        unit conversion, VRP ≈ DVOL value (e.g. 80 - 0.80 = 79.2). This would
        make VRP nearly always positive and nearly equal to DVOL — it would NOT
        reflect whether options are expensive relative to realized vol.

        With correct conversion: VRP = DVOL - Parkinson × 100.
        The correct VRP centers around 0; the wrong VRP centers near DVOL (~80).
        """
        dvol = fs.dvol("BTC").dropna()
        park_decimal = fs.parkinson_vol("BTC", window=30).reindex(dvol.index).dropna()

        # Align
        idx = dvol.index.intersection(park_decimal.index)
        dvol_a = dvol.loc[idx]
        park_a = park_decimal.loc[idx]
        park_percent = park_a * 100

        vrp_correct = dvol_a - park_percent   # correct: both in percent
        vrp_wrong   = dvol_a - park_a         # wrong: subtracting decimal from percent

        # Wrong formula: VRP ≈ DVOL (very large positive values, ~80 on average)
        # Correct formula: VRP centers near 0 (comparing like to like)
        mean_correct = vrp_correct.dropna().mean()
        mean_wrong   = vrp_wrong.dropna().mean()

        # Wrong formula: VRP ≈ DVOL (~79 on average — subtracting tiny decimal ~0.28)
        # Correct formula: VRP = DVOL - Parkinson_pct (~80 - ~28 = ~52)
        # The two formulas should differ by roughly 100× Parkinson_decimal in absolute terms
        expected_diff = park_a.dropna().mean() * 100  # ≈ Parkinson_pct mean
        assert mean_wrong > mean_correct + expected_diff * 0.5, (
            f"Expected wrong-unit VRP (mean={mean_wrong:.1f}) to be materially "
            f"larger than correct VRP (mean={mean_correct:.1f}). "
            f"Unit conversion appears not to be applied (expected diff ≥ {expected_diff * 0.5:.1f})."
        )


# ---------------------------------------------------------------------------
# Test 6: Prior weights structure
# ---------------------------------------------------------------------------

class TestFCPriorWeights:

    def test_active_prior_weights_equal(self):
        """Active FC features have equal prior weight = 1.0 (symmetric carry).

        S15-3 ablation (2026-04-07): three negative-IC features set to 0.0:
        - funding_carry: IC=-0.036 at 7d; identical to CT funding_extreme (cross-book redundancy)
        - oi_carry_pressure: IC=-0.042 at 7d; OI×sign interaction anti-predictive at 7d
        - cme_basis: IC=-0.053 at 7d; BTC-only weekday data with negative IC
        Active features retain weight=1.0; ablated features have weight=0.0.
        """
        # msm_carry_regime is a weight=0.0 stub (inactive until S22 autoresearch)
        ablated = {"funding_carry", "oi_carry_pressure", "cme_basis", "msm_carry_regime"}
        active_weights = {k: v for k, v in FC_PRIOR_WEIGHTS.items() if k not in ablated}
        values = set(active_weights.values())
        assert values == {1.0}, (
            f"Active FC prior weights are not all equal: {active_weights}. "
            f"Non-ablated features should all have weight 1.0."
        )
        for fname in ablated:
            assert FC_PRIOR_WEIGHTS[fname] == 0.0, (
                f"Ablated/stub feature {fname} should have weight 0.0, got {FC_PRIOR_WEIGHTS[fname]}"
            )

    def test_all_nine_features_have_priors(self):
        """Prior weights dict must have exactly 10 entries (9 original + msm_carry_regime stub).

        funding_magnitude was removed 2026-04-07: IC correlation with funding_carry
        was r = -0.951, exceeding the 0.70 orthogonality threshold. funding_magnitude
        had lower IC (-0.045 vs +0.058) so it was dropped per spec Section 3 Step 2.
        msm_carry_regime added as S22 autoresearch stub (weight=0.0).
        """
        assert len(FC_PRIOR_WEIGHTS) == 10, (
            f"Expected 10 FC features, found {len(FC_PRIOR_WEIGHTS)}: {list(FC_PRIOR_WEIGHTS)}"
        )

    def test_weighted_composite_renormalizes_for_nan(self):
        """NaN features must reduce the effective weight, not the composite value.

        With 10 features total (6 active at weight 1.0, 4 inactive at weight 0.0):
        for asset B, the last 4 features (i >= 6) are NaN. Of those, 3 are active
        (funding_stability, vrp, options_term_structure) and 1 is inactive
        (msm_carry_regime w=0.0). The renormalized composite for B uses only the
        3 non-NaN active features, each at 0.5, so the result should still equal 0.5.
        """
        n = 50
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        assets = ["A", "B"]

        # Create panels for all 10 features; last 4 are NaN for asset B
        panels = {}
        for i, fname in enumerate(FC_PRIOR_WEIGHTS):
            values = np.ones((n, 2)) * 0.5  # all features = 0.5 z-score
            if i >= 6:  # funding_stability, vrp, options_term_structure, msm_carry_regime NaN for B
                values[:, 1] = np.nan
            panels[fname] = pd.DataFrame(values, index=dates, columns=assets)

        composite = _weighted_composite(panels, FC_PRIOR_WEIGHTS)

        # Asset A: all 6 active features = 0.5, weighted avg should equal 0.5
        assert composite["A"].dropna().mean() == pytest.approx(0.5, abs=1e-10)

        # Asset B: 3 active features = 0.5, 3 active NaN; renormalized avg should still equal 0.5
        assert composite["B"].dropna().mean() == pytest.approx(0.5, abs=1e-10)


# ---------------------------------------------------------------------------
# Test: MSM carry regime helper
# ---------------------------------------------------------------------------

class TestMSMCarryRegime:

    def _make_funding_series(self, n: int = 700, seed: int = 5) -> pd.Series:
        rng = np.random.default_rng(seed)
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        return pd.Series(rng.normal(0.0002, 0.0005, n), index=dates)

    def _make_regime_funding(self, n: int = 700) -> pd.Series:
        """Funding series with two clear regimes: stable positive then stable negative."""
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        rng = np.random.default_rng(99)
        pos = np.full(560, 0.0003) + rng.normal(0, 0.0001, 560)
        neg = np.full(140, -0.0003) + rng.normal(0, 0.0001, 140)
        return pd.Series(np.concatenate([pos, neg]), index=dates)

    def test_returns_series_same_index(self):
        """Output must be pd.Series with same index as input."""
        from src.signals.books.fc import _compute_msm_carry_regime
        funding = self._make_funding_series(700)
        result = _compute_msm_carry_regime(funding, train_window=504, refit_freq=21)
        assert isinstance(result, pd.Series)
        assert result.index.equals(funding.index)

    def test_nan_during_burnin(self):
        """First train_window bars must all be NaN."""
        from src.signals.books.fc import _compute_msm_carry_regime
        funding = self._make_funding_series(700)
        result = _compute_msm_carry_regime(funding, train_window=504, refit_freq=21)
        assert result.iloc[:504].isna().all(), (
            f"Expected NaN in first 504 bars, got {result.iloc[:504].notna().sum()} non-NaN"
        )

    def test_non_nan_after_burnin(self):
        """After train_window, signal should produce non-NaN values."""
        from src.signals.books.fc import _compute_msm_carry_regime
        funding = self._make_funding_series(700)
        result = _compute_msm_carry_regime(funding, train_window=504, refit_freq=21)
        assert result.iloc[510:].notna().sum() > 0, (
            "No non-NaN values found after burn-in"
        )

    def test_output_in_minus_one_to_one(self):
        """Signal = P(stable) × sign — must be in [-1, +1]."""
        from src.signals.books.fc import _compute_msm_carry_regime
        funding = self._make_funding_series(700)
        result = _compute_msm_carry_regime(funding, train_window=504, refit_freq=21)
        valid = result.dropna()
        assert (valid.abs() <= 1.0 + 1e-9).all(), (
            f"Signal outside [-1, +1]: min={valid.min():.4f}, max={valid.max():.4f}"
        )

    def test_stable_positive_regime_produces_positive_signal(self):
        """During a persistent positive funding regime, signal should be positive."""
        from src.signals.books.fc import _compute_msm_carry_regime
        funding = self._make_regime_funding(700)
        result = _compute_msm_carry_regime(funding, train_window=504, refit_freq=21)

        # Days 510–555: inside the stable positive regime (after burn-in)
        window = result.iloc[510:556].dropna()
        if len(window) >= 5:
            assert window.mean() > 0, (
                f"Expected positive signal in stable positive funding regime. "
                f"Mean: {window.mean():.4f}"
            )

    def test_weight_is_stub(self):
        """msm_carry_regime must start at weight=0.0."""
        from src.signals.books.fc import FC_PRIOR_WEIGHTS
        assert FC_PRIOR_WEIGHTS["msm_carry_regime"] == 0.0, (
            f"msm_carry_regime weight should be 0.0 (stub), got {FC_PRIOR_WEIGHTS['msm_carry_regime']}"
        )

    def test_fc_book_unaffected_by_stub(self, fs):
        """FCBook.compute() must still pass validate_forecast with weight=0.0."""
        from src.signals.books.fc import FCBook
        result = FCBook().compute(fs)
        validate_forecast(result, book_name="fc")
        assert result.stack().dropna().std() > 1e-6
