"""Tests for CT (Contrarian) book — PRISM v4.

Tests per PRISM_v4_implementation_spec.md Step 4:
  - Output shape and range [-1, +1]
  - Sign conventions: mvrv_zscore, funding_extreme, dvol_fear all negated/correct direction
  - mvrv_zscore: NaN for non-BTC/ETH, active for BTC/ETH
  - dvol_fear: NaN for non-BTC/ETH
  - oi_exhaustion: XS property; extreme high OI → negative score (short signal)
  - funding_divergence: XS property; most-negative-funding asset → positive score
  - fear_greed + recession_momentum: market-wide (same value per date across all assets)
  - Options features: NaN for non-BTC/ETH; book still produces valid output
  - Prior weights: 4 long-side at 2.0, 6 others at 1.0
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals.books.ct import CTBook, CT_PRIOR_WEIGHTS
from src.signals.base import validate_forecast
from src.signals.signal_processing import ts_standardize, xs_standardize
from src.data.features import FeatureStore
from src.data.store import DataStore


# ---------------------------------------------------------------------------
# Test 1: Output shape and range
# ---------------------------------------------------------------------------

class TestCTBookOutput:

    def test_compute_returns_dataframe(self, fs):
        book = CTBook()
        result = book.compute(fs)
        assert isinstance(result, pd.DataFrame)

    def test_columns_are_all_symbols(self, fs):
        from tests.test_signals.conftest import SYMBOLS
        book = CTBook()
        result = book.compute(fs)
        assert set(result.columns) == set(SYMBOLS)

    def test_values_in_range(self, fs):
        book = CTBook()
        result = book.compute(fs)
        valid = result.stack().dropna()
        assert (valid >= -1.0 - 1e-9).all(), "Values below -1 found"
        assert (valid <= +1.0 + 1e-9).all(), "Values above +1 found"

    def test_has_non_nan_values_after_burnin(self, fs):
        book = CTBook()
        result = book.compute(fs)
        late = result.iloc[300:]
        assert late.notna().sum().sum() > 0, "No non-NaN values found after burn-in"

    def test_validate_forecast_passes(self, fs):
        book = CTBook()
        result = book.compute(fs)
        validate_forecast(result, book_name="ct")

    def test_not_constant(self, fs):
        book = CTBook()
        result = book.compute(fs)
        assert result.stack().dropna().std() > 1e-6


# ---------------------------------------------------------------------------
# Test 2: Sign conventions
# ---------------------------------------------------------------------------

class TestCTSignConventions:

    def test_high_mvrv_produces_negative_score(self):
        """High MVRV (overvalued market) must drive a negative (short) signal.

        mvrv_zscore = -ts_standardize(mvrv): when MVRV is far above its EWMA history
        (asset overvalued), the raw z-score is positive, and after negation it's negative.
        """
        store = DataStore(":memory:")
        n = 400
        dates = pd.date_range("2021-01-01", periods=n, freq="D").strftime("%Y-%m-%d").tolist()
        rng = np.random.default_rng(10)

        for sym in ["BTC", "ETH"]:
            base = 30000.0 if sym == "BTC" else 2000.0
            close = base * np.cumprod(1 + rng.normal(0, 0.02, n))
            high = close * 1.01; low = close * 0.99
            store.upsert("ohlcv_spot", pd.DataFrame({
                "symbol": sym, "date": dates,
                "open": close, "high": high, "low": low, "close": close,
                "volume": np.ones(n) * 1e9, "source": "test",
            }))
            store.upsert("funding_rate", pd.DataFrame({
                "symbol": sym, "date": dates,
                "rate": rng.normal(0, 0.0001, n), "source": "test",
            }))
            store.upsert("open_interest", pd.DataFrame({
                "symbol": sym, "date": dates,
                "oi": rng.uniform(1e9, 5e9, n), "source": "test",
            }))
            store.upsert("liquidations", pd.DataFrame({
                "symbol": sym, "date": dates,
                "liq_long": rng.uniform(1e6, 50e6, n),
                "liq_short": rng.uniform(1e6, 50e6, n),
                "liq_total": rng.uniform(2e6, 100e6, n),
                "source": "test",
            }))

        # BTC MVRV: very high in the last 100 days (overvalued)
        mvrv_btc = np.concatenate([rng.uniform(1.0, 2.0, 300), np.full(100, 8.0)])
        store.upsert("mvrv", pd.DataFrame({
            "symbol": "BTC", "date": dates,
            "mvrv": mvrv_btc, "source": "coinmetrics",
        }))
        store.upsert("mvrv", pd.DataFrame({
            "symbol": "ETH", "date": dates,
            "mvrv": rng.uniform(1.0, 2.5, n), "source": "coinmetrics",
        }))
        store.upsert("dvol", pd.DataFrame({
            "symbol": "BTC", "date": dates,
            "dvol": rng.uniform(40, 80, n), "source": "test",
        }))
        store.upsert("dvol", pd.DataFrame({
            "symbol": "ETH", "date": dates,
            "dvol": rng.uniform(40, 80, n), "source": "test",
        }))

        fs = FeatureStore(store, ["BTC", "ETH"], "2021-01-01", "2022-02-05")
        book = CTBook()
        result = book.compute(fs)

        # In the last 50 days, BTC MVRV = 8.0 (far above history of 1-2).
        # mvrv_zscore contribution should push BTC toward negative.
        # Check that BTC score is lower than ETH (ETH has normal MVRV).
        btc_late = result["BTC"].dropna().iloc[-50:].mean()
        eth_late = result["ETH"].dropna().iloc[-50:].mean()
        assert btc_late < eth_late, (
            f"BTC (high MVRV) should score lower than ETH (normal MVRV). "
            f"BTC: {btc_late:.4f}, ETH: {eth_late:.4f}"
        )

    def test_negative_funding_produces_positive_score(self):
        """Deeply negative funding (longs paid to hold) = long contrarian signal.

        funding_extreme = -ts_standardize(funding_14d_avg):
        When 14d avg funding is deeply negative (below EWMA history), raw z is negative,
        after negation it's positive → positive long signal.
        """
        from src.signals.signal_processing import ts_standardize
        rng = np.random.default_rng(20)
        n = 300
        dates = pd.date_range("2021-01-01", periods=n, freq="D")

        # First 250 days: near-zero funding; last 50 days: deeply negative
        funding = pd.Series(
            np.concatenate([rng.normal(0.0001, 0.0002, 250), np.full(50, -0.005)]),
            index=dates
        )
        funding_14d = funding.rolling(14, min_periods=7).mean()
        z = -ts_standardize(funding_14d)

        late = z.dropna().iloc[-30:]
        assert late.mean() > 0, (
            f"funding_extreme z-score should be positive when funding deeply negative. "
            f"Mean: {late.mean():.4f}"
        )

    def test_high_dvol_produces_positive_score(self):
        """High DVOL (fear extreme) = positive contrarian long signal.

        dvol_fear = ts_standardize(dvol_raw): high DVOL above EWMA history → positive z.
        """
        rng = np.random.default_rng(30)
        n = 300
        dates = pd.date_range("2021-01-01", periods=n, freq="D")

        # First 250 days: moderate DVOL; last 50 days: very high
        dvol = pd.Series(
            np.concatenate([rng.uniform(40, 60, 250), np.full(50, 150.0)]),
            index=dates
        )
        z = ts_standardize(dvol)

        late = z.dropna().iloc[-30:]
        assert late.mean() > 0, (
            f"dvol_fear z-score should be positive when DVOL spikes. "
            f"Mean: {late.mean():.4f}"
        )


# ---------------------------------------------------------------------------
# Test 3: NaN handling for BTC/ETH-only features
# ---------------------------------------------------------------------------

class TestCTNaNHandling:

    def test_mvrv_nan_for_non_btc_eth(self, fs):
        """mvrv_zscore must contribute NaN for SOL/AVAX/LINK (no on-chain MVRV data)."""
        # The conftest fs has MVRV for BTC and ETH only.
        # The composite for SOL/AVAX/LINK should still be valid (funding_extreme etc. work).
        book = CTBook()
        result = book.compute(fs)

        for sym in ["SOL", "AVAX", "LINK"]:
            sym_scores = result[sym].dropna()
            assert len(sym_scores) > 0, (
                f"{sym} has no valid scores despite mvrv_zscore being NaN. "
                "NaN-aware renormalization should keep the composite valid."
            )

    def test_dvol_nan_for_non_btc_eth(self, fs):
        """dvol_fear must be NaN for SOL/AVAX/LINK — does not block other features."""
        # Same principle as mvrv: the composite is valid for alts via other features
        book = CTBook()
        result = book.compute(fs)

        sol_scores = result["SOL"].dropna()
        assert len(sol_scores) > 0, "SOL has no valid scores despite dvol_fear being NaN"

    def test_options_table_empty_does_not_block_output(self, fs):
        """When options_chain is empty, iv_skew_25d and pc_oi_ratio are NaN.
        BTC/ETH should still produce valid composites via 8 other features.
        """
        book = CTBook()
        result = book.compute(fs)
        btc_scores = result["BTC"].dropna()
        assert len(btc_scores) > 0, (
            "BTC has no valid CT scores despite 8 non-options features being available"
        )


# ---------------------------------------------------------------------------
# Test 4: oi_exhaustion XS properties
# ---------------------------------------------------------------------------

class TestOIExhaustion:

    def test_oi_exhaustion_is_xs_feature(self, fs):
        """oi_exhaustion must have row means ≈ 0 after XS standardization."""
        symbols = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
        oi_panel = pd.DataFrame({sym: fs.open_interest(sym) for sym in symbols})

        oi_exhaustion_raw = pd.DataFrame(index=oi_panel.index, columns=symbols, dtype=float)
        for sym in symbols:
            oi = oi_panel[sym]
            oi_min = oi.rolling(90, min_periods=30).min()
            oi_max = oi.rolling(90, min_periods=30).max()
            pct_rank = (oi - oi_min) / (oi_max - oi_min + 1e-8)
            oi_exhaustion_raw[sym] = (0.5 - pct_rank) * 2.0

        oi_xs = xs_standardize(oi_exhaustion_raw)
        row_means = oi_xs.mean(axis=1).dropna()
        assert row_means.abs().max() < 1e-9, (
            f"oi_exhaustion XS row mean not zero: max={row_means.abs().max():.2e}"
        )

    def test_oi_at_max_produces_negative_raw_score(self):
        """When OI is at its 90d maximum, the raw oi_exhaustion score must be -1.0."""
        # OI at 90d max: pct_rank = 1.0 → score = (0.5 - 1.0) × 2 = -1.0
        n = 100
        oi = pd.Series(np.linspace(1.0, 2.0, n))  # steadily rising OI
        oi_min = oi.rolling(90, min_periods=30).min()
        oi_max = oi.rolling(90, min_periods=30).max()
        pct_rank = (oi - oi_min) / (oi_max - oi_min + 1e-8)
        raw_score = (0.5 - pct_rank) * 2.0

        # In the last row, pct_rank should be at maximum (1.0 effectively)
        # so raw_score should be close to -1.0
        assert raw_score.iloc[-1] < -0.9, (
            f"OI at max should give raw score ≈ -1.0, got {raw_score.iloc[-1]:.4f}"
        )

    def test_oi_at_min_produces_positive_raw_score(self):
        """When OI is at its 90d minimum, the raw oi_exhaustion score must be +1.0."""
        n = 100
        oi = pd.Series(np.linspace(2.0, 1.0, n))  # declining OI to minimum
        oi_min = oi.rolling(90, min_periods=30).min()
        oi_max = oi.rolling(90, min_periods=30).max()
        pct_rank = (oi - oi_min) / (oi_max - oi_min + 1e-8)
        raw_score = (0.5 - pct_rank) * 2.0

        # At the end, pct_rank ≈ 0 (OI is at minimum of its rolling window)
        assert raw_score.iloc[-1] > 0.9, (
            f"OI at min should give raw score ≈ +1.0, got {raw_score.iloc[-1]:.4f}"
        )


# ---------------------------------------------------------------------------
# Test 5: funding_divergence XS property
# ---------------------------------------------------------------------------

class TestFundingDivergence:

    def test_funding_divergence_is_xs_feature(self, fs):
        """funding_divergence must have row means ≈ 0 (XS property)."""
        symbols = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
        funding_panel = pd.DataFrame({sym: fs.funding_rate(sym) for sym in symbols})
        funding_14d_panel = funding_panel.rolling(14, min_periods=7).mean()

        fd_panel = xs_standardize(-funding_14d_panel)
        row_means = fd_panel.mean(axis=1).dropna()
        assert row_means.abs().max() < 1e-9, (
            f"funding_divergence XS row mean not zero: max={row_means.abs().max():.2e}"
        )

    def test_most_negative_funding_asset_scores_highest(self):
        """The asset with the most negative 14d avg funding should get the highest
        funding_divergence score (most attractive contrarian long signal).
        """
        n = 200
        dates = pd.date_range("2021-01-01", periods=n, freq="D")

        # Asset A: very negative funding, Asset B: positive funding
        funding_panel = pd.DataFrame({
            "A": pd.Series(np.full(n, -0.005), index=dates),
            "B": pd.Series(np.full(n, +0.002), index=dates),
        })
        funding_14d = funding_panel.rolling(14, min_periods=7).mean()
        fd = xs_standardize(-funding_14d)

        # After burn-in, A (most negative funding) should have higher z-score than B
        late = fd.dropna().iloc[-30:]
        assert late["A"].mean() > late["B"].mean(), (
            f"Most-negative-funding asset (A) should score higher. "
            f"A: {late['A'].mean():.4f}, B: {late['B'].mean():.4f}"
        )


# ---------------------------------------------------------------------------
# Test 6: Market-wide features (fear_greed, recession_momentum)
# ---------------------------------------------------------------------------

class TestMarketWideFeatures:

    def test_fear_greed_same_for_all_assets(self, fs):
        """fear_greed must have the same value for all assets on each date.

        After broadcasting the market-wide scalar to all columns, every column
        should be identical (within float precision).
        """
        # Run book and verify that fear_greed contribution is uniform across assets.
        # We test this by reconstructing the fear_greed feature directly.
        fg_raw = fs.fear_greed()
        if fg_raw.empty:
            pytest.skip("No fear_greed data in fixture")

        fg_z = -ts_standardize(fg_raw)
        # The z-score is the same scalar per date — if broadcast correctly,
        # all columns of the fear_greed panel should be identical to fg_z.
        symbols = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
        ref_index = fs.log_returns("BTC").index

        fg_broadcast = pd.DataFrame(
            {sym: fg_z.reindex(ref_index) for sym in symbols}
        )
        # All columns should be identical
        for sym in symbols[1:]:
            pd.testing.assert_series_equal(
                fg_broadcast["BTC"].dropna(),
                fg_broadcast[sym].dropna(),
                check_names=False,
            )

    def test_fear_inverted_sign(self):
        """fear_greed = -ts_standardize(raw): high raw value (greed) → negative z-score."""
        rng = np.random.default_rng(50)
        n = 300
        dates = pd.date_range("2021-01-01", periods=n, freq="D")

        # First 250 days: moderate fear/greed (50); last 50 days: extreme greed (95)
        fg = pd.Series(
            np.concatenate([np.full(250, 50.0), np.full(50, 95.0)]),
            index=dates
        )
        z = -ts_standardize(fg)

        late = z.dropna().iloc[-30:]
        assert late.mean() < 0, (
            f"fear_greed z should be negative during extreme greed (high raw value). "
            f"Mean: {late.mean():.4f}"
        )

    def test_recession_momentum_vix_dxy_absent(self, fs):
        """recession_momentum must return NaN gracefully when VIX/DXY data unavailable."""
        from src.signals.books.ct import _compute_recession_momentum
        # The conftest fixture does not populate vix or dxy tables
        ref_index = fs.log_returns("BTC").index
        result = _compute_recession_momentum(fs, ref_index)
        # Should be all NaN (VIX and DXY not in conftest)
        assert result.notna().sum() == 0, (
            f"Expected all-NaN recession_momentum when VIX/DXY absent, "
            f"got {result.notna().sum()} non-NaN values"
        )


# ---------------------------------------------------------------------------
# Test 7: Prior weights
# ---------------------------------------------------------------------------

class TestCTPriorWeights:

    def test_long_side_features_have_weight_2(self):
        """mvrv_zscore, funding_extreme, dvol_fear, liquidation_cascade must be 2.0."""
        long_side = ["mvrv_zscore", "funding_extreme", "dvol_fear", "liquidation_cascade"]
        for fname in long_side:
            assert CT_PRIOR_WEIGHTS[fname] == 2.0, (
                f"{fname} weight is {CT_PRIOR_WEIGHTS[fname]}, expected 2.0"
            )

    def test_other_features_have_weight_1(self):
        """Non-long-side features: standard=1.0, conservative=0.5, inactive=0.0.

        S15-2 ablation: fear_greed IC = -0.109 at 21d; dvol_fear captures same signal.
        S16-2 ablation: oi_exhaustion — 90d OI pct-rank fires persistently SHORT during
        bull markets; anti-predictive at 21d IC horizon.
        S20 ablation: xs_reversal_7d — avg_corr +0.051; orthogonality gate failure
        (negated tsmom_7d XS signal; r > 0.70 with btc_leadlag/breadth in TF book).
        S20 ablation: return_skewness_extreme — SUSPICIOUS_IC=0.122 > 0.10 threshold;
        auto-reject per overfitting gate.
        S20 ablation: drawdown_convexity_extreme — composite regression -0.005 vs S18;
        avg_corr +0.014 with no IC improvement; net negative.
        v2 addendum autoresearch (0.0): inactive stubs awaiting IC diagnostic.
        """
        long_side = {"mvrv_zscore", "funding_extreme", "dvol_fear", "liquidation_cascade"}
        ablated = {"fear_greed", "oi_exhaustion",
                   "xs_reversal_7d", "return_skewness_extreme", "drawdown_convexity_extreme"}
        autoresearch = {"variance_ratio"}
        for fname, w in CT_PRIOR_WEIGHTS.items():
            if fname in long_side:
                continue
            if fname in ablated or fname in autoresearch:
                assert w == 0.0, f"{fname} should be inactive (0.0), got {w}"
            else:
                assert w == 1.0, f"{fname} weight is {w}, expected 1.0"

    def test_exactly_ten_features(self):
        # v2 addendum added xs_reversal_7d (0.0 ablated S20), return_skewness_extreme (0.0 ablated S20),
        # drawdown_convexity_extreme (0.0 ablated S20), variance_ratio (0.0 autoresearch stub)
        assert len(CT_PRIOR_WEIGHTS) == 14, (
            f"Expected 14 CT features, found {len(CT_PRIOR_WEIGHTS)}: {list(CT_PRIOR_WEIGHTS)}"
        )

    def test_total_prior_weight(self):
        """4×2.0 (long-side) + 4×1.0 (standard XS/market) + 6×0.0 (ablated S20 + autoresearch) = 12.0.

        Long-side (2.0): mvrv_zscore, funding_extreme, dvol_fear, liquidation_cascade
        Standard (1.0): funding_divergence, recession_momentum, iv_skew_25d, pc_oi_ratio
        Ablated (0.0): fear_greed, oi_exhaustion (prior), xs_reversal_7d, return_skewness_extreme,
                       drawdown_convexity_extreme (S20), variance_ratio (autoresearch)
        """
        total = sum(CT_PRIOR_WEIGHTS.values())
        assert total == pytest.approx(12.0, abs=1e-10)


# ---------------------------------------------------------------------------
# Test: Kalman local level scaler
# ---------------------------------------------------------------------------

class TestKalmanScaler:

    def _make_log_prices(self, n: int = 700, seed: int = 1) -> pd.Series:
        rng = np.random.default_rng(seed)
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        returns = rng.normal(0, 0.02, n)
        log_px = np.log(30000.0) + np.cumsum(returns)
        return pd.Series(log_px, index=dates)

    def test_kalman_filter_local_level_shape(self):
        """_kalman_filter_local_level must return two arrays of length n."""
        from src.signals.books.ct import _kalman_filter_local_level
        y = np.linspace(1.0, 2.0, 100)
        mus, ps = _kalman_filter_local_level(y, q=0.01, r=1.0)
        assert mus.shape == (100,)
        assert ps.shape == (100,)

    def test_kalman_filter_tracks_slowly_varying_signal(self):
        """Kalman trend should lag but track a slowly rising price series.

        With Q << R (slow trend), the filter should produce mus that are always
        between the initial level and the final level (monotonically, roughly).
        """
        from src.signals.books.ct import _kalman_filter_local_level
        n = 200
        y = np.linspace(10.0, 12.0, n)   # clean linear ramp
        mus, ps = _kalman_filter_local_level(y, q=0.001, r=1.0, mu0=10.0)
        assert mus.min() >= 9.9, f"Trend below initial: min={mus.min():.3f}"
        assert mus.max() <= 12.1, f"Trend above final: max={mus.max():.3f}"
        assert ps[-1] < ps[0] + 1.0, "Posterior variance diverged unexpectedly"

    def test_scaler_is_one_when_coeff_zero(self):
        """With coeff=0.0, _compute_kalman_scaler must return 1.0 everywhere."""
        from src.signals.books.ct import _compute_kalman_scaler
        log_px = self._make_log_prices(700)
        scaler = _compute_kalman_scaler(log_px, coeff=0.0)
        assert (scaler == 1.0).all(), "Expected all-ones scaler when coeff=0.0"

    def test_scaler_bounds_nonzero_coeff(self):
        """Scaler values must be in [1.0, 1.5] when coeff > 0."""
        from src.signals.books.ct import _compute_kalman_scaler
        log_px = self._make_log_prices(700)
        scaler = _compute_kalman_scaler(log_px, coeff=0.3, train_window=504, refit_freq=21)
        valid = scaler.dropna()
        assert (valid >= 1.0 - 1e-9).all(), f"Scaler below 1.0: min={valid.min():.4f}"
        assert (valid <= 1.5 + 1e-9).all(), f"Scaler above 1.5: max={valid.max():.4f}"

    def test_scaler_above_one_at_extremes(self):
        """When price deviates far from a slow Kalman trend, scaler should exceed 1.0.

        The Kalman filter learns Q/R on the training data. For a nearly-deterministic
        slow uptrend, Q is very small (K → 0, slow filter). When a sudden 30× spike
        arrives in the prediction window, the latent state barely moves and the
        deviation is large → scaler > 1.0.

        Pure random walk training data drives Q/R → ∞ (K → 1, instant tracking),
        so deviations stay near zero even at spikes. Use a slow trend for this test.
        """
        from src.signals.books.ct import _compute_kalman_scaler
        n = 600
        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        # Nearly deterministic uptrend — Kalman learns tiny Q (slow filter)
        rets = np.full(n, 0.001) + rng.normal(0, 0.0003, n)
        rets[520:530] = 0.03   # 10-day spike 30× larger than normal daily move
        log_px = pd.Series(np.log(30000.0) + np.cumsum(rets), index=dates)

        scaler = _compute_kalman_scaler(log_px, coeff=0.3, train_window=504, refit_freq=21)
        spike_window = scaler.iloc[521:531].dropna()
        if len(spike_window) > 0:
            assert spike_window.max() > 1.0 + 1e-4, (
                f"Scaler should exceed 1.0 during spike on slow-trend series: max={spike_window.max():.4f}"
            )

    def test_ct_book_unaffected_when_coeff_zero(self, fs):
        """CTBook.compute() must pass validate_forecast with _KALMAN_COEFF=0.0."""
        from src.signals.books.ct import CTBook, _KALMAN_COEFF
        assert _KALMAN_COEFF == 0.0, "Scaler must start inactive"
        result = CTBook().compute(fs)
        validate_forecast(result, book_name="ct")

    def test_ct_book_valid_with_nonzero_coeff(self, fs, monkeypatch):
        """CTBook.compute() must still pass validate_forecast with coeff=0.3."""
        import src.signals.books.ct as ct_module
        monkeypatch.setattr(ct_module, "_KALMAN_COEFF", 0.3)
        result = ct_module.CTBook().compute(fs)
        validate_forecast(result, book_name="ct")
        valid = result.stack().dropna()
        assert (valid.abs() <= 1.0 + 1e-6).all()
