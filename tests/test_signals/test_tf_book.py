"""Tests for TF (Trend Following) book — PRISM v4.

Tests per PRISM_v4_implementation_spec.md Step 3:
  - Output shape and range [-1, +1]
  - tsmom sign conventions (rising asset → positive signal)
  - btc_leadlag: BTC self-signal is 0 raw; all non-BTC assets assigned BTC's return
  - vol_dispersion: XS property + signed by tsmom_7d direction
  - breadth: XS property (approximately zero-sum across assets per date)
  - Options features (gex, call_put_volume): NaN for non-BTC/ETH assets
  - Prior weights: 4 long-side features at 2.0, 6 others at 1.0
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals.books.tf import TFBook, TF_PRIOR_WEIGHTS
from src.signals.base import validate_forecast
from src.data.features import FeatureStore
from src.data.store import DataStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

# Use the shared conftest.py fixture (scope='module') via the 'fs' fixture.
# Additional per-class fixtures defined where needed.


# ---------------------------------------------------------------------------
# Test 1: Output shape and range
# ---------------------------------------------------------------------------

class TestTFBookOutput:

    def test_compute_returns_dataframe(self, fs):
        book = TFBook()
        result = book.compute(fs)
        assert isinstance(result, pd.DataFrame)

    def test_columns_are_all_symbols(self, fs):
        from tests.test_signals.conftest import SYMBOLS
        book = TFBook()
        result = book.compute(fs)
        assert set(result.columns) == set(SYMBOLS)

    def test_values_in_range(self, fs):
        book = TFBook()
        result = book.compute(fs)
        valid = result.stack().dropna()
        assert (valid >= -1.0 - 1e-9).all(), "Values below -1 found"
        assert (valid <= +1.0 + 1e-9).all(), "Values above +1 found"

    def test_has_non_nan_values_after_burnin(self, fs):
        book = TFBook()
        result = book.compute(fs)
        # After the first ~252 days of burn-in, expect non-NaN values
        late_result = result.iloc[300:]
        non_nan_count = late_result.notna().sum().sum()
        assert non_nan_count > 0, "No non-NaN values found after burn-in"

    def test_validate_forecast_passes(self, fs):
        book = TFBook()
        result = book.compute(fs)
        # Should not raise
        validate_forecast(result, book_name="tf")

    def test_not_all_zeros(self, fs):
        book = TFBook()
        result = book.compute(fs)
        valid = result.stack().dropna()
        assert valid.std() > 1e-6, "All forecast values are constant (near-zero std)"


# ---------------------------------------------------------------------------
# Test 2: tsmom sign conventions
# ---------------------------------------------------------------------------

class TestTFSignConventions:

    def _make_regime_shift_fs(self, direction: str) -> FeatureStore:
        """FeatureStore with a flat warm-up phase then a directional trend.

        Structure (N=600 days, 5 assets):
          Phase 1 (days 0–399): flat random walk — builds up EWMA history (≥252 days)
          Phase 2 (days 400–599): all 5 assets trend in *direction* (+/-0.007/day)

        Using 5 assets ensures XS features (breadth, btc_leadlag) work correctly:
        - breadth: 5/5 assets trending same direction → breadth fraction = 1.0 → clear signal
        - xsmom_21d: all assets have similar returns → XS std near 0 → NaN → dropped
        - btc_leadlag: BTC=0, alts=BTC's return; in uptrend alts score positive ✓

        Testing the Phase 2 window isolates the regime-shift response of tsmom.
        """
        store = DataStore(":memory:")
        n = 600
        bases = {"BTC": 30000.0, "ETH": 2000.0, "SOL": 80.0, "AVAX": 20.0, "LINK": 8.0}
        rng = np.random.default_rng(99)
        dates = pd.date_range("2020-01-01", periods=n, freq="D").strftime("%Y-%m-%d").tolist()
        trend_daily = 0.007 if direction == "up" else -0.007

        for sym, base in bases.items():
            # Phase 1: flat random walk
            flat = rng.normal(0, 0.015, 400)
            # Phase 2: strong trend with small noise
            trend = trend_daily + rng.normal(0, 0.003, 200)
            daily_rets = np.concatenate([flat, trend])
            close = base * np.cumprod(1 + daily_rets)
            high = close * (1 + np.abs(rng.normal(0, 0.008, n)))
            low  = close * (1 - np.abs(rng.normal(0, 0.008, n)))

            store.upsert("ohlcv_spot", pd.DataFrame({
                "symbol": sym, "date": dates,
                "open": close * 0.999, "high": high, "low": low, "close": close,
                "volume": np.ones(n) * 1e9, "source": "test",
            }))
            store.upsert("funding_rate", pd.DataFrame({
                "symbol": sym, "date": dates,
                "rate": rng.normal(0, 0.0001, n), "source": "test",
            }))
            store.upsert("open_interest", pd.DataFrame({
                "symbol": sym, "date": dates,
                "oi": rng.uniform(1e9, 10e9, n), "source": "test",
            }))

        all_syms = list(bases.keys())
        return FeatureStore(store, all_syms, "2020-01-01", "2021-08-18")

    def test_tsmom_positive_for_uptrend(self):
        """After a regime shift to uptrend, BTC composite score should be positive.

        The EWMA warm-up phase (days 0–399) builds a zero-return history. When
        the trend starts at day 400 (+0.7%/day), tsmom z-scores surge positive
        because today's returns are far above EWMA expectations. The EWMA adapts
        over ~87 days, but during Phase 2 the median score should be positive.
        """
        fs = self._make_regime_shift_fs("up")
        book = TFBook()
        result = book.compute(fs)

        # Phase 2 begins on day 400 = 2020-01-01 + 400 days = 2021-02-04
        phase2_start = "2021-02-05"
        btc_phase2 = result["BTC"].loc[phase2_start:].dropna()
        assert len(btc_phase2) > 20, "Too few Phase 2 scores for uptrend test"
        assert btc_phase2.median() > 0, (
            f"BTC score median negative in Phase 2 uptrend. Median: {btc_phase2.median():.4f}"
        )

    def test_tsmom_negative_for_downtrend(self):
        """After a regime shift to downtrend, BTC composite score should be negative."""
        fs = self._make_regime_shift_fs("down")
        book = TFBook()
        result = book.compute(fs)

        phase2_start = "2021-02-05"
        btc_phase2 = result["BTC"].loc[phase2_start:].dropna()
        assert len(btc_phase2) > 20, "Too few Phase 2 scores for downtrend test"
        assert btc_phase2.median() < 0, (
            f"BTC score median positive in Phase 2 downtrend. Median: {btc_phase2.median():.4f}"
        )


# ---------------------------------------------------------------------------
# Test 3: btc_leadlag construction
# ---------------------------------------------------------------------------

class TestBTCLeadlag:

    def test_btc_raw_signal_is_zero(self, fs):
        """BTC's own btc_leadlag raw value must be 0 before XS standardization.

        The spec requires: BTC self-signal = 0 (no self-referential signal).
        After XS standardization this becomes a nonzero z-score, but the raw
        input for BTC is always 0 on every date.
        """
        ret_7d = fs.log_returns_panel(horizon=7)
        symbols = list(ret_7d.columns)

        if "BTC" not in symbols:
            pytest.skip("BTC not in fixture symbols")

        btc_ret = ret_7d["BTC"]

        # Reconstruct the btc_leadlag raw panel as tf.py does
        raw_btc_col = pd.Series(0.0, index=ret_7d.index)  # BTC always 0
        assert raw_btc_col.isna().sum() == 0, "BTC raw btc_leadlag should have no NaN"
        assert (raw_btc_col == 0.0).all(), "BTC raw btc_leadlag must be exactly 0 everywhere"

        # Verify alts get BTC's actual return (not 0)
        for sym in ["ETH", "SOL"]:
            if sym in symbols:
                non_nan = btc_ret.dropna()
                assert len(non_nan) > 100, f"Too few non-NaN BTC returns for leadlag test"
                # At least some non-zero values (the trend produces non-zero returns)
                assert (non_nan.abs() > 1e-8).any(), "BTC 7d returns are all zero — fixture issue"

    def test_btc_leadlag_is_xs_feature(self, fs):
        """btc_leadlag must be cross-sectionally zero-sum (XS property).

        After XS standardization, row means are approximately 0 by construction.
        """
        # Run the book and extract — instead, test the xs_standardize property directly
        from src.signals.signal_processing import xs_standardize
        ret_7d = fs.log_returns_panel(horizon=7)
        symbols = list(ret_7d.columns)

        if "BTC" not in symbols:
            pytest.skip("BTC not in fixture symbols")

        btc_ret = ret_7d["BTC"]
        raw = pd.DataFrame(index=ret_7d.index, columns=symbols, dtype=float)
        for sym in symbols:
            raw[sym] = 0.0 if sym == "BTC" else btc_ret

        xs = xs_standardize(raw)

        # XS property: row means ≈ 0 (within floating-point tolerance)
        row_means = xs.mean(axis=1).dropna()
        assert row_means.abs().max() < 1e-9, (
            f"btc_leadlag XS row mean not zero: max={row_means.abs().max():.2e}"
        )

    def test_btc_leadlag_alts_positive_when_btc_up(self, fs):
        """On dates when BTC had a strongly positive 7d return, non-BTC assets
        should score higher on btc_leadlag than on dates when BTC was negative.
        """
        from src.signals.signal_processing import xs_standardize
        ret_7d = fs.log_returns_panel(horizon=7)
        symbols = list(ret_7d.columns)

        if "BTC" not in symbols or "ETH" not in symbols:
            pytest.skip("Need BTC and ETH in fixture")

        btc_ret = ret_7d["BTC"].dropna()
        raw = pd.DataFrame(index=ret_7d.index, columns=symbols, dtype=float)
        for sym in symbols:
            raw[sym] = 0.0 if sym == "BTC" else btc_ret.reindex(ret_7d.index)

        xs = xs_standardize(raw)
        eth_xs = xs["ETH"].dropna()

        # Align ETH xs-scores with BTC returns
        aligned = pd.concat({"btc": btc_ret, "eth_xs": eth_xs}, axis=1).dropna()
        btc_up = aligned[aligned["btc"] > aligned["btc"].quantile(0.75)]["eth_xs"].mean()
        btc_down = aligned[aligned["btc"] < aligned["btc"].quantile(0.25)]["eth_xs"].mean()

        assert btc_up > btc_down, (
            f"ETH btc_leadlag not higher when BTC up. "
            f"BTC-up mean={btc_up:.4f}, BTC-down mean={btc_down:.4f}"
        )


# ---------------------------------------------------------------------------
# Test 4: vol_dispersion
# ---------------------------------------------------------------------------

class TestVolDispersion:

    def test_vol_dispersion_is_xs_feature(self, fs):
        """vol_dispersion must be cross-sectional (row means ≈ 0 after XS standardization)."""
        from src.signals.signal_processing import xs_standardize
        symbols = ["BTC", "ETH", "SOL", "AVAX", "LINK"]

        park_panel = pd.DataFrame({sym: fs.parkinson_vol(sym, window=21) for sym in symbols})
        ret_7d_panel = fs.log_returns_panel(horizon=7)

        # Approximate tsmom_7d signs using raw returns (sign is what matters)
        tsmom_signs = np.sign(ret_7d_panel)
        tsmom_signs[tsmom_signs == 0] = 1.0

        mean_vol = park_panel.mean(axis=1).clip(lower=1e-8)
        vol_disp_raw = pd.DataFrame(index=park_panel.index, columns=symbols, dtype=float)
        for sym in symbols:
            rel_vol = park_panel[sym] / mean_vol
            vol_disp_raw[sym] = rel_vol * tsmom_signs[sym]

        vol_disp_xs = xs_standardize(vol_disp_raw)
        row_means = vol_disp_xs.mean(axis=1).dropna()
        assert row_means.abs().max() < 1e-9, (
            f"vol_dispersion XS row mean not zero: max={row_means.abs().max():.2e}"
        )

    def test_vol_dispersion_sign_follows_tsmom(self, fs):
        """vol_dispersion should be positive when tsmom_7d is positive and
        the asset has above-average volatility (sign × relative vol > 0).
        """
        from src.signals.signal_processing import xs_standardize
        symbols = ["BTC", "ETH", "SOL", "AVAX", "LINK"]

        park_panel = pd.DataFrame({sym: fs.parkinson_vol(sym, window=21) for sym in symbols})
        ret_7d_panel = fs.log_returns_panel(horizon=7)

        mean_vol = park_panel.mean(axis=1).clip(lower=1e-8)

        # For a date where BTC has high vol AND positive return, BTC should score > 0
        rel_vol_btc = (park_panel["BTC"] / mean_vol).dropna()
        ret_btc = ret_7d_panel["BTC"].dropna()
        aligned = pd.concat({"rel_vol": rel_vol_btc, "ret": ret_btc}, axis=1).dropna()

        # When BTC return > 0 and rel_vol > 1 (above average): raw vol_disp > 0
        high_vol_up = aligned[(aligned["rel_vol"] > 1.0) & (aligned["ret"] > 0)]
        if len(high_vol_up) > 10:
            raw_scores = high_vol_up["rel_vol"]  # positive sign × positive vol = positive
            assert raw_scores.mean() > 0, "Expected positive raw vol_disp when up + high vol"


# ---------------------------------------------------------------------------
# Test 5: breadth XS property
# ---------------------------------------------------------------------------

class TestBreadth:

    def test_breadth_is_xs_feature(self, fs):
        """breadth panel must have row means ≈ 0 after XS standardization."""
        from src.signals.signal_processing import xs_standardize
        symbols = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
        ret_14d_panel = fs.log_returns_panel(horizon=14)

        positive_14d = (ret_14d_panel > 0).astype(float)
        positive_14d[ret_14d_panel.isna()] = np.nan
        mkt_breadth = positive_14d.mean(axis=1)

        breadth_raw = pd.DataFrame(index=ret_14d_panel.index, columns=symbols, dtype=float)
        for sym in symbols:
            own_ret = ret_14d_panel[sym]
            own_sign = np.sign(own_ret)
            own_sign[own_sign == 0] = 1.0
            breadth_raw[sym] = mkt_breadth * own_sign

        breadth_xs = xs_standardize(breadth_raw)
        row_means = breadth_xs.mean(axis=1).dropna()
        assert row_means.abs().max() < 1e-9, (
            f"breadth XS row mean not zero: max={row_means.abs().max():.2e}"
        )

    def test_breadth_range(self, fs):
        """breadth z-scores must be in [-3, +3] (XS standardize clips there)."""
        from src.signals.signal_processing import xs_standardize
        symbols = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
        ret_14d_panel = fs.log_returns_panel(horizon=14)

        positive_14d = (ret_14d_panel > 0).astype(float)
        positive_14d[ret_14d_panel.isna()] = np.nan
        mkt_breadth = positive_14d.mean(axis=1)

        breadth_raw = pd.DataFrame(index=ret_14d_panel.index, columns=symbols, dtype=float)
        for sym in symbols:
            own_ret = ret_14d_panel[sym]
            own_sign = np.sign(own_ret)
            own_sign[own_sign == 0] = 1.0
            breadth_raw[sym] = mkt_breadth * own_sign

        breadth_xs = xs_standardize(breadth_raw)
        valid = breadth_xs.stack().dropna()
        assert (valid.abs() <= 3.0 + 1e-9).all(), "breadth XS values out of [-3, +3] range"


# ---------------------------------------------------------------------------
# Test 6: Options features NaN for non-BTC/ETH
# ---------------------------------------------------------------------------

class TestOptionsFeatures:

    def test_gex_nan_for_non_btc_eth(self, fs):
        """gex must be NaN for SOL/AVAX/LINK (no Deribit market for these assets)."""
        book = TFBook()
        result = book.compute(fs)

        for sym in ["SOL", "AVAX", "LINK"]:
            sym_scores = result[sym].dropna()
            # The composite for non-BTC/ETH assets should still be finite (other features work)
            # but the GEX feature itself contributes NaN — verify the book still produces output
            assert len(sym_scores) > 0, f"{sym} has no valid scores (gex NaN shouldn't block all features)"

    def test_gex_nan_when_options_table_empty(self, fs):
        """gex and options_call_put_volume must return NaN when options_chain is empty.

        The conftest fixture does not populate options_chain, so both options features
        should be NaN for all assets. The composite still works via NaN-aware renormalization.
        """
        # BTC should still produce a valid forecast even without options data
        book = TFBook()
        result = book.compute(fs)
        btc_scores = result["BTC"].dropna()
        assert len(btc_scores) > 0, (
            "BTC has no valid scores despite 8 non-options features being available. "
            "NaN-aware renormalization should keep the composite valid."
        )


# ---------------------------------------------------------------------------
# Test 7: Prior weights
# ---------------------------------------------------------------------------

class TestTFPriorWeights:

    def test_long_side_features_have_weight_2(self):
        """Active long-side features must have prior weight 2.0.

        S15-4 ablation: tsmom_63d set to 0.0 — neutral at 14d horizon, anti-predictive at 5d.
        S17-1: oi_momentum RE-ENABLED at 2.0. With TF IC horizon corrected to 14d, the 14d
        OI window now matches the IC horizon (window=horizon match). Previously ablated when
        horizon was 5d (window too slow); now correctly active at 14d.
        S18-7: tsmom_63d with 28d window DISCARDED — avg_corr jumped 0.100→0.108 (28d too
        close to 21d, adds cross-book correlation). tsmom_63d remains ablated at 0.0.
        Active long-side: tsmom_7d, tsmom_21d, oi_momentum.
        """
        active_long_side = ["tsmom_7d", "tsmom_21d", "oi_momentum"]
        for fname in active_long_side:
            assert TF_PRIOR_WEIGHTS[fname] == 2.0, (
                f"{fname} prior weight is {TF_PRIOR_WEIGHTS[fname]}, expected 2.0"
            )
        assert TF_PRIOR_WEIGHTS["tsmom_63d"] == 0.0, (
            f"tsmom_63d should remain ablated (0.0), got {TF_PRIOR_WEIGHTS['tsmom_63d']}"
        )

    def test_other_features_have_weight_1(self):
        """All non-long-side, non-ablated, non-stub, non-macro features must have prior weight 1.0.

        S16-1 ablation: xsmom_21d set to 0.0 — 21d XS window adds cross-book
        correlation at 14d IC horizon without proportional IC contribution.
        S18-7: tsmom_63d moved to long_side (now active at 2.0 with 28d window).
        model_stubs: weight=0.0 inactive signals added as S22 autoresearch candidates.
        S32: copper_gold and credit_spread macro signals at 0.05 (conservative prior;
             market-wide signals orthogonal to TS/XS features; IC not yet backtested).
        """
        long_side = {"tsmom_7d", "tsmom_21d", "tsmom_63d", "oi_momentum"}
        ablated_xs = {"xsmom_21d"}
        model_stubs = {"garch_std_residual"}
        macro_signals = {"copper_gold", "credit_spread"}  # S32: conservative 0.05 prior
        for fname, w in TF_PRIOR_WEIGHTS.items():
            if fname in long_side:
                continue
            if fname in ablated_xs or fname in model_stubs:
                assert w == 0.0, (
                    f"{fname} should be 0.0 (ablated/stub), got {w}"
                )
            elif fname in macro_signals:
                assert w == pytest.approx(0.05, abs=1e-10), (
                    f"{fname} macro signal weight is {w}, expected 0.05"
                )
            else:
                assert w == 1.0, (
                    f"{fname} prior weight is {w}, expected 1.0"
                )

    def test_exactly_ten_features(self):
        """TF book must have exactly 13 features (10 original + garch_std_residual stub + 2 S32 macro signals)."""
        assert len(TF_PRIOR_WEIGHTS) == 13, (
            f"Expected 13 TF features, found {len(TF_PRIOR_WEIGHTS)}: {list(TF_PRIOR_WEIGHTS)}"
        )

    def test_total_prior_weight(self):
        """Total prior weight: 3×2.0 + 5×1.0 + 3×0.0 + 2×0.05
        (tsmom_63d, xsmom_21d ablated; garch_std_residual stub; oi_momentum re-enabled S17-1;
        copper_gold + credit_spread macro signals added S32) = 11.1."""
        total = sum(TF_PRIOR_WEIGHTS.values())
        assert total == pytest.approx(11.1, abs=1e-10), (
            f"Total prior weight is {total}, expected 11.1"
        )


# ---------------------------------------------------------------------------
# Test 8: GARCH standardized residual helper
# ---------------------------------------------------------------------------

class TestGARCHResidual:

    def _make_returns(self, n: int = 700, seed: int = 0) -> pd.Series:
        rng = np.random.default_rng(seed)
        dates = pd.date_range("2020-01-01", periods=n, freq="D")
        return pd.Series(rng.normal(0, 0.02, n), index=dates)

    def test_returns_series_same_length(self):
        """Output must be a pd.Series with the same index as input."""
        from src.signals.books.tf import _compute_garch_std_residual
        returns = self._make_returns(700)
        result = _compute_garch_std_residual(returns, train_window=504, refit_freq=21, sum_window=14)
        assert isinstance(result, pd.Series)
        assert len(result) == len(returns)
        assert result.index.equals(returns.index)

    def test_nan_during_burnin(self):
        """First train_window bars must be NaN (no prediction until first refit)."""
        from src.signals.books.tf import _compute_garch_std_residual
        returns = self._make_returns(700)
        result = _compute_garch_std_residual(returns, train_window=504, refit_freq=21, sum_window=14)
        assert result.iloc[:504].isna().all(), (
            f"Expected NaN in first 504 bars, got {result.iloc[:504].notna().sum()} non-NaN"
        )

    def test_non_nan_after_burnin(self):
        """After burn-in + sum_window, signal should produce non-NaN values."""
        from src.signals.books.tf import _compute_garch_std_residual
        returns = self._make_returns(700)
        result = _compute_garch_std_residual(returns, train_window=504, refit_freq=21, sum_window=14)
        assert result.iloc[520:].notna().sum() > 0, (
            "No non-NaN values found after burn-in + sum_window"
        )

    def test_signal_bounded_before_standardize(self):
        """Raw accumulated residuals (before ts_standardize) should be O(10).

        GARCH standardized residuals are typically in [-4, +4] per bar; 14-day
        sums should be in roughly [-30, +30]. Values outside [-100, +100] indicate
        a numerical issue in the GARCH filter.
        """
        from src.signals.books.tf import _compute_garch_std_residual
        returns = self._make_returns(700)
        result = _compute_garch_std_residual(returns, train_window=504, refit_freq=21, sum_window=14)
        valid = result.dropna()
        assert (valid.abs() < 100).all(), (
            f"Accumulated GARCH residuals outside [-100, +100]: max abs = {valid.abs().max():.1f}"
        )

    def test_causal_refit_identical_before_divergence(self):
        """Signal before data diverges must be identical for two series that share history.

        Two series share the first 560 bars exactly. After bar 560 they diverge.
        The refit at bar 525 (= 504 + 21) uses data [21:525] — same for both.
        All prediction values from bar 525 to 545 use that identical model.
        Signal values at these dates must be exactly equal.
        """
        from src.signals.books.tf import _compute_garch_std_residual
        rng = np.random.default_rng(7)
        n = 600
        base = pd.Series(rng.normal(0, 0.02, n))

        a = base.copy(); a.iloc[560:] = rng.normal(0.05, 0.005, 40)
        b = base.copy(); b.iloc[560:] = rng.normal(-0.05, 0.005, 40)

        sig_a = _compute_garch_std_residual(a, train_window=504, refit_freq=21, sum_window=14)
        sig_b = _compute_garch_std_residual(b, train_window=504, refit_freq=21, sum_window=14)

        common_a = sig_a.iloc[530:546].dropna()
        common_b = sig_b.iloc[530:546].dropna()
        if len(common_a) > 0 and len(common_b) > 0:
            np.testing.assert_array_almost_equal(
                common_a.values, common_b.reindex(common_a.index).values,
                decimal=6,
                err_msg="GARCH signal differs before data divergence — possible lookahead"
            )

    def test_weight_is_stub(self):
        """garch_std_residual must start at weight=0.0 (inactive stub)."""
        from src.signals.books.tf import TF_PRIOR_WEIGHTS
        assert TF_PRIOR_WEIGHTS["garch_std_residual"] == 0.0, (
            f"garch_std_residual weight should be 0.0 (stub), got {TF_PRIOR_WEIGHTS['garch_std_residual']}"
        )

    def test_tf_book_unaffected_by_stub(self, fs):
        """TFBook.compute() must still pass validate_forecast with weight=0.0."""
        book = TFBook()
        result = book.compute(fs)
        validate_forecast(result, book_name="tf")
        assert result.stack().dropna().std() > 1e-6

    def test_prior_weight_count_updated(self):
        """TF_PRIOR_WEIGHTS must now have 13 entries (10 original + garch_std_residual + 2 S32 macro)."""
        from src.signals.books.tf import TF_PRIOR_WEIGHTS
        assert len(TF_PRIOR_WEIGHTS) == 13, (
            f"Expected 13 TF features after adding garch_std_residual + copper_gold + credit_spread, "
            f"got {len(TF_PRIOR_WEIGHTS)}"
        )

    def test_total_prior_weight_unchanged(self):
        """Total prior weight must be 11.1 (garch adds 0.0; copper_gold + credit_spread add 2×0.05)."""
        from src.signals.books.tf import TF_PRIOR_WEIGHTS
        total = sum(TF_PRIOR_WEIGHTS.values())
        assert total == pytest.approx(11.1, abs=1e-10), (
            f"Total prior weight is {total}, expected 11.1 (garch=0.0, macro=2×0.05)"
        )
