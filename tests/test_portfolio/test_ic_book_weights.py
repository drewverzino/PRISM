"""Tests for rolling IC-proportional book weight allocation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio.ic_book_weights import (
    compute_rolling_book_ic,
    apply_rolling_ic_weights,
    _EQUAL_WEIGHT,
    BOOKS,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

N = 300
SYMBOLS = ["BTC", "ETH", "SOL"]
START = "2022-01-01"


@pytest.fixture
def close_panel():
    dates = pd.date_range(START, periods=N, freq="D").strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(0)
    data = {sym: 1000.0 * np.cumprod(1 + rng.normal(0, 0.02, N)) for sym in SYMBOLS}
    return pd.DataFrame(data, index=dates)


@pytest.fixture
def book_scores(close_panel):
    """Synthetic book scores with a moderate positive trend in TFL, mixed others."""
    rng = np.random.default_rng(42)
    dates = close_panel.index.tolist()
    scores = {}
    for book in BOOKS:
        data = rng.uniform(-0.4, 0.4, (N, len(SYMBOLS)))
        scores[book] = pd.DataFrame(data, index=dates, columns=SYMBOLS)
    return scores


@pytest.fixture
def regime_weights():
    """Synthetic regime_weights as blender output (columns include exposure_scalar)."""
    dates = pd.date_range(START, periods=N, freq="D").strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(7)
    raw = rng.dirichlet([2, 1, 2, 1], size=N)
    df = pd.DataFrame(raw, index=dates, columns=BOOKS)
    df["exposure_scalar"] = rng.uniform(0.5, 1.0, N)
    return df


# ---------------------------------------------------------------------------
# compute_rolling_book_ic
# ---------------------------------------------------------------------------

class TestComputeRollingBookIC:
    def test_returns_dataframe(self, book_scores, close_panel):
        result = compute_rolling_book_ic(book_scores, close_panel)
        assert isinstance(result, pd.DataFrame)

    def test_columns_are_books(self, book_scores, close_panel):
        result = compute_rolling_book_ic(book_scores, close_panel)
        assert list(result.columns) == BOOKS

    def test_index_matches_book_scores(self, book_scores, close_panel):
        result = compute_rolling_book_ic(book_scores, close_panel)
        ref_idx = next(iter(book_scores.values())).index
        assert list(result.index) == list(ref_idx)

    def test_warmup_rows_are_nan(self, book_scores, close_panel):
        result = compute_rolling_book_ic(book_scores, close_panel)
        # First 63+7+30 = 100 rows should be NaN
        assert result.iloc[:100].isna().all().all()

    def test_post_warmup_values_finite(self, book_scores, close_panel):
        result = compute_rolling_book_ic(book_scores, close_panel)
        post_warmup = result.iloc[100:]
        non_nan = post_warmup.dropna()
        assert len(non_nan) > 0
        assert np.isfinite(non_nan.values).all()

    def test_ic_in_valid_range(self, book_scores, close_panel):
        """Spearman IC is bounded [-1, +1]."""
        result = compute_rolling_book_ic(book_scores, close_panel)
        valid = result.dropna()
        assert (valid.values >= -1.0).all()
        assert (valid.values <= 1.0).all()

    def test_step_function_between_refits(self, book_scores, close_panel):
        """IC is constant between 21-day refit periods (step function)."""
        result = compute_rolling_book_ic(book_scores, close_panel)
        # Find first non-NaN refit point (~row 100)
        first_valid = result["tfl"].first_valid_index()
        if first_valid is None:
            pytest.skip("No valid IC in this window")
        idx = result.index.get_loc(first_valid)
        # Check constant for up to 20 rows after the refit
        end = min(idx + 20, len(result) - 1)
        vals = result["tfl"].iloc[idx:end].dropna()
        if len(vals) > 1:
            assert vals.nunique() == 1, "IC should be constant between refits"

    def test_no_lookahead_in_ic(self, book_scores, close_panel):
        """Verify IC at refit t uses only data up to t-7 for signals."""
        # This is a structural test: run two IC computations, one with future
        # close prices set to NaN after a cutoff. IC should be identical up
        # to the cutoff point since future data is not used.
        cutoff = 200
        dates = close_panel.index.tolist()
        close_truncated = close_panel.copy()
        close_truncated.iloc[cutoff:] = np.nan

        result_full = compute_rolling_book_ic(book_scores, close_panel)
        result_truncated = compute_rolling_book_ic(book_scores, close_truncated)

        # IC values before cutoff - 7 (horizon) should be identical
        safe_end = cutoff - 7 - 21  # leave a refit interval buffer
        if safe_end > 100:
            for b in BOOKS:
                full_vals = result_full[b].iloc[:safe_end].dropna()
                trunc_vals = result_truncated[b].iloc[:safe_end].dropna()
                if len(full_vals) > 0 and len(trunc_vals) > 0:
                    common = full_vals.index.intersection(trunc_vals.index)
                    np.testing.assert_allclose(
                        full_vals.loc[common].values,
                        trunc_vals.loc[common].values,
                        rtol=1e-6,
                        err_msg=f"Book {b}: IC differs before cutoff — lookahead suspected",
                    )


# ---------------------------------------------------------------------------
# apply_rolling_ic_weights
# ---------------------------------------------------------------------------

class TestApplyRollingICWeights:
    def test_returns_dataframe(self, regime_weights, book_scores, close_panel):
        book_ic = compute_rolling_book_ic(book_scores, close_panel)
        result = apply_rolling_ic_weights(regime_weights, book_ic)
        assert isinstance(result, pd.DataFrame)

    def test_same_shape_as_regime_weights(self, regime_weights, book_scores, close_panel):
        book_ic = compute_rolling_book_ic(book_scores, close_panel)
        result = apply_rolling_ic_weights(regime_weights, book_ic)
        assert result.shape == regime_weights.shape

    def test_exposure_scalar_preserved(self, regime_weights, book_scores, close_panel):
        """exposure_scalar must be unchanged — regime still controls risk magnitude."""
        book_ic = compute_rolling_book_ic(book_scores, close_panel)
        result = apply_rolling_ic_weights(regime_weights, book_ic)
        pd.testing.assert_series_equal(
            result["exposure_scalar"],
            regime_weights["exposure_scalar"],
        )

    def test_book_weights_sum_to_one(self, regime_weights, book_scores, close_panel):
        """Book weights must sum to 1.0 per row."""
        book_ic = compute_rolling_book_ic(book_scores, close_panel)
        result = apply_rolling_ic_weights(regime_weights, book_ic)
        row_sums = result[BOOKS].sum(axis=1)
        np.testing.assert_allclose(row_sums.values, 1.0, atol=1e-9)

    def test_minimum_floor_applied(self, regime_weights, book_scores, close_panel):
        """Every book must have weight >= min_weight (default 0.05)."""
        book_ic = compute_rolling_book_ic(book_scores, close_panel)
        result = apply_rolling_ic_weights(regime_weights, book_ic, min_weight=0.05)
        assert (result[BOOKS].values >= 0.05 - 1e-9).all()

    def test_warmup_gives_equal_weights(self, regime_weights, book_scores, close_panel):
        """During warmup (NaN IC), all books should receive equal weight."""
        book_ic = compute_rolling_book_ic(book_scores, close_panel)
        result = apply_rolling_ic_weights(regime_weights, book_ic)

        warmup_mask = book_ic[BOOKS].isna().any(axis=1)
        warmup_result = result.loc[warmup_mask, BOOKS]
        if len(warmup_result) > 0:
            np.testing.assert_allclose(
                warmup_result.values,
                _EQUAL_WEIGHT,
                atol=1e-9,
            )

    def test_all_zero_ic_gives_equal_weights(self, regime_weights):
        """When all books have IC = 0, fall back to equal weights."""
        dates = regime_weights.index.tolist()
        zero_ic = pd.DataFrame(0.0, index=dates, columns=BOOKS)
        result = apply_rolling_ic_weights(regime_weights, zero_ic, min_weight=0.0)
        np.testing.assert_allclose(
            result[BOOKS].values,
            _EQUAL_WEIGHT,
            atol=1e-9,
        )

    def test_negative_ic_clipped_to_zero(self, regime_weights):
        """Negative IC books should be treated as zero IC (floor weight only)."""
        dates = regime_weights.index.tolist()
        # CTS very negative, others moderate positive
        ic_data = {
            "tfl": [0.10] * len(dates),
            "tfs": [0.05] * len(dates),
            "ctl": [0.08] * len(dates),
            "cts": [-0.20] * len(dates),  # negative IC
        }
        neg_ic = pd.DataFrame(ic_data, index=dates)
        result = apply_rolling_ic_weights(regime_weights, neg_ic, min_weight=0.05)
        # CTS should only have the floor weight (0.05), not more
        # (since negative IC is clipped to 0 before proportional allocation)
        cts_weights = result["cts"].values
        # After floor (0.05) and renorm with 3 positive books, CTS ≤ any positive book
        tfl_weights = result["tfl"].values
        assert (cts_weights <= tfl_weights + 1e-9).all(), (
            "CTS (negative IC) should not exceed TFL (positive IC) after floor"
        )

    def test_shrinkage_toward_equal(self, regime_weights):
        """With shrinkage=1.0, all weights should equal 1/K regardless of IC."""
        dates = regime_weights.index.tolist()
        ic_data = {"tfl": [0.5] * len(dates), "tfs": [0.1] * len(dates),
                   "ctl": [0.3] * len(dates), "cts": [0.2] * len(dates)}
        ic_df = pd.DataFrame(ic_data, index=dates)
        result = apply_rolling_ic_weights(regime_weights, ic_df, shrinkage=1.0)
        np.testing.assert_allclose(
            result[BOOKS].values,
            _EQUAL_WEIGHT,
            atol=1e-9,
        )

    def test_shrinkage_zero_is_pure_ic_proportional(self, regime_weights):
        """With shrinkage=0 and min_weight=0, weights should be pure IC-proportional."""
        dates = regime_weights.index.tolist()
        ic_data = {"tfl": [0.40] * len(dates), "tfs": [0.10] * len(dates),
                   "ctl": [0.30] * len(dates), "cts": [0.20] * len(dates)}
        ic_df = pd.DataFrame(ic_data, index=dates)
        result = apply_rolling_ic_weights(regime_weights, ic_df, shrinkage=0.0, min_weight=0.0)
        # Expected: proportional to [0.40, 0.10, 0.30, 0.20] → [0.40, 0.10, 0.30, 0.20]
        np.testing.assert_allclose(result["tfl"].values, 0.40, atol=1e-9)
        np.testing.assert_allclose(result["tfs"].values, 0.10, atol=1e-9)
        np.testing.assert_allclose(result["ctl"].values, 0.30, atol=1e-9)
        np.testing.assert_allclose(result["cts"].values, 0.20, atol=1e-9)

    def test_columns_unchanged_order(self, regime_weights, book_scores, close_panel):
        book_ic = compute_rolling_book_ic(book_scores, close_panel)
        result = apply_rolling_ic_weights(regime_weights, book_ic)
        assert list(result.columns) == list(regime_weights.columns)

    def test_result_index_unchanged(self, regime_weights, book_scores, close_panel):
        book_ic = compute_rolling_book_ic(book_scores, close_panel)
        result = apply_rolling_ic_weights(regime_weights, book_ic)
        assert list(result.index) == list(regime_weights.index)

    def test_does_not_mutate_regime_weights(self, regime_weights, book_scores, close_panel):
        """apply_rolling_ic_weights must not modify the input DataFrame."""
        original = regime_weights.copy()
        book_ic = compute_rolling_book_ic(book_scores, close_panel)
        apply_rolling_ic_weights(regime_weights, book_ic)
        pd.testing.assert_frame_equal(regime_weights, original)
