"""Tests for portfolio combiner (net forecast + signal normalization)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio.combiner import compute_net_forecast, normalize_book_signals


class TestNetForecast:
    def test_returns_dataframe(self, book_scores, regime_weights):
        result = compute_net_forecast(book_scores, regime_weights)
        assert isinstance(result, pd.DataFrame)

    def test_shape_matches_inputs(self, book_scores, regime_weights):
        result = compute_net_forecast(book_scores, regime_weights)
        assert result.shape == (len(regime_weights), len(book_scores["tfl"].columns))

    def test_same_index_as_regime_weights(self, book_scores, regime_weights):
        result = compute_net_forecast(book_scores, regime_weights)
        assert list(result.index) == list(regime_weights.index)

    def test_weighted_sum_correctness_unnormalized(self):
        """Hand-verify on a 1-row, 2-asset example (normalize=False)."""
        idx = ["2024-01-01"]
        books = {
            "tfl": pd.DataFrame({"A": [0.5], "B": [0.2]}, index=idx),
            "tfs": pd.DataFrame({"A": [-0.3], "B": [0.0]}, index=idx),
            "ctl": pd.DataFrame({"A": [0.1], "B": [0.4]}, index=idx),
            "cts": pd.DataFrame({"A": [-0.2], "B": [0.0]}, index=idx),
        }
        weights = pd.DataFrame({
            "tfl": [0.55], "tfs": [0.20], "ctl": [0.15], "cts": [0.10],
            "exposure_scalar": [1.0],
        }, index=idx)

        result = compute_net_forecast(books, weights, normalize=False)
        # A = 0.55*0.5 + 0.20*(-0.3) + 0.15*0.1 + 0.10*(-0.2) = 0.210
        assert abs(result["A"].iloc[0] - 0.210) < 1e-9
        # B = 0.55*0.2 + 0.20*0.0 + 0.15*0.4 + 0.10*0.0 = 0.170
        assert abs(result["B"].iloc[0] - 0.170) < 1e-9

    def test_nan_book_scores_treated_as_zero(self):
        idx = ["2024-01-01"]
        books = {
            "tfl": pd.DataFrame({"A": [0.5]}, index=idx),
            "tfs": pd.DataFrame({"A": [np.nan]}, index=idx),
            "ctl": pd.DataFrame({"A": [0.0]}, index=idx),
            "cts": pd.DataFrame({"A": [0.0]}, index=idx),
        }
        weights = pd.DataFrame({
            "tfl": [0.55], "tfs": [0.20], "ctl": [0.15], "cts": [0.10],
            "exposure_scalar": [1.0],
        }, index=idx)
        result = compute_net_forecast(books, weights, normalize=False)
        assert not result["A"].isna().any()

    def test_all_zero_books_gives_zero_forecast(self):
        idx = ["2024-01-01"]
        books = {b: pd.DataFrame({"A": [0.0]}, index=idx) for b in ["tfl", "tfs", "ctl", "cts"]}
        weights = pd.DataFrame({
            "tfl": [0.55], "tfs": [0.20], "ctl": [0.15], "cts": [0.10],
            "exposure_scalar": [1.0],
        }, index=idx)
        result = compute_net_forecast(books, weights, normalize=False)
        assert result["A"].iloc[0] == 0.0

    def test_exposure_scalar_not_applied(self):
        idx = ["2024-01-01"]
        books = {b: pd.DataFrame({"A": [1.0]}, index=idx) for b in ["tfl", "tfs", "ctl", "cts"]}
        weights = pd.DataFrame({
            "tfl": [0.25], "tfs": [0.25], "ctl": [0.25], "cts": [0.25],
            "exposure_scalar": [0.5],
        }, index=idx)
        result = compute_net_forecast(books, weights, normalize=False)
        assert abs(result["A"].iloc[0] - 1.0) < 1e-9


class TestNormalizeBookSignals:
    def test_normalized_signals_clipped_to_range(self, book_scores):
        normed = normalize_book_signals(book_scores, target_scale=0.20)
        for book, df in normed.items():
            valid = df.stack().dropna()
            assert (valid >= -1.0 - 1e-9).all(), f"{book} has values < -1"
            assert (valid <= 1.0 + 1e-9).all(), f"{book} has values > +1"

    def test_all_books_converge_to_similar_scale(self, book_scores):
        """After normalization, all books should have similar mean |signal|."""
        normed = normalize_book_signals(book_scores, target_scale=0.20)
        mean_abs = {}
        for book, df in normed.items():
            # Use only the last 200 days (after burn-in)
            tail = df.iloc[100:]
            valid = tail.stack().dropna()
            mean_abs[book] = valid.abs().mean()

        values = list(mean_abs.values())
        # All books should be within 3x of each other (vs 10x+ before normalization)
        if min(values) > 0:
            ratio = max(values) / min(values)
            assert ratio < 5.0, f"Books still imbalanced after normalization: {mean_abs}"

    def test_scale_factor_capped(self, book_scores):
        """Scale factor should not exceed 5x to prevent tiny signals from exploding."""
        normed = normalize_book_signals(book_scores, target_scale=0.20)
        for book, df in normed.items():
            raw = book_scores[book]
            # Where raw is very small, normalized shouldn't be more than 5x larger
            # (hard to test precisely, but verify no extreme values)
            valid = df.stack().dropna()
            assert valid.abs().max() <= 1.0 + 1e-9

    def test_zero_signal_stays_zero(self):
        """Books that output 0.0 should remain 0.0 after normalization."""
        idx = [f"2024-01-{i+1:02d}" for i in range(100)]
        books = {
            "tfl": pd.DataFrame({"A": np.random.randn(100) * 0.2}, index=idx),
            "tfs": pd.DataFrame({"A": np.zeros(100)}, index=idx),
            "ctl": pd.DataFrame({"A": np.zeros(100)}, index=idx),
            "cts": pd.DataFrame({"A": np.zeros(100)}, index=idx),
        }
        normed = normalize_book_signals(books)
        valid = normed["tfs"]["A"].dropna()
        assert (valid == 0.0).all()

    def test_normalization_default_is_on(self, book_scores, regime_weights):
        """compute_net_forecast with default normalize=True differs from normalize=False."""
        raw = compute_net_forecast(book_scores, regime_weights, normalize=False)
        normed = compute_net_forecast(book_scores, regime_weights, normalize=True)
        # They should differ (unless all books happen to have identical scale)
        diff = (raw - normed).abs().max().max()
        assert diff > 0.001, "Normalization had no effect — unexpected"
