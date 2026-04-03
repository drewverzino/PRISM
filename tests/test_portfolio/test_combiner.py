"""Tests for portfolio combiner (net forecast)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio.combiner import compute_net_forecast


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

    def test_weighted_sum_correctness(self):
        """Hand-verify on a 1-row, 2-asset example."""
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

        result = compute_net_forecast(books, weights)
        # A = 0.55*0.5 + 0.20*(-0.3) + 0.15*0.1 + 0.10*(-0.2)
        #   = 0.275 - 0.060 + 0.015 - 0.020 = 0.210
        assert abs(result["A"].iloc[0] - 0.210) < 1e-9
        # B = 0.55*0.2 + 0.20*0.0 + 0.15*0.4 + 0.10*0.0
        #   = 0.110 + 0.060 = 0.170
        assert abs(result["B"].iloc[0] - 0.170) < 1e-9

    def test_nan_book_scores_treated_as_zero(self):
        """NaN in a book score should not propagate to the net forecast."""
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
        result = compute_net_forecast(books, weights)
        assert not result["A"].isna().any()

    def test_all_zero_books_gives_zero_forecast(self):
        idx = ["2024-01-01"]
        books = {b: pd.DataFrame({"A": [0.0]}, index=idx) for b in ["tfl", "tfs", "ctl", "cts"]}
        weights = pd.DataFrame({
            "tfl": [0.55], "tfs": [0.20], "ctl": [0.15], "cts": [0.10],
            "exposure_scalar": [1.0],
        }, index=idx)
        result = compute_net_forecast(books, weights)
        assert result["A"].iloc[0] == 0.0

    def test_exposure_scalar_not_applied(self):
        """Combiner should NOT apply exposure_scalar — that's the constructor's job."""
        idx = ["2024-01-01"]
        books = {b: pd.DataFrame({"A": [1.0]}, index=idx) for b in ["tfl", "tfs", "ctl", "cts"]}
        weights = pd.DataFrame({
            "tfl": [0.25], "tfs": [0.25], "ctl": [0.25], "cts": [0.25],
            "exposure_scalar": [0.5],  # should be ignored
        }, index=idx)
        result = compute_net_forecast(books, weights)
        # Should be 0.25*1 + 0.25*1 + 0.25*1 + 0.25*1 = 1.0, NOT 0.5
        assert abs(result["A"].iloc[0] - 1.0) < 1e-9
