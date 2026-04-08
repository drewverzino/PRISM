"""Tests for src/signals/adaptive_window.py."""

import numpy as np
import pandas as pd
import pytest

from src.signals.adaptive_window import WINDOW_BOUNDS, compute_adaptive_window


class TestAdaptiveWindow:
    def _make_returns(self, n=100, seed=42):
        rng = np.random.default_rng(seed)
        idx = pd.date_range("2023-01-01", periods=n, freq="D")
        return pd.Series(rng.normal(0, 0.01, n), index=idx)

    def test_output_is_series_same_index(self):
        returns = self._make_returns()
        result = compute_adaptive_window(returns, book="tf")
        assert isinstance(result, pd.Series)
        assert result.index.equals(returns.index)

    def test_output_within_bounds_tf(self):
        returns = self._make_returns(n=200)
        result = compute_adaptive_window(returns, book="tf")
        w_min, w_max = WINDOW_BOUNDS["tf"]
        valid = result.dropna()
        assert (valid >= w_min).all(), "Window below w_min"
        assert (valid <= w_max).all(), "Window above w_max"

    def test_output_within_bounds_ct(self):
        returns = self._make_returns(n=200)
        result = compute_adaptive_window(returns, book="ct")
        w_min, w_max = WINDOW_BOUNDS["ct"]
        valid = result.dropna()
        assert (valid >= w_min).all()
        assert (valid <= w_max).all()

    def test_output_within_bounds_fc(self):
        returns = self._make_returns(n=200)
        result = compute_adaptive_window(returns, book="fc")
        w_min, w_max = WINDOW_BOUNDS["fc"]
        valid = result.dropna()
        assert (valid >= w_min).all()
        assert (valid <= w_max).all()

    def test_nan_in_returns_preserved_as_nan(self):
        returns = self._make_returns(n=50)
        returns.iloc[10] = np.nan
        returns.iloc[25] = np.nan
        result = compute_adaptive_window(returns, book="tf")
        assert pd.isna(result.iloc[10])
        assert pd.isna(result.iloc[25])

    def test_window_near_w_min_after_changepoint(self):
        """After a large spike, MAP run-length resets to 0 or 1 -> W near W_min.

        After a changepoint, BOCPD's MAP run-length is 0 or 1 (the r=0 hypothesis
        becomes most probable). W_t = clip(w_min + r*, w_min, w_max), so W_t is
        w_min or w_min+1. We allow up to w_min+2 as a stable tolerance.
        """
        n = 50
        rng = np.random.default_rng(0)
        idx = pd.date_range("2023-01-01", periods=n + 1, freq="D")
        stable = rng.normal(0, 0.01, n).tolist()
        spike = [1.0]  # extreme changepoint
        returns = pd.Series(stable + spike, index=idx)

        result = compute_adaptive_window(returns, book="tf")
        w_min = WINDOW_BOUNDS["tf"][0]
        assert result.iloc[-1] <= w_min + 2

    def test_window_grows_in_stable_regime(self):
        """In a long stable period, MAP run-length grows -> W increases toward w_max."""
        n = 400
        rng = np.random.default_rng(5)
        idx = pd.date_range("2023-01-01", periods=n, freq="D")
        returns = pd.Series(rng.normal(0, 0.005, n), index=idx)

        result = compute_adaptive_window(returns, book="tf", hazard_lambda=1.0 / 1000)
        w_min = WINDOW_BOUNDS["tf"][0]
        # Late window should be larger than the initial window
        assert result.dropna().iloc[-1] > w_min

    def test_unknown_book_raises(self):
        returns = self._make_returns()
        with pytest.raises(ValueError, match="Unknown book"):
            compute_adaptive_window(returns, book="invalid")

    def test_all_nan_input_returns_all_nan(self):
        idx = pd.date_range("2023-01-01", periods=10, freq="D")
        returns = pd.Series(np.nan, index=idx)
        result = compute_adaptive_window(returns, book="tf")
        assert result.isna().all()
