"""Tests for conviction scorer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio.conviction import (
    compute_conviction,
    compute_vol_stability,
    fallback_conviction_scalar,
)
from src.portfolio.combiner import compute_net_forecast


class TestVolStability:
    def test_perfect_stability(self):
        """vol_30 == vol_90 → stability ≈ 1.0."""
        v30 = pd.Series([0.5, 0.3])
        v90 = pd.Series([0.5, 0.3])
        result = compute_vol_stability(v30, v90)
        assert (result > 0.99).all()

    def test_double_vol_gives_near_zero(self):
        """vol_30 == 2 × vol_90 → ratio≈2, stability ≈ 0."""
        v30 = pd.Series([1.0])
        v90 = pd.Series([0.5])
        result = compute_vol_stability(v30, v90)
        assert result.iloc[0] < 0.01

    def test_range_zero_to_one(self, fs):
        v30 = fs.parkinson_vol("BTC", 30)
        v90 = fs.parkinson_vol("BTC", 90)
        result = compute_vol_stability(v30, v90).dropna()
        assert (result >= 0).all() and (result <= 1).all()


class TestFallbackConvictionScalar:
    def test_zero_forecast_gives_zero(self):
        assert fallback_conviction_scalar(0.0, 1.0, 1.0) == 0.0

    def test_perfect_inputs_give_one(self):
        assert abs(fallback_conviction_scalar(1.0, 1.0, 1.0) - 1.0) < 1e-9

    def test_result_in_zero_one(self):
        for f in [0.0, 0.1, 0.5, 1.0, 2.0]:
            for a in [0.4, 0.7, 1.0]:
                for v in [0.0, 0.5, 1.0]:
                    c = fallback_conviction_scalar(f, a, v)
                    assert 0.0 <= c <= 1.0, f"c={c} for f={f}, a={a}, v={v}"

    def test_monotonic_in_forecast(self):
        """Higher forecast magnitude → higher conviction."""
        c1 = fallback_conviction_scalar(0.2, 0.7, 0.8)
        c2 = fallback_conviction_scalar(0.8, 0.7, 0.8)
        assert c2 > c1

    def test_negative_forecast_same_as_positive(self):
        """Conviction is based on abs(forecast)."""
        c1 = fallback_conviction_scalar(0.5, 0.7, 0.8)
        c2 = fallback_conviction_scalar(-0.5, 0.7, 0.8)
        assert abs(c1 - c2) < 1e-9


class TestComputeConviction:
    def test_returns_dataframe(self, book_scores, regime_weights, fs):
        net = compute_net_forecast(book_scores, regime_weights)
        result = compute_conviction(net, regime_weights, fs)
        assert isinstance(result, pd.DataFrame)

    def test_values_in_zero_one(self, book_scores, regime_weights, fs):
        net = compute_net_forecast(book_scores, regime_weights)
        result = compute_conviction(net, regime_weights, fs)
        valid = result.stack().dropna()
        assert (valid >= 0).all() and (valid <= 1.0 + 1e-9).all()

    def test_shape_matches_net_forecast(self, book_scores, regime_weights, fs):
        net = compute_net_forecast(book_scores, regime_weights)
        result = compute_conviction(net, regime_weights, fs)
        assert result.shape == net.shape
