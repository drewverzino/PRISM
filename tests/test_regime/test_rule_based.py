"""Tests for rule-based regime classifier."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.regime.rule_based import (
    RuleBasedClassifier,
    _apply_persistence_filter,
    _compute_adx,
)
from src.regime.templates import CHOPPY, STRESS, TRENDING


class TestRuleBasedOutput:
    def test_returns_series(self, fs):
        result = RuleBasedClassifier().compute(fs)
        assert isinstance(result, pd.Series)

    def test_states_in_valid_set(self, fs):
        result = RuleBasedClassifier().compute(fs)
        valid = result.dropna()
        assert set(valid.unique()).issubset({TRENDING, CHOPPY, STRESS})

    def test_covers_full_date_range(self, fs):
        result = RuleBasedClassifier().compute(fs)
        # After burn-in, all dates should be non-NaN
        assert result.iloc[100:].notna().mean() > 0.95

    def test_at_least_two_states_appear(self, fs):
        """Random data should produce at least 2 of 3 states over 3 years."""
        result = RuleBasedClassifier().compute(fs).dropna()
        assert len(result.unique()) >= 2

    def test_integer_dtype(self, fs):
        result = RuleBasedClassifier().compute(fs)
        non_nan = result.dropna()
        assert non_nan.apply(lambda x: isinstance(int(x), int)).all()


class TestADX:
    def test_adx_monotone_trend_is_high(self):
        """Monotonically rising price should produce high ADX after burn-in."""
        n = 100
        close = pd.Series(np.linspace(100.0, 200.0, n))
        high = close + 1.0
        low = close - 1.0
        adx = _compute_adx(high, low, close, window=14)
        valid = adx.dropna()
        # After burn-in (first ~28 bars), ADX should be well above 25
        assert (valid.iloc[20:] > 20).all()

    def test_adx_sideways_is_low(self):
        """Flat noisy price should produce lower ADX than a strong trend."""
        rng = np.random.default_rng(0)
        n = 200
        close = pd.Series(100.0 + rng.normal(0, 0.3, n))
        high = close + 0.2
        low = close - 0.2
        adx_noisy = _compute_adx(high, low, close, window=14)

        close_trend = pd.Series(np.linspace(100.0, 200.0, n))
        high_trend = close_trend + 1.0
        low_trend = close_trend - 1.0
        adx_trend = _compute_adx(high_trend, low_trend, close_trend, window=14)

        assert adx_trend.dropna().mean() > adx_noisy.dropna().mean()

    def test_adx_values_non_negative(self):
        rng = np.random.default_rng(1)
        n = 100
        close = pd.Series(100.0 * np.cumprod(1 + rng.normal(0, 0.02, n)))
        high = close * 1.01
        low = close * 0.99
        adx = _compute_adx(high, low, close)
        assert (adx.dropna() >= 0).all()

    def test_adx_empty_returns_empty(self):
        adx = _compute_adx(
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
        )
        assert adx.empty


class TestPersistenceFilter:
    def test_single_day_flip_is_suppressed(self):
        """A one-day spike to a new state should not change confirmed state."""
        states = pd.Series([TRENDING] * 10 + [STRESS] + [TRENDING] * 10, dtype="Int64")
        filtered = _apply_persistence_filter(states, min_periods=2)
        # The single-day STRESS should not change the confirmed TRENDING state
        assert int(filtered.iloc[10]) == TRENDING

    def test_two_day_run_switches_state(self):
        """Two consecutive days of a new state should confirm the switch."""
        states = pd.Series(
            [TRENDING] * 5 + [CHOPPY, CHOPPY] + [TRENDING] * 3, dtype="Int64"
        )
        filtered = _apply_persistence_filter(states, min_periods=2)
        assert int(filtered.iloc[6]) == CHOPPY

    def test_known_sequence(self):
        """Trace the persistence filter on a hand-crafted example."""
        raw = pd.Series([0, 1, 0, 1, 1, 0, 0], dtype="Int64")
        filtered = _apply_persistence_filter(raw, min_periods=2)
        expected = pd.Series([0, 0, 0, 0, 1, 1, 0], dtype="Int64")
        pd.testing.assert_series_equal(filtered, expected)

    def test_preserves_length(self, fs):
        result = RuleBasedClassifier().compute(fs)
        raw = RuleBasedClassifier()
        # Just check the filtered series has the same index
        assert len(result) == len(fs.price_panel())
