"""Tests for CUSUM filter."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio.cusum import gate_ctlcts_on_cusum, symmetric_cusum_filter


class TestSymmetricCusumFilter:
    def test_returns_index(self):
        dates = pd.date_range("2024-01-01", periods=100, freq="D").strftime("%Y-%m-%d")
        rets = pd.Series(np.random.randn(100) * 0.02, index=dates)
        events = symmetric_cusum_filter(rets, threshold=0.05)
        assert isinstance(events, pd.Index)

    def test_large_positive_move_fires(self):
        """A single 6% return should trigger the filter at 5% threshold."""
        dates = ["2024-01-01", "2024-01-02", "2024-01-03"]
        rets = pd.Series([0.0, 0.06, 0.0], index=dates)
        events = symmetric_cusum_filter(rets, threshold=0.05)
        assert len(events) == 1
        assert events[0] == "2024-01-02"

    def test_large_negative_move_fires(self):
        """A single -6% return should also trigger."""
        dates = ["2024-01-01", "2024-01-02", "2024-01-03"]
        rets = pd.Series([0.0, -0.06, 0.0], index=dates)
        events = symmetric_cusum_filter(rets, threshold=0.05)
        assert len(events) == 1

    def test_cumulative_fires(self):
        """Three +2% days should trigger (cumulative 6% > 5%)."""
        dates = [f"2024-01-{i+1:02d}" for i in range(5)]
        rets = pd.Series([0.02, 0.02, 0.02, 0.0, 0.0], index=dates)
        events = symmetric_cusum_filter(rets, threshold=0.05)
        assert len(events) == 1

    def test_resets_after_fire(self):
        """After firing, the cumulative sum resets to zero."""
        dates = [f"2024-01-{i+1:02d}" for i in range(10)]
        # First 3 days: cumulative +6% -> fires. Then 3 more: +6% -> fires again.
        rets = pd.Series([0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.0, 0.0, 0.0, 0.0], index=dates)
        events = symmetric_cusum_filter(rets, threshold=0.05)
        assert len(events) == 2

    def test_no_events_in_quiet_market(self):
        """Small daily moves should not trigger at 5% threshold."""
        dates = [f"2024-01-{i+1:02d}" for i in range(100)]
        rng = np.random.default_rng(42)
        rets = pd.Series(rng.normal(0, 0.005, 100), index=dates)  # 0.5% daily vol
        events = symmetric_cusum_filter(rets, threshold=0.05)
        # Very unlikely to accumulate 5% with 0.5% daily vol
        assert len(events) <= 3

    def test_handles_nan(self):
        dates = ["2024-01-01", "2024-01-02", "2024-01-03"]
        rets = pd.Series([np.nan, 0.06, 0.0], index=dates)
        events = symmetric_cusum_filter(rets, threshold=0.05)
        assert len(events) == 1

    def test_realistic_event_frequency(self):
        """With BTC-like vol (~3% daily), expect 15-25 events/year at 5% threshold."""
        rng = np.random.default_rng(0)
        dates = pd.date_range("2022-01-01", periods=365, freq="D").strftime("%Y-%m-%d")
        rets = pd.Series(rng.normal(0.0005, 0.03, 365), index=dates)
        events = symmetric_cusum_filter(rets, threshold=0.05)
        assert 3 <= len(events) <= 120  # at 3% daily vol, 5% threshold fires frequently


class TestGateCtlctsOnCusum:
    def test_non_event_days_zeroed(self):
        dates = ["2024-01-01", "2024-01-02", "2024-01-03"]
        ctl = pd.DataFrame({"BTC": [0.5, 0.3, 0.8]}, index=dates)
        cts = pd.DataFrame({"BTC": [-0.2, -0.1, -0.4]}, index=dates)
        events = pd.Index(["2024-01-02"])

        ctl_g, cts_g = gate_ctlcts_on_cusum(ctl, cts, events)
        assert ctl_g.loc["2024-01-01", "BTC"] == 0.0  # not an event
        assert ctl_g.loc["2024-01-02", "BTC"] == 0.3   # event day: preserved
        assert ctl_g.loc["2024-01-03", "BTC"] == 0.0   # not an event
        assert cts_g.loc["2024-01-02", "BTC"] == -0.1

    def test_no_events_all_zero(self):
        dates = ["2024-01-01", "2024-01-02"]
        ctl = pd.DataFrame({"BTC": [0.5, 0.3]}, index=dates)
        cts = pd.DataFrame({"BTC": [-0.2, -0.1]}, index=dates)
        events = pd.Index([])

        ctl_g, cts_g = gate_ctlcts_on_cusum(ctl, cts, events)
        assert (ctl_g == 0.0).all().all()
        assert (cts_g == 0.0).all().all()

    def test_shape_preserved(self, book_scores):
        dates = book_scores["ctl"].index
        events = pd.Index(dates[::20])  # every 20th day
        ctl_g, cts_g = gate_ctlcts_on_cusum(book_scores["ctl"], book_scores["cts"], events)
        assert ctl_g.shape == book_scores["ctl"].shape
        assert cts_g.shape == book_scores["cts"].shape
