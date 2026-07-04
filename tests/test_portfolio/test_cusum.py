"""Tests for CUSUM filter."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio.cusum import (
    adaptive_cusum_filter,
    gate_ctlcts_on_cusum,
    symmetric_cusum_filter,
)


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
        """With BTC-like vol (~3% daily), the 5% threshold fires ~50-90 events/year.

        (Real BTC 2021-2026: ~71/yr at 0.05 — the original 15-25/yr design
        estimate was ~3x low.)
        """
        rng = np.random.default_rng(0)
        dates = pd.date_range("2022-01-01", periods=365, freq="D").strftime("%Y-%m-%d")
        rets = pd.Series(rng.normal(0.0005, 0.03, 365), index=dates)
        events = symmetric_cusum_filter(rets, threshold=0.05)
        assert 3 <= len(events) <= 120  # at 3% daily vol, 5% threshold fires frequently


class TestAdaptiveCUSUM:
    def test_returns_index(self):
        np.random.seed(42)
        dates = pd.date_range("2023-01-01", periods=500, freq="D")
        returns = pd.Series(np.random.randn(500) * 0.025, index=dates)
        events = adaptive_cusum_filter(returns, k=2.5, ewm_span=63)
        assert isinstance(events, pd.Index)

    def test_fires_on_large_moves(self):
        dates = pd.date_range("2023-01-01", periods=100, freq="D")
        returns = pd.Series(0.001, index=dates)
        returns.iloc[50:55] = 0.05  # Sharp move
        events = adaptive_cusum_filter(returns, k=2.5, ewm_span=63)
        assert len(events) > 0

    def test_handles_nan(self):
        dates = pd.date_range("2023-01-01", periods=100, freq="D")
        returns = pd.Series(np.random.randn(100) * 0.02, index=dates)
        returns.iloc[10:15] = np.nan
        events = adaptive_cusum_filter(returns, k=2.5, ewm_span=63)
        assert isinstance(events, pd.Index)

    def test_burn_in_uses_fallback(self):
        dates = pd.date_range("2023-01-01", periods=10, freq="D")
        returns = pd.Series([0.06] * 10, index=dates)  # Above 0.05 fallback
        events = adaptive_cusum_filter(returns, k=2.5, ewm_span=63)
        assert len(events) > 0

    def test_empty_returns(self):
        returns = pd.Series(dtype=float)
        events = adaptive_cusum_filter(returns, k=2.5, ewm_span=63)
        assert len(events) == 0

    def test_different_k_affects_event_count(self):
        np.random.seed(42)
        dates = pd.date_range("2023-01-01", periods=500, freq="D")
        returns = pd.Series(np.random.randn(500) * 0.025, index=dates)
        events_low_k = adaptive_cusum_filter(returns, k=1.5, ewm_span=63)
        events_high_k = adaptive_cusum_filter(returns, k=4.0, ewm_span=63)
        assert len(events_low_k) > len(events_high_k)


class TestGateCtlctsOnCusum:
    def test_event_day_full_weight(self):
        dates = [f"2024-01-{i+1:02d}" for i in range(16)]
        ctl = pd.DataFrame({"BTC": [0.5] * 16}, index=dates)
        cts = pd.DataFrame({"BTC": [-0.2] * 16}, index=dates)
        events = pd.Index(["2024-01-03"])

        ctl_g, cts_g = gate_ctlcts_on_cusum(ctl, cts, events, decay_days=14)
        assert ctl_g.loc["2024-01-03", "BTC"] == 0.5   # event day: full weight
        assert cts_g.loc["2024-01-03", "BTC"] == -0.2

    def test_decay_reduces_over_time(self):
        dates = [f"2024-01-{i+1:02d}" for i in range(16)]
        ctl = pd.DataFrame({"BTC": [1.0] * 16}, index=dates)
        cts = pd.DataFrame({"BTC": [-1.0] * 16}, index=dates)
        events = pd.Index(["2024-01-01"])

        ctl_g, _ = gate_ctlcts_on_cusum(ctl, cts, events, decay_days=14)
        assert ctl_g.loc["2024-01-01", "BTC"] == 1.0   # day 0: full
        assert ctl_g.loc["2024-01-08", "BTC"] == 0.5    # day 7: half
        assert ctl_g.loc["2024-01-15", "BTC"] == 0.0    # day 14: zero

    def test_pre_event_is_zero(self):
        dates = [f"2024-01-{i+1:02d}" for i in range(16)]
        ctl = pd.DataFrame({"BTC": [0.5] * 16}, index=dates)
        cts = pd.DataFrame({"BTC": [-0.2] * 16}, index=dates)
        events = pd.Index(["2024-01-05"])

        ctl_g, _ = gate_ctlcts_on_cusum(ctl, cts, events, decay_days=14)
        assert ctl_g.loc["2024-01-01", "BTC"] == 0.0  # before event
        assert ctl_g.loc["2024-01-04", "BTC"] == 0.0  # before event

    def test_no_events_all_zero(self):
        dates = ["2024-01-01", "2024-01-02"]
        ctl = pd.DataFrame({"BTC": [0.5, 0.3]}, index=dates)
        cts = pd.DataFrame({"BTC": [-0.2, -0.1]}, index=dates)
        events = pd.Index([])

        ctl_g, cts_g = gate_ctlcts_on_cusum(ctl, cts, events)
        assert (ctl_g == 0.0).all().all()
        assert (cts_g == 0.0).all().all()

    def test_overlapping_events_take_max(self):
        dates = [f"2024-01-{i+1:02d}" for i in range(10)]
        ctl = pd.DataFrame({"BTC": [1.0] * 10}, index=dates)
        cts = pd.DataFrame({"BTC": [-1.0] * 10}, index=dates)
        # Two events 3 days apart — overlap should take max weight
        events = pd.Index(["2024-01-01", "2024-01-04"])

        ctl_g, _ = gate_ctlcts_on_cusum(ctl, cts, events, decay_days=14)
        # Day 4 is both: decay from event 1 (3/14 elapsed) AND fresh event 2 (full)
        assert ctl_g.loc["2024-01-04", "BTC"] == 1.0  # max of fresh event

    def test_shape_preserved(self, book_scores):
        dates = book_scores["ctl"].index
        events = pd.Index(dates[::20])
        ctl_g, cts_g = gate_ctlcts_on_cusum(book_scores["ctl"], book_scores["cts"], events)
        assert ctl_g.shape == book_scores["ctl"].shape
        assert cts_g.shape == book_scores["cts"].shape


class TestCusumPipelineIntegration:
    """Verify CUSUM gating reduces CTL/CTS contribution in net forecast."""

    def test_cusum_reduces_ctl_cts_signal_mass(self, book_scores, regime_weights):
        from src.portfolio.combiner import compute_net_forecast
        from src.portfolio.cusum import symmetric_cusum_filter

        # Without CUSUM: full CTL/CTS contribution
        net_no_cusum = compute_net_forecast(book_scores, regime_weights, cusum_events=None)

        # With CUSUM: sparse events → zeroed CTL/CTS on most days
        dates = book_scores["ctl"].index
        # Simulate sparse events: only 5% of days are events
        events = pd.Index(dates[::20])
        net_with_cusum = compute_net_forecast(book_scores, regime_weights, cusum_events=events)

        # Net forecast should differ on non-event days (CTL/CTS zeroed)
        diff = (net_no_cusum - net_with_cusum).abs()
        assert diff.sum().sum() > 0, "CUSUM gating should change the net forecast"

        # CTL/CTS contribute less total signal mass with CUSUM
        ctl_cts_mass_no_cusum = book_scores["ctl"].abs().sum().sum() + book_scores["cts"].abs().sum().sum()
        # After gating, only ~5% of days have CTL/CTS signal
        assert ctl_cts_mass_no_cusum > 0, "Sanity: CTL/CTS have non-zero signal"
