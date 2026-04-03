"""Tests for risk management (drawdown scaling + circuit breakers)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio.risk import RiskManager, drawdown_scale_factor


class TestDrawdownScaleFactor:
    def test_no_drawdown_gives_one(self):
        assert drawdown_scale_factor(nav=100, hwm=100) == 1.0

    def test_new_high_gives_one(self):
        assert drawdown_scale_factor(nav=110, hwm=100) == 1.0

    def test_half_drawdown_gives_half(self):
        # -15% DD with -30% full exit → scale = 1 - 0.15/0.30 = 0.5
        scale = drawdown_scale_factor(nav=85, hwm=100, dd_full_exit=-0.30)
        assert abs(scale - 0.5) < 1e-9

    def test_full_drawdown_gives_zero(self):
        # -30% DD → scale = 0
        scale = drawdown_scale_factor(nav=70, hwm=100, dd_full_exit=-0.30)
        assert scale == 0.0

    def test_beyond_full_drawdown_clipped_to_zero(self):
        # -50% DD → still 0, not negative
        scale = drawdown_scale_factor(nav=50, hwm=100, dd_full_exit=-0.30)
        assert scale == 0.0

    def test_linearity(self):
        """Scale factor should decrease linearly with drawdown."""
        hwm = 100
        for pct_dd in [0, 5, 10, 15, 20, 25, 30]:
            nav = hwm * (1 - pct_dd / 100)
            expected = max(0, 1 - (pct_dd / 100) / 0.30)
            actual = drawdown_scale_factor(nav, hwm)
            assert abs(actual - expected) < 1e-9, f"DD={pct_dd}%: {actual} != {expected}"


class TestRiskManager:
    def _weights(self) -> pd.Series:
        return pd.Series({"BTC": 0.20, "ETH": 0.15, "SOL": 0.10})

    def test_no_risk_event_passes_through(self):
        rm = RiskManager(initial_nav=20000)
        result = rm.apply(self._weights(), nav=20000)
        # No drawdown, no vol spike → weights unchanged
        pd.testing.assert_series_equal(result, self._weights())

    def test_full_liquidation_below_threshold(self):
        rm = RiskManager(initial_nav=20000)
        result = rm.apply(self._weights(), nav=9000)  # < 0.50 × 20000
        assert (result == 0.0).all()

    def test_drawdown_scaling_reduces_weights(self):
        rm = RiskManager(initial_nav=20000)
        # First update at HWM
        rm.apply(self._weights(), nav=20000)
        # Now drawdown to -15%
        result = rm.apply(self._weights(), nav=17000)
        assert (result.abs() < self._weights().abs()).all()

    def test_hwm_only_increases(self):
        rm = RiskManager(initial_nav=20000)
        rm.apply(self._weights(), nav=22000)
        assert rm.hwm == 22000
        rm.apply(self._weights(), nav=21000)
        assert rm.hwm == 22000  # HWM should NOT decrease

    def test_vol_spike_halves_for_5_days(self):
        rm = RiskManager(initial_nav=20000)
        w = self._weights()
        # Trigger vol spike
        result = rm.apply(w, nav=20000, portfolio_vol_5d=0.60, portfolio_vol_60d=0.20)
        assert (result.abs() < w.abs() * 0.6).all()  # halved (with dd_scale ~1.0)

        # Should still be halved on day 2
        result2 = rm.apply(w, nav=20000, portfolio_vol_5d=0.20, portfolio_vol_60d=0.20)
        assert rm._vol_spike_remaining == 3  # 5 - 1 (trigger) - 1 (this call)

    def test_vol_spike_expires_after_5_days(self):
        rm = RiskManager(initial_nav=20000)
        w = self._weights()
        # Trigger vol spike
        rm.apply(w, nav=20000, portfolio_vol_5d=0.60, portfolio_vol_60d=0.20)
        # Run through 5 more days
        for _ in range(5):
            rm.apply(w, nav=20000)
        # Now spike should be expired
        assert rm._vol_spike_remaining == 0

    def test_single_asset_loss_zeros_that_asset(self):
        rm = RiskManager(initial_nav=20000)
        asset_returns = pd.Series({"BTC": -0.20, "ETH": 0.01, "SOL": -0.05})
        result = rm.apply(self._weights(), nav=20000, asset_returns=asset_returns)
        assert result["BTC"] == 0.0  # -20% > -15% threshold
        assert result["ETH"] != 0.0
        assert result["SOL"] != 0.0  # -5% < -15% threshold, kept

    def test_asymmetric_recovery(self):
        """Scale should recover at half the rate it dropped."""
        rm = RiskManager(initial_nav=20000)
        rm.apply(self._weights(), nav=20000)  # set HWM

        # Drop to -15% DD
        rm.apply(self._weights(), nav=17000)
        scale_after_drop = rm._dd_scale

        # Recover back to HWM
        rm.apply(self._weights(), nav=20000)
        scale_after_recovery = rm._dd_scale

        # Should not fully recover in one step due to half-rate
        assert scale_after_recovery < 1.0
        assert scale_after_recovery > scale_after_drop
