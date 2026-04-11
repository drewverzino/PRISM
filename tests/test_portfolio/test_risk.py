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

    def test_linear_half_drawdown(self):
        """With exponent=1 and dd_full_exit=-0.30: -15% DD → 0.5."""
        scale = drawdown_scale_factor(nav=85, hwm=100, dd_full_exit=-0.30,
                                       exponent=1.0, floor=0.0)
        assert abs(scale - 0.5) < 1e-9

    def test_linear_full_drawdown_no_floor(self):
        """With exponent=1, floor=0: -30% DD → 0.0."""
        scale = drawdown_scale_factor(nav=70, hwm=100, dd_full_exit=-0.30,
                                       exponent=1.0, floor=0.0)
        assert scale == 0.0

    def test_beyond_full_drawdown_returns_floor(self):
        """Past DDmax → returns floor (default 0.10), not 0."""
        scale = drawdown_scale_factor(nav=50, hwm=100)  # default DDmax=-0.35
        assert scale == pytest.approx(0.10)

    def test_convex_preserves_more_at_moderate_dd(self):
        """Convex (1.5) preserves more exposure than linear (1.0) at -15% DD."""
        linear = drawdown_scale_factor(nav=85, hwm=100, dd_full_exit=-0.35,
                                        exponent=1.0, floor=0.0)
        convex = drawdown_scale_factor(nav=85, hwm=100, dd_full_exit=-0.35,
                                        exponent=1.5, floor=0.0)
        assert convex > linear

    def test_convex_at_15pct_dd(self):
        """At -15% DD, DDmax=-35%, exponent=1.5: 1 - (15/35)^1.5 ≈ 0.719."""
        scale = drawdown_scale_factor(nav=85, hwm=100, dd_full_exit=-0.35,
                                       exponent=1.5, floor=0.0)
        expected = 1.0 - (15.0 / 35.0) ** 1.5
        assert abs(scale - expected) < 1e-6

    def test_floor_prevents_zero_exposure(self):
        """Scale never drops below the floor."""
        scale = drawdown_scale_factor(nav=60, hwm=100, dd_full_exit=-0.35,
                                       exponent=1.5, floor=0.10)
        assert scale >= 0.10

    def test_exponent_one_matches_old_linear(self):
        """exponent=1.0, floor=0.0 replicates the old linear formula."""
        hwm = 100
        for pct_dd in [0, 5, 10, 15, 20, 25, 30]:
            nav = hwm * (1 - pct_dd / 100)
            expected = max(0, 1 - (pct_dd / 100) / 0.30)
            actual = drawdown_scale_factor(nav, hwm, dd_full_exit=-0.30,
                                            exponent=1.0, floor=0.0)
            assert abs(actual - expected) < 1e-9, f"DD={pct_dd}%: {actual} != {expected}"

    def test_default_params(self):
        """Default params: DDmax=-0.35, exponent=1.5, floor=0.10."""
        # At -35% DD → floor
        scale = drawdown_scale_factor(nav=65, hwm=100)
        assert scale == pytest.approx(0.10)
        # At 0% DD → 1.0
        scale = drawdown_scale_factor(nav=100, hwm=100)
        assert scale == 1.0

    def test_zero_hwm_returns_one(self):
        assert drawdown_scale_factor(nav=100, hwm=0) == 1.0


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

    def test_risk_manager_accepts_new_params(self):
        """RiskManager should accept convex scaling parameters."""
        rm = RiskManager(
            initial_nav=20000,
            dd_full_exit=-0.40,
            dd_exponent=2.0,
            dd_floor=0.15,
        )
        assert rm.dd_full_exit == -0.40
        assert rm.dd_exponent == 2.0
        assert rm.dd_floor == 0.15

    def test_floor_preserves_minimum_exposure(self):
        """Even at extreme drawdowns, floor exposure is maintained."""
        rm = RiskManager(initial_nav=20000, dd_floor=0.10)
        rm.apply(self._weights(), nav=20000)  # set HWM
        # Severe drawdown but above liquidation threshold
        result = rm.apply(self._weights(), nav=13000)  # -35% DD
        # Floor should prevent weights from hitting zero
        assert (result.abs() > 0).any()


class TestRiskManagerDailyStopLoss:
    """Phase 3 (v5 refactor) — per-position stop-loss scales with periods_per_step.

    The pre-v5 `apply()` hardcoded `weekly_vol = w * vol * sqrt(7/252)` which is
    wrong by a factor of sqrt(7) at daily cadence. The v5 fix adds a
    `periods_per_step: int = 7` parameter; the daily-mode pipeline passes 1.
    """

    def test_daily_cadence_stop_loss_triggers_faster_than_weekly(self):
        """At periods_per_step=1, the stop-loss threshold is ~sqrt(7) tighter than weekly."""
        # Daily cadence: threshold = 3 * 0.5 * 0.80 * sqrt(1/252) ≈ 0.0756
        rm_daily = RiskManager(initial_nav=10_000, stop_loss_sigma=3.0)
        weights_daily = pd.Series({"BTC": 0.5})
        rm_daily.notify_rebalance(weights_daily)

        adjusted = weights_daily.copy()
        for _day in range(12):  # -0.12 cumret, should cross -0.0756
            asset_rets = pd.Series({"BTC": -0.01})
            realized_vol = pd.Series({"BTC": 0.80})
            adjusted = rm_daily.apply(
                adjusted, nav=10_000,
                asset_returns=asset_rets,
                realized_vol=realized_vol,
                periods_per_step=1,
            )
            if adjusted["BTC"] == 0.0:
                break

        assert adjusted["BTC"] == 0.0, (
            "Daily cadence stop-loss should fire before 12 days of -1% daily returns"
        )
        assert "BTC" in rm_daily._stopped_out

    def test_weekly_cadence_default_behavior_unchanged(self):
        """At periods_per_step=7 (default), a single -10% weekly move does not trigger stop-loss."""
        # Weekly cadence: threshold = 3 * 0.5 * 0.80 * sqrt(7/252) ≈ 0.200
        rm_weekly = RiskManager(initial_nav=10_000, stop_loss_sigma=3.0)
        weights = pd.Series({"BTC": 0.5})
        rm_weekly.notify_rebalance(weights)

        asset_rets = pd.Series({"BTC": -0.10})
        realized_vol = pd.Series({"BTC": 0.80})
        adjusted = rm_weekly.apply(
            weights, nav=10_000,
            asset_returns=asset_rets,
            realized_vol=realized_vol,
        )
        # Default periods_per_step=7: threshold ~-0.200, cumret -0.10 → no stop-out
        assert adjusted["BTC"] > 0.0
        assert "BTC" not in rm_weekly._stopped_out
