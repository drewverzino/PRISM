"""Tests for all-perp funding carry and margin buffer (Step 0B, Amendment B).

Verifies the symmetric funding P&L formula and margin buffer check.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio.risk import compute_funding_pnl, check_margin_buffer


# ---------------------------------------------------------------------------
# compute_funding_pnl tests
# ---------------------------------------------------------------------------

ASSETS = ["BTC", "ETH", "SOL"]


def _weights(**kw: float) -> pd.Series:
    return pd.Series(kw)


def _rates(**kw: float) -> pd.Series:
    return pd.Series(kw)


def test_long_positive_funding_is_cost():
    """Long position (weight > 0) with positive funding → negative P&L (cost)."""
    weights = _weights(BTC=0.10)
    funding = _rates(BTC=0.15)  # 15% annualised
    pnl = compute_funding_pnl(weights, funding, nav=20_000.0, holding_period_days=7.0)
    assert pnl["BTC"] < 0, "Long + positive funding should be a cost"


def test_short_positive_funding_is_income():
    """Short position (weight < 0) with positive funding → positive P&L (income)."""
    weights = _weights(BTC=-0.10)
    funding = _rates(BTC=0.15)
    pnl = compute_funding_pnl(weights, funding, nav=20_000.0, holding_period_days=7.0)
    assert pnl["BTC"] > 0, "Short + positive funding should be income"


def test_long_negative_funding_is_income():
    """Long position (weight > 0) with negative funding → positive P&L (income)."""
    weights = _weights(ETH=0.08)
    funding = _rates(ETH=-0.20)  # deeply negative
    pnl = compute_funding_pnl(weights, funding, nav=20_000.0, holding_period_days=7.0)
    assert pnl["ETH"] > 0, "Long + negative funding should be income (FC carry)"


def test_short_negative_funding_is_cost():
    """Short position (weight < 0) with negative funding → negative P&L (cost)."""
    weights = _weights(ETH=-0.08)
    funding = _rates(ETH=-0.20)
    pnl = compute_funding_pnl(weights, funding, nav=20_000.0, holding_period_days=7.0)
    assert pnl["ETH"] < 0, "Short + negative funding should be a cost"


def test_dollar_neutral_uniform_funding_zero_net():
    """Dollar-neutral portfolio with uniform funding → zero net P&L."""
    weights = _weights(BTC=0.10, ETH=-0.05, SOL=-0.05)
    assert abs(weights.sum()) < 1e-10, "Test setup: weights must sum to zero"
    funding = _rates(BTC=0.12, ETH=0.12, SOL=0.12)  # uniform rate
    pnl = compute_funding_pnl(weights, funding, nav=20_000.0, holding_period_days=7.0)
    assert abs(pnl.sum()) < 1e-8, f"Dollar-neutral, uniform funding should net to zero; got {pnl.sum()}"


def test_funding_pnl_magnitude():
    """Verify P&L magnitude against hand-calculation."""
    # Long 10% BTC, 15% annual funding, $20K NAV, 7-day hold
    # Expected: -0.15 × 0.10 × 20000 × (7/365) = -5.753...
    weights = _weights(BTC=0.10)
    funding = _rates(BTC=0.15)
    pnl = compute_funding_pnl(weights, funding, nav=20_000.0, holding_period_days=7.0)
    expected = -0.15 * 0.10 * 20_000.0 * (7.0 / 365.0)
    assert abs(pnl["BTC"] - expected) < 1e-6


def test_index_alignment_drops_unmatched():
    """Assets not in both weights and funding_rates are dropped silently."""
    weights = _weights(BTC=0.10, ETH=0.05)
    funding = _rates(BTC=0.15)  # ETH missing
    pnl = compute_funding_pnl(weights, funding, nav=20_000.0)
    assert "ETH" not in pnl.index
    assert "BTC" in pnl.index


# ---------------------------------------------------------------------------
# check_margin_buffer tests
# ---------------------------------------------------------------------------

def test_margin_buffer_safe():
    """Portfolio with low gross leverage should pass margin check."""
    # 0.29× gross leverage, 10% margin rate → 2.9% required → 97.1% free
    weights = pd.Series({"BTC": 0.05, "ETH": 0.05, "SOL": -0.05, "AVAX": 0.04, "LINK": -0.10})
    is_safe, adjusted = check_margin_buffer(weights, nav=20_000.0, initial_margin_rate=0.10)
    assert is_safe
    pd.testing.assert_series_equal(adjusted, weights)


def test_margin_buffer_unsafe_scales_down():
    """Portfolio exceeding buffer threshold should be scaled down proportionally.

    At 10% margin rate, need gross leverage > 7× to leave < 30% free margin.
    Use 8.0× gross to reliably trigger the buffer check.
    """
    weights = pd.Series({"BTC": 4.0, "ETH": 4.0})  # 8.0× gross leverage
    # Required margin = 8.0 × 0.10 = 80% → free = 20% < 30% buffer → unsafe
    is_safe, adjusted = check_margin_buffer(
        weights, nav=20_000.0, initial_margin_rate=0.10, buffer_threshold=0.30,
    )
    assert not is_safe
    # Adjusted positions should leave exactly 30% free margin
    gross_notional_adjusted = adjusted.abs().sum() * 20_000.0
    required_margin = gross_notional_adjusted * 0.10
    free_fraction = (20_000.0 - required_margin) / 20_000.0
    assert abs(free_fraction - 0.30) < 1e-6


def test_margin_buffer_preserves_direction():
    """Scaling must not change the sign of any weight."""
    weights = pd.Series({"BTC": 5.0, "ETH": -4.0})  # 9.0× gross → 90% required → unsafe
    is_safe, adjusted = check_margin_buffer(
        weights, nav=20_000.0, initial_margin_rate=0.10, buffer_threshold=0.30,
    )
    assert not is_safe
    assert (adjusted.gt(0) == weights.gt(0)).all(), "Signs must be preserved after scaling"


def test_margin_buffer_proportional():
    """Scaling is proportional — relative weights between assets are preserved."""
    weights = pd.Series({"BTC": 5.0, "ETH": -4.0, "SOL": 2.0})  # 11× gross → unsafe
    is_safe, adjusted = check_margin_buffer(
        weights, nav=20_000.0, initial_margin_rate=0.10, buffer_threshold=0.30,
    )
    assert not is_safe
    # Ratio between any two weights should be unchanged
    ratio_before = weights["BTC"] / weights["ETH"]
    ratio_after = adjusted["BTC"] / adjusted["ETH"]
    assert abs(ratio_before - ratio_after) < 1e-9
