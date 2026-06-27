"""Tests for the total transaction-cost model."""

from __future__ import annotations

import math

import pytest

from src.data.lake.transaction_cost import book_walk_impact_frac, fee_bps, sqrt_impact_bps


def test_sqrt_impact_scales_with_sqrt_notional():
    a = sqrt_impact_bps(1e4, 0.04, 1e9, eta=1.0)
    b = sqrt_impact_bps(4e4, 0.04, 1e9, eta=1.0)   # 4x notional -> 2x impact
    assert b == pytest.approx(2 * a, rel=1e-9)


def test_sqrt_impact_small_at_retail_but_scales():
    # $2.5K vs $1B ADV, 4% daily vol, eta=1 -> sub-bp (small vs ~10bps fees, not 0).
    retail = sqrt_impact_bps(2500.0, 0.04, 1e9, eta=1.0)
    institutional = sqrt_impact_bps(25e6, 0.04, 1e9, eta=1.0)
    assert retail < 1.0, f"retail impact should be sub-bp, got {retail:.3f}"
    assert institutional > 10 * retail, "impact must grow with size (size-aware)"


def test_sqrt_impact_zero_when_no_liquidity():
    assert sqrt_impact_bps(1e4, 0.04, 0.0) == 0.0
    assert sqrt_impact_bps(0.0, 0.04, 1e9) == 0.0


def test_book_walk_interpolates_within_band():
    # cumulative depth: $1M within 1%, $3M within 2%
    bands = {1.0: 1_000_000.0, 2.0: 3_000_000.0}
    # $2M is halfway (in depth) between the 1% and 2% bands -> 1.5%
    assert book_walk_impact_frac(bands, 2_000_000.0) == pytest.approx(0.015)
    # below first band -> sub-1%
    assert book_walk_impact_frac(bands, 500_000.0) == pytest.approx(0.005)


def test_book_walk_extrapolates_beyond_deepest_band():
    bands = {1.0: 1_000_000.0, 5.0: 5_000_000.0}
    # $10M is 2x the deepest band depth -> beyond 5%
    assert book_walk_impact_frac(bands, 10_000_000.0) > 0.05


def test_fee_bps_by_venue():
    # BTC routes to CFM, a Phase-2 asset routes to Kraken (different fee)
    assert fee_bps("BTC") > 0
    assert fee_bps("UNI") > 0
