"""Tests for tiered transaction costs and funding rate carry."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio.costs import (
    DEFAULT_COST_BPS,
    compute_funding_carry,
    compute_tiered_cost,
)


class TestComputeTieredCost:
    def test_first_rebalance_from_cash(self):
        """First rebalance (prev=None) treats all weights as new entries."""
        weights = pd.Series({"BTC": 0.20, "ETH": 0.15, "SOL": -0.10})
        cost = compute_tiered_cost(weights, prev_weights=None)
        expected = 0.20 * 0.0010 + 0.15 * 0.0010 + 0.10 * 0.0025
        assert abs(cost - expected) < 1e-10

    def test_no_change_zero_cost(self):
        """Identical weights → zero cost."""
        weights = pd.Series({"BTC": 0.20, "ETH": 0.15})
        cost = compute_tiered_cost(weights, prev_weights=weights.copy())
        assert cost == 0.0

    def test_partial_change_only_delta(self):
        """Only the changed portion incurs cost."""
        prev = pd.Series({"BTC": 0.20, "ETH": 0.15, "SOL": -0.10})
        new = pd.Series({"BTC": 0.25, "ETH": 0.15, "SOL": -0.10})
        cost = compute_tiered_cost(new, prev)
        # Only BTC changed by 0.05
        expected = 0.05 * 0.0010
        assert abs(cost - expected) < 1e-10

    def test_exit_position_incurs_cost(self):
        """Going from a position to zero incurs cost on the exit."""
        prev = pd.Series({"BTC": 0.20, "ETH": 0.15})
        new = pd.Series({"BTC": 0.20, "ETH": 0.0})
        cost = compute_tiered_cost(new, prev)
        expected = 0.15 * 0.0010  # ETH exit
        assert abs(cost - expected) < 1e-10

    def test_default_bps_covers_all_universe_assets(self):
        """DEFAULT_COST_BPS should have entries for BTC, ETH, SOL, AVAX, LINK."""
        for sym in ["BTC", "ETH", "SOL", "AVAX", "LINK"]:
            assert sym in DEFAULT_COST_BPS

    def test_custom_cost_bps(self):
        """Custom cost dict is used when provided."""
        custom = {"BTC": 0.0005, "ETH": 0.0005}
        weights = pd.Series({"BTC": 0.30, "ETH": 0.20})
        cost = compute_tiered_cost(weights, None, cost_bps=custom)
        expected = 0.30 * 0.0005 + 0.20 * 0.0005
        assert abs(cost - expected) < 1e-10

    def test_unknown_asset_uses_fallback(self):
        """Assets not in cost_bps get the fallback rate."""
        weights = pd.Series({"XRP": 0.10})
        cost = compute_tiered_cost(weights, None, cost_bps={"BTC": 0.0010})
        # XRP not in dict → fallback 20 bps
        assert cost == pytest.approx(0.10 * 0.0020)

    def test_cost_always_positive(self):
        """Cost is always positive regardless of direction change."""
        prev = pd.Series({"BTC": 0.20})
        new = pd.Series({"BTC": -0.10})  # flip direction
        cost = compute_tiered_cost(new, prev)
        assert cost > 0

    def test_link_more_expensive_than_btc(self):
        """LINK trades cost more than BTC for the same turnover amount."""
        prev = pd.Series({"BTC": 0.0, "LINK": 0.0})
        new_btc = pd.Series({"BTC": 0.10, "LINK": 0.0})
        new_link = pd.Series({"BTC": 0.0, "LINK": 0.10})
        cost_btc = compute_tiered_cost(new_btc, prev)
        cost_link = compute_tiered_cost(new_link, prev)
        assert cost_link > cost_btc


class TestComputeFundingCarry:
    def test_short_positive_funding_is_income(self):
        """Shorts receive positive funding → positive return for portfolio."""
        weights = pd.Series({"BTC": -0.10})
        funding_ann = pd.Series({"BTC": 0.10})  # 10% annualised
        pnl = compute_funding_carry(weights, funding_ann)
        expected = 0.10 * 0.10 / 52  # |w| * rate / 52
        assert pnl == pytest.approx(expected)
        assert pnl > 0

    def test_short_negative_funding_is_cost(self):
        """Shorts pay negative funding → negative return for portfolio."""
        weights = pd.Series({"BTC": -0.10})
        funding_ann = pd.Series({"BTC": -0.05})  # -5% annualised
        pnl = compute_funding_carry(weights, funding_ann)
        expected = 0.10 * (-0.05) / 52  # negative
        assert pnl == pytest.approx(expected)
        assert pnl < 0

    def test_long_position_no_funding(self):
        """Long (spot) positions have zero funding impact."""
        weights = pd.Series({"BTC": 0.20, "ETH": 0.15})
        funding_ann = pd.Series({"BTC": 0.10, "ETH": 0.10})
        pnl = compute_funding_carry(weights, funding_ann)
        assert pnl == 0.0

    def test_mixed_long_short(self):
        """Only shorts contribute to funding P&L."""
        weights = pd.Series({"BTC": 0.20, "ETH": -0.10, "SOL": -0.05})
        funding_ann = pd.Series({"BTC": 0.10, "ETH": 0.08, "SOL": 0.12})
        pnl = compute_funding_carry(weights, funding_ann)
        # Only ETH and SOL (shorts) contribute
        expected = 0.10 * 0.08 / 52 + 0.05 * 0.12 / 52
        assert pnl == pytest.approx(expected)

    def test_nan_funding_rate_ignored(self):
        """NaN funding rates are treated as zero."""
        weights = pd.Series({"BTC": -0.10})
        funding_ann = pd.Series({"BTC": float("nan")})
        pnl = compute_funding_carry(weights, funding_ann)
        assert pnl == 0.0

    def test_zero_weights_zero_pnl(self):
        """All-zero weights → zero funding P&L."""
        weights = pd.Series({"BTC": 0.0, "ETH": 0.0})
        funding_ann = pd.Series({"BTC": 0.10, "ETH": 0.10})
        pnl = compute_funding_carry(weights, funding_ann)
        assert pnl == 0.0

    def test_realistic_crypto_funding(self):
        """Realistic scenario: 0.01% per 8h on BTC → ~10.95% annualised."""
        rate_8h = 0.0001  # 0.01% per 8h
        funding_ann = rate_8h * 3 * 365  # = 0.1095
        weights = pd.Series({"BTC": -0.15})
        pnl = compute_funding_carry(weights, pd.Series({"BTC": funding_ann}))
        # Weekly income from short BTC: 0.15 * 0.1095 / 52 ≈ 0.000316
        assert pnl == pytest.approx(0.15 * funding_ann / 52)
        assert pnl > 0  # income, not cost
