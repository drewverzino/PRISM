"""Tests for execution layer data models."""
from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from src.execution.models import (
    ExecutionMode,
    ExecutionPlan,
    ExecutionResult,
    Fill,
    OrderSide,
    OrderStatusEnum,
    OrderType,
    PlannedTrade,
    ReconciliationStatus,
    Venue,
)


class TestEnums:
    def test_venue_values(self):
        assert Venue.COINBASE_SPOT == "coinbase_spot"
        assert Venue.COINBASE_PERP == "coinbase_perp"
        assert Venue.KRAKEN_FUTURES == "kraken_futures"

    def test_execution_mode_values(self):
        assert ExecutionMode.SHADOW == "shadow"
        assert ExecutionMode.LIVE == "live"
        assert ExecutionMode.HALTED == "halted"

    def test_order_side_values(self):
        assert OrderSide.BUY == "buy"
        assert OrderSide.SELL == "sell"


class TestPlannedTrade:
    def test_create_planned_trade(self):
        trade = PlannedTrade(
            symbol="BTC",
            venue=Venue.COINBASE_SPOT,
            side=OrderSide.BUY,
            target_weight=Decimal("0.15"),
            delta_weight=Decimal("0.05"),
            notional_usd=Decimal("1000"),
            contracts=1,
            product_id="BTC-USD",
        )
        assert trade.symbol == "BTC"
        assert trade.venue == Venue.COINBASE_SPOT
        assert trade.contracts == 1

    def test_planned_trade_json_roundtrip(self):
        trade = PlannedTrade(
            symbol="ETH",
            venue=Venue.COINBASE_PERP,
            side=OrderSide.SELL,
            target_weight=Decimal("-0.10"),
            delta_weight=Decimal("-0.10"),
            notional_usd=Decimal("500"),
            contracts=5,
            product_id="ETH-PERP-INTX",
        )
        data = trade.model_dump()
        restored = PlannedTrade(**data)
        assert restored == trade


class TestExecutionPlan:
    def test_create_plan_with_trades(self):
        trade = PlannedTrade(
            symbol="BTC",
            venue=Venue.COINBASE_SPOT,
            side=OrderSide.BUY,
            target_weight=Decimal("0.15"),
            delta_weight=Decimal("0.05"),
            notional_usd=Decimal("1000"),
            contracts=1,
            product_id="BTC-USD",
        )
        plan = ExecutionPlan(
            plan_id="test-uuid",
            rebalance_date=date(2026, 4, 18),
            mode=ExecutionMode.SHADOW,
            nav=Decimal("20000"),
            trades=[trade],
            risk_checks={"kill_switch": "pass", "nav_viability": "pass"},
            paper_comparison=None,
            created_at=datetime(2026, 4, 18, 16, 0, tzinfo=timezone.utc),
        )
        assert len(plan.trades) == 1
        assert plan.mode == ExecutionMode.SHADOW


class TestFill:
    def test_create_fill(self):
        fill = Fill(
            fill_id="fill-uuid",
            order_id="order-uuid",
            symbol="BTC",
            venue=Venue.COINBASE_SPOT,
            side=OrderSide.BUY,
            price=Decimal("64000.50"),
            quantity=Decimal("0.01"),
            fee=Decimal("0.32"),
            fee_currency="USD",
            filled_at=datetime(2026, 4, 18, 16, 5, tzinfo=timezone.utc),
            is_maker=False,
        )
        assert fill.price == Decimal("64000.50")
        assert not fill.is_maker
