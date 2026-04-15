"""Tests for ExecutionStore CRUD operations."""
from __future__ import annotations

import json
from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from src.execution.models import (
    ExecutionMode, ExecutionPlan, Fill, OrderSide, OrderStatusEnum,
    OrderType, PlanStatus, PlannedTrade, ReconciliationStatus, Venue,
)
from src.execution.store import ExecutionStore


@pytest.fixture
def store(tmp_path):
    db_path = tmp_path / "test_execution.db"
    s = ExecutionStore(db_path)
    yield s
    s.close()


@pytest.fixture
def sample_plan():
    return ExecutionPlan(
        plan_id="plan-001",
        rebalance_date=date(2026, 4, 18),
        mode=ExecutionMode.SHADOW,
        nav=Decimal("20000"),
        trades=[
            PlannedTrade(
                symbol="BTC", venue=Venue.COINBASE_SPOT, side=OrderSide.BUY,
                target_weight=Decimal("0.15"), delta_weight=Decimal("0.05"),
                notional_usd=Decimal("1000"), contracts=1, product_id="BTC-USD",
            ),
        ],
        risk_checks={"kill_switch": "pass"},
        paper_comparison=None,
        created_at=datetime(2026, 4, 18, 16, 0, tzinfo=timezone.utc),
    )


class TestInsertPlan:
    def test_insert_and_get_plan(self, store, sample_plan):
        store.insert_plan(sample_plan)
        got = store.get_plan("plan-001")
        assert got is not None
        assert got["plan_id"] == "plan-001"
        assert got["mode"] == "shadow"

    def test_insert_duplicate_raises(self, store, sample_plan):
        store.insert_plan(sample_plan)
        with pytest.raises(Exception):
            store.insert_plan(sample_plan)


class TestUpdatePlanStatus:
    def test_update_to_completed(self, store, sample_plan):
        store.insert_plan(sample_plan)
        store.update_plan_status("plan-001", PlanStatus.COMPLETED)
        got = store.get_plan("plan-001")
        assert got["status"] == "completed"
        assert got["completed_at"] is not None


class TestInsertOrder:
    def test_insert_and_list_orders(self, store, sample_plan):
        store.insert_plan(sample_plan)
        store.insert_order(
            order_id="ord-001", plan_id="plan-001", client_order_id="client-001",
            symbol="BTC", venue="coinbase_spot", side="buy",
            order_type="limit", quantity=0.01, limit_price=64000.0,
        )
        orders = store.get_orders_for_plan("plan-001")
        assert len(orders) == 1
        assert orders[0]["client_order_id"] == "client-001"


class TestInsertFill:
    def test_insert_and_list_fills(self, store, sample_plan):
        store.insert_plan(sample_plan)
        store.insert_order(
            order_id="ord-001", plan_id="plan-001", client_order_id="c-001",
            symbol="BTC", venue="coinbase_spot", side="buy",
            order_type="market", quantity=0.01,
        )
        store.insert_fill(
            fill_id="fill-001", order_id="ord-001", exchange_fill_id="ex-fill-001",
            price=64000.0, quantity=0.01, fee=0.32, fee_currency="USD",
            is_maker=False, filled_at=datetime(2026, 4, 18, 16, 5, tzinfo=timezone.utc).isoformat(),
        )
        fills = store.get_fills_for_order("ord-001")
        assert len(fills) == 1
        assert fills[0]["price"] == 64000.0


class TestReconciliationSnapshot:
    def test_insert_and_get_latest(self, store):
        store.insert_reconciliation_snapshot(
            snapshot_id="snap-001", venue="coinbase_spot",
            positions_json="{}", expected_json="{}", discrepancies_json="[]",
            status="ok", balances_json="{}",
        )
        latest = store.get_latest_reconciliation()
        assert latest is not None
        assert latest["status"] == "ok"
