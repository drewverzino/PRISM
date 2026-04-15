"""Tests for ExecutionEngine -- mock venues, real store."""
from __future__ import annotations

import asyncio
from datetime import date, datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock

import pandas as pd
import pytest

from src.execution.config import ExecutionConfig, TwapConfig, RetryConfig, SafetyConfig
from src.execution.engine import ExecutionEngine
from src.execution.models import (
    ExecutionMode, OrderBook, OrderResult, OrderSide,
    OrderStatusEnum, PlanStatus, Position, Venue, CancelResult,
)
from src.execution.store import ExecutionStore


@pytest.fixture
def store(tmp_path):
    s = ExecutionStore(tmp_path / "test.db")
    yield s
    s.close()


def _make_mock_venue():
    v = AsyncMock()
    v.venue_name = "Mock"
    v.get_positions = AsyncMock(return_value={})
    v.get_balances = AsyncMock(return_value={"USD": Decimal("20000")})
    v.get_orderbook = AsyncMock(return_value=OrderBook(
        product_id="BTC-USD", best_bid=Decimal("64000"), best_ask=Decimal("64010"),
        timestamp=datetime.now(timezone.utc),
    ))
    v.place_order = AsyncMock(return_value=OrderResult(success=True, order_id="o1", exchange_order_id="ex1"))
    v.get_order_status = AsyncMock(return_value=OrderStatusEnum.FILLED)
    v.cancel_order = AsyncMock(return_value=CancelResult(success=True))
    v.connect_ws = AsyncMock()
    v.disconnect_ws = AsyncMock()
    v.close = AsyncMock()
    return v


class TestPrepare:
    def test_prepare_creates_plan(self, store):
        config = ExecutionConfig(mode="shadow")
        engine = ExecutionEngine(config=config, store=store, coinbase=_make_mock_venue(), kraken=_make_mock_venue())
        target_weights = pd.Series({"BTC": 0.15, "ETH": 0.10})
        plan = asyncio.get_event_loop().run_until_complete(
            engine.prepare(target_weights, nav=20000.0, rebalance_date=date(2026, 4, 18))
        )
        assert plan is not None
        assert len(plan.trades) > 0
        assert plan.mode == ExecutionMode.SHADOW


class TestShadowMode:
    def test_shadow_logs_but_does_not_execute(self, store):
        config = ExecutionConfig(mode="shadow")
        cb = _make_mock_venue()
        engine = ExecutionEngine(config=config, store=store, coinbase=cb, kraken=_make_mock_venue())
        target_weights = pd.Series({"BTC": 0.10})
        result = asyncio.get_event_loop().run_until_complete(
            engine.run(target_weights, nav=20000.0, rebalance_date=date(2026, 4, 18))
        )
        stored = store.get_latest_plan()
        assert stored is not None
        assert stored["status"] == "shadow"
        cb.place_order.assert_not_called()


class TestHaltedMode:
    def test_halted_raises(self, store):
        config = ExecutionConfig(mode="halted")
        engine = ExecutionEngine(config=config, store=store, coinbase=_make_mock_venue(), kraken=_make_mock_venue())
        with pytest.raises(RuntimeError, match="HALTED"):
            asyncio.get_event_loop().run_until_complete(
                engine.run(pd.Series({"BTC": 0.1}), nav=20000.0, rebalance_date=date(2026, 4, 18))
            )
