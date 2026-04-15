"""End-to-end test: full 5-phase execution flow with mock venues."""
from __future__ import annotations

import asyncio
from datetime import date, datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock

import pandas as pd
import pytest

from src.execution.config import ExecutionConfig, RetryConfig, SafetyConfig, TwapConfig
from src.execution.engine import ExecutionEngine
from src.execution.models import (
    CancelResult, ExecutionMode, OrderBook, OrderResult,
    OrderSide, OrderStatusEnum, PlanStatus, Position, Venue,
)
from src.execution.store import ExecutionStore


def _make_mock_venue(positions=None):
    v = AsyncMock()
    v.venue_name = "MockVenue"
    v.get_positions = AsyncMock(return_value=positions or {})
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


class TestE2EShadowFlow:
    def test_shadow_full_flow(self, tmp_path):
        store = ExecutionStore(tmp_path / "e2e.db")
        config = ExecutionConfig(
            mode="shadow",
            twap=TwapConfig(n_slices=1, window_minutes=1),
            retry=RetryConfig(max_attempts=1, backoff_seconds=(0.01,)),
        )
        coinbase = _make_mock_venue()
        kraken = _make_mock_venue()
        engine = ExecutionEngine(config=config, store=store, coinbase=coinbase, kraken=kraken)

        weights = pd.Series({"BTC": 0.15, "ETH": 0.10, "SOL": 0.05})
        result = asyncio.get_event_loop().run_until_complete(
            engine.run(weights, nav=20000.0, rebalance_date=date(2026, 4, 18))
        )

        assert result.plan.mode == ExecutionMode.SHADOW
        assert len(result.fills) == 0
        coinbase.place_order.assert_not_called()

        stored = store.get_latest_plan()
        assert stored["status"] == "shadow"
        store.close()


class TestE2ELiveFlow:
    def test_live_full_flow(self, tmp_path):
        store = ExecutionStore(tmp_path / "e2e.db")
        config = ExecutionConfig(
            mode="live",
            twap=TwapConfig(n_slices=1, window_minutes=0.01),
            retry=RetryConfig(max_attempts=1, backoff_seconds=(0.01,)),
            safety=SafetyConfig(max_single_trade_usd=50000),
        )
        coinbase = _make_mock_venue()
        kraken = _make_mock_venue()
        engine = ExecutionEngine(config=config, store=store, coinbase=coinbase, kraken=kraken)

        weights = pd.Series({"BTC": 0.15})
        result = asyncio.get_event_loop().run_until_complete(
            engine.run(weights, nav=20000.0, rebalance_date=date(2026, 4, 18))
        )

        assert result.plan.mode == ExecutionMode.LIVE
        assert coinbase.place_order.called

        stored = store.get_latest_plan()
        assert stored["status"] == "completed"
        store.close()
