"""Tests for Reconciler — position drift detection and kill switch."""
from __future__ import annotations

import asyncio
from decimal import Decimal
from unittest.mock import AsyncMock

import pytest

from src.execution.config import ReconciliationConfig
from src.execution.models import OrderSide, Position, ReconciliationStatus, Venue
from src.execution.reconciler import Reconciler
from src.execution.store import ExecutionStore


@pytest.fixture
def mock_coinbase():
    v = AsyncMock()
    v.get_positions = AsyncMock(return_value={
        "BTC": Position(symbol="BTC", venue=Venue.COINBASE_SPOT, side=OrderSide.BUY,
                        quantity=Decimal("0.01"), product_id="BTC-USD"),
    })
    v.get_balances = AsyncMock(return_value={"USD": Decimal("19000")})
    v.place_order = AsyncMock()
    v.cancel_order = AsyncMock()
    return v


@pytest.fixture
def mock_kraken():
    v = AsyncMock()
    v.get_positions = AsyncMock(return_value={})
    v.get_balances = AsyncMock(return_value={})
    v.place_order = AsyncMock()
    v.cancel_order = AsyncMock()
    return v


@pytest.fixture
def store(tmp_path):
    s = ExecutionStore(tmp_path / "test.db")
    yield s
    s.close()


class TestReconcile:
    def test_no_discrepancies_when_flat(self, store, mock_coinbase, mock_kraken):
        mock_coinbase.get_positions = AsyncMock(return_value={})
        mock_kraken.get_positions = AsyncMock(return_value={})
        recon = Reconciler(
            store=store, coinbase=mock_coinbase, kraken=mock_kraken,
            config=ReconciliationConfig(),
        )
        status = asyncio.get_event_loop().run_until_complete(recon.run_once())
        assert status == ReconciliationStatus.OK

    def test_detects_position_drift(self, store, mock_coinbase, mock_kraken):
        # Store says we should have 0.02 BTC, exchange says 0.01
        recon = Reconciler(
            store=store, coinbase=mock_coinbase, kraken=mock_kraken,
            config=ReconciliationConfig(warn_threshold_pct=0.5, alert_threshold_pct=2.0),
            expected_positions={"BTC": Decimal("0.02")},
        )
        status = asyncio.get_event_loop().run_until_complete(recon.run_once())
        # 50% drift > 2% alert threshold
        assert status == ReconciliationStatus.ALERT
