"""Tests for Kraken Futures venue client -- uses mocked HTTP."""
from __future__ import annotations

from decimal import Decimal

import pytest

from src.execution.models import Order, OrderSide, OrderType, Venue
from src.execution.venues.kraken import KrakenClient


@pytest.fixture
def client():
    return KrakenClient(
        api_key="test-api-key",
        api_secret="dGVzdC1zZWNyZXQ=",  # base64("test-secret")
    )


class TestProductMapping:
    def test_symbol_to_product(self, client):
        assert client.get_product_id("BTC") == "PF_BTCUSD"
        assert client.get_product_id("ETH") == "PF_ETHUSD"
        assert client.get_product_id("AAVE") == "PF_AAVEUSD"

    def test_unknown_symbol_fallback(self, client):
        assert client.get_product_id("UNKNOWN") == "PF_UNKNOWNUSD"


class TestOrderBuilding:
    def test_build_limit_buy(self, client):
        order = Order(
            order_id="test-001", plan_id="plan-001",
            client_order_id="client-001", symbol="BCH",
            venue=Venue.KRAKEN_FUTURES, side=OrderSide.BUY,
            order_type=OrderType.LIMIT, quantity=Decimal("2"),
            limit_price=Decimal("450.00"),
        )
        payload = client._build_order_payload(order)
        assert payload["symbol"] == "PF_BCHUSD"
        assert payload["side"] == "buy"
        assert payload["orderType"] == "lmt"
        assert payload["size"] == 2.0
        assert payload["limitPrice"] == 450.0

    def test_build_market_sell(self, client):
        order = Order(
            order_id="test-002", plan_id="plan-001",
            client_order_id="client-002", symbol="INJ",
            venue=Venue.KRAKEN_FUTURES, side=OrderSide.SELL,
            order_type=OrderType.MARKET, quantity=Decimal("10"),
        )
        payload = client._build_order_payload(order)
        assert payload["orderType"] == "ioc"
        assert payload["side"] == "sell"


class TestAuthSigning:
    def test_sign_produces_nonempty(self, client):
        sig = client._sign("postdata", "/derivatives/api/v3/sendorder")
        assert isinstance(sig, str)
        assert len(sig) > 0
