"""Tests for Coinbase venue client — uses mocked HTTP/WS."""
from __future__ import annotations

from decimal import Decimal

import pytest

from src.execution.models import (
    Order, OrderSide, OrderType, Venue,
)
from src.execution.venues.coinbase import CoinbaseClient


@pytest.fixture
def client():
    return CoinbaseClient(
        api_key="organizations/test-org/apiKeys/test-key",
        api_secret="-----BEGIN EC PRIVATE KEY-----\nfake\n-----END EC PRIVATE KEY-----",
    )


class TestProductMapping:
    def test_spot_product_id(self, client):
        assert client.get_product_id("BTC", is_perp=False) == "BTC-USD"
        assert client.get_product_id("ETH", is_perp=False) == "ETH-USD"

    def test_perp_product_id(self, client):
        assert client.get_product_id("BTC", is_perp=True) == "BTC-PERP-INTX"
        assert client.get_product_id("ETH", is_perp=True) == "ETH-PERP-INTX"


class TestVenueProperties:
    def test_venue_name(self, client):
        assert client.venue_name == "Coinbase Advanced Trade"

    def test_not_connected_initially(self, client):
        assert not client.is_connected


class TestOrderBuilding:
    def test_build_spot_market_buy(self, client):
        order = Order(
            order_id="test-001", plan_id="plan-001",
            client_order_id="client-001", symbol="BTC",
            venue=Venue.COINBASE_SPOT, side=OrderSide.BUY,
            order_type=OrderType.MARKET, quantity=Decimal("50.00"),
        )
        payload = client._build_order_payload(order)
        assert payload["product_id"] == "BTC-USD"
        assert payload["side"] == "BUY"
        assert "market_market_ioc" in payload["order_configuration"]
        assert "quote_size" in payload["order_configuration"]["market_market_ioc"]

    def test_build_perp_market_sell(self, client):
        order = Order(
            order_id="test-002", plan_id="plan-001",
            client_order_id="client-002", symbol="BTC",
            venue=Venue.COINBASE_PERP, side=OrderSide.SELL,
            order_type=OrderType.MARKET, quantity=Decimal("1"),
        )
        payload = client._build_order_payload(order)
        assert payload["product_id"] == "BTC-PERP-INTX"
        assert "market_market_fok" in payload["order_configuration"]

    def test_build_limit_order(self, client):
        order = Order(
            order_id="test-003", plan_id="plan-001",
            client_order_id="client-003", symbol="ETH",
            venue=Venue.COINBASE_SPOT, side=OrderSide.BUY,
            order_type=OrderType.LIMIT, quantity=Decimal("0.1"),
            limit_price=Decimal("3500.00"),
        )
        payload = client._build_order_payload(order)
        config = payload["order_configuration"]["limit_limit_gtc"]
        assert config["base_size"] == "0.1"
        assert config["limit_price"] == "3500.00"
