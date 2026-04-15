"""Coinbase Advanced Trade venue client (CDP API key auth)."""
from __future__ import annotations

import asyncio
import json
import logging
import secrets
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Optional

import jwt as pyjwt
import websockets

from src.execution.models import (
    CancelResult,
    Fill,
    Order,
    OrderBook,
    OrderResult,
    OrderSide,
    OrderStatusEnum,
    OrderType,
    Position,
    Venue,
)
from src.execution.venues.base import AbstractVenueClient

logger = logging.getLogger(__name__)

# Map SDK order status strings to our enum
_STATUS_MAP: dict[str, OrderStatusEnum] = {
    "PENDING": OrderStatusEnum.PENDING,
    "OPEN": OrderStatusEnum.SUBMITTED,
    "FILLED": OrderStatusEnum.FILLED,
    "CANCELLED": OrderStatusEnum.CANCELLED,
    "EXPIRED": OrderStatusEnum.CANCELLED,
    "FAILED": OrderStatusEnum.FAILED,
}

_WS_URL = "wss://advanced-trade-ws-user.coinbase.com"
_JWT_REFRESH_INTERVAL = 90  # seconds


class CoinbaseClient(AbstractVenueClient):
    """Coinbase Advanced Trade client using the coinbase-advanced-py SDK."""

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        *,
        sandbox: bool = False,
    ) -> None:
        self._api_key = api_key
        self._api_secret = api_secret
        self._sandbox = sandbox

        # Lazy SDK client
        self._sdk: Any | None = None

        # WebSocket state
        self._ws: Any | None = None
        self._ws_task: asyncio.Task | None = None
        self._ws_connected = False

        # Callbacks
        self._fill_callbacks: list[Callable[[Fill], Awaitable[None]]] = []
        self._order_callbacks: list[Callable[[OrderStatusEnum, str], Awaitable[None]]] = []

    # ── Properties ────────────────────────────────────────────────

    @property
    def venue_name(self) -> str:
        return "Coinbase Advanced Trade"

    @property
    def is_connected(self) -> bool:
        return self._sdk is not None

    # ── Product ID mapping ────────────────────────────────────────

    @staticmethod
    def get_product_id(symbol: str, *, is_perp: bool = False) -> str:
        """Map internal symbol to Coinbase product ID."""
        if is_perp:
            return f"{symbol}-PERP-INTX"
        return f"{symbol}-USD"

    # ── SDK lazy init ─────────────────────────────────────────────

    def _get_sdk_client(self) -> Any:
        """Lazy-initialise the coinbase-advanced-py RESTClient."""
        if self._sdk is None:
            from coinbase.rest import RESTClient

            self._sdk = RESTClient(
                api_key=self._api_key,
                api_secret=self._api_secret,
            )
        return self._sdk

    # ── Order payload builder ─────────────────────────────────────

    def _build_order_payload(self, order: Order) -> dict[str, Any]:
        """Build the kwargs dict for sdk.create_order()."""
        is_perp = order.venue == Venue.COINBASE_PERP
        product_id = self.get_product_id(order.symbol, is_perp=is_perp)
        side = order.side.value.upper()

        payload: dict[str, Any] = {
            "client_order_id": order.client_order_id,
            "product_id": product_id,
            "side": side,
        }

        if order.order_type == OrderType.MARKET:
            if is_perp:
                # Perps use fill-or-kill with base_size
                payload["order_configuration"] = {
                    "market_market_fok": {
                        "base_size": str(order.quantity),
                    }
                }
            else:
                # Spot: buys use quote_size (USD), sells use base_size
                if order.side == OrderSide.BUY:
                    payload["order_configuration"] = {
                        "market_market_ioc": {
                            "quote_size": str(order.quantity),
                        }
                    }
                else:
                    payload["order_configuration"] = {
                        "market_market_ioc": {
                            "base_size": str(order.quantity),
                        }
                    }

        elif order.order_type == OrderType.LIMIT:
            if order.limit_price is None:
                raise ValueError("Limit orders require a limit_price")
            payload["order_configuration"] = {
                "limit_limit_gtc": {
                    "base_size": str(order.quantity),
                    "limit_price": str(order.limit_price),
                }
            }

        return payload

    # ── REST methods ──────────────────────────────────────────────

    async def place_order(self, order: Order) -> OrderResult:
        """Submit an order to Coinbase."""
        sdk = self._get_sdk_client()
        payload = self._build_order_payload(order)

        try:
            resp = sdk.create_order(**payload)
            success = getattr(resp, "success", False)
            exchange_id = getattr(resp, "order_id", None) or getattr(
                resp, "success_response", {}
            ).get("order_id")

            if success:
                return OrderResult(
                    success=True,
                    order_id=order.order_id,
                    exchange_order_id=exchange_id,
                )
            else:
                error = getattr(resp, "error_response", {})
                msg = error.get("message", "Unknown error") if isinstance(error, dict) else str(error)
                return OrderResult(
                    success=False,
                    order_id=order.order_id,
                    error_message=msg,
                )
        except Exception as exc:
            logger.exception("Coinbase place_order failed")
            return OrderResult(
                success=False,
                order_id=order.order_id,
                error_message=str(exc),
            )

    async def cancel_order(self, order_id: str) -> CancelResult:
        """Cancel an order by exchange order ID."""
        sdk = self._get_sdk_client()
        try:
            resp = sdk.cancel_orders(order_ids=[order_id])
            results = getattr(resp, "results", [])
            if results and getattr(results[0], "success", False):
                return CancelResult(success=True)
            return CancelResult(success=False, error_message="Cancel rejected by exchange")
        except Exception as exc:
            logger.exception("Coinbase cancel_order failed")
            return CancelResult(success=False, error_message=str(exc))

    async def get_order_status(self, order_id: str) -> OrderStatusEnum:
        """Query order status by exchange order ID."""
        sdk = self._get_sdk_client()
        resp = sdk.get_order(order_id=order_id)
        raw_status = getattr(resp, "status", "PENDING")
        return _STATUS_MAP.get(raw_status, OrderStatusEnum.PENDING)

    async def get_positions(self) -> dict[str, Position]:
        """Get open positions (perps only — spot uses balances)."""
        # Coinbase Advanced does not have a unified positions endpoint for spot.
        # For perps, we would query the INTX portfolio. Stub for now.
        return {}

    async def get_balances(self) -> dict[str, Decimal]:
        """Get account balances keyed by currency."""
        sdk = self._get_sdk_client()
        resp = sdk.get_accounts()
        balances: dict[str, Decimal] = {}
        accounts = getattr(resp, "accounts", [])
        for acct in accounts:
            currency = getattr(acct, "currency", None)
            available = getattr(acct, "available_balance", None)
            if currency and available:
                value = getattr(available, "value", "0")
                balances[currency] = Decimal(str(value))
        return balances

    async def get_fills(self, since: datetime) -> list[Fill]:
        """Get fills since a given timestamp."""
        sdk = self._get_sdk_client()
        ts = since.strftime("%Y-%m-%dT%H:%M:%SZ")
        resp = sdk.get_fills(start_sequence_timestamp=ts)
        fills: list[Fill] = []
        raw_fills = getattr(resp, "fills", [])
        for f in raw_fills:
            fills.append(
                Fill(
                    fill_id=getattr(f, "trade_id", str(uuid.uuid4())),
                    order_id=getattr(f, "order_id", ""),
                    symbol=getattr(f, "product_id", "").replace("-USD", "").replace("-PERP-INTX", ""),
                    venue=Venue.COINBASE_SPOT,
                    side=OrderSide.BUY if getattr(f, "side", "").upper() == "BUY" else OrderSide.SELL,
                    price=Decimal(str(getattr(f, "price", "0"))),
                    quantity=Decimal(str(getattr(f, "size", "0"))),
                    fee=Decimal(str(getattr(f, "commission", "0"))),
                    fee_currency="USD",
                    filled_at=datetime.now(tz=timezone.utc),
                    is_maker=getattr(f, "liquidity_indicator", "") == "MAKER",
                )
            )
        return fills

    async def get_orderbook(self, product_id: str, depth: int = 5) -> OrderBook:
        """Get top-of-book for a product."""
        sdk = self._get_sdk_client()
        resp = sdk.get_product_book(product_id=product_id, limit=depth)
        pricebook = getattr(resp, "pricebook", resp)
        bids = getattr(pricebook, "bids", [])
        asks = getattr(pricebook, "asks", [])
        best_bid = Decimal(str(getattr(bids[0], "price", "0"))) if bids else Decimal("0")
        best_ask = Decimal(str(getattr(asks[0], "price", "0"))) if asks else Decimal("0")
        return OrderBook(
            product_id=product_id,
            best_bid=best_bid,
            best_ask=best_ask,
            timestamp=datetime.now(tz=timezone.utc),
        )

    async def close(self) -> None:
        """Clean up resources."""
        await self.disconnect_ws()
        self._sdk = None

    # ── WebSocket ─────────────────────────────────────────────────

    def _generate_jwt(self) -> str:
        """Generate a short-lived JWT for WebSocket auth."""
        now = int(time.time())
        payload = {
            "sub": self._api_key,
            "iss": "cdp",
            "nbf": now,
            "exp": now + 120,
        }
        headers = {
            "kid": self._api_key,
            "nonce": secrets.token_hex(16),
            "typ": "JWT",
        }
        return pyjwt.encode(payload, self._api_secret, algorithm="ES256", headers=headers)

    async def connect_ws(self) -> None:
        """Connect to the Coinbase private WebSocket feed."""
        if self._ws_connected:
            return
        self._ws_task = asyncio.create_task(self._ws_loop())

    async def disconnect_ws(self) -> None:
        """Disconnect the WebSocket feed."""
        self._ws_connected = False
        if self._ws:
            await self._ws.close()
            self._ws = None
        if self._ws_task:
            self._ws_task.cancel()
            self._ws_task = None

    async def _ws_loop(self) -> None:
        """WebSocket event loop with auto-reconnect and JWT refresh."""
        while True:
            try:
                token = self._generate_jwt()
                async with websockets.connect(
                    _WS_URL,
                    additional_headers={"Authorization": f"Bearer {token}"},
                ) as ws:
                    self._ws = ws
                    self._ws_connected = True

                    # Subscribe to user channel
                    subscribe_msg = json.dumps({
                        "type": "subscribe",
                        "channel": "user",
                        "jwt": token,
                    })
                    await ws.send(subscribe_msg)

                    last_refresh = time.time()
                    async for raw_msg in ws:
                        # JWT refresh
                        if time.time() - last_refresh > _JWT_REFRESH_INTERVAL:
                            token = self._generate_jwt()
                            refresh_msg = json.dumps({
                                "type": "subscribe",
                                "channel": "user",
                                "jwt": token,
                            })
                            await ws.send(refresh_msg)
                            last_refresh = time.time()

                        msg = json.loads(raw_msg)
                        await self._handle_ws_message(msg)

            except websockets.ConnectionClosed:
                logger.warning("Coinbase WS disconnected, reconnecting in 5s...")
                self._ws_connected = False
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Coinbase WS error, reconnecting in 10s...")
                self._ws_connected = False
                await asyncio.sleep(10)

    async def _handle_ws_message(self, msg: dict) -> None:
        """Dispatch incoming WS messages to registered callbacks."""
        channel = msg.get("channel", "")
        events = msg.get("events", [])

        for event in events:
            event_type = event.get("type", "")

            if event_type == "fill":
                for order_data in event.get("orders", []):
                    fill = Fill(
                        fill_id=str(uuid.uuid4()),
                        order_id=order_data.get("order_id", ""),
                        symbol=order_data.get("product_id", "").replace("-USD", "").replace("-PERP-INTX", ""),
                        venue=Venue.COINBASE_SPOT,
                        side=OrderSide.BUY if order_data.get("side", "").upper() == "BUY" else OrderSide.SELL,
                        price=Decimal(str(order_data.get("avg_price", "0"))),
                        quantity=Decimal(str(order_data.get("filled_size", "0"))),
                        fee=Decimal(str(order_data.get("total_fees", "0"))),
                        fee_currency="USD",
                        filled_at=datetime.now(tz=timezone.utc),
                        is_maker=False,
                    )
                    for cb in self._fill_callbacks:
                        await cb(fill)

            elif event_type == "update":
                for order_data in event.get("orders", []):
                    exchange_id = order_data.get("order_id", "")
                    raw_status = order_data.get("status", "PENDING")
                    status = _STATUS_MAP.get(raw_status, OrderStatusEnum.PENDING)
                    for cb in self._order_callbacks:
                        await cb(status, exchange_id)

    def on_fill(self, callback: Callable[[Fill], Awaitable[None]]) -> None:
        """Register a fill callback."""
        self._fill_callbacks.append(callback)

    def on_order_update(
        self, callback: Callable[[OrderStatusEnum, str], Awaitable[None]]
    ) -> None:
        """Register an order-update callback."""
        self._order_callbacks.append(callback)
