"""Kraken Futures venue client — HMAC-SHA512 auth, PF_*USD perpetuals."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional

import httpx

from src.config import KRAKEN_SYMBOL_MAP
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

BASE_URL = "https://futures.kraken.com/derivatives/api/v3"
WS_URL = "wss://futures.kraken.com/ws/v1"


class KrakenClient(AbstractVenueClient):
    """Kraken Futures venue client for PF_*USD perpetual contracts."""

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        *,
        base_url: str = BASE_URL,
        timeout: float = 10.0,
    ) -> None:
        self._api_key = api_key
        self._api_secret = api_secret  # base64-encoded secret
        self._base_url = base_url.rstrip("/")
        self._http = httpx.AsyncClient(base_url=self._base_url, timeout=timeout)
        self._connected = False
        self._fill_callbacks: list[Callable[[Fill], Awaitable[None]]] = []
        self._order_callbacks: list[Callable[[OrderStatusEnum, str], Awaitable[None]]] = []

    # ── Properties ────────────────────────────────────────────────

    @property
    def venue_name(self) -> str:
        return "Kraken Futures"

    @property
    def is_connected(self) -> bool:
        return self._connected

    # ── Symbol mapping ────────────────────────────────────────────

    def get_product_id(self, symbol: str) -> str:
        """Map internal symbol to Kraken product ID. Falls back to PF_{SYMBOL}USD."""
        return KRAKEN_SYMBOL_MAP.get(symbol, f"PF_{symbol}USD")

    # ── Auth / signing ────────────────────────────────────────────

    def _sign(self, post_data: str, endpoint_path: str) -> str:
        """Kraken Futures HMAC-SHA512 signature.

        1. SHA-256(postData + nonce + endpointPath)
        2. HMAC-SHA512(decoded_secret, sha256_digest)
        3. base64-encode the result
        """
        # nonce is embedded in post_data for real requests; for signing we
        # concatenate as specified by the API docs.
        sha256_hash = hashlib.sha256(
            (post_data + endpoint_path).encode("utf-8")
        ).digest()
        secret_bytes = base64.b64decode(self._api_secret)
        mac = hmac.new(secret_bytes, sha256_hash, hashlib.sha512)
        return base64.b64encode(mac.digest()).decode("utf-8")

    def _auth_headers(self, post_data: str, endpoint_path: str) -> dict[str, str]:
        """Build authentication headers for a request."""
        nonce = str(int(time.time() * 1_000))
        data_with_nonce = post_data + f"&nonce={nonce}" if post_data else f"nonce={nonce}"
        sig = self._sign(data_with_nonce, endpoint_path)
        return {
            "APIKey": self._api_key,
            "Authent": sig,
            "Nonce": nonce,
        }

    # ── Order helpers ─────────────────────────────────────────────

    def _build_order_payload(self, order: Order) -> dict:
        """Convert an Order model to Kraken sendorder payload."""
        payload: dict = {
            "symbol": self.get_product_id(order.symbol),
            "side": order.side.value,
            "size": float(order.quantity),
            "orderType": "lmt" if order.order_type == OrderType.LIMIT else "ioc",
        }
        if order.limit_price is not None:
            payload["limitPrice"] = float(order.limit_price)
        if order.client_order_id:
            payload["cliOrdId"] = order.client_order_id
        return payload

    # ── REST: place / cancel / status ─────────────────────────────

    async def place_order(self, order: Order) -> OrderResult:
        """Submit an order via POST /sendorder."""
        endpoint = "/derivatives/api/v3/sendorder"
        payload = self._build_order_payload(order)
        post_data = "&".join(f"{k}={v}" for k, v in payload.items())
        headers = self._auth_headers(post_data, endpoint)
        try:
            resp = await self._http.post("/sendorder", data=payload, headers=headers)
            resp.raise_for_status()
            body = resp.json()
            if body.get("result") == "success":
                status = body.get("sendStatus", {})
                return OrderResult(
                    success=True,
                    order_id=order.order_id,
                    exchange_order_id=status.get("order_id", ""),
                )
            return OrderResult(
                success=False,
                order_id=order.order_id,
                error_message=body.get("error", str(body)),
            )
        except httpx.HTTPStatusError as exc:
            return OrderResult(
                success=False,
                order_id=order.order_id,
                error_message=f"HTTP {exc.response.status_code}: {exc.response.text}",
            )

    async def cancel_order(self, order_id: str) -> CancelResult:
        """Cancel an order via POST /cancelorder."""
        endpoint = "/derivatives/api/v3/cancelorder"
        post_data = f"order_id={order_id}"
        headers = self._auth_headers(post_data, endpoint)
        try:
            resp = await self._http.post(
                "/cancelorder", data={"order_id": order_id}, headers=headers,
            )
            resp.raise_for_status()
            body = resp.json()
            return CancelResult(success=body.get("result") == "success")
        except httpx.HTTPStatusError as exc:
            return CancelResult(
                success=False,
                error_message=f"HTTP {exc.response.status_code}: {exc.response.text}",
            )

    async def get_order_status(self, order_id: str) -> OrderStatusEnum:
        """Query order status via GET /orders/status."""
        endpoint = "/derivatives/api/v3/orders/status"
        headers = self._auth_headers(f"orderIds={order_id}", endpoint)
        resp = await self._http.get(
            "/orders/status", params={"orderIds": order_id}, headers=headers,
        )
        resp.raise_for_status()
        body = resp.json()
        orders = body.get("orders", [])
        if not orders:
            return OrderStatusEnum.FAILED
        raw = orders[0].get("status", "").lower()
        mapping = {
            "placed": OrderStatusEnum.SUBMITTED,
            "partiallyFilled": OrderStatusEnum.PARTIAL,
            "filled": OrderStatusEnum.FILLED,
            "cancelled": OrderStatusEnum.CANCELLED,
        }
        return mapping.get(raw, OrderStatusEnum.PENDING)

    # ── REST: positions / balances / fills / orderbook ─────────────

    async def get_positions(self) -> dict[str, Position]:
        """Get open positions via GET /openpositions."""
        endpoint = "/derivatives/api/v3/openpositions"
        headers = self._auth_headers("", endpoint)
        resp = await self._http.get("/openpositions", headers=headers)
        resp.raise_for_status()
        body = resp.json()
        result: dict[str, Position] = {}
        # Reverse lookup: product_id -> internal symbol
        reverse_map = {v: k for k, v in KRAKEN_SYMBOL_MAP.items()}
        for pos in body.get("openPositions", []):
            product = pos.get("symbol", "")
            symbol = reverse_map.get(product, product.replace("PF_", "").replace("USD", ""))
            side = OrderSide.BUY if pos.get("side") == "long" else OrderSide.SELL
            result[symbol] = Position(
                symbol=symbol,
                venue=Venue.KRAKEN_FUTURES,
                side=side,
                quantity=Decimal(str(pos.get("size", 0))),
                entry_price=Decimal(str(pos.get("price", 0))),
                product_id=product,
            )
        return result

    async def get_balances(self) -> dict[str, Decimal]:
        """Get account balances via GET /accounts."""
        endpoint = "/derivatives/api/v3/accounts"
        headers = self._auth_headers("", endpoint)
        resp = await self._http.get("/accounts", headers=headers)
        resp.raise_for_status()
        body = resp.json()
        balances: dict[str, Decimal] = {}
        for acct in body.get("accounts", {}).values():
            currency = acct.get("currency", "USD").upper()
            balances[currency] = Decimal(str(acct.get("availableBalance", 0)))
        return balances

    async def get_fills(self, since: datetime) -> list[Fill]:
        """Get trade fills via GET /fills."""
        endpoint = "/derivatives/api/v3/fills"
        ts_ms = int(since.timestamp() * 1_000)
        params = {"lastFillTime": ts_ms}
        headers = self._auth_headers(f"lastFillTime={ts_ms}", endpoint)
        resp = await self._http.get("/fills", params=params, headers=headers)
        resp.raise_for_status()
        body = resp.json()
        reverse_map = {v: k for k, v in KRAKEN_SYMBOL_MAP.items()}
        fills: list[Fill] = []
        for f in body.get("fills", []):
            product = f.get("symbol", "")
            symbol = reverse_map.get(product, product.replace("PF_", "").replace("USD", ""))
            fills.append(Fill(
                fill_id=f.get("fill_id", ""),
                order_id=f.get("order_id", ""),
                symbol=symbol,
                venue=Venue.KRAKEN_FUTURES,
                side=OrderSide.BUY if f.get("side") == "buy" else OrderSide.SELL,
                price=Decimal(str(f.get("price", 0))),
                quantity=Decimal(str(f.get("size", 0))),
                fee=Decimal(str(f.get("fee", 0))),
                fee_currency="USD",
                filled_at=datetime.fromtimestamp(
                    f.get("fillTime", 0) / 1_000, tz=timezone.utc,
                ),
                is_maker=f.get("fillType", "") == "maker",
            ))
        return fills

    async def get_orderbook(self, product_id: str, depth: int = 5) -> OrderBook:
        """Get top-of-book via GET /orderbook."""
        resp = await self._http.get("/orderbook", params={"symbol": product_id})
        resp.raise_for_status()
        body = resp.json().get("orderBook", {})
        bids = body.get("bids", [])
        asks = body.get("asks", [])
        return OrderBook(
            product_id=product_id,
            best_bid=Decimal(str(bids[0][0])) if bids else Decimal("0"),
            best_ask=Decimal(str(asks[0][0])) if asks else Decimal("0"),
            timestamp=datetime.now(tz=timezone.utc),
        )

    async def close(self) -> None:
        """Shut down the HTTP client."""
        await self._http.aclose()
        self._connected = False

    # ── WebSocket (stub — challenge-based auth) ───────────────────

    async def connect_ws(self) -> None:
        """Connect to Kraken Futures private WebSocket feed.

        Uses challenge-based auth: send api_key, receive challenge,
        sign challenge with HMAC-SHA512, send signed_challenge back.
        """
        logger.info("Kraken WS connect requested (not yet implemented)")
        self._connected = True

    async def disconnect_ws(self) -> None:
        """Disconnect the private WebSocket feed."""
        logger.info("Kraken WS disconnect requested")
        self._connected = False

    def on_fill(self, callback: Callable[[Fill], Awaitable[None]]) -> None:
        self._fill_callbacks.append(callback)

    def on_order_update(
        self, callback: Callable[[OrderStatusEnum, str], Awaitable[None]],
    ) -> None:
        self._order_callbacks.append(callback)
