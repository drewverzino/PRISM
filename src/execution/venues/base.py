"""Abstract base class for exchange venue clients."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from datetime import datetime
from decimal import Decimal
from typing import Optional

from src.execution.models import (
    CancelResult,
    Fill,
    Order,
    OrderBook,
    OrderResult,
    OrderStatusEnum,
    Position,
)


class AbstractVenueClient(ABC):
    """Interface that all venue clients must implement."""

    @property
    @abstractmethod
    def venue_name(self) -> str:
        """Human-readable venue name for logging."""

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Whether the REST client is authenticated and ready."""

    # ── REST methods ───────────────────────────────────────────────

    @abstractmethod
    async def place_order(self, order: Order) -> OrderResult:
        """Submit an order to the exchange. Returns OrderResult with exchange_order_id."""

    @abstractmethod
    async def cancel_order(self, order_id: str) -> CancelResult:
        """Cancel an open order by exchange_order_id."""

    @abstractmethod
    async def get_order_status(self, order_id: str) -> OrderStatusEnum:
        """Query current status of an order by exchange_order_id."""

    @abstractmethod
    async def get_positions(self) -> dict[str, Position]:
        """Get all open positions. Keys are internal symbols (BTC, ETH, ...)."""

    @abstractmethod
    async def get_balances(self) -> dict[str, Decimal]:
        """Get account balances. Keys are currency codes (USD, BTC, ...)."""

    @abstractmethod
    async def get_fills(self, since: datetime) -> list[Fill]:
        """Get trade fills since a given timestamp."""

    @abstractmethod
    async def get_orderbook(self, product_id: str, depth: int = 5) -> OrderBook:
        """Get top-of-book snapshot for mid-price computation."""

    @abstractmethod
    async def close(self) -> None:
        """Clean up HTTP client resources."""

    # ── WebSocket methods ──────────────────────────────────────────

    @abstractmethod
    async def connect_ws(self) -> None:
        """Connect to the private WebSocket feed."""

    @abstractmethod
    async def disconnect_ws(self) -> None:
        """Disconnect the private WebSocket feed."""

    @abstractmethod
    def on_fill(self, callback: Callable[[Fill], Awaitable[None]]) -> None:
        """Register a callback for real-time fill events."""

    @abstractmethod
    def on_order_update(self, callback: Callable[[OrderStatusEnum, str], Awaitable[None]]) -> None:
        """Register a callback for order status changes. Args: (new_status, exchange_order_id)."""
