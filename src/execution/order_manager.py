"""TWAP order manager — splits trades into time-weighted slices with retry logic."""
from __future__ import annotations

import asyncio
import logging
import uuid
from decimal import Decimal, ROUND_DOWN

from src.execution.config import RetryConfig, TwapConfig
from src.execution.models import (
    CancelResult,
    Order,
    OrderResult,
    OrderSide,
    OrderStatusEnum,
    OrderType,
    PlannedTrade,
)
from src.execution.store import ExecutionStore
from src.execution.venues.base import AbstractVenueClient

logger = logging.getLogger(__name__)

_QUANTIZE_8 = Decimal("0.00000001")
_QUANTIZE_2 = Decimal("0.01")
_BPS = Decimal("10000")
_POLL_INTERVAL_SECONDS = 5


class OrderManager:
    """Executes PlannedTrades via TWAP slicing with limit-then-market fallback."""

    def __init__(
        self,
        store: ExecutionStore,
        twap_config: TwapConfig,
        retry_config: RetryConfig,
    ) -> None:
        self._store = store
        self._twap = twap_config
        self._retry = retry_config

    # ── Static helpers ────────────────────────────────────────────

    @staticmethod
    def compute_slices(total_quantity: Decimal, n_slices: int) -> list[Decimal]:
        """Split *total_quantity* into *n_slices* pieces.

        Each slice is quantized to 8 decimal places (ROUND_DOWN).
        Any remainder from rounding is added to the last slice so the
        sum equals *total_quantity* exactly.
        """
        if n_slices <= 0:
            raise ValueError("n_slices must be positive")

        base = (total_quantity / n_slices).quantize(_QUANTIZE_8, rounding=ROUND_DOWN)
        slices = [base] * n_slices
        remainder = total_quantity - base * n_slices
        slices[-1] += remainder
        return slices

    @staticmethod
    def compute_limit_price(
        mid_price: Decimal,
        side: OrderSide,
        offset_bps: int,
    ) -> Decimal:
        """Compute a limit price offset from *mid_price* by *offset_bps*.

        BUY  -> mid + offset  (willing to pay slightly more)
        SELL -> mid - offset  (willing to receive slightly less)
        """
        offset = mid_price * Decimal(offset_bps) / _BPS
        if side == OrderSide.BUY:
            price = mid_price + offset
        else:
            price = mid_price - offset
        return price.quantize(_QUANTIZE_2)

    # ── Core execution ────────────────────────────────────────────

    async def execute_twap(
        self,
        trade: PlannedTrade,
        plan_id: str,
        venue: AbstractVenueClient,
    ) -> list[str]:
        """Execute a single PlannedTrade as N TWAP slices.

        Returns a list of order_ids created during execution.
        """
        total_qty = Decimal(str(trade.contracts))
        slices = self.compute_slices(total_qty, self._twap.n_slices)
        slice_window = (self._twap.window_minutes * 60) / self._twap.n_slices

        order_ids: list[str] = []

        for i, qty in enumerate(slices):
            order_id = str(uuid.uuid4())
            client_order_id = str(uuid.uuid4())

            # Fetch current mid price for limit computation
            book = await venue.get_orderbook(trade.product_id)
            limit_price = self.compute_limit_price(
                book.mid_price, trade.side, self._twap.limit_offset_bps,
            )

            order = Order(
                order_id=order_id,
                plan_id=plan_id,
                client_order_id=client_order_id,
                symbol=trade.symbol,
                venue=trade.venue,
                side=trade.side,
                order_type=OrderType.LIMIT,
                quantity=qty,
                limit_price=limit_price,
            )

            # Persist to store
            self._store.insert_order(
                order_id=order.order_id,
                plan_id=plan_id,
                client_order_id=order.client_order_id,
                symbol=order.symbol,
                venue=order.venue.value,
                side=order.side.value,
                order_type=order.order_type.value,
                quantity=float(order.quantity),
                limit_price=float(order.limit_price) if order.limit_price else None,
            )

            # Place with retry
            result = await self._place_with_retry(venue, order)

            if not result.success:
                self._store.update_order_status(
                    order_id, OrderStatusEnum.FAILED.value,
                    error_message=result.error_message,
                )
                order_ids.append(order_id)
                logger.error(
                    "Slice %d/%d FAILED for %s: %s",
                    i + 1, len(slices), trade.symbol, result.error_message,
                )
                continue

            exchange_oid = result.exchange_order_id or ""
            self._store.update_order_status(
                order_id, OrderStatusEnum.SUBMITTED.value,
                exchange_order_id=exchange_oid,
            )

            # Wait for fill within the slice window
            filled = await self._wait_for_fill(venue, exchange_oid, timeout=slice_window)

            if filled:
                self._store.update_order_status(
                    order_id, OrderStatusEnum.FILLED.value,
                    filled_quantity=float(qty),
                )
            elif self._twap.market_fallback:
                # Cancel limit, replace with market
                await venue.cancel_order(exchange_oid)
                self._store.update_order_status(
                    order_id, OrderStatusEnum.CANCELLED.value,
                )

                market_order_id = str(uuid.uuid4())
                market_client_id = str(uuid.uuid4())
                market_order = Order(
                    order_id=market_order_id,
                    plan_id=plan_id,
                    client_order_id=market_client_id,
                    symbol=trade.symbol,
                    venue=trade.venue,
                    side=trade.side,
                    order_type=OrderType.MARKET,
                    quantity=qty,
                    parent_order_id=order_id,
                )
                self._store.insert_order(
                    order_id=market_order.order_id,
                    plan_id=plan_id,
                    client_order_id=market_order.client_order_id,
                    symbol=market_order.symbol,
                    venue=market_order.venue.value,
                    side=market_order.side.value,
                    order_type=market_order.order_type.value,
                    quantity=float(market_order.quantity),
                    parent_order_id=order_id,
                )

                mkt_result = await self._place_with_retry(venue, market_order)
                if mkt_result.success:
                    self._store.update_order_status(
                        market_order_id, OrderStatusEnum.FILLED.value,
                        exchange_order_id=mkt_result.exchange_order_id,
                        filled_quantity=float(qty),
                    )
                else:
                    self._store.update_order_status(
                        market_order_id, OrderStatusEnum.FAILED.value,
                        error_message=mkt_result.error_message,
                    )

                order_ids.append(market_order_id)
            else:
                # No market fallback — cancel and mark failed
                await venue.cancel_order(exchange_oid)
                self._store.update_order_status(
                    order_id, OrderStatusEnum.CANCELLED.value,
                )

            order_ids.append(order_id)

        return order_ids

    # ── Internal helpers ──────────────────────────────────────────

    async def _place_with_retry(
        self,
        venue: AbstractVenueClient,
        order: Order,
    ) -> OrderResult:
        """Place an order with exponential backoff retries."""
        last_error = ""
        for attempt in range(self._retry.max_attempts):
            try:
                result = await venue.place_order(order)
                if result.success:
                    return result
                last_error = result.error_message or "unknown error"
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)

            # Backoff before next attempt
            if attempt < self._retry.max_attempts - 1:
                backoff_idx = min(attempt, len(self._retry.backoff_seconds) - 1)
                await asyncio.sleep(self._retry.backoff_seconds[backoff_idx])

        return OrderResult(success=False, error_message=f"exhausted {self._retry.max_attempts} retries: {last_error}")

    async def _wait_for_fill(
        self,
        venue: AbstractVenueClient,
        exchange_order_id: str,
        timeout: float,
    ) -> bool:
        """Poll order status until FILLED or timeout.

        Returns True if the order reached FILLED status within *timeout* seconds.
        """
        elapsed = 0.0
        while elapsed < timeout:
            status = await venue.get_order_status(exchange_order_id)
            if status == OrderStatusEnum.FILLED:
                return True
            if status in (OrderStatusEnum.CANCELLED, OrderStatusEnum.FAILED):
                return False
            await asyncio.sleep(_POLL_INTERVAL_SECONDS)
            elapsed += _POLL_INTERVAL_SECONDS
        return False
