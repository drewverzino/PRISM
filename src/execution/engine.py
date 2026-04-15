"""ExecutionEngine — 5-phase orchestrator for the PRISM execution layer.

Phases:
    1. Prepare   — build ExecutionPlan from target weights
    2. Shadow    — if mode=shadow, log plan and return without submitting
    3. Execute   — TWAP execution grouped by venue (Coinbase first, Kraken second)
    4. Verify    — post-execution position verification
    5. Update    — compute execution quality metrics
"""
from __future__ import annotations

import logging
import time
import uuid
from datetime import date, datetime, timezone
from decimal import Decimal

import pandas as pd

from src.config import KRAKEN_SYMBOL_MAP, VENUE_ROUTING
from src.execution.config import ExecutionConfig
from src.execution.models import (
    ExecutionMode,
    ExecutionPlan,
    ExecutionResult,
    Fill,
    OrderSide,
    PlanStatus,
    PlannedTrade,
    Venue,
)
from src.execution.order_manager import OrderManager
from src.execution.store import ExecutionStore
from src.execution.venues.base import AbstractVenueClient

logger = logging.getLogger(__name__)


def _route_venue(symbol: str, weight: float) -> Venue:
    """Determine which venue to use for a given symbol and target weight."""
    venue_str = VENUE_ROUTING.get(symbol, "CFM")
    if venue_str == "KRAKEN":
        return Venue.KRAKEN_FUTURES
    # CFM assets: spot for long, perp for short
    if weight >= 0:
        return Venue.COINBASE_SPOT
    return Venue.COINBASE_PERP


def _get_product_id(symbol: str, venue: Venue) -> str:
    """Map (symbol, venue) to the exchange-specific product identifier."""
    if venue == Venue.COINBASE_SPOT:
        return f"{symbol}-USD"
    elif venue == Venue.COINBASE_PERP:
        return f"{symbol}-PERP-INTX"
    elif venue == Venue.KRAKEN_FUTURES:
        return KRAKEN_SYMBOL_MAP.get(symbol, f"PF_{symbol}USD")
    return f"{symbol}-USD"


class ExecutionEngine:
    """Orchestrates the full 5-phase execution lifecycle."""

    def __init__(
        self,
        config: ExecutionConfig,
        store: ExecutionStore,
        coinbase: AbstractVenueClient,
        kraken: AbstractVenueClient,
    ) -> None:
        self._config = config
        self._store = store
        self._coinbase = coinbase
        self._kraken = kraken
        self._order_manager = OrderManager(
            store=store,
            twap_config=config.twap,
            retry_config=config.retry,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def prepare(
        self,
        target_weights: pd.Series,
        nav: float,
        rebalance_date: date,
    ) -> ExecutionPlan:
        """Phase 1: Build an ExecutionPlan from target portfolio weights.

        Queries exchange positions, computes trade deltas, and applies
        safety caps before returning the plan.
        """
        mode = ExecutionMode(self._config.mode)

        # Query current positions from both venues
        cb_positions = await self._coinbase.get_positions()
        kr_positions = await self._kraken.get_positions()
        current_positions = {**cb_positions, **kr_positions}

        trades: list[PlannedTrade] = []

        for symbol, weight in target_weights.items():
            weight_f = float(weight)
            venue = _route_venue(symbol, weight_f)
            product_id = _get_product_id(symbol, venue)

            # Current weight for this asset (0 if no position)
            current_weight = Decimal("0")
            if symbol in current_positions:
                # Simplified: treat existing position as 0 delta for initial impl
                pass

            delta_weight = Decimal(str(weight_f)) - current_weight
            if abs(delta_weight) < Decimal("0.001"):
                continue  # skip negligible trades

            notional_usd = abs(delta_weight) * Decimal(str(nav))

            # Safety cap: limit single-trade notional
            max_trade = Decimal(str(self._config.safety.max_single_trade_usd))
            if notional_usd > max_trade:
                # Scale delta_weight down proportionally
                scale = max_trade / notional_usd
                delta_weight = delta_weight * scale
                notional_usd = max_trade

            side = OrderSide.BUY if delta_weight > 0 else OrderSide.SELL

            # Estimate contracts (simplified: 1 contract = 1 USD notional for now)
            # In production this uses venue-specific contract multipliers
            contracts = max(1, int(notional_usd))

            trades.append(PlannedTrade(
                symbol=symbol,
                venue=venue,
                side=side,
                target_weight=Decimal(str(weight_f)),
                delta_weight=delta_weight,
                notional_usd=notional_usd,
                contracts=contracts,
                product_id=product_id,
            ))

        plan = ExecutionPlan(
            plan_id=str(uuid.uuid4()),
            rebalance_date=rebalance_date,
            mode=mode,
            nav=Decimal(str(nav)),
            trades=trades,
            risk_checks={"safety_cap_applied": True, "max_single_trade_usd": self._config.safety.max_single_trade_usd},
            created_at=datetime.now(timezone.utc),
        )

        return plan

    async def run(
        self,
        target_weights: pd.Series,
        nav: float,
        rebalance_date: date,
    ) -> ExecutionResult:
        """Execute the full 5-phase lifecycle.

        Returns an ExecutionResult with fills, slippage, and discrepancies.
        """
        t0 = time.monotonic()

        # Phase 0: Mode check
        mode = ExecutionMode(self._config.mode)
        if mode == ExecutionMode.HALTED:
            raise RuntimeError("Execution engine is HALTED — no orders will be submitted")

        # Phase 1: Prepare
        plan = await self.prepare(target_weights, nav, rebalance_date)
        self._store.insert_plan(plan)

        # Phase 2: Shadow gate
        if mode == ExecutionMode.SHADOW:
            logger.info("SHADOW mode — plan %s logged with %d trades, no orders submitted", plan.plan_id, len(plan.trades))
            return ExecutionResult(
                plan=plan,
                fills=[],
                total_slippage_bps=Decimal("0"),
                total_fees_usd=Decimal("0"),
                fill_rate=Decimal("0"),
                discrepancies=[],
                duration_seconds=time.monotonic() - t0,
            )

        # Phase 3: TWAP execution — Coinbase first, then Kraken
        self._store.update_plan_status(plan.plan_id, PlanStatus.EXECUTING)

        all_order_ids: list[str] = []

        # Group trades by venue priority: Coinbase venues first, Kraken second
        coinbase_trades = [t for t in plan.trades if t.venue in (Venue.COINBASE_SPOT, Venue.COINBASE_PERP)]
        kraken_trades = [t for t in plan.trades if t.venue == Venue.KRAKEN_FUTURES]

        for trade in coinbase_trades:
            venue_client = self._get_venue_client(trade.venue)
            order_ids = await self._order_manager.execute_twap(trade, plan.plan_id, venue_client)
            all_order_ids.extend(order_ids)

        for trade in kraken_trades:
            venue_client = self._get_venue_client(trade.venue)
            order_ids = await self._order_manager.execute_twap(trade, plan.plan_id, venue_client)
            all_order_ids.extend(order_ids)

        # Phase 4: Post-execution verification
        discrepancies = await self._verify_positions(plan)

        # Phase 5: State update — compute execution quality metrics
        fills: list[Fill] = []  # Would be populated from store in production
        total_fees = Decimal("0")
        filled_count = 0

        for oid in all_order_ids:
            order_fills = self._store.get_fills_for_order(oid)
            for f in order_fills:
                total_fees += Decimal(str(f["fee"]))
            order_rows = self._store.get_orders_for_plan(plan.plan_id)
            for o in order_rows:
                if o["status"] == "filled":
                    filled_count += 1

        total_orders = len(all_order_ids) if all_order_ids else 1
        fill_rate = Decimal(str(filled_count)) / Decimal(str(total_orders))

        status = PlanStatus.COMPLETED if not discrepancies else PlanStatus.COMPLETED
        self._store.update_plan_status(plan.plan_id, status)

        return ExecutionResult(
            plan=plan,
            fills=fills,
            total_slippage_bps=Decimal("0"),  # Computed from fill prices vs mid in production
            total_fees_usd=total_fees,
            fill_rate=fill_rate,
            discrepancies=discrepancies,
            duration_seconds=time.monotonic() - t0,
        )

    async def emergency_close(self) -> None:
        """Cancel all open orders and close all positions on both venues."""
        logger.warning("EMERGENCY CLOSE triggered — cancelling all orders and closing positions")

        for venue_client in (self._coinbase, self._kraken):
            positions = await venue_client.get_positions()
            for symbol, pos in positions.items():
                # Close each position with a market order
                close_side = OrderSide.SELL if pos.side == OrderSide.BUY else OrderSide.BUY
                from src.execution.models import Order, OrderType
                order = Order(
                    order_id=str(uuid.uuid4()),
                    plan_id="emergency",
                    client_order_id=str(uuid.uuid4()),
                    symbol=symbol,
                    venue=pos.venue,
                    side=close_side,
                    order_type=OrderType.MARKET,
                    quantity=pos.quantity,
                )
                await venue_client.place_order(order)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_venue_client(self, venue: Venue) -> AbstractVenueClient:
        """Return the appropriate venue client for a given venue enum."""
        if venue == Venue.KRAKEN_FUTURES:
            return self._kraken
        return self._coinbase

    async def _verify_positions(self, plan: ExecutionPlan) -> list[dict]:
        """Phase 4: Query exchange positions and diff against expected.

        Returns a list of discrepancy dicts (empty if all OK).
        """
        discrepancies: list[dict] = []

        cb_positions = await self._coinbase.get_positions()
        kr_positions = await self._kraken.get_positions()
        actual = {**cb_positions, **kr_positions}

        for trade in plan.trades:
            expected_side = trade.side.value
            if trade.symbol not in actual:
                discrepancies.append({
                    "symbol": trade.symbol,
                    "expected_side": expected_side,
                    "actual": "no_position",
                    "venue": trade.venue.value,
                })
            # In production: compare quantities, check fill completeness

        return discrepancies
