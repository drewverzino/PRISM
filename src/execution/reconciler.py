"""Reconciler — periodic position drift detection and kill switch enforcement."""
from __future__ import annotations

import json
import logging
import uuid
from decimal import Decimal

from src.execution.config import ReconciliationConfig
from src.execution.models import (
    Order,
    OrderSide,
    OrderType,
    ReconciliationStatus,
)
from src.execution.store import ExecutionStore
from src.execution.venues.base import AbstractVenueClient

logger = logging.getLogger(__name__)


class Reconciler:
    """Compares actual exchange positions against expected, classifies drift, persists snapshots."""

    def __init__(
        self,
        store: ExecutionStore,
        coinbase: AbstractVenueClient,
        kraken: AbstractVenueClient,
        config: ReconciliationConfig | None = None,
        expected_positions: dict[str, Decimal] | None = None,
    ) -> None:
        self._store = store
        self._coinbase = coinbase
        self._kraken = kraken
        self._config = config or ReconciliationConfig()
        self._expected = expected_positions or {}

    async def run_once(self) -> ReconciliationStatus:
        """Query both venues, diff against expected positions, persist snapshot, return worst status."""
        # Gather actual positions from both venues
        cb_positions = await self._coinbase.get_positions()
        kr_positions = await self._kraken.get_positions()

        # Merge into a single actual quantity map
        actual: dict[str, Decimal] = {}
        for sym, pos in cb_positions.items():
            actual[sym] = actual.get(sym, Decimal("0")) + pos.quantity
        for sym, pos in kr_positions.items():
            actual[sym] = actual.get(sym, Decimal("0")) + pos.quantity

        # Compute discrepancies for every symbol in the union of actual and expected
        all_symbols = set(actual.keys()) | set(self._expected.keys())
        discrepancies: list[dict] = []
        worst = ReconciliationStatus.OK

        for sym in sorted(all_symbols):
            act_qty = actual.get(sym, Decimal("0"))
            exp_qty = self._expected.get(sym, Decimal("0"))
            diff = abs(act_qty - exp_qty)

            if exp_qty == Decimal("0"):
                # Expected nothing — any actual holding is 100% drift
                drift_pct = float(100) if act_qty != Decimal("0") else float(0)
            else:
                drift_pct = float(diff / abs(exp_qty) * 100)

            status = self._classify(drift_pct)
            discrepancies.append({
                "symbol": sym,
                "actual": str(act_qty),
                "expected": str(exp_qty),
                "drift_pct": drift_pct,
                "status": status.value,
            })

            if self._severity(status) > self._severity(worst):
                worst = status

        # Gather balances for the snapshot
        cb_balances = await self._coinbase.get_balances()
        kr_balances = await self._kraken.get_balances()
        all_balances = {k: str(v) for k, v in {**cb_balances, **kr_balances}.items()}

        # Persist reconciliation snapshot
        snapshot_id = str(uuid.uuid4())
        self._store.insert_reconciliation_snapshot(
            snapshot_id=snapshot_id,
            venue="all",
            positions_json=json.dumps({s: str(q) for s, q in actual.items()}),
            expected_json=json.dumps({s: str(q) for s, q in self._expected.items()}),
            discrepancies_json=json.dumps(discrepancies),
            status=worst.value,
            balances_json=json.dumps(all_balances),
        )

        if worst != ReconciliationStatus.OK:
            logger.warning("Reconciliation %s: %s — %s", worst.value, snapshot_id, discrepancies)

        return worst

    async def enforce_kill_switch(self) -> None:
        """Close all positions on both venues with market orders."""
        for venue in (self._coinbase, self._kraken):
            positions = await venue.get_positions()
            for sym, pos in positions.items():
                close_side = OrderSide.SELL if pos.side == OrderSide.BUY else OrderSide.BUY
                order = Order(
                    order_id=str(uuid.uuid4()),
                    plan_id="kill-switch",
                    client_order_id=f"kill-{sym}-{uuid.uuid4().hex[:8]}",
                    symbol=sym,
                    venue=pos.venue,
                    side=close_side,
                    order_type=OrderType.MARKET,
                    quantity=pos.quantity,
                )
                logger.warning("Kill switch: closing %s %s %s on %s", pos.quantity, sym, close_side.value, pos.venue.value)
                await venue.place_order(order)

    def _classify(self, drift_pct: float) -> ReconciliationStatus:
        if drift_pct >= self._config.alert_threshold_pct:
            return ReconciliationStatus.ALERT
        if drift_pct >= self._config.warn_threshold_pct:
            return ReconciliationStatus.WARN
        return ReconciliationStatus.OK

    @staticmethod
    def _severity(status: ReconciliationStatus) -> int:
        return {ReconciliationStatus.OK: 0, ReconciliationStatus.WARN: 1, ReconciliationStatus.ALERT: 2}[status]
