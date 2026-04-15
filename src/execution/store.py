"""SQLite audit trail for execution plans, orders, fills, and reconciliation."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.execution.models import ExecutionPlan, PlanStatus

_DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "execution.db"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS execution_plans (
    plan_id         TEXT PRIMARY KEY,
    rebalance_date  TEXT NOT NULL,
    mode            TEXT NOT NULL,
    nav             REAL NOT NULL,
    trades_json     TEXT NOT NULL,
    risk_checks_json TEXT NOT NULL,
    paper_comparison_json TEXT,
    status          TEXT NOT NULL DEFAULT 'planned',
    error_message   TEXT,
    created_at      TEXT NOT NULL,
    completed_at    TEXT
);

CREATE TABLE IF NOT EXISTS orders (
    order_id          TEXT PRIMARY KEY,
    plan_id           TEXT NOT NULL REFERENCES execution_plans(plan_id),
    client_order_id   TEXT UNIQUE NOT NULL,
    exchange_order_id TEXT,
    symbol            TEXT NOT NULL,
    venue             TEXT NOT NULL,
    side              TEXT NOT NULL,
    order_type        TEXT NOT NULL,
    quantity          REAL NOT NULL,
    limit_price       REAL,
    status            TEXT NOT NULL DEFAULT 'pending',
    parent_order_id   TEXT,
    filled_quantity   REAL NOT NULL DEFAULT 0,
    avg_fill_price    REAL,
    total_fees        REAL NOT NULL DEFAULT 0,
    error_message     TEXT,
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS fills (
    fill_id           TEXT PRIMARY KEY,
    order_id          TEXT NOT NULL REFERENCES orders(order_id),
    exchange_fill_id  TEXT,
    price             REAL NOT NULL,
    quantity          REAL NOT NULL,
    fee               REAL NOT NULL DEFAULT 0,
    fee_currency      TEXT NOT NULL DEFAULT 'USD',
    is_maker          INTEGER NOT NULL DEFAULT 0,
    filled_at         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reconciliation_snapshots (
    snapshot_id        TEXT PRIMARY KEY,
    timestamp          TEXT NOT NULL,
    venue              TEXT NOT NULL,
    positions_json     TEXT NOT NULL,
    expected_json      TEXT NOT NULL,
    discrepancies_json TEXT NOT NULL,
    status             TEXT NOT NULL,
    balances_json      TEXT NOT NULL
);
"""


class ExecutionStore:
    def __init__(self, db_path: Path = _DEFAULT_DB) -> None:
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    def insert_plan(self, plan: ExecutionPlan) -> None:
        trades_json = json.dumps([t.model_dump(mode="json") for t in plan.trades])
        risk_json = json.dumps(plan.risk_checks)
        paper_json = json.dumps(plan.paper_comparison) if plan.paper_comparison else None
        status = PlanStatus.SHADOW.value if plan.mode.value == "shadow" else PlanStatus.PLANNED.value
        self._conn.execute(
            """INSERT INTO execution_plans
               (plan_id, rebalance_date, mode, nav, trades_json, risk_checks_json,
                paper_comparison_json, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (plan.plan_id, plan.rebalance_date.isoformat(), plan.mode.value,
             float(plan.nav), trades_json, risk_json, paper_json,
             status, plan.created_at.isoformat()),
        )
        self._conn.commit()

    def get_plan(self, plan_id: str) -> Optional[dict]:
        row = self._conn.execute(
            "SELECT * FROM execution_plans WHERE plan_id = ?", (plan_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_latest_plan(self) -> Optional[dict]:
        row = self._conn.execute(
            "SELECT * FROM execution_plans ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None

    def update_plan_status(self, plan_id: str, status: PlanStatus, error_message: str | None = None) -> None:
        now = datetime.now(timezone.utc).isoformat()
        completed_at = now if status in (PlanStatus.COMPLETED, PlanStatus.FAILED) else None
        self._conn.execute(
            """UPDATE execution_plans SET status = ?, error_message = ?, completed_at = ? WHERE plan_id = ?""",
            (status.value, error_message, completed_at, plan_id),
        )
        self._conn.commit()

    def insert_order(self, *, order_id: str, plan_id: str, client_order_id: str,
                     symbol: str, venue: str, side: str, order_type: str,
                     quantity: float, limit_price: float | None = None,
                     parent_order_id: str | None = None) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """INSERT INTO orders
               (order_id, plan_id, client_order_id, symbol, venue, side,
                order_type, quantity, limit_price, parent_order_id,
                status, filled_quantity, total_fees, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, 0, ?, ?)""",
            (order_id, plan_id, client_order_id, symbol, venue, side,
             order_type, quantity, limit_price, parent_order_id, now, now),
        )
        self._conn.commit()

    def update_order_status(self, order_id: str, status: str,
                            exchange_order_id: str | None = None,
                            filled_quantity: float | None = None,
                            avg_fill_price: float | None = None,
                            total_fees: float | None = None,
                            error_message: str | None = None) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """UPDATE orders SET status = ?, exchange_order_id = COALESCE(?, exchange_order_id),
               filled_quantity = COALESCE(?, filled_quantity),
               avg_fill_price = COALESCE(?, avg_fill_price),
               total_fees = COALESCE(?, total_fees),
               error_message = COALESCE(?, error_message),
               updated_at = ? WHERE order_id = ?""",
            (status, exchange_order_id, filled_quantity, avg_fill_price,
             total_fees, error_message, now, order_id),
        )
        self._conn.commit()

    def get_orders_for_plan(self, plan_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM orders WHERE plan_id = ? ORDER BY created_at", (plan_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def insert_fill(self, *, fill_id: str, order_id: str, exchange_fill_id: str,
                    price: float, quantity: float, fee: float, fee_currency: str,
                    is_maker: bool, filled_at: str) -> None:
        self._conn.execute(
            """INSERT INTO fills
               (fill_id, order_id, exchange_fill_id, price, quantity,
                fee, fee_currency, is_maker, filled_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (fill_id, order_id, exchange_fill_id, price, quantity,
             fee, fee_currency, int(is_maker), filled_at),
        )
        self._conn.commit()

    def get_fills_for_order(self, order_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM fills WHERE order_id = ? ORDER BY filled_at", (order_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def get_all_fills_for_plan(self, plan_id: str) -> list[dict]:
        rows = self._conn.execute(
            """SELECT f.* FROM fills f JOIN orders o ON f.order_id = o.order_id
               WHERE o.plan_id = ? ORDER BY f.filled_at""", (plan_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def insert_reconciliation_snapshot(self, *, snapshot_id: str, venue: str,
                                        positions_json: str, expected_json: str,
                                        discrepancies_json: str, status: str,
                                        balances_json: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """INSERT INTO reconciliation_snapshots
               (snapshot_id, timestamp, venue, positions_json, expected_json,
                discrepancies_json, status, balances_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (snapshot_id, now, venue, positions_json, expected_json,
             discrepancies_json, status, balances_json),
        )
        self._conn.commit()

    def get_latest_reconciliation(self) -> Optional[dict]:
        row = self._conn.execute(
            "SELECT * FROM reconciliation_snapshots ORDER BY timestamp DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None

    def close(self) -> None:
        self._conn.close()
