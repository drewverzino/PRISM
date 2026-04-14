"""SQLite-backed persistence for high-frequency NAV snapshots.

Stores MTM NAV at 1-minute, 1-hour, and 1-day resolution in the same
``paper_trade.db`` database alongside the weekly ``paper_trade_log``.

Table: nav_snapshots — one row per (timestamp, resolution) pair.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from src.config import PROJECT_ROOT

DEFAULT_PAPER_DB = PROJECT_ROOT / "data" / "paper_trade.db"

_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS nav_snapshots (
    timestamp         TEXT NOT NULL,
    resolution        TEXT NOT NULL,
    nav               REAL NOT NULL,
    drawdown          REAL,
    base_nav          REAL,
    unrealized_pnl    REAL,
    position_pnl_json TEXT,
    regime_state      TEXT,
    p_trending        REAL,
    p_choppy          REAL,
    p_stress          REAL,
    PRIMARY KEY (timestamp, resolution)
)
"""

_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_nav_snap_res_ts
    ON nav_snapshots(resolution, timestamp)
"""

# Retention policy: how far back to keep each resolution
_RETENTION = {
    "1m": timedelta(days=7),
    "1h": timedelta(days=90),
    "1d": timedelta(days=1095),  # ~3 years
}


class NavSnapshotStore:
    """Read/write access to the nav_snapshots table.

    Parameters
    ----------
    db_path:
        Path to the SQLite file. Uses the same ``paper_trade.db`` as
        :class:`PaperTradeStore` by default.
    """

    def __init__(self, db_path: Path = DEFAULT_PAPER_DB) -> None:
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(_CREATE_SQL)
        self._conn.execute(_INDEX_SQL)
        self._conn.commit()

    def insert_snapshot(
        self,
        timestamp: str,
        resolution: str,
        nav: float,
        drawdown: Optional[float] = None,
        base_nav: Optional[float] = None,
        unrealized_pnl: Optional[float] = None,
        position_pnl_json: Optional[str] = None,
        regime_state: Optional[str] = None,
        p_trending: Optional[float] = None,
        p_choppy: Optional[float] = None,
        p_stress: Optional[float] = None,
    ) -> None:
        """Insert or replace a single snapshot row."""
        self._conn.execute(
            """INSERT OR REPLACE INTO nav_snapshots
               (timestamp, resolution, nav, drawdown, base_nav, unrealized_pnl,
                position_pnl_json, regime_state, p_trending, p_choppy, p_stress)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                timestamp, resolution, nav, drawdown, base_nav, unrealized_pnl,
                position_pnl_json, regime_state, p_trending, p_choppy, p_stress,
            ),
        )
        self._conn.commit()

    def insert_batch(self, rows: list[dict]) -> None:
        """Bulk insert snapshot rows (for daily backfill)."""
        if not rows:
            return
        self._conn.executemany(
            """INSERT OR IGNORE INTO nav_snapshots
               (timestamp, resolution, nav, drawdown, base_nav, unrealized_pnl,
                position_pnl_json, regime_state, p_trending, p_choppy, p_stress)
               VALUES (:timestamp, :resolution, :nav, :drawdown, :base_nav,
                       :unrealized_pnl, :position_pnl_json, :regime_state,
                       :p_trending, :p_choppy, :p_stress)""",
            rows,
        )
        self._conn.commit()

    def query(
        self,
        resolution: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
        limit: int = 500,
    ) -> list[dict]:
        """Return snapshot rows for a given resolution, ordered ascending.

        Parameters
        ----------
        resolution : '1m' | '1h' | '1d'
        start, end : ISO-8601 timestamp bounds (inclusive).
        limit : Max rows to return.
        """
        clauses = ["resolution = ?"]
        params: list = [resolution]

        if start:
            clauses.append("timestamp >= ?")
            params.append(start)
        if end:
            clauses.append("timestamp <= ?")
            params.append(end)

        where = " AND ".join(clauses)
        sql = f"""
            SELECT timestamp, resolution, nav, drawdown, base_nav,
                   unrealized_pnl, position_pnl_json, regime_state,
                   p_trending, p_choppy, p_stress
              FROM nav_snapshots
             WHERE {where}
             ORDER BY timestamp ASC
             LIMIT ?
        """
        params.append(limit)

        cursor = self._conn.execute(sql, params)
        cols = [d[0] for d in cursor.description]
        return [dict(zip(cols, row)) for row in cursor.fetchall()]

    def latest(self, resolution: str) -> Optional[dict]:
        """Return the most recent snapshot at the given resolution."""
        cursor = self._conn.execute(
            """SELECT timestamp, resolution, nav, drawdown, base_nav,
                      unrealized_pnl, position_pnl_json, regime_state,
                      p_trending, p_choppy, p_stress
                 FROM nav_snapshots
                WHERE resolution = ?
                ORDER BY timestamp DESC
                LIMIT 1""",
            (resolution,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        cols = [d[0] for d in cursor.description]
        return dict(zip(cols, row))

    def prune(self, resolution: str, older_than: Optional[datetime] = None) -> int:
        """Delete rows older than the retention cutoff. Returns rows deleted."""
        if older_than is None:
            retention = _RETENTION.get(resolution)
            if retention is None:
                return 0
            older_than = datetime.now(timezone.utc) - retention

        cutoff = older_than.strftime("%Y-%m-%dT%H:%M:%S")
        cursor = self._conn.execute(
            "DELETE FROM nav_snapshots WHERE resolution = ? AND timestamp < ?",
            (resolution, cutoff),
        )
        self._conn.commit()
        return cursor.rowcount

    def count(self, resolution: str) -> int:
        """Return the number of rows at a given resolution."""
        row = self._conn.execute(
            "SELECT COUNT(*) FROM nav_snapshots WHERE resolution = ?",
            (resolution,),
        ).fetchone()
        return row[0] if row else 0

    def close(self) -> None:
        self._conn.close()


# Module-level singleton — avoids PRAGMA + CREATE TABLE on every request
_instance: NavSnapshotStore | None = None


def get_nav_store(db_path: Path = DEFAULT_PAPER_DB) -> NavSnapshotStore:
    """Return a shared NavSnapshotStore instance (created once)."""
    global _instance
    if _instance is None:
        _instance = NavSnapshotStore(db_path)
    return _instance
