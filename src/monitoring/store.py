"""SQLite-backed persistence for monitor snapshots and alert history.

Separate from paper_trade.db and prism.db to avoid write contention.
The monitor service writes here hourly; the dashboard API reads.

Tables
------
- ``monitor_snapshots`` — one row per monitor cycle (hourly)
- ``alert_log`` — one row per Discord alert sent
"""
from __future__ import annotations

import dataclasses
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.config import PROJECT_ROOT

DEFAULT_MONITOR_DB = PROJECT_ROOT / "data" / "monitor.db"

_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS monitor_snapshots (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp           TEXT NOT NULL,
    overall_status      TEXT NOT NULL,
    nav                 REAL,
    drawdown            REAL,
    rolling_sharpe      REAL,
    regime_state        TEXT,
    exposure_scalar     REAL,
    kill_switch_active  INTEGER DEFAULT 0,
    weeks_logged        INTEGER,
    flags_json          TEXT,
    data_freshness_json TEXT
);

CREATE TABLE IF NOT EXISTS alert_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT NOT NULL,
    alert_type      TEXT NOT NULL,
    alert_key       TEXT NOT NULL,
    payload_json    TEXT,
    sent            INTEGER DEFAULT 1
);

CREATE INDEX IF NOT EXISTS idx_snapshots_ts ON monitor_snapshots(timestamp);
CREATE INDEX IF NOT EXISTS idx_alerts_key ON alert_log(alert_key);
"""


class MonitorStore:
    """SQLite persistence for monitor history and alert log.

    Parameters
    ----------
    db_path:
        Path to the SQLite file. Created if it does not exist.
        Defaults to ``data/monitor.db``.
    """

    def __init__(self, db_path: Path = DEFAULT_MONITOR_DB) -> None:
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_CREATE_SQL)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Snapshots
    # ------------------------------------------------------------------

    def insert_snapshot(self, report) -> int:
        """Persist a MonitorReport as a snapshot row. Returns the row id."""
        rd = dataclasses.asdict(report)
        flags_json = json.dumps(rd["flags"])
        freshness_json = json.dumps(rd["data_freshness"])

        cursor = self._conn.execute(
            """
            INSERT INTO monitor_snapshots
                (timestamp, overall_status, nav, drawdown, rolling_sharpe,
                 regime_state, exposure_scalar, kill_switch_active,
                 weeks_logged, flags_json, data_freshness_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rd["generated_at"],
                rd["overall_status"],
                rd.get("current_nav"),
                rd.get("current_drawdown"),
                rd.get("rolling_13w_sharpe"),
                rd.get("regime_state"),
                None,  # exposure_scalar not in MonitorReport yet
                int(rd.get("kill_switch_active", False)),
                rd.get("weeks_logged", 0),
                flags_json,
                freshness_json,
            ),
        )
        self._conn.commit()
        return cursor.lastrowid

    def get_latest_snapshot(self) -> Optional[dict]:
        """Return the most recent snapshot as a dict, or None."""
        row = self._conn.execute(
            "SELECT * FROM monitor_snapshots ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        return self._row_to_dict(row)

    def get_previous_snapshot(self) -> Optional[dict]:
        """Return the second-most-recent snapshot, or None."""
        row = self._conn.execute(
            "SELECT * FROM monitor_snapshots ORDER BY id DESC LIMIT 1 OFFSET 1"
        ).fetchone()
        if row is None:
            return None
        return self._row_to_dict(row)

    def get_all_snapshots(self, limit: int = 1000) -> list[dict]:
        """Return snapshots ordered by timestamp ascending."""
        rows = self._conn.execute(
            "SELECT * FROM monitor_snapshots ORDER BY timestamp ASC LIMIT ?",
            (limit,),
        ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Alert log
    # ------------------------------------------------------------------

    def log_alert(self, alert_type: str, alert_key: str, payload: dict) -> None:
        """Record a sent alert."""
        self._conn.execute(
            """
            INSERT INTO alert_log (timestamp, alert_type, alert_key, payload_json)
            VALUES (?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                alert_type,
                alert_key,
                json.dumps(payload),
            ),
        )
        self._conn.commit()

    def was_alert_sent(self, alert_key: str) -> bool:
        """Check if an alert with this key was already sent."""
        row = self._conn.execute(
            "SELECT 1 FROM alert_log WHERE alert_key = ?", (alert_key,)
        ).fetchone()
        return row is not None

    def get_recent_alerts(self, limit: int = 50) -> list[dict]:
        """Return recent alerts, newest first."""
        rows = self._conn.execute(
            "SELECT * FROM alert_log ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict:
        d = dict(row)
        # Parse JSON fields back to Python objects
        for key in ("flags_json", "data_freshness_json", "payload_json"):
            if key in d and d[key] is not None:
                try:
                    d[key] = json.loads(d[key])
                except (json.JSONDecodeError, TypeError):
                    pass
        return d
