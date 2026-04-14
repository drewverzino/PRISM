"""SQLite-backed persistence for PRISM paper trade log.

Separate from the main data/prism.db to keep market data clean.
Table: paper_trade_log — one row per weekly rebalance.

Schema notes
------------
- ``realized_return`` is NULL when first logged; filled by the NEXT week's run.
- ``rolling_13w_sharpe`` is NULL until 13 completed weeks exist.
- ``regime_attribution`` is stored as a JSON string.
- ``hwm`` tracks the portfolio high-water mark independently of market data.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import PROJECT_ROOT

DEFAULT_PAPER_DB = PROJECT_ROOT / "data" / "paper_trade.db"

_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS paper_trade_log (
    rebalance_date      TEXT PRIMARY KEY,
    regime_state        TEXT,
    exposure_scalar     REAL,
    -- v3 legacy book weights (NULL for v4 entries)
    tfl_w               REAL,
    tfs_w               REAL,
    ctl_w               REAL,
    cts_w               REAL,
    -- v4 regime posterior (blended HMM + rule-based)
    p_trending          REAL,
    p_choppy            REAL,
    p_stress            REAL,
    dominant_regime     TEXT,
    -- v4 book amplitude scalars (phi = SCALAR_MATRIX @ posterior)
    tf_phi              REAL,
    ct_phi              REAL,
    fc_phi              REAL,
    -- v4 BOCPD changepoint posterior
    bocpd_pi_t          REAL,
    -- v4 per-asset IC routing weights (JSON: {book: {symbol: IC}})
    per_asset_ic_json   TEXT,
    -- Asset target weights (positive=long, negative=short)
    btc_w               REAL,
    eth_w               REAL,
    sol_w               REAL,
    avax_w              REAL,
    link_w              REAL,
    -- Net signed forecasts that drove sizing
    btc_forecast        REAL,
    eth_forecast        REAL,
    sol_forecast        REAL,
    avax_forecast       REAL,
    link_forecast       REAL,
    -- Portfolio exposure metrics
    gross_exposure      REAL,
    net_exposure        REAL,
    dd_scale            REAL,
    -- Implied trades (weight delta from previous rebalance)
    btc_trade           REAL,
    eth_trade           REAL,
    sol_trade           REAL,
    avax_trade          REAL,
    link_trade          REAL,
    -- Forward-looking (filled in by NEXT week's run)
    realized_return     REAL,
    -- Running metrics (updated when realized_return is filled)
    nav                 REAL,
    hwm                 REAL,
    drawdown            REAL,
    cumulative_return   REAL,
    rolling_13w_sharpe  REAL,
    -- Regime attribution (JSON: {regime_state: fraction_of_weeks})
    regime_attribution  TEXT,
    -- Full-universe JSON columns (18-asset, added for dynamic expansion)
    weights_json        TEXT,
    forecasts_json      TEXT,
    trades_json         TEXT,
    -- Timestamps
    logged_at           TEXT,
    updated_at          TEXT
)
"""


class PaperTradeStore:
    """SQLite log of all paper trade rebalances.

    Each row represents one weekly rebalance cycle: the target weights at
    decision time, plus realized return filled in the following week.

    Parameters
    ----------
    db_path:
        Path to the SQLite file. Created if it does not exist.
        Defaults to ``data/paper_trade.db``.
    """

    def __init__(self, db_path: Path = DEFAULT_PAPER_DB) -> None:
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(_CREATE_SQL)
        self._conn.commit()
        self._migrate_schema()
        self._backfill_json_columns()

    # ------------------------------------------------------------------
    # Schema migration (backward-compatible)
    # ------------------------------------------------------------------

    def _migrate_schema(self) -> None:
        """Add JSON columns if they don't exist (for existing DBs)."""
        cursor = self._conn.execute("PRAGMA table_info(paper_trade_log)")
        existing = {row[1] for row in cursor.fetchall()}
        for col in ("weights_json", "forecasts_json", "trades_json"):
            if col not in existing:
                self._conn.execute(
                    f"ALTER TABLE paper_trade_log ADD COLUMN {col} TEXT"
                )
        self._conn.commit()

    def _backfill_json_columns(self) -> None:
        """Populate JSON columns from legacy 5-asset columns where missing."""
        _LEGACY_SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
        rows = self._conn.execute(
            "SELECT rebalance_date, btc_w, eth_w, sol_w, avax_w, link_w, "
            "btc_forecast, eth_forecast, sol_forecast, avax_forecast, link_forecast, "
            "btc_trade, eth_trade, sol_trade, avax_trade, link_trade, "
            "weights_json FROM paper_trade_log WHERE weights_json IS NULL"
        ).fetchall()
        if not rows:
            return
        for row in rows:
            rd = row[0]
            w = {sym: float(row[i + 1] or 0) for i, sym in enumerate(_LEGACY_SYMBOLS)}
            f = {sym: float(row[i + 6] or 0) for i, sym in enumerate(_LEGACY_SYMBOLS)}
            t = {sym: float(row[i + 11] or 0) for i, sym in enumerate(_LEGACY_SYMBOLS)}
            self._conn.execute(
                "UPDATE paper_trade_log SET weights_json=?, forecasts_json=?, trades_json=? "
                "WHERE rebalance_date=?",
                (json.dumps(w), json.dumps(f), json.dumps(t), rd),
            )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def has_entry(self, rebalance_date: str) -> bool:
        """Return True if a row already exists for *rebalance_date*."""
        row = self._conn.execute(
            "SELECT 1 FROM paper_trade_log WHERE rebalance_date = ?",
            (rebalance_date,),
        ).fetchone()
        return row is not None

    def insert_entry(self, entry: dict) -> None:
        """Insert or replace a paper trade log row.

        ``regime_attribution`` dict is JSON-serialised automatically.
        ``logged_at`` is stamped with the current UTC time if not provided.
        """
        entry = dict(entry)
        if isinstance(entry.get("regime_attribution"), dict):
            entry["regime_attribution"] = json.dumps(entry["regime_attribution"])
        entry.setdefault("logged_at", datetime.now(timezone.utc).isoformat())

        cols = ", ".join(entry.keys())
        placeholders = ", ".join("?" for _ in entry)
        self._conn.execute(
            f"INSERT OR REPLACE INTO paper_trade_log ({cols}) VALUES ({placeholders})",
            list(entry.values()),
        )
        self._conn.commit()

    def update_realized(
        self,
        rebalance_date: str,
        realized_return: float,
        nav: float,
        hwm: float,
        drawdown: float,
        cumulative_return: float,
        rolling_13w_sharpe: Optional[float],
    ) -> None:
        """Fill in realized return and running metrics for a past rebalance row."""
        self._conn.execute(
            """
            UPDATE paper_trade_log
               SET realized_return    = ?,
                   nav                = ?,
                   hwm                = ?,
                   drawdown           = ?,
                   cumulative_return  = ?,
                   rolling_13w_sharpe = ?,
                   updated_at         = ?
             WHERE rebalance_date = ?
            """,
            (
                realized_return,
                nav,
                hwm,
                drawdown,
                cumulative_return,
                rolling_13w_sharpe,
                datetime.now(timezone.utc).isoformat(),
                rebalance_date,
            ),
        )
        self._conn.commit()

    def get_last_entry(self) -> Optional[dict]:
        """Return the most-recent row as a dict, or None if the log is empty."""
        cursor = self._conn.execute(
            "SELECT * FROM paper_trade_log ORDER BY rebalance_date DESC LIMIT 1"
        )
        row = cursor.fetchone()
        if row is None:
            return None
        cols = [d[0] for d in cursor.description]
        return dict(zip(cols, row))

    def get_all(self) -> pd.DataFrame:
        """Return all rows ordered by rebalance_date (ascending)."""
        return pd.read_sql(
            "SELECT * FROM paper_trade_log ORDER BY rebalance_date",
            self._conn,
        )

    def close(self) -> None:
        self._conn.close()
