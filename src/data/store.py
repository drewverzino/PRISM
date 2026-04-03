"""DataStore: SQLite-backed persistence layer for all PRISM raw data tables.

Responsibilities
----------------
* Open / create the SQLite database and run schema migrations.
* ``upsert(table, df)`` — INSERT OR REPLACE from a :class:`pandas.DataFrame`.
* ``query(table, symbol, start, end)`` — return a DataFrame indexed by date.
* ``last_date(table, symbol)`` — most-recent date string for incremental fetches.
* ``log_backfill(...)`` — audit every data-ingestion run.
* ``export_parquet(table, output_dir, symbol)`` — dump table to Parquet.
* ``close()`` — close the underlying connection.

Tables with a ``symbol`` column (composite PK on symbol + date):
    ohlcv_spot, funding_rate, open_interest, liquidations, long_short_ratio,
    leverage_ratio, mvrv, nupl, dvol

Market-wide tables (date-only PK):
    fear_greed, google_trends, cme_basis, vix, dxy, tips_10y, recession_prob
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from src.data.schema import create_all_tables

# ---------------------------------------------------------------------------
# Module-level constant used by store.py AND integrity.py (Task 12)
# ---------------------------------------------------------------------------

_SYMBOL_TABLES: frozenset[str] = frozenset({
    "ohlcv_spot",
    "funding_rate",
    "open_interest",
    "liquidations",
    "long_short_ratio",
    "leverage_ratio",
    "mvrv",
    "nupl",
    "dvol",
})


class DataStore:
    """Thin SQLite wrapper providing upsert / query / audit primitives.

    Parameters
    ----------
    db_path:
        Path to the SQLite database file, or ``":memory:"`` for an in-memory
        database (useful for testing).
    """

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        # WAL mode: better concurrency, no blocking reads during writes
        self._conn.execute("PRAGMA journal_mode=WAL")
        create_all_tables(self._conn)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def upsert(self, table: str, df: pd.DataFrame) -> int:
        """INSERT OR REPLACE all rows in *df* into *table*.

        Parameters
        ----------
        table:
            Name of an existing PRISM table (see :data:`ALL_TABLES`).
        df:
            DataFrame whose columns match the target table's columns exactly.
            Column order does not matter — the method uses named placeholders.

        Returns
        -------
        int
            Number of rows written (equal to ``len(df)``).
        """
        if df.empty:
            return 0

        cols = list(df.columns)
        placeholders = ", ".join("?" for _ in cols)
        col_names = ", ".join(f'"{c}"' for c in cols)
        sql = (
            f"INSERT OR REPLACE INTO {table} ({col_names}) "
            f"VALUES ({placeholders})"
        )
        rows = [tuple(row) for row in df.itertuples(index=False, name=None)]
        self._conn.executemany(sql, rows)
        self._conn.commit()
        return len(rows)

    def query(
        self,
        table: str,
        symbol: Optional[str] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """Query *table* with optional filters, returning a DataFrame.

        Parameters
        ----------
        table:
            Table name to query.
        symbol:
            If provided (and the table is a symbol table), filter to this asset.
        start:
            ISO-8601 date string (inclusive lower bound on ``date``).
        end:
            ISO-8601 date string (inclusive upper bound on ``date``).

        Returns
        -------
        pd.DataFrame
            Results indexed by ``date`` (as a string index).  Empty DataFrame
            when the table has no matching rows.
        """
        conditions: list[str] = []
        params: list[str] = []

        if symbol is not None and table in _SYMBOL_TABLES:
            conditions.append("symbol = ?")
            params.append(symbol)
        if start is not None:
            conditions.append("date >= ?")
            params.append(start)
        if end is not None:
            conditions.append("date <= ?")
            params.append(end)

        where_clause = f" WHERE {' AND '.join(conditions)}" if conditions else ""
        sql = f"SELECT * FROM {table}{where_clause} ORDER BY date"

        df = pd.read_sql_query(sql, self._conn, params=params)
        if not df.empty:
            df = df.set_index("date")
        return df

    def last_date(
        self,
        table: str,
        symbol: Optional[str] = None,
    ) -> Optional[str]:
        """Return the most-recent ``date`` value in *table*, or ``None``.

        Parameters
        ----------
        table:
            Table name to inspect.
        symbol:
            Asset filter (only meaningful for symbol tables).

        Returns
        -------
        str or None
            ISO-8601 date string of the latest row, or ``None`` when the table
            is empty (or has no rows matching *symbol*).
        """
        conditions: list[str] = []
        params: list[str] = []

        if symbol is not None and table in _SYMBOL_TABLES:
            conditions.append("symbol = ?")
            params.append(symbol)

        where_clause = f" WHERE {' AND '.join(conditions)}" if conditions else ""
        sql = f"SELECT MAX(date) FROM {table}{where_clause}"

        row = self._conn.execute(sql, params).fetchone()
        return row[0] if row and row[0] is not None else None

    def log_backfill(
        self,
        *,
        table_name: str,
        source: str,
        start_date: str,
        end_date: str,
        rows_upserted: int,
        duration_sec: float,
        symbol: Optional[str] = None,
        status: str = "ok",
        error_msg: Optional[str] = None,
    ) -> None:
        """Insert a row into ``backfill_log`` recording one ingestion run.

        All parameters are keyword-only to prevent positional argument errors.

        Parameters
        ----------
        table_name:
            Name of the data table that was populated.
        source:
            Data source identifier (e.g. ``"yfinance"``, ``"gate"``).
        start_date:
            ISO-8601 start date of the backfilled range.
        end_date:
            ISO-8601 end date of the backfilled range.
        rows_upserted:
            Number of rows written.
        duration_sec:
            Wall-clock seconds taken for the backfill.
        symbol:
            Asset ticker (``None`` for market-wide tables).
        status:
            ``"ok"`` on success, ``"error"`` on failure.
        error_msg:
            Exception message or description when *status* is ``"error"``.
        """
        created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        self._conn.execute(
            """
            INSERT INTO backfill_log
                (table_name, symbol, source, start_date, end_date,
                 rows_upserted, duration_sec, status, error_msg, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                table_name,
                symbol,
                source,
                start_date,
                end_date,
                rows_upserted,
                duration_sec,
                status,
                error_msg,
                created_at,
            ),
        )
        self._conn.commit()

    def export_parquet(
        self,
        table: str,
        output_dir: str | Path,
        symbol: Optional[str] = None,
    ) -> Path:
        """Export *table* (optionally filtered by *symbol*) to a Parquet file.

        Parameters
        ----------
        table:
            Table name to export.
        output_dir:
            Directory where the Parquet file is written.  Created if absent.
        symbol:
            Asset filter for symbol tables.  When ``None``, exports all rows.

        Returns
        -------
        Path
            Absolute path to the written Parquet file.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        df = self.query(table, symbol=symbol)

        # Build a descriptive filename
        suffix = f"_{symbol}" if symbol else ""
        filename = f"{table}{suffix}.parquet"
        out_path = output_dir / filename

        df.to_parquet(out_path)
        return out_path.resolve()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()
