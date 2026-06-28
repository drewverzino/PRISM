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

from src.data.schema import ALL_TABLES, create_all_tables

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
    # Spec #2 data-expansion per-symbol tables (2026-06-27). Must be listed here
    # or query()/query_bulk() silently ignore the symbol filter for them.
    "realized_vol",
    "addr_active",
    "exchange_flow",
    "order_flow",
    "perp_basis",
    "book_depth",
    "spread_estimate",
})


class DataStore:
    """Thin SQLite wrapper providing upsert / query / audit primitives."""

    # ------------------------------------------------------------------
    # Export map: table → (feature_store sub-directory, is_per_symbol)
    # ------------------------------------------------------------------
    _EXPORT_MAP: dict[str, tuple[str, bool]] = {
        "ohlcv_spot": ("price", True),
        "funding_rate": ("derivatives", True),
        "open_interest": ("derivatives", True),
        "liquidations": ("derivatives", True),
        "long_short_ratio": ("derivatives", True),
        "leverage_ratio": ("derivatives", True),
        "mvrv": ("onchain", True),
        "nupl": ("onchain", True),
        "fear_greed": ("sentiment", False),
        "google_trends": ("sentiment", False),
        "dvol": ("volatility", True),
        "cme_basis": ("basis", False),
        "vix": ("macro", False),
        "dxy": ("macro", False),
        "tips_10y": ("macro", False),
        "recession_prob": ("macro", False),
        "commodity_prices": ("macro", False),
        "credit_spread": ("macro", False),
        "risk_free_rate": ("macro", False),
    }

    def __init__(self, db_path: str | Path) -> None:
        """Open the database file and run schema migrations.

        Parameters
        ----------
        db_path:
            Path to the SQLite database file, or ``":memory:"`` for an
            in-memory database (useful for testing).
        """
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
        columns: Optional[list[str]] = None,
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
        columns:
            If provided, select only these columns (plus ``date`` for indexing).
            Default ``None`` selects all columns (``SELECT *``).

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

        if columns is not None:
            # Always include date for indexing
            col_set = {"date"} | set(columns)
            col_clause = ", ".join(sorted(col_set))
        else:
            col_clause = "*"
        where_clause = f" WHERE {' AND '.join(conditions)}" if conditions else ""
        sql = f"SELECT {col_clause} FROM {table}{where_clause} ORDER BY date"

        df = pd.read_sql_query(sql, self._conn, params=params)
        if not df.empty:
            df = df.set_index("date")
        return df

    def query_bulk(
        self,
        table: str,
        symbols: list[str],
        start: Optional[str] = None,
        end: Optional[str] = None,
        columns: Optional[list[str]] = None,
    ) -> dict[str, pd.DataFrame]:
        """Fetch *table* for multiple symbols in a single SQL round-trip.

        Returns a dict mapping each symbol to its DataFrame (date-indexed).
        Symbols with no data appear as empty DataFrames. For non-symbol
        tables, returns a single entry keyed by ``"__market__"``.

        Parameters
        ----------
        table:
            Table name to query.
        symbols:
            List of asset symbols to fetch.
        start, end:
            Optional ISO-8601 date bounds.
        columns:
            Optional column subset (``date`` is always included).
        """
        if table not in _SYMBOL_TABLES:
            # Market-wide table: single query, no symbol filter
            df = self.query(table, symbol=None, start=start, end=end, columns=columns)
            return {"__market__": df}

        conditions: list[str] = []
        params: list[str] = []

        placeholders = ", ".join("?" for _ in symbols)
        conditions.append(f"symbol IN ({placeholders})")
        params.extend(symbols)

        if start is not None:
            conditions.append("date >= ?")
            params.append(start)
        if end is not None:
            conditions.append("date <= ?")
            params.append(end)

        if columns is not None:
            col_set = {"date", "symbol"} | set(columns)
            col_clause = ", ".join(sorted(col_set))
        else:
            col_clause = "*"

        where_clause = f" WHERE {' AND '.join(conditions)}" if conditions else ""
        sql = f"SELECT {col_clause} FROM {table}{where_clause} ORDER BY symbol, date"

        df = pd.read_sql_query(sql, self._conn, params=params)
        result: dict[str, pd.DataFrame] = {}
        if df.empty:
            for sym in symbols:
                result[sym] = pd.DataFrame()
        else:
            for sym in symbols:
                mask = df["symbol"] == sym
                sub = df.loc[mask].drop(columns=["symbol"], errors="ignore")
                if not sub.empty:
                    sub = sub.set_index("date")
                result[sym] = sub
        return result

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

    def export_all_parquet(self, feature_store_dir: str | Path) -> dict[str, Path]:
        """Export all tables to a structured ``feature_store/`` directory tree.

        For per-symbol tables, one Parquet file is written per distinct symbol
        found in the database.  For market-wide tables, one file is written.
        Empty tables are skipped silently.

        Directory layout mirrors :attr:`_EXPORT_MAP`::

            feature_store_dir/
                price/
                    ohlcv_spot_BTC.parquet
                    ohlcv_spot_ETH.parquet
                derivatives/
                    funding_rate_BTC.parquet
                sentiment/
                    fear_greed.parquet
                ...

        Parameters
        ----------
        feature_store_dir:
            Root directory for the exported Parquet files.  Created if absent.

        Returns
        -------
        dict
            Maps ``"table_symbol"`` (or ``"table"`` for market-wide) to the
            absolute :class:`~pathlib.Path` of the written file.  Only tables
            with at least one row are included.
        """
        feature_store_dir = Path(feature_store_dir)
        paths: dict[str, Path] = {}

        for table, (subdir, is_per_symbol) in self._EXPORT_MAP.items():
            out_dir = feature_store_dir / subdir

            if is_per_symbol:
                # Discover distinct symbols actually stored in this table
                rows = self._conn.execute(
                    f"SELECT DISTINCT symbol FROM {table} ORDER BY symbol"
                ).fetchall()
                for (sym,) in rows:
                    path = self.export_parquet(table, out_dir, symbol=sym)
                    paths[f"{table}_{sym}"] = path
            else:
                df = self.query(table)
                if df.empty:
                    continue
                path = self.export_parquet(table, out_dir)
                paths[table] = path

        return paths

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()
