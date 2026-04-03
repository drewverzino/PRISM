"""BackfillOrchestrator: coordinate historical data ingestion across all sources.

Responsibilities
----------------
* ``backfill_source`` — fetch one source, upsert each table, log results.
* ``backfill_all`` — iterate every registered source.
* ``incremental_backfill`` — resume from the last stored date per table/symbol.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Optional

from src.data.fetchers import FETCHER_REGISTRY
from src.data.store import DataStore, _SYMBOL_TABLES

log = logging.getLogger(__name__)


@dataclass
class BackfillResult:
    """Summary of one backfill run for a single source."""

    source: str
    status: str = "success"
    total_rows: int = 0
    tables_written: dict[str, int] = field(default_factory=dict)
    error_msg: Optional[str] = None


class BackfillOrchestrator:
    """Coordinate data ingestion from one or more fetchers into a DataStore.

    Parameters
    ----------
    store:
        An open :class:`~src.data.store.DataStore` instance.  The orchestrator
        does NOT own it — callers are responsible for closing it.
    """

    _DEFAULT_START = "2022-01-01"

    def __init__(self, store: DataStore) -> None:
        self._store = store

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def backfill_source(
        self,
        source: str,
        symbols: list[str],
        start: str,
        end: str,
    ) -> BackfillResult:
        """Fetch *source* data for *symbols* over [start, end] and upsert.

        Parameters
        ----------
        source:
            Key in :data:`~src.data.fetchers.FETCHER_REGISTRY`
            (e.g. ``"yfinance"``).
        symbols:
            List of PRISM symbols (e.g. ``["BTC", "ETH"]``).
        start:
            ISO-8601 start date (inclusive).
        end:
            ISO-8601 end date (inclusive).

        Returns
        -------
        BackfillResult
            Summary with status ``"success"`` or ``"error"``.

        Raises
        ------
        ValueError
            When *source* is not in :data:`~src.data.fetchers.FETCHER_REGISTRY`.
        """
        if source not in FETCHER_REGISTRY:
            raise ValueError(
                f"Unknown source '{source}'. "
                f"Available: {sorted(FETCHER_REGISTRY)}"
            )

        result = BackfillResult(source=source)
        t0 = time.monotonic()

        try:
            fetcher_cls = FETCHER_REGISTRY[source]
            fetcher = fetcher_cls()
            tables_data = fetcher.fetch_all(symbols, start, end)

            for table, df in tables_data.items():
                if df is None or df.empty:
                    log.debug("Source %s: table %s returned 0 rows.", source, table)
                    continue

                rows = self._store.upsert(table, df)
                result.tables_written[table] = rows
                result.total_rows += rows

                # Determine symbol for the log entry (None for market-wide)
                # For ohlcv_spot and other per-symbol tables, log per-symbol.
                if table in _SYMBOL_TABLES and "symbol" in df.columns:
                    for sym in df["symbol"].unique():
                        sym_rows = int((df["symbol"] == sym).sum())
                        duration = time.monotonic() - t0
                        self._store.log_backfill(
                            table_name=table,
                            source=source,
                            start_date=start,
                            end_date=end,
                            rows_upserted=sym_rows,
                            duration_sec=round(duration, 3),
                            symbol=sym,
                            status="ok",
                        )
                else:
                    duration = time.monotonic() - t0
                    self._store.log_backfill(
                        table_name=table,
                        source=source,
                        start_date=start,
                        end_date=end,
                        rows_upserted=rows,
                        duration_sec=round(duration, 3),
                        symbol=None,
                        status="ok",
                    )

        except Exception as exc:
            duration = time.monotonic() - t0
            error_msg = str(exc)
            log.error("Backfill failed for source %s: %s", source, error_msg)
            result.status = "error"
            result.error_msg = error_msg
            self._store.log_backfill(
                table_name="unknown",
                source=source,
                start_date=start,
                end_date=end,
                rows_upserted=0,
                duration_sec=round(duration, 3),
                symbol=None,
                status="error",
                error_msg=error_msg,
            )

        return result

    def backfill_all(
        self,
        symbols: list[str],
        start: str,
        end: str,
    ) -> dict[str, BackfillResult]:
        """Run :meth:`backfill_source` for every source in the registry.

        Parameters
        ----------
        symbols:
            List of PRISM symbols.
        start:
            ISO-8601 start date.
        end:
            ISO-8601 end date.

        Returns
        -------
        dict
            Maps source name → :class:`BackfillResult`.
        """
        results: dict[str, BackfillResult] = {}
        for source in FETCHER_REGISTRY:
            log.info("Backfilling source: %s", source)
            results[source] = self.backfill_source(source, symbols, start, end)
        return results

    def incremental_backfill(
        self,
        source: str,
        symbols: list[str],
    ) -> BackfillResult:
        """Resume backfill from the last stored date, fetching up to today.

        For each symbol × table combination, checks ``store.last_date()`` and
        starts from (last_date + 1 day).  Falls back to
        :attr:`_DEFAULT_START` when no data exists yet.

        Parameters
        ----------
        source:
            Key in :data:`~src.data.fetchers.FETCHER_REGISTRY`.
        symbols:
            List of PRISM symbols.

        Returns
        -------
        BackfillResult
        """
        if source not in FETCHER_REGISTRY:
            raise ValueError(
                f"Unknown source '{source}'. "
                f"Available: {sorted(FETCHER_REGISTRY)}"
            )

        fetcher_cls = FETCHER_REGISTRY[source]
        tables = fetcher_cls.tables

        # Find the earliest start date needed across all tables × symbols
        today_str = date.today().isoformat()
        start_str = today_str  # will be overridden

        for table in tables:
            if table in _SYMBOL_TABLES:
                for sym in symbols:
                    last = self._store.last_date(table, symbol=sym)
                    if last is None:
                        candidate = self._DEFAULT_START
                    else:
                        next_day = (
                            date.fromisoformat(last) + timedelta(days=1)
                        ).isoformat()
                        candidate = next_day
                    if candidate < start_str:
                        start_str = candidate
            else:
                last = self._store.last_date(table)
                if last is None:
                    candidate = self._DEFAULT_START
                else:
                    next_day = (
                        date.fromisoformat(last) + timedelta(days=1)
                    ).isoformat()
                    candidate = next_day
                if candidate < start_str:
                    start_str = candidate

        if start_str >= today_str:
            log.info("Source %s is already up to date.", source)
            return BackfillResult(source=source, status="success", total_rows=0)

        log.info(
            "Incremental backfill for %s: %s → %s", source, start_str, today_str
        )
        return self.backfill_source(source, symbols, start_str, today_str)
