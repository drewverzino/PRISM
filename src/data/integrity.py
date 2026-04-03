"""DataIntegrityChecker: gap detection, staleness checks, and coverage reporting.

Responsibilities
----------------
* ``gap_report`` — find date gaps exceeding a threshold (crypto trades 365d/yr).
* ``staleness_check`` — verify that a table's most-recent date is fresh.
* ``volume_sanity`` — flag dates where OHLCV volume falls below a threshold.
* ``coverage_report`` — per-table, per-symbol summary DataFrame.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Optional

import pandas as pd

from src.data.schema import ALL_TABLES
from src.data.store import DataStore, _SYMBOL_TABLES

# Sentinel used in coverage_report for market-wide (non-symbol) tables.
_MARKET = "_MARKET"


class DataIntegrityChecker:
    """Integrity checks for raw data stored in a :class:`DataStore`.

    Parameters
    ----------
    store:
        An open :class:`~src.data.store.DataStore` instance.  The checker does
        NOT own it — callers are responsible for closing it.
    """

    def __init__(self, store: DataStore) -> None:
        self._store = store

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def gap_report(
        self,
        table: str,
        symbol: str,
        max_gap_days: int = 2,
    ) -> list[tuple[str, str, int]]:
        """Find date gaps larger than *max_gap_days* in *table* for *symbol*.

        Crypto markets trade 365 days per year — weekends are NOT gaps.

        Parameters
        ----------
        table:
            Table name to inspect.
        symbol:
            Asset symbol (used for symbol tables; ignored for market-wide).
        max_gap_days:
            Consecutive calendar-day gap threshold (exclusive).  A gap of
            exactly ``max_gap_days`` is *not* flagged; only strictly larger
            gaps are returned.

        Returns
        -------
        list of (gap_start, gap_end, gap_days)
            Each tuple describes one gap: the date immediately before the gap,
            the date immediately after it, and the number of calendar days
            separating them.  Empty list if no gaps found.
        """
        df = self._store.query(table, symbol=symbol)
        if df.empty or len(df) < 2:
            return []

        dates = sorted(df.index.tolist())
        gaps: list[tuple[str, str, int]] = []

        for i in range(len(dates) - 1):
            d0 = date.fromisoformat(dates[i])
            d1 = date.fromisoformat(dates[i + 1])
            delta = (d1 - d0).days
            if delta > max_gap_days:
                gaps.append((dates[i], dates[i + 1], delta))

        return gaps

    def staleness_check(
        self,
        table: str,
        symbol: Optional[str] = None,
        max_stale_days: int = 3,
    ) -> bool:
        """Return ``True`` if *table* data is fresh (within *max_stale_days*).

        Parameters
        ----------
        table:
            Table name to check.
        symbol:
            Asset symbol for symbol tables.  Pass ``None`` for market-wide
            tables.
        max_stale_days:
            Maximum acceptable age in calendar days.

        Returns
        -------
        bool
            ``True`` when the most-recent date is within *max_stale_days* of
            today.  ``False`` if the table is empty or the data is stale.
        """
        last = self._store.last_date(table, symbol=symbol)
        if last is None:
            return False

        last_date = date.fromisoformat(last)
        cutoff = date.today() - timedelta(days=max_stale_days)
        return last_date >= cutoff

    def volume_sanity(
        self,
        symbol: str,
        min_daily_volume: float = 1_000_000,
    ) -> list[str]:
        """Flag dates where OHLCV spot volume is below *min_daily_volume*.

        Parameters
        ----------
        symbol:
            Asset symbol to check.
        min_daily_volume:
            Minimum acceptable daily volume (in native units).

        Returns
        -------
        list of str
            ISO-8601 date strings where volume < *min_daily_volume*.  Empty
            list if all dates pass.
        """
        df = self._store.query("ohlcv_spot", symbol=symbol)
        if df.empty or "volume" not in df.columns:
            return []

        low_vol = df[df["volume"] < min_daily_volume]
        return sorted(low_vol.index.tolist())

    def coverage_report(self, symbols: list[str]) -> pd.DataFrame:
        """Return a per-table, per-symbol coverage summary.

        For symbol tables, one row is produced per (table, symbol) pair.
        For market-wide tables, one row is produced per table with
        ``symbol="_MARKET"``.

        Parameters
        ----------
        symbols:
            List of asset symbols to check for symbol tables.

        Returns
        -------
        pd.DataFrame
            Columns: ``table``, ``symbol``, ``first_date``, ``last_date``,
            ``total_rows``, ``gap_count``.
        """
        rows: list[dict] = []

        for table in ALL_TABLES:
            if table in _SYMBOL_TABLES:
                for sym in symbols:
                    df = self._store.query(table, symbol=sym)
                    first = df.index.min() if not df.empty else None
                    last = df.index.max() if not df.empty else None
                    total = len(df)
                    gap_count = len(self.gap_report(table, sym))
                    rows.append({
                        "table": table,
                        "symbol": sym,
                        "first_date": first,
                        "last_date": last,
                        "total_rows": total,
                        "gap_count": gap_count,
                    })
            else:
                df = self._store.query(table)
                first = df.index.min() if not df.empty else None
                last = df.index.max() if not df.empty else None
                total = len(df)
                gap_count = len(self.gap_report(table, _MARKET))
                rows.append({
                    "table": table,
                    "symbol": _MARKET,
                    "first_date": first,
                    "last_date": last,
                    "total_rows": total,
                    "gap_count": gap_count,
                })

        return pd.DataFrame(
            rows,
            columns=["table", "symbol", "first_date", "last_date", "total_rows", "gap_count"],
        )
