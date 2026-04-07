"""Extend PRISM backtest window by backfilling free data sources to late 2019.

Fills the gap before 2022-01-01 using entirely FREE sources:
- Gate.io: funding rates for BTC/ETH (from Nov 2019), LINK (Feb 2020),
  SOL (Nov 2020), AVAX (Sep 2020)
- yfinance: OHLCV spot for BTC/ETH from 2019-01, LINK from 2019-01,
  SOL from 2020-04, AVAX from 2020-09
- CoinMetrics: MVRV/NUPL for BTC/ETH from 2019-01
- Deribit: DVOL for BTC from 2021-03, ETH from 2021-09
- Alternative.me: Fear & Greed from 2018 (full history pull)
- FRED: TIPS, recession prob from 2019
- yfinance: VIX, DXY, CME basis from 2019
- Google Trends: 5-year rolling window (~2021-present)

Binance Futures API is geo-blocked from US IPs (HTTP 451). Gate.io provides
equivalent funding rate data and is US-accessible.

Does NOT overwrite existing data — only fills dates before current earliest.
"""

from __future__ import annotations

import logging
import sqlite3
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

# Ensure project root on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.store import DataStore
from src.data.fetchers.gate import GateFetcher
from src.data.fetchers.yfinance import YFinanceFetcher
from src.data.fetchers.coinmetrics import CoinMetricsFetcher
from src.data.fetchers.deribit import DeribitFetcher
from src.data.fetchers.alternative import AlternativeMeFetcher
from src.data.fetchers.fred import FredFetcher
from src.data.fetchers.pytrends_ import GoogleTrendsFetcher
from src.data.fetchers.commodities import CommoditiesFetcher

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("extend_backfill")

# Earliest Gate.io funding rate dates (verified via API pagination 2026-04-06)
GATE_EARLIEST_DATES = {
    "BTC":  "2019-11-18",
    "ETH":  "2019-11-20",
    "SOL":  "2020-11-09",
    "AVAX": "2020-09-22",
    "LINK": "2020-02-24",
}

# Earliest viable yfinance OHLCV dates
OHLCV_START_DATES = {
    "BTC":  "2019-01-01",
    "ETH":  "2019-01-01",
    "SOL":  "2020-04-10",   # SOL CoinMarketCap listing ~Apr 2020
    "AVAX": "2020-09-22",   # AVAX mainnet Sep 2020
    "LINK": "2019-01-01",
}

# Global start for market-wide series (VIX, FRED, etc.)
GLOBAL_START = "2019-01-01"


def _get_earliest_date(store: DataStore, table: str, symbol: str | None = None) -> str | None:
    """Get the earliest date for a table/symbol in the DB."""
    conn = store._conn
    if symbol:
        cursor = conn.execute(
            f"SELECT MIN(date) FROM {table} WHERE symbol = ?", (symbol,)
        )
    else:
        cursor = conn.execute(f"SELECT MIN(date) FROM {table}")
    row = cursor.fetchone()
    return row[0] if row and row[0] else None


def _count_rows(store: DataStore, table: str, symbol: str | None = None) -> int:
    """Count rows for a table/symbol."""
    conn = store._conn
    if symbol:
        cursor = conn.execute(
            f"SELECT COUNT(*) FROM {table} WHERE symbol = ?", (symbol,)
        )
    else:
        cursor = conn.execute(f"SELECT COUNT(*) FROM {table}")
    return cursor.fetchone()[0]


def backfill_gate_funding_extended(store: DataStore) -> dict[str, int]:
    """Extend Gate.io funding rates back to earliest available date per symbol.

    Gate.io provides funding rates from Nov 2019 for BTC/ETH (US-accessible).
    This fills the gap between earliest available and current DB start (2022-01-01).
    Also backfills AVAX which only had 90 days of data.
    """
    log.info("=" * 60)
    log.info("PHASE 1: Gate.io extended funding rate backfill")
    log.info("=" * 60)

    fetcher = GateFetcher()
    results = {}

    for symbol in DEFAULT_SYMBOLS:
        target_start = GATE_EARLIEST_DATES.get(symbol)
        if target_start is None:
            log.info("  %s: no known earliest date — skipping", symbol)
            results[symbol] = 0
            continue

        current_earliest = _get_earliest_date(store, "funding_rate", symbol)

        if current_earliest and current_earliest <= target_start:
            log.info("  %s: already starts at %s (target %s) — skipping",
                     symbol, current_earliest, target_start)
            results[symbol] = 0
            continue

        # Fetch from earliest available to current earliest (or today if no data)
        end_date = current_earliest if current_earliest else date.today().isoformat()
        log.info("  %s: extending funding from %s to %s (currently starts %s)",
                 symbol, target_start, end_date, current_earliest or "N/A")

        # GateFetcher.fetch returns funding_rate + OI + liquidations + L/S
        # We only want funding_rate for this extension
        result = fetcher.fetch(symbol, target_start, end_date)
        df = result.get("funding_rate", pd.DataFrame())

        if df.empty:
            log.warning("  %s: Gate.io returned empty for extended period", symbol)
            results[symbol] = 0
        else:
            n = store.upsert("funding_rate", df)
            log.info("  %s: wrote %d funding_rate rows", symbol, n)
            results[symbol] = n

            # Also store OI/liquidations/L-S if available in the extended period
            for extra_table in ["open_interest", "liquidations", "long_short_ratio"]:
                extra_df = result.get(extra_table, pd.DataFrame())
                if not extra_df.empty:
                    extra_n = store.upsert(extra_table, extra_df)
                    log.info("  %s/%s: wrote %d rows", symbol, extra_table, extra_n)

        time.sleep(0.5)

    return results


def backfill_ohlcv_extended(store: DataStore) -> dict[str, int]:
    """Extend yfinance OHLCV back to 2020 for BTC/ETH, 2020-04 for SOL."""
    log.info("=" * 60)
    log.info("PHASE 2: Extended OHLCV backfill via yfinance")
    log.info("=" * 60)

    fetcher = YFinanceFetcher()
    results = {}

    for symbol in DEFAULT_SYMBOLS:
        target_start = OHLCV_START_DATES.get(symbol, "2022-01-01")
        current_earliest = _get_earliest_date(store, "ohlcv_spot", symbol)

        if current_earliest and current_earliest <= target_start:
            log.info("  %s: already starts at %s (target %s) — skipping",
                     symbol, current_earliest, target_start)
            results[symbol] = 0
            continue

        end_date = current_earliest if current_earliest else date.today().isoformat()
        log.info("  %s: extending from %s to %s", symbol, target_start, end_date)

        result = fetcher.fetch(symbol, target_start, end_date)
        df = result.get("ohlcv_spot", pd.DataFrame())

        if df.empty:
            log.warning("  %s: yfinance returned empty", symbol)
            results[symbol] = 0
        else:
            n = store.upsert("ohlcv_spot", df)
            log.info("  %s: wrote %d rows", symbol, n)
            results[symbol] = n

        time.sleep(0.5)

    return results


def backfill_coinmetrics_extended(store: DataStore) -> dict[str, int]:
    """Extend CoinMetrics MVRV/NUPL back to 2019 for BTC/ETH."""
    log.info("=" * 60)
    log.info("PHASE 3: Extended CoinMetrics MVRV/NUPL backfill")
    log.info("=" * 60)

    fetcher = CoinMetricsFetcher()
    results = {}

    for symbol in ["BTC", "ETH"]:
        current_earliest = _get_earliest_date(store, "mvrv", symbol)

        if current_earliest and current_earliest <= GLOBAL_START:
            log.info("  %s: MVRV already starts at %s — skipping", symbol, current_earliest)
            results[symbol] = 0
            continue

        end_date = current_earliest if current_earliest else date.today().isoformat()
        log.info("  %s: extending MVRV from %s to %s", symbol, GLOBAL_START, end_date)

        result = fetcher.fetch(symbol, GLOBAL_START, end_date)

        for table in ["mvrv", "nupl"]:
            df = result.get(table, pd.DataFrame())
            if not df.empty:
                n = store.upsert(table, df)
                log.info("  %s/%s: wrote %d rows", symbol, table, n)
                results[f"{symbol}_{table}"] = n

        time.sleep(1.0)  # CoinMetrics rate limit: 10 req / 6 sec

    return results


def backfill_deribit_extended(store: DataStore) -> dict[str, int]:
    """Extend Deribit DVOL — BTC from 2021-03, ETH from 2021-09."""
    log.info("=" * 60)
    log.info("PHASE 4: Extended Deribit DVOL backfill")
    log.info("=" * 60)

    fetcher = DeribitFetcher()
    results = {}

    # DVOL index: try from early 2021; Deribit returns empty if no data yet
    dvol_starts = {"BTC": "2021-01-01", "ETH": "2021-01-01"}

    for symbol in ["BTC", "ETH"]:
        current_earliest = _get_earliest_date(store, "dvol", symbol)
        target_start = dvol_starts[symbol]

        if current_earliest and current_earliest <= target_start:
            log.info("  %s: DVOL already starts at %s — skipping", symbol, current_earliest)
            results[symbol] = 0
            continue

        end_date = current_earliest if current_earliest else date.today().isoformat()
        log.info("  %s: extending DVOL from %s to %s", symbol, target_start, end_date)

        result = fetcher.fetch(symbol, target_start, end_date)
        df = result.get("dvol", pd.DataFrame())

        if df.empty:
            log.warning("  %s: Deribit returned empty", symbol)
            results[symbol] = 0
        else:
            n = store.upsert("dvol", df)
            log.info("  %s: wrote %d rows", symbol, n)
            results[symbol] = n

        time.sleep(1.0)

    return results


def backfill_fear_greed_extended(store: DataStore) -> int:
    """Extend Fear & Greed — full history from 2018-02-01."""
    log.info("=" * 60)
    log.info("PHASE 5: Extended Fear & Greed backfill")
    log.info("=" * 60)

    fetcher = AlternativeMeFetcher()
    current_earliest = _get_earliest_date(store, "fear_greed")

    if current_earliest and current_earliest <= "2018-02-01":
        log.info("  Fear & Greed already starts at %s — skipping", current_earliest)
        return 0

    # Alternative.me returns full history regardless of start param
    result = fetcher.fetch("", "2018-02-01", date.today().isoformat())
    df = result.get("fear_greed", pd.DataFrame())

    if df.empty:
        log.warning("  Fear & Greed returned empty")
        return 0

    n = store.upsert("fear_greed", df)
    log.info("  Fear & Greed: wrote %d rows (from %s to %s)",
             n, df["date"].min(), df["date"].max())
    return n


def backfill_fred_extended(store: DataStore) -> dict[str, int]:
    """Extend FRED data (TIPS, recession prob, credit spread) to 2020."""
    log.info("=" * 60)
    log.info("PHASE 6: Extended FRED data backfill")
    log.info("=" * 60)

    fetcher = FredFetcher()
    results = {}

    # FRED is market-wide; fetch_all with dummy symbol list
    try:
        result = fetcher.fetch_all(["BTC"], GLOBAL_START, date.today().isoformat())
    except Exception as e:
        log.error("  FRED fetch failed: %s", e)
        return results

    for table_name, df in result.items():
        if df.empty:
            log.info("  %s: empty", table_name)
            results[table_name] = 0
        else:
            n = store.upsert(table_name, df)
            log.info("  %s: wrote %d rows (from %s to %s)",
                     table_name, n, df["date"].min(), df["date"].max())
            results[table_name] = n

    return results


def backfill_yfinance_market_extended(store: DataStore) -> dict[str, int]:
    """Extend yfinance market-wide series (VIX, DXY, CME basis) to 2020."""
    log.info("=" * 60)
    log.info("PHASE 7: Extended yfinance market-wide backfill (VIX, DXY, CME basis)")
    log.info("=" * 60)

    fetcher = YFinanceFetcher()
    results = {}

    # The yfinance fetcher has special methods for market-wide series
    # We need to call fetch_all which internally calls fetch_vix, fetch_dxy, fetch_cme_basis
    try:
        result = fetcher.fetch_all(["BTC"], GLOBAL_START, date.today().isoformat())
    except Exception as e:
        log.error("  yfinance market-wide fetch failed: %s", e)
        return results

    for table_name in ["vix", "dxy", "cme_basis"]:
        df = result.get(table_name, pd.DataFrame())
        if df.empty:
            log.info("  %s: empty", table_name)
            results[table_name] = 0
        else:
            n = store.upsert(table_name, df)
            log.info("  %s: wrote %d rows (from %s to %s)",
                     table_name, n, df["date"].min(), df["date"].max())
            results[table_name] = n

    return results


def backfill_google_trends(store: DataStore) -> int:
    """Refresh Google Trends — pytrends 'today 5-y' gives ~2021-present."""
    log.info("=" * 60)
    log.info("PHASE 8: Google Trends refresh (5-year window)")
    log.info("=" * 60)

    fetcher = GoogleTrendsFetcher()

    try:
        result = fetcher.fetch("", GLOBAL_START, date.today().isoformat())
    except Exception as e:
        log.error("  Google Trends fetch failed: %s", e)
        return 0

    df = result.get("google_trends", pd.DataFrame())
    if df.empty:
        log.warning("  Google Trends returned empty")
        return 0

    n = store.upsert("google_trends", df)
    log.info("  Google Trends: wrote %d rows (from %s to %s)",
             n, df["date"].min(), df["date"].max())
    return n


def backfill_commodities_extended(store: DataStore) -> int:
    """Extend commodities (copper/gold) to 2020."""
    log.info("=" * 60)
    log.info("PHASE 9: Extended commodities (copper/gold) backfill")
    log.info("=" * 60)

    fetcher = CommoditiesFetcher()

    try:
        result = fetcher.fetch("", GLOBAL_START, date.today().isoformat())
    except Exception as e:
        log.error("  Commodities fetch failed: %s", e)
        return 0

    df = result.get("commodity_prices", pd.DataFrame())
    if df.empty:
        log.warning("  Commodities returned empty")
        return 0

    n = store.upsert("commodity_prices", df)
    log.info("  Commodities: wrote %d rows (from %s to %s)",
             n, df["date"].min(), df["date"].max())
    return n


def print_coverage_report(store: DataStore) -> None:
    """Print updated data coverage after all backfills."""
    log.info("=" * 60)
    log.info("FINAL DATA COVERAGE REPORT")
    log.info("=" * 60)

    symbol_tables = [
        ("funding_rate", "rate"),
        ("ohlcv_spot", "close"),
        ("mvrv", "mvrv"),
        ("nupl", "nupl"),
        ("dvol", "dvol"),
    ]
    market_tables = [
        "fear_greed", "google_trends", "vix", "dxy",
        "tips_10y", "recession_prob", "cme_basis", "commodity_prices",
    ]

    for table, _ in symbol_tables:
        log.info("\n  %s:", table)
        for symbol in DEFAULT_SYMBOLS + ["BTC", "ETH"]:
            earliest = _get_earliest_date(store, table, symbol)
            count = _count_rows(store, table, symbol)
            if count > 0:
                latest = store._conn.execute(
                    f"SELECT MAX(date) FROM {table} WHERE symbol = ?", (symbol,)
                ).fetchone()[0]
                log.info("    %s: %s → %s (%d rows)", symbol, earliest, latest, count)

    for table in market_tables:
        try:
            earliest = _get_earliest_date(store, table)
            count = _count_rows(store, table)
            if count > 0:
                latest = store._conn.execute(
                    f"SELECT MAX(date) FROM {table}"
                ).fetchone()[0]
                log.info("  %s: %s → %s (%d rows)", table, earliest, latest, count)
            else:
                log.info("  %s: (empty)", table)
        except Exception:
            log.info("  %s: (table not found)", table)


def main() -> None:
    log.info("Extended backtest data backfill — targeting 2020-01-01 start")
    log.info("DB path: %s", DB_PATH)

    store = DataStore(DB_PATH)

    # Run all phases
    gate_results = backfill_gate_funding_extended(store)
    ohlcv_results = backfill_ohlcv_extended(store)
    cm_results = backfill_coinmetrics_extended(store)
    dvol_results = backfill_deribit_extended(store)
    fg_rows = backfill_fear_greed_extended(store)
    fred_results = backfill_fred_extended(store)
    yf_market_results = backfill_yfinance_market_extended(store)
    gt_rows = backfill_google_trends(store)
    comm_rows = backfill_commodities_extended(store)

    # Summary
    log.info("=" * 60)
    log.info("BACKFILL SUMMARY")
    log.info("=" * 60)
    log.info("Gate.io funding extended: %s", gate_results)
    log.info("OHLCV extended: %s", ohlcv_results)
    log.info("CoinMetrics extended: %s", cm_results)
    log.info("DVOL extended: %s", dvol_results)
    log.info("Fear & Greed: %d rows", fg_rows)
    log.info("FRED data: %s", fred_results)
    log.info("yfinance market: %s", yf_market_results)
    log.info("Google Trends: %d rows", gt_rows)
    log.info("Commodities: %d rows", comm_rows)

    print_coverage_report(store)


if __name__ == "__main__":
    main()
