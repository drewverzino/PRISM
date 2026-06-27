"""Data-quality validation: coverage/sparsity audit, before/after comparison,
three-way spot reconciliation, and integrity assertions.

This is the deliverable of the remediation — it does NOT touch the strategy or
run any backtest. It reports, in honest terms, what is now dense and what remains
sparse (and why), per the data-quality-validator role.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import BINANCE_US_BASE
from src.data.lake import flatfile_client as fc

log = logging.getLogger(__name__)

# Tables keyed by (symbol, date); the rest are market-wide (date only).
_SYMBOL_TABLES = {
    "ohlcv_spot", "funding_rate", "open_interest", "liquidations",
    "long_short_ratio", "leverage_ratio", "mvrv", "nupl", "dvol",
    "realized_vol", "addr_active", "exchange_flow",
    "kraken_funding_rate", "kraken_ohlcv",
}


def _tables(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT IN "
        "('backfill_log','sqlite_sequence') ORDER BY name"
    ).fetchall()
    return [r[0] for r in rows]


def _has_symbol_col(conn: sqlite3.Connection, table: str) -> bool:
    cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]
    return "symbol" in cols


def coverage_audit(db_path: str | Path) -> pd.DataFrame:
    """Per-(table, symbol) coverage: row count, first/last date, gaps, staleness."""
    today = datetime.now(timezone.utc).date()
    conn = sqlite3.connect(str(db_path))
    records: list[dict] = []
    try:
        for table in _tables(conn):
            try:
                cnt = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            except sqlite3.OperationalError:
                continue
            if cnt == 0:
                records.append({"table": table, "symbol": "(empty)", "rows": 0,
                                "first": None, "last": None, "gaps_gt2d": None,
                                "stale_days": None})
                continue
            if _has_symbol_col(conn, table):
                df = pd.read_sql_query(f"SELECT symbol, date FROM {table}", conn)
                for sym, grp in df.groupby("symbol"):
                    records.append(_coverage_row(table, sym, grp["date"], today))
            else:
                df = pd.read_sql_query(f"SELECT date FROM {table}", conn)
                records.append(_coverage_row(table, "(market)", df["date"], today))
    finally:
        conn.close()
    return pd.DataFrame(records)


def _coverage_row(table: str, sym: str, dates: pd.Series, today: date) -> dict:
    d = pd.to_datetime(dates).sort_values()
    gaps = (d.diff().dt.days > 2).sum()
    last = d.iloc[-1].date()
    return {
        "table": table, "symbol": sym, "rows": len(d),
        "first": d.iloc[0].strftime("%Y-%m-%d"),
        "last": last.strftime("%Y-%m-%d"),
        "gaps_gt2d": int(gaps),
        "stale_days": (today - last).days,
    }


def compare_coverage(baseline_db: str | Path, current_db: str | Path) -> pd.DataFrame:
    """Before/after coverage delta per (table, symbol)."""
    base = coverage_audit(baseline_db).set_index(["table", "symbol"])
    cur = coverage_audit(current_db).set_index(["table", "symbol"])
    joined = base.join(cur, lsuffix="_base", rsuffix="_now", how="outer")
    joined["rows_delta"] = joined["rows_now"].fillna(0) - joined["rows_base"].fillna(0)
    return joined.reset_index()


def reconcile_spot_vs_baseline(current_db: str | Path, baseline_db: str | Path,
                               symbols: list[str]) -> pd.DataFrame:
    """Compare daily closes: current (binance_global) vs baseline (yfinance).

    Reports per-symbol median/95p/max abs pct difference over the overlap window.
    A large divergence flags a data-quality problem (or a venue basis to explain).
    """
    cur = sqlite3.connect(str(current_db))
    base = sqlite3.connect(str(baseline_db))
    out: list[dict] = []
    try:
        for sym in symbols:
            a = pd.read_sql_query(
                "SELECT date, close FROM ohlcv_spot WHERE symbol=? ORDER BY date",
                cur, params=[sym]).set_index("date")["close"]
            b = pd.read_sql_query(
                "SELECT date, close FROM ohlcv_spot WHERE symbol=? ORDER BY date",
                base, params=[sym]).set_index("date")["close"]
            j = pd.concat([a.rename("now"), b.rename("base")], axis=1).dropna()
            if j.empty:
                out.append({"symbol": sym, "overlap_days": 0, "median_abs_pct": None,
                            "p95_abs_pct": None, "max_abs_pct": None})
                continue
            pct = ((j["now"] - j["base"]).abs() / j["base"] * 100.0)
            out.append({
                "symbol": sym, "overlap_days": len(j),
                "median_abs_pct": round(pct.median(), 4),
                "p95_abs_pct": round(pct.quantile(0.95), 4),
                "max_abs_pct": round(pct.max(), 4),
            })
    finally:
        cur.close()
        base.close()
    return pd.DataFrame(out)


def reconcile_binance_us(symbols: list[str], current_db: str | Path,
                         month: str = "2024-01") -> pd.DataFrame:
    """Third QC leg: pull one month of Binance.US 5m for *symbols*, compare daily
    close to the current (binance_global) store. Validates global vs US venue."""
    cur = sqlite3.connect(str(current_db))
    out: list[dict] = []
    try:
        for sym in symbols:
            url = f"{BINANCE_US_BASE}/spot/monthly/klines/{sym}USDT/5m/{sym}USDT-5m-{month}.zip"
            try:
                csv = fc.download_verified_csv(url, verify=False)
            except Exception as e:
                csv = None
                log.warning("binance.us %s %s: %s", sym, month, e)
            if csv is None:
                out.append({"symbol": sym, "us_available": False, "overlap_days": 0,
                            "median_abs_pct": None, "max_abs_pct": None})
                continue
            us = fc.parse_klines_csv(csv)
            us_daily = (us.assign(date=us["open_time"].dt.strftime("%Y-%m-%d"))
                        .groupby("date")["close"].last())
            gl = pd.read_sql_query(
                "SELECT date, close FROM ohlcv_spot WHERE symbol=? AND date LIKE ?",
                cur, params=[sym, f"{month}%"]).set_index("date")["close"]
            j = pd.concat([us_daily.rename("us"), gl.rename("gl")], axis=1).dropna()
            pct = ((j["gl"] - j["us"]).abs() / j["us"] * 100.0) if not j.empty else pd.Series(dtype=float)
            out.append({
                "symbol": sym, "us_available": True, "overlap_days": len(j),
                "median_abs_pct": round(pct.median(), 4) if len(pct) else None,
                "max_abs_pct": round(pct.max(), 4) if len(pct) else None,
            })
    finally:
        cur.close()
    return pd.DataFrame(out)


def integrity_checks(db_path: str | Path) -> list[str]:
    """Return a list of integrity violation strings (empty == all pass)."""
    conn = sqlite3.connect(str(db_path))
    problems: list[str] = []
    try:
        # OHLC invariants on the refined binance rows
        bad = conn.execute(
            "SELECT COUNT(*) FROM ohlcv_spot WHERE high < open OR high < close "
            "OR low > open OR low > close OR low > high"
        ).fetchone()[0]
        if bad:
            problems.append(f"ohlcv_spot: {bad} rows violate OHLC invariants")
        # Date sanity — guard the ms/us parse bug, which produces impossible dates
        # (us-parsed-as-ms -> year ~56000). Pre-2017 rows are legitimate: BTC/LTC
        # yfinance history predates Binance's 2017-08 spot start. Bound at the true
        # impossibility range (Bitcoin genesis 2009 -> 2030).
        bad_date = conn.execute(
            "SELECT COUNT(*) FROM ohlcv_spot WHERE date < '2009-01-01' OR date > '2030-01-01'"
        ).fetchone()[0]
        if bad_date:
            problems.append(f"ohlcv_spot: {bad_date} rows with impossible dates (ms/us bug)")
        # Realized vol sanity: non-negative, not absurd (>1000% annualized)
        bad_rv = conn.execute(
            "SELECT COUNT(*) FROM realized_vol WHERE rv_5m < 0 OR rv_5m > 10"
        ).fetchone()[0]
        if bad_rv:
            problems.append(f"realized_vol: {bad_rv} rows with implausible rv_5m")
    finally:
        conn.close()
    return problems
