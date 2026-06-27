"""Backfill orchestration: download flat files into the Parquet lake, then
refine into the SQLite store.

Concurrency: per-symbol thread pool for the (I/O-bound) downloads; Parquet writes
happen in the main thread per symbol to avoid file races. Idempotent via the lake
manifest — already-ingested (dataset, symbol, period) pairs are skipped.

Checksum policy: monthly files (spot, perp, funding) are SHA256-verified against
their .CHECKSUM sidecar. The ~30k daily *metrics* files skip per-file checksum
(verify=False) to halve request volume; their integrity is enforced by ZIP
decode + the OHLC/OI invariant asserts at audit time. This tradeoff is logged.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import pandas as pd

from src import config
from src.data.lake import flatfile_client as fc
from src.data.lake import refine as rf
from src.data.lake import sources as src
from src.data.store import DataStore

log = logging.getLogger(__name__)

_MAX_WORKERS = 12


def _today_utc() -> date:
    return datetime.now(timezone.utc).date()


def _current_month() -> str:
    d = _today_utc()
    return f"{d.year:04d}-{d.month:02d}"


# ---------------------------------------------------------------------------
# Generic concurrent download driver
# ---------------------------------------------------------------------------

def _download_periods(
    dataset: str,
    symbol: str,
    periods: list[str],
    url_fn,
    parse_fn,
    lake_dir: Path,
    time_col: str,
    *,
    verify: bool,
    extra_cols: dict | None = None,
    seen: set[tuple],
) -> tuple[int, int, list[dict]]:
    """Download+parse all *periods* for one (dataset, symbol) into the lake.

    Returns (rows_written, files_ok, manifest_records).
    """
    todo = [p for p in periods if (dataset, symbol, p) not in seen]
    if not todo:
        return 0, 0, []

    def _one(period: str):
        url = url_fn(symbol, period)
        try:
            csv = fc.download_verified_csv(url, verify=verify)
        except Exception as e:  # checksum/zip errors -> treat as failure, keep going
            log.warning("%s %s %s: %s", dataset, symbol, period, e)
            return period, None
        if csv is None:
            return period, None
        df = parse_fn(csv)
        return period, df

    frames: list[pd.DataFrame] = []
    records: list[dict] = []
    files_ok = 0
    with ThreadPoolExecutor(max_workers=_MAX_WORKERS) as ex:
        futs = [ex.submit(_one, p) for p in todo]
        for fut in as_completed(futs):
            period, df = fut.result()
            if df is None or df.empty:
                continue
            if extra_cols:
                for k, v in extra_cols.items():
                    df[k] = v
            frames.append(df)
            files_ok += 1
            records.append({
                "dataset": dataset, "symbol": symbol, "period": period,
                "rows": len(df), "ingested_at": datetime.now(timezone.utc).isoformat(),
            })

    if not frames:
        return 0, 0, []

    combined = pd.concat(frames, ignore_index=True)
    rows = fc.write_parquet(combined, dataset, symbol, lake_dir, time_col=time_col)
    return rows, files_ok, records


# ---------------------------------------------------------------------------
# Per-dataset backfills
# ---------------------------------------------------------------------------

def backfill_spot(symbols: list[str], lake_dir: Path | None = None, verify: bool = True) -> dict:
    lake_dir = lake_dir or config.LAKE_DIR
    seen = fc.manifest_keys(lake_dir)
    cur = _current_month()
    summary: dict[str, int] = {}
    for sym in symbols:
        earliest = src.SPOT_EARLIEST.get(sym)
        if earliest is None:
            log.warning("no spot earliest for %s — skipping", sym)
            continue
        periods = src.months_between(earliest, cur)
        rows, ok, recs = _download_periods(
            "spot_klines_5m", sym, periods, src.spot_klines_url, fc.parse_klines_csv,
            lake_dir, time_col="open_time", verify=verify, seen=seen,
        )
        fc.append_manifest_batch(lake_dir, recs)
        summary[sym] = rows
        log.info("spot %s: %d months ok, %d rows", sym, ok, rows)
    return summary


def backfill_spot_recent(symbols: list[str], lake_dir: Path | None = None, verify: bool = True) -> dict:
    """Fetch trailing DAILY spot 5m files for the current month.

    Binance monthly archives lag (a month is archived only after it ends), so the
    current calendar month exists only as daily files. Fetching them closes the
    freshness gap between the last monthly archive and ~yesterday. No overlap with
    monthly archives (the current month has none yet); refine also dedups defensively.
    """
    lake_dir = lake_dir or config.LAKE_DIR
    seen = fc.manifest_keys(lake_dir)
    today = _today_utc()
    first_of_month = today.replace(day=1)
    periods = src.days_between(first_of_month.isoformat(), today - timedelta(days=1))
    summary: dict[str, int] = {}
    for sym in symbols:
        if sym not in src.SPOT_EARLIEST:
            continue
        rows, ok, recs = _download_periods(
            "spot_klines_5m", sym, periods, src.spot_klines_daily_url, fc.parse_klines_csv,
            lake_dir, time_col="open_time", verify=verify, seen=seen,
        )
        fc.append_manifest_batch(lake_dir, recs)
        summary[sym] = rows
        log.info("spot recent %s: %d days ok, %d rows", sym, ok, rows)
    return summary


def backfill_funding(symbols: list[str], lake_dir: Path | None = None, verify: bool = True) -> dict:
    lake_dir = lake_dir or config.LAKE_DIR
    seen = fc.manifest_keys(lake_dir)
    cur = _current_month()
    summary: dict[str, int] = {}
    for sym in symbols:
        earliest = src.PERP_EARLIEST.get(sym)
        if earliest is None:
            continue
        periods = src.months_between(earliest, cur)
        rows, ok, recs = _download_periods(
            "perp_funding", sym, periods, src.funding_url, fc.parse_funding_csv,
            lake_dir, time_col="calc_time", verify=verify, seen=seen,
        )
        fc.append_manifest_batch(lake_dir, recs)
        summary[sym] = rows
        log.info("funding %s: %d months ok, %d rows", sym, ok, rows)
    return summary


def backfill_metrics(symbols: list[str], lake_dir: Path | None = None, verify: bool = False) -> dict:
    """Metrics are DAILY files; verify defaults False (see module docstring)."""
    lake_dir = lake_dir or config.LAKE_DIR
    seen = fc.manifest_keys(lake_dir)
    yesterday = _today_utc()
    summary: dict[str, int] = {}
    for sym in symbols:
        earliest = src.metrics_earliest(sym)
        periods = src.days_between(earliest, yesterday)
        rows, ok, recs = _download_periods(
            "perp_metrics_5m", sym, periods, src.metrics_url, fc.parse_metrics_csv,
            lake_dir, time_col="create_time", verify=verify, seen=seen,
        )
        # metrics CSV's own 'symbol' col (BTCUSDT) is dropped in write_parquet;
        # the PRISM symbol comes from the partition path.
        fc.append_manifest_batch(lake_dir, recs)
        summary[sym] = rows
        log.info("metrics %s: %d days ok, %d rows", sym, ok, rows)
    return summary


def backfill_perp_klines_1d(symbols: list[str], lake_dir: Path | None = None, verify: bool = True) -> dict:
    """Perp 1d klines (monthly, tiny) -> lake 'perp_klines_1d' for the basis series."""
    lake_dir = lake_dir or config.LAKE_DIR
    seen = fc.manifest_keys(lake_dir)
    cur = _current_month()
    summary: dict[str, int] = {}
    for sym in symbols:
        earliest = src.PERP_EARLIEST.get(sym)
        if earliest is None:
            continue
        periods = src.months_between(earliest, cur)
        rows, ok, recs = _download_periods(
            "perp_klines_1d", sym, periods, src.perp_klines_1d_url, fc.parse_klines_csv,
            lake_dir, time_col="open_time", verify=verify, seen=seen,
        )
        fc.append_manifest_batch(lake_dir, recs)
        summary[sym] = rows
        log.info("perp 1d %s: %d months ok, %d rows", sym, ok, rows)
    return summary


def backfill_book_depth(symbols: list[str], lake_dir: Path | None = None, verify: bool = False) -> dict:
    """Order-book depth daily files (~2023-06+) -> lake 'book_depth_raw'.

    verify defaults False (daily-file volume; ZIP decode + refine asserts guard
    integrity, matching the metrics policy).
    """
    lake_dir = lake_dir or config.LAKE_DIR
    seen = fc.manifest_keys(lake_dir)
    yesterday = _today_utc() - timedelta(days=1)
    summary: dict[str, int] = {}
    for sym in symbols:
        periods = src.days_between(src.BOOKDEPTH_FLOOR, yesterday)
        rows, ok, recs = _download_periods(
            "book_depth_raw", sym, periods, src.bookdepth_url, fc.parse_bookdepth_csv,
            lake_dir, time_col="timestamp", verify=verify, seen=seen,
        )
        fc.append_manifest_batch(lake_dir, recs)
        summary[sym] = rows
        log.info("book_depth %s: %d days ok, %d rows", sym, ok, rows)
    return summary


# ---------------------------------------------------------------------------
# Refine lake -> SQLite store
# ---------------------------------------------------------------------------

def refine_all(lake_dir: Path | None = None, db_path: str | Path | None = None) -> dict:
    lake_dir = lake_dir or config.LAKE_DIR
    db_path = db_path or config.DB_PATH
    con = duckdb.connect()
    store = DataStore(db_path)
    out: dict[str, int] = {}
    try:
        spot_glob = rf._glob(lake_dir, "spot_klines_5m")
        if (Path(lake_dir) / "spot_klines_5m").exists():
            ohlcv = rf.refine_daily_ohlcv(con, spot_glob)
            out["ohlcv_spot"] = store.upsert("ohlcv_spot", ohlcv)
            rv = rf.refine_realized_vol(con, spot_glob, window=21)
            out["realized_vol"] = store.upsert("realized_vol", rv)
            of = rf.refine_order_flow(con, spot_glob)
            out["order_flow"] = store.upsert("order_flow", of)

        perp1d_glob = rf._glob(lake_dir, "perp_klines_1d")
        if (Path(lake_dir) / "perp_klines_1d").exists() and (Path(lake_dir) / "spot_klines_5m").exists():
            basis = rf.refine_perp_basis(con, perp1d_glob, spot_glob)
            out["perp_basis"] = store.upsert("perp_basis", basis)

        bd_glob = rf._glob(lake_dir, "book_depth_raw")
        if (Path(lake_dir) / "book_depth_raw").exists():
            bd = rf.refine_book_depth(con, bd_glob)
            out["book_depth"] = store.upsert("book_depth", bd)

        fund_glob = rf._glob(lake_dir, "perp_funding")
        if (Path(lake_dir) / "perp_funding").exists():
            fund = rf.refine_daily_funding(con, fund_glob)
            out["funding_rate"] = store.upsert("funding_rate", fund)

        met_glob = rf._glob(lake_dir, "perp_metrics_5m")
        if (Path(lake_dir) / "perp_metrics_5m").exists():
            oi = rf.refine_daily_oi(con, met_glob)
            out["open_interest"] = store.upsert("open_interest", oi)
            lsr = rf.refine_daily_lsr(con, met_glob)
            out["long_short_ratio"] = store.upsert("long_short_ratio", lsr)
    finally:
        store.close()
        con.close()
    return out
