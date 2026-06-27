"""Binance public flat-file ingestion client.

Downloads monthly/daily ZIP archives from the Binance flat-file CDNs, verifies
their SHA256 ``.CHECKSUM`` sidecars, parses the CSVs into typed DataFrames, and
writes them to a Hive-partitioned Parquet lake.

Two verified footguns this module handles (probed 2026-06-26):

1. **No header row.** Binance 5-minute *klines* CSVs have no header row, even in
   recent (2024/2025) files. Funding and metrics CSVs *do* carry a header. The
   parser auto-detects a header by testing whether the first field of the first
   line is numeric.

2. **Timestamp unit switch (ms -> us).** ``open_time``/``close_time`` are encoded
   in **milliseconds before ~Jan 2025 and microseconds after**. A naive parse of
   a microsecond epoch as milliseconds yields year ~56000. :func:`detect_ts_unit`
   resolves the unit per file from the magnitude of the first timestamp.

Provenance: ``data.binance.vision`` is Binance GLOBAL; ``data.binance.us`` is the
US-regulated spot-only entity used here only as a QC cross-check. Futures funding
and open interest exist only on the GLOBAL CDN and are treated as proxy data.
"""

from __future__ import annotations

import hashlib
import io
import logging
import time
import zipfile
from pathlib import Path
from typing import Literal

import httpx
import pandas as pd

log = logging.getLogger(__name__)

# Threshold separating millisecond from microsecond epochs. A millisecond epoch
# for any plausible date (1973-2286) has <= 13 digits (< 1e13); a microsecond
# epoch has 16 digits (>= 1e15). 1e15 is a safe, unambiguous cut point.
_US_THRESHOLD: int = 1_000_000_000_000_000  # 1e15

# Positional column layout of Binance kline CSVs (12 columns, no header).
_KLINE_COLS: list[str] = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trade_count",
    "taker_buy_base", "taker_buy_quote", "ignore",
]
_KLINE_KEEP: list[str] = [
    "open_time", "open", "high", "low", "close", "volume",
    "quote_volume", "trade_count", "taker_buy_base",
]

_FUNDING_COLS: list[str] = ["calc_time", "funding_interval_hours", "last_funding_rate"]

_METRICS_COLS: list[str] = [
    "create_time", "symbol", "sum_open_interest", "sum_open_interest_value",
    "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
    "count_long_short_ratio", "sum_taker_long_short_vol_ratio",
]


# ---------------------------------------------------------------------------
# Pure parsing primitives (unit-tested, no I/O)
# ---------------------------------------------------------------------------

def detect_ts_unit(value: int | float) -> Literal["ms", "us"]:
    """Return the epoch unit of a single Binance timestamp.

    Parameters
    ----------
    value:
        A raw ``open_time``/``close_time``/``calc_time`` epoch integer.

    Returns
    -------
    ``"us"`` if the value is a microsecond epoch (>= 1e15), else ``"ms"``.
    """
    return "us" if float(value) >= _US_THRESHOLD else "ms"


def _epoch_to_utc(series: pd.Series, unit: Literal["ms", "us"]) -> pd.Series:
    """Convert an integer epoch Series to tz-naive UTC datetimes."""
    return pd.to_datetime(series.astype("int64"), unit=unit, utc=True).dt.tz_convert("UTC").dt.tz_localize(None)


def _has_header(first_line: str) -> bool:
    """Heuristic: a CSV has a header iff its first field is not numeric."""
    first_field = first_line.split(",", 1)[0].strip()
    try:
        float(first_field)
        return False
    except ValueError:
        return True


def _read_csv(raw: bytes, names: list[str]) -> pd.DataFrame:
    """Read a Binance CSV that may or may not carry a header row.

    Always returns a DataFrame with exactly *names* as columns (positional).
    """
    text = raw.decode("utf-8")
    first_line = text.split("\n", 1)[0]
    skiprows = 1 if _has_header(first_line) else 0
    return pd.read_csv(
        io.StringIO(text),
        header=None,
        names=names,
        skiprows=skiprows,
        dtype=str,  # parse numerics explicitly downstream to avoid surprises
    )


def parse_klines_csv(raw: bytes) -> pd.DataFrame:
    """Parse a Binance 5m kline CSV (spot or perp) into a typed DataFrame.

    Handles the ms/us timestamp switch (per-file detection from the first
    ``open_time``) and the absence of a header row.

    Returns columns: ``open_time`` (UTC datetime), ``open``, ``high``, ``low``,
    ``close``, ``volume``, ``quote_volume``, ``trade_count``, ``taker_buy_base``.
    """
    df = _read_csv(raw, _KLINE_COLS)
    if df.empty:
        return pd.DataFrame(columns=_KLINE_KEEP)

    unit = detect_ts_unit(int(df["open_time"].iloc[0]))
    df["open_time"] = _epoch_to_utc(df["open_time"], unit)

    for c in ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["trade_count"] = pd.to_numeric(df["trade_count"], errors="coerce").astype("Int64")

    return df[_KLINE_KEEP].reset_index(drop=True)


def parse_funding_csv(raw: bytes) -> pd.DataFrame:
    """Parse a Binance USD-M funding-rate CSV.

    Returns columns: ``calc_time`` (UTC datetime), ``funding_interval_hours``,
    ``last_funding_rate``.
    """
    df = _read_csv(raw, _FUNDING_COLS)
    if df.empty:
        return pd.DataFrame(columns=_FUNDING_COLS)

    unit = detect_ts_unit(int(df["calc_time"].iloc[0]))
    df["calc_time"] = _epoch_to_utc(df["calc_time"], unit)
    df["funding_interval_hours"] = pd.to_numeric(df["funding_interval_hours"], errors="coerce").astype("Int64")
    df["last_funding_rate"] = pd.to_numeric(df["last_funding_rate"], errors="coerce")
    return df.reset_index(drop=True)


def parse_metrics_csv(raw: bytes) -> pd.DataFrame:
    """Parse a Binance USD-M metrics CSV (OI + long/short ratios).

    Returns ``create_time`` (UTC datetime) plus the numeric metric columns.
    ``create_time`` in the metrics product is a human-readable string
    (``YYYY-MM-DD HH:MM:SS``), not an epoch — handled accordingly.
    """
    df = _read_csv(raw, _METRICS_COLS)
    if df.empty:
        return pd.DataFrame(columns=_METRICS_COLS)

    first = str(df["create_time"].iloc[0]).strip()
    if first.replace(".", "").isdigit():  # epoch encoding
        unit = detect_ts_unit(float(first))
        df["create_time"] = _epoch_to_utc(pd.to_numeric(df["create_time"]), unit)
    else:  # 'YYYY-MM-DD HH:MM:SS'
        df["create_time"] = pd.to_datetime(df["create_time"], utc=True).dt.tz_localize(None)

    for c in _METRICS_COLS[2:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.reset_index(drop=True)


def parse_bookdepth_csv(raw: bytes) -> pd.DataFrame:
    """Parse a Binance USD-M bookDepth CSV.

    Columns: ``timestamp`` (UTC datetime), ``percentage`` (-5..-1 bid side,
    +1..+5 ask side), ``depth`` (base qty), ``notional`` (USD). Has a header row.
    """
    df = _read_csv(raw, ["timestamp", "percentage", "depth", "notional"])
    if df.empty:
        return pd.DataFrame(columns=["timestamp", "percentage", "depth", "notional"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_localize(None)
    for c in ["percentage", "depth", "notional"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.reset_index(drop=True)


def verify_checksum(data: bytes, checksum_line: str) -> bool:
    """Return True iff ``sha256(data)`` matches the hash in *checksum_line*.

    Binance ``.CHECKSUM`` files contain a single line ``"<sha256>  <filename>"``.
    """
    expected = checksum_line.strip().split()[0].lower()
    actual = hashlib.sha256(data).hexdigest().lower()
    return actual == expected


def unzip_single_csv(zip_bytes: bytes) -> bytes:
    """Extract the single CSV member from a Binance ZIP archive."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not names:
            raise ValueError("no CSV member found in zip archive")
        return zf.read(names[0])


# ---------------------------------------------------------------------------
# Network I/O
# ---------------------------------------------------------------------------

def _get(url: str, *, retries: int = 4, backoff: float = 1.5, timeout: float = 60.0) -> httpx.Response | None:
    """GET with retry/backoff. Returns the Response, or None on a clean 404."""
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = httpx.get(url, timeout=timeout, follow_redirects=True)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            return resp
        except (httpx.HTTPStatusError, httpx.RequestError) as e:
            last_exc = e
            time.sleep(backoff ** attempt)
    log.warning("GET failed after %d retries: %s (%s)", retries, url, last_exc)
    return None


def download_verified_csv(zip_url: str, *, verify: bool = True) -> bytes | None:
    """Download a Binance flat-file ZIP, verify its checksum, return the CSV bytes.

    Returns None if the file does not exist (404). Raises on checksum mismatch.
    """
    resp = _get(zip_url)
    if resp is None:
        return None
    zip_bytes = resp.content

    if verify:
        chk = _get(zip_url + ".CHECKSUM")
        if chk is not None and not verify_checksum(zip_bytes, chk.text):
            raise ValueError(f"checksum mismatch for {zip_url}")

    return unzip_single_csv(zip_bytes)


def fetch_text(url: str) -> str | None:
    """Fetch a URL as text (used for S3 XML listings)."""
    resp = _get(url)
    return resp.text if resp is not None else None


# ---------------------------------------------------------------------------
# Parquet lake writer + ingestion manifest
# ---------------------------------------------------------------------------

def write_parquet(df: pd.DataFrame, dataset: str, symbol: str, lake_dir: Path, time_col: str) -> int:
    """Append *df* to the lake under ``{lake_dir}/{dataset}/symbol={symbol}/``.

    Partitioned by year (derived from *time_col*). One Parquet file per
    (symbol, year) is overwritten on each call for that year-slice; callers pass
    a full year (or month batches accumulated) of data. Returns rows written.
    """
    if df.empty:
        return 0
    df = df.copy()
    # The symbol is encoded in the partition path; drop any redundant in-file
    # symbol column so DuckDB hive_partitioning does not see a duplicate.
    df = df.drop(columns=[c for c in ("symbol", "prism_symbol") if c in df.columns])
    df["__year"] = pd.to_datetime(df[time_col]).dt.year
    total = 0
    for year, grp in df.groupby("__year"):
        out_dir = lake_dir / dataset / f"symbol={symbol}" / f"year={int(year)}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out = grp.drop(columns="__year")
        path = out_dir / "part.parquet"
        # MERGE, do not clobber: a later write to an existing (symbol, year)
        # partition (e.g. trailing-daily after monthly) must preserve prior rows.
        # Concat with any existing data and dedup on the time column.
        if path.exists():
            existing = pd.read_parquet(path)
            out = pd.concat([existing, out], ignore_index=True)
            out = out.drop_duplicates(subset=[time_col], keep="last").sort_values(time_col)
        out.to_parquet(path, compression="zstd", index=False)
        total += len(out)
    return total


def append_manifest(lake_dir: Path, record: dict) -> None:
    """Append one ingestion record to ``{lake_dir}/_manifest.parquet``."""
    lake_dir.mkdir(parents=True, exist_ok=True)
    path = lake_dir / "_manifest.parquet"
    row = pd.DataFrame([record])
    if path.exists():
        existing = pd.read_parquet(path)
        row = pd.concat([existing, row], ignore_index=True)
    row.to_parquet(path, index=False)


def append_manifest_batch(lake_dir: Path, records: list[dict]) -> None:
    """Append many ingestion records to the manifest in a single write."""
    if not records:
        return
    lake_dir.mkdir(parents=True, exist_ok=True)
    path = lake_dir / "_manifest.parquet"
    rows = pd.DataFrame(records)
    if path.exists():
        rows = pd.concat([pd.read_parquet(path), rows], ignore_index=True)
    rows.to_parquet(path, index=False)


def manifest_keys(lake_dir: Path) -> set[tuple]:
    """Return the set of (dataset, symbol, period) keys already ingested."""
    path = lake_dir / "_manifest.parquet"
    if not path.exists():
        return set()
    m = pd.read_parquet(path)
    if m.empty:
        return set()
    return set(zip(m["dataset"], m["symbol"], m["period"]))
