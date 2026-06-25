"""yfinance-backed fetcher for the macro-overlay sleeves.

Sleeves: equities (SPY), gold (GLD), commodities (DBC), dollar (UUP). Plus the
13-week T-bill yield (``^IRX``) used by the equity-carry signal. Keyless — yfinance
is already a Core-v1 required dependency of the repo.

Design:
- ``auto_adjust=True`` close → total-return price (dividends reinvested), used for sleeve returns.
- ``yf.Ticker("SPY").dividends`` → raw cash dividend amounts, used for the carry dividend yield.
- ``^IRX`` close / 100 → 3-month T-bill yield in decimal, the carry T-bill leg.

Data is cached to ``data/macro/*.parquet``; the backtest reads only the cache so reruns
are deterministic and offline. See spec docs/superpowers/specs/2026-06-24-macro-sleeve-overlay-design.md.
"""
from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import pandas as pd

try:
    import yfinance as yf
except ImportError as exc:  # pragma: no cover
    raise ImportError("yfinance is required: pip install yfinance") from exc

logger = logging.getLogger(__name__)

CACHE_DIR = Path("data/macro")
MACRO_ETFS = ["SPY", "GLD", "DBC", "UUP"]
_INGEST_START = "2015-01-01"  # well before the 2019-11 window + 252d TF warm-up


def _normalize_close(raw: pd.DataFrame) -> pd.Series:
    """Extract an ascending, tz-naive float ``close`` Series from a yfinance download.

    Handles the MultiIndex columns yfinance returns for single-ticker downloads.
    """
    if raw is None or raw.empty:
        raise ValueError("empty yfinance download")
    if isinstance(raw.columns, pd.MultiIndex):
        raw = raw.copy()
        raw.columns = raw.columns.get_level_values(0)
    s = raw["Close"].astype(float)
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s.index = idx
    return s.sort_index().rename("close")


# --------------------------------------------------------------------------- #
# Network fetchers
# --------------------------------------------------------------------------- #

def fetch_close(ticker: str, start: str, end: str) -> pd.Series:
    raw = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    return _normalize_close(raw)


def fetch_dividends(ticker: str) -> pd.Series:
    div = yf.Ticker(ticker).dividends
    if div is None or len(div) == 0:
        return pd.Series(dtype=float, name="dividend")
    idx = pd.DatetimeIndex(div.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    div.index = idx
    return div.astype(float).sort_index().rename("dividend")


def fetch_tbill_3m(start: str, end: str) -> pd.Series:
    raw = yf.download("^IRX", start=start, end=end, progress=False, auto_adjust=True)
    # ^IRX is quoted in percent (e.g. 5.25 == 5.25%); convert to decimal.
    return (_normalize_close(raw) / 100.0).rename("tbill_3m")


# --------------------------------------------------------------------------- #
# Cache ingest + loaders
# --------------------------------------------------------------------------- #

def ingest_all(start: str = _INGEST_START, end: str | None = None) -> None:
    """Fetch all macro series and write the parquet cache. Run once."""
    end = end or date.today().isoformat()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for sym in MACRO_ETFS:
        logger.info("fetching %s adj close %s..%s", sym, start, end)
        fetch_close(sym, start, end).to_frame().to_parquet(CACHE_DIR / f"{sym}_daily.parquet")
    logger.info("fetching SPY dividends")
    fetch_dividends("SPY").to_frame().to_parquet(CACHE_DIR / "SPY_dividends.parquet")
    logger.info("fetching 3m T-bill (^IRX)")
    fetch_tbill_3m(start, end).to_frame().to_parquet(CACHE_DIR / "tbill_3m.parquet")
    logger.info("macro cache written to %s", CACHE_DIR)


def load_close(symbol: str) -> pd.Series:
    return pd.read_parquet(CACHE_DIR / f"{symbol}_daily.parquet")["close"]


def load_dividends(symbol: str) -> pd.Series:
    return pd.read_parquet(CACHE_DIR / f"{symbol}_dividends.parquet")["dividend"]


def load_tbill_3m() -> pd.Series:
    return pd.read_parquet(CACHE_DIR / "tbill_3m.parquet")["tbill_3m"]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ingest_all()
