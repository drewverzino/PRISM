"""Kraken Futures public API fetcher (Amendment F — Phase 2 venue).

Fetches perpetual contract data from Kraken Futures (futures.kraken.com),
a CFTC-regulated (NFC designation) venue that is US-legal for retail traders.

Key facts:
- Symbol convention: PF_{BASE}USD (e.g. PF_ATOMUSD, PF_NEARUSD)
- Funding mechanism: hourly premium records (not 8-hour like Gate.io/Binance)
- Rate limit: 60 requests/minute on public endpoints (~1 req/s safely)
- Historical data available from each contract's listing date

Funding rate conversion:
  hourly_premium → daily: daily_rate = sum(24 hourly premiums)
  daily → annualised: annual_rate = daily_rate × 365
  For comparability with Gate.io (8-hour funding, annualised):
    gate_daily = gate_8h_rate × 3 (three 8h periods)
    kraken_daily = sum(24 hourly premiums)
  Both are then annualised as rate × 365. Units match.

Reference: PRISM_spec.md §2.2, Amendment F.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

import httpx
import pandas as pd

log = logging.getLogger(__name__)

_BASE_URL = "https://futures.kraken.com/derivatives/api/v3"
_CHARTS_URL = "https://futures.kraken.com/api/charts/v1"
_RATE_LIMIT_DELAY = 1.1  # ~0.9 req/s, within 1 req/s limit
_MAX_RETRIES = 3
_RETRY_DELAY = 5.0


def _get(endpoint: str, params: dict | None = None, timeout: int = 30) -> dict:
    """GET request with retry logic and rate limiting."""
    url = f"{_BASE_URL}/{endpoint}"
    for attempt in range(_MAX_RETRIES):
        try:
            resp = httpx.get(url, params=params or {}, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPStatusError as exc:
            log.warning("Kraken Futures HTTP %s for %s (attempt %d/%d)",
                        exc.response.status_code, url, attempt + 1, _MAX_RETRIES)
            if attempt < _MAX_RETRIES - 1:
                time.sleep(_RETRY_DELAY)
        except Exception as exc:
            log.warning("Kraken Futures request failed: %s (attempt %d/%d)",
                        exc, attempt + 1, _MAX_RETRIES)
            if attempt < _MAX_RETRIES - 1:
                time.sleep(_RETRY_DELAY)
    return {}


def _parse_iso_to_ms(date_str: str) -> int:
    """Convert ISO date string to Unix milliseconds (start of day UTC)."""
    dt = datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


# ---------------------------------------------------------------------------
# Function 1: fetch_instruments
# ---------------------------------------------------------------------------

def fetch_instruments() -> pd.DataFrame:
    """Fetch all active Kraken Futures perpetual contracts and their specs.

    Returns
    -------
    pd.DataFrame
        Columns: symbol, contract_size, tick_size, margin_rate, listing_date.
        Filtered to PF_* (perpetual futures) instruments only.
        Empty DataFrame if the API call fails.

    Notes
    -----
    Use this to:
    - Verify that PF_{ASSET}USD exists and is active (Gate 2 check)
    - Retrieve contract multipliers for src/config.py:KRAKEN_CONTRACT_MULTIPLIERS
    - Retrieve initial margin rates for src/config.py:KRAKEN_MARGIN_RATES
    """
    data = _get("instruments")
    instruments = data.get("instruments", [])
    if not instruments:
        log.error("fetch_instruments: empty response from Kraken Futures")
        return pd.DataFrame()

    rows = []
    for inst in instruments:
        symbol = inst.get("symbol", "")
        if not symbol.startswith("PF_"):
            continue  # skip non-perpetual instruments

        # Extract base asset from PF_ATOMUSD → ATOM
        base = symbol[3:-3] if symbol.endswith("USD") else None

        rows.append({
            "symbol": symbol,
            "base": base,
            "contract_size": inst.get("contractSize", inst.get("contract_size")),
            "tick_size": inst.get("tickSize", inst.get("tick_size")),
            "margin_rate": inst.get("marginLevels", [{}])[0].get("initialMargin") if inst.get("marginLevels") else None,
            "listing_date": inst.get("openingDate", inst.get("listing_date", "")),
            "tradeable": inst.get("tradeable", True),
            "tag": inst.get("tag", ""),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Parse listing_date
    df["listing_date"] = pd.to_datetime(df["listing_date"], errors="coerce").dt.strftime("%Y-%m-%d")

    log.info("fetch_instruments: found %d active PF perpetuals", len(df))
    return df


# ---------------------------------------------------------------------------
# Function 2: fetch_funding_rates
# ---------------------------------------------------------------------------

def fetch_funding_rates(
    symbol: str,
    start: str,
    end: str,
) -> pd.DataFrame:
    """Fetch historical premium (funding rate) records for a Kraken Futures perpetual.

    Kraken uses hourly premium records. This function aggregates to daily rates
    and annualises them to match the Gate.io funding rate convention used in
    the IS backtest.

    Parameters
    ----------
    symbol:
        Kraken Futures symbol (e.g. "PF_ATOMUSD"). Use KRAKEN_SYMBOL_MAP to
        convert PRISM asset names.
    start:
        ISO date string (inclusive).
    end:
        ISO date string (inclusive).

    Returns
    -------
    pd.DataFrame
        Columns: date (str), rate (float, annualised), source ('kraken_futures').
        One row per date. Dates with no hourly premiums are excluded.
        Empty DataFrame if the API call fails or returns no data.

    Notes
    -----
    Kraken funding convention:
        premium_rate_per_hour × 8760 = annualised funding rate
    Daily rate (sum of 24 hourly premiums):
        daily_rate_annualised = sum(hourly_premiums_for_day) × 365
    For comparability with Gate.io (3 × 8-hour rates per day):
        Both are converted to same-day annualised convention → directly comparable.
    """
    start_ms = _parse_iso_to_ms(start)
    end_ms = _parse_iso_to_ms(end) + 86_400_000  # inclusive end

    all_records: list[dict] = []
    current_start_ms = start_ms

    while current_start_ms < end_ms:
        data = _get("history", params={
            "tick_type": "premium_record",
            "symbol": symbol,
            "startTime": current_start_ms,
        })
        history = data.get("history", [])

        if not history:
            break

        all_records.extend(history)

        # Kraken returns records with 'time' in ms
        latest_ms = max(r.get("time", 0) for r in history)
        if latest_ms <= current_start_ms or latest_ms >= end_ms:
            break

        current_start_ms = latest_ms + 1
        time.sleep(_RATE_LIMIT_DELAY)

    if not all_records:
        log.warning("fetch_funding_rates: no data for %s %s–%s", symbol, start, end)
        return pd.DataFrame()

    df = pd.DataFrame(all_records)

    # 'premium' column contains the hourly rate
    if "premium" not in df.columns and "rate" not in df.columns:
        log.error("fetch_funding_rates: unexpected columns %s", df.columns.tolist())
        return pd.DataFrame()

    rate_col = "premium" if "premium" in df.columns else "rate"
    df["datetime"] = pd.to_datetime(df.get("time", df.get("timestamp", 0)), unit="ms", utc=True)
    df["date"] = df["datetime"].dt.strftime("%Y-%m-%d")
    df = df[(df["date"] >= start) & (df["date"] <= end)]

    # Aggregate hourly to daily: sum premiums per day, then annualise
    daily = df.groupby("date")[rate_col].sum().reset_index()
    daily.columns = ["date", "daily_rate_sum"]
    daily["rate"] = daily["daily_rate_sum"] * 365  # annualise
    daily["source"] = "kraken_futures"

    result = daily[["date", "rate", "source"]].copy()
    log.info("fetch_funding_rates: %d daily records for %s %s–%s", len(result), symbol, start, end)
    return result


# ---------------------------------------------------------------------------
# Function 3: fetch_ohlcv
# ---------------------------------------------------------------------------

def fetch_ohlcv(
    symbol: str,
    start: str,
    end: str,
) -> pd.DataFrame:
    """Fetch historical daily OHLCV data for a Kraken Futures perpetual.

    Uses the Kraken Charts API (separate base URL from the derivatives API).
    Paginates automatically using the `more_candles` flag.

    Parameters
    ----------
    symbol:
        Kraken Futures symbol (e.g. "PF_ATOMUSD").
    start, end:
        ISO date strings (inclusive).

    Returns
    -------
    pd.DataFrame
        Columns: symbol (str), date (str), open, high, low, close, volume (float),
        source ('kraken_futures').
        Empty DataFrame if the API call fails.
    """
    start_sec = _parse_iso_to_ms(start) // 1000
    end_sec = (_parse_iso_to_ms(end) + 86_400_000) // 1000

    all_candles: list[dict] = []
    current_from = start_sec

    while True:
        url = f"{_CHARTS_URL}/trade/{symbol}/1D"
        for attempt in range(_MAX_RETRIES):
            try:
                resp = httpx.get(url, params={"from": current_from, "to": end_sec}, timeout=30)
                resp.raise_for_status()
                data = resp.json()
                break
            except Exception as exc:
                log.warning("Kraken Charts %s attempt %d/%d: %s", symbol, attempt + 1, _MAX_RETRIES, exc)
                if attempt < _MAX_RETRIES - 1:
                    time.sleep(_RETRY_DELAY)
                else:
                    data = {}

        candles = data.get("candles", [])
        if not candles:
            break

        all_candles.extend(candles)

        if not data.get("more_candles", False):
            break

        # Advance window past the last returned candle
        last_time_ms = max(int(c["time"]) for c in candles)
        current_from = last_time_ms // 1000 + 86_400
        time.sleep(_RATE_LIMIT_DELAY)

    if not all_candles:
        log.warning("fetch_ohlcv: no data for %s %s to %s", symbol, start, end)
        return pd.DataFrame()

    rows = []
    for c in all_candles:
        ts_ms = int(c["time"])
        dt = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
        date_str = dt.strftime("%Y-%m-%d")
        if date_str < start or date_str > end:
            continue
        rows.append({
            "symbol": symbol,
            "date": date_str,
            "open":   float(c.get("open",  "nan")),
            "high":   float(c.get("high",  "nan")),
            "low":    float(c.get("low",   "nan")),
            "close":  float(c.get("close", "nan")),
            "volume": float(c.get("volume", 0.0)),
            "source": "kraken_futures",
        })

    df = pd.DataFrame(rows).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    log.info("fetch_ohlcv: %d daily bars for %s %s to %s", len(df), symbol, start, end)
    return df


# ---------------------------------------------------------------------------
# Function 4: fetch_open_interest
# ---------------------------------------------------------------------------

def fetch_open_interest(symbol: str) -> float | None:
    """Fetch current open interest for a Kraken Futures perpetual in USD.

    Parameters
    ----------
    symbol:
        Kraken Futures symbol (e.g. "PF_ATOMUSD").

    Returns
    -------
    float or None
        Open interest in USD (contracts × contract_size × mark_price).
        None if the ticker is not found or the API call fails.
    """
    data = _get("tickers")
    tickers = data.get("tickers", [])

    for ticker in tickers:
        if ticker.get("symbol") == symbol:
            oi_contracts = ticker.get("openInterest", 0.0)
            mark_price = ticker.get("markPrice", ticker.get("last", 0.0))
            # Without the contract multiplier, return OI in contract units × price
            # The caller must multiply by the contract size from fetch_instruments().
            return float(oi_contracts) * float(mark_price) if mark_price else None

    log.warning("fetch_open_interest: symbol %s not found in tickers", symbol)
    return None
