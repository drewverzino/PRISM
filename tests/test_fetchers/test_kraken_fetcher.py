"""Tests for kraken_futures.py (Step 0E).

Pure unit tests covering data transformation logic. No live API calls.
All network-dependent functions are tested with mocked responses.
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.data.fetchers.kraken_futures import (
    _parse_iso_to_ms,
    fetch_funding_rates,
    fetch_instruments,
    fetch_ohlcv,
    fetch_open_interest,
)


# ---------------------------------------------------------------------------
# _parse_iso_to_ms helper
# ---------------------------------------------------------------------------

def test_parse_iso_to_ms_known_date():
    ms = _parse_iso_to_ms("2022-01-01")
    # 2022-01-01 00:00:00 UTC = 1640995200 seconds
    assert ms == 1640995200000


def test_parse_iso_to_ms_sequential():
    ms1 = _parse_iso_to_ms("2022-01-01")
    ms2 = _parse_iso_to_ms("2022-01-02")
    assert ms2 - ms1 == 86_400_000  # exactly 24 hours


# ---------------------------------------------------------------------------
# fetch_instruments — mocked
# ---------------------------------------------------------------------------

_MOCK_INSTRUMENTS_RESPONSE = {
    "instruments": [
        {
            "symbol": "PF_ATOMUSD",
            "contractSize": 1.0,
            "tickSize": 0.001,
            "marginLevels": [{"initialMargin": 0.05}],
            "openingDate": "2021-04-01T00:00:00Z",
            "tradeable": True,
            "tag": "perpetual",
        },
        {
            "symbol": "PF_NEARUSD",
            "contractSize": 1.0,
            "tickSize": 0.001,
            "marginLevels": [{"initialMargin": 0.05}],
            "openingDate": "2021-06-15T00:00:00Z",
            "tradeable": True,
            "tag": "perpetual",
        },
        {
            "symbol": "FI_XBTUSD_250328",  # non-perpetual — should be excluded
            "contractSize": 1.0,
            "tradeable": True,
        },
    ]
}


def test_fetch_instruments_pf_only():
    """Only PF_* symbols (perpetuals) should appear in the result."""
    with patch("src.data.fetchers.kraken_futures._get", return_value=_MOCK_INSTRUMENTS_RESPONSE):
        df = fetch_instruments()
    assert "PF_ATOMUSD" in df["symbol"].values
    assert "PF_NEARUSD" in df["symbol"].values
    assert "FI_XBTUSD_250328" not in df["symbol"].values


def test_fetch_instruments_multiplier_non_null():
    """contract_size must be present and non-null."""
    with patch("src.data.fetchers.kraken_futures._get", return_value=_MOCK_INSTRUMENTS_RESPONSE):
        df = fetch_instruments()
    atom_row = df[df["symbol"] == "PF_ATOMUSD"]
    assert not atom_row.empty
    assert atom_row.iloc[0]["contract_size"] is not None


def test_fetch_instruments_listing_date_parseable():
    """listing_date must be a valid ISO date string."""
    with patch("src.data.fetchers.kraken_futures._get", return_value=_MOCK_INSTRUMENTS_RESPONSE):
        df = fetch_instruments()
    for _, row in df.iterrows():
        if row["listing_date"]:
            pd.Timestamp(row["listing_date"])  # should not raise


def test_fetch_instruments_empty_response():
    """Empty API response returns empty DataFrame."""
    with patch("src.data.fetchers.kraken_futures._get", return_value={}):
        df = fetch_instruments()
    assert df.empty


# ---------------------------------------------------------------------------
# fetch_funding_rates — mocked
# ---------------------------------------------------------------------------

def _make_hourly_records(date: str, n: int = 24, rate: float = 0.0001) -> list[dict]:
    """Generate n hourly premium records for a given date."""
    base_ms = _parse_iso_to_ms(date)
    return [
        {"time": base_ms + i * 3_600_000, "premium": rate}
        for i in range(n)
    ]


def test_fetch_funding_rates_symbol_format():
    """Confirm PF_ATOMUSD format is accepted (not ATOM-USD or ATOMUSD)."""
    records = _make_hourly_records("2022-06-01", rate=0.0001)
    mock_response = {"history": records}

    with patch("src.data.fetchers.kraken_futures._get", return_value=mock_response) as mock_get:
        fetch_funding_rates("PF_ATOMUSD", "2022-06-01", "2022-06-01")
    call_args = mock_get.call_args_list[0]
    assert call_args[0][0] == "history"
    assert call_args[1]["params"]["symbol"] == "PF_ATOMUSD"


def test_fetch_funding_rates_daily_aggregation():
    """24 hourly premiums of 0.0001 → daily rate = 0.0024, annualised = 0.876.

    The mock returns records on first call and empty on subsequent calls to
    prevent the loop from fetching the same records twice.
    """
    records = _make_hourly_records("2022-06-01", n=24, rate=0.0001)
    # Return records once, then empty to terminate the loop cleanly
    call_count = {"n": 0}

    def _mock_get(endpoint, params=None):
        if params and params.get("tick_type") == "premium_record":
            call_count["n"] += 1
            if call_count["n"] == 1:
                return {"history": records}
        return {"history": []}

    with patch("src.data.fetchers.kraken_futures._get", side_effect=_mock_get):
        with patch("src.data.fetchers.kraken_futures.time.sleep"):
            df = fetch_funding_rates("PF_ATOMUSD", "2022-06-01", "2022-06-01")

    assert not df.empty
    assert "date" in df.columns and "rate" in df.columns
    # 24 hourly × 0.0001 = 0.0024 daily, × 365 = 0.876 annualised
    assert abs(df.iloc[0]["rate"] - 0.0024 * 365) < 1e-6


def test_fetch_funding_rates_plausible_range():
    """Annualised funding rate should be in a plausible range (-5 to +5 per year)."""
    records = _make_hourly_records("2022-06-01", n=24, rate=0.0001)

    def _mock_get(endpoint, params=None):
        return {"history": records}

    with patch("src.data.fetchers.kraken_futures._get", side_effect=_mock_get):
        with patch("src.data.fetchers.kraken_futures.time.sleep"):
            df = fetch_funding_rates("PF_ATOMUSD", "2022-06-01", "2022-06-30")

    if not df.empty:
        assert (df["rate"].abs() <= 5.0).all(), "Annualised rates outside [-5, +5] are suspicious"


def test_fetch_funding_rates_no_future_dates():
    """Result should not contain dates beyond the requested end date."""
    records = _make_hourly_records("2022-06-01", n=24, rate=0.0001)

    with patch("src.data.fetchers.kraken_futures._get", return_value={"history": records}):
        with patch("src.data.fetchers.kraken_futures.time.sleep"):
            df = fetch_funding_rates("PF_ATOMUSD", "2022-06-01", "2022-06-01")

    if not df.empty:
        assert (df["date"] <= "2022-06-01").all()


def test_fetch_funding_rates_rate_limit_sleep_called():
    """The fetcher must sleep between requests (rate limit compliance)."""
    records = _make_hourly_records("2022-06-01", n=24, rate=0.0001)

    with patch("src.data.fetchers.kraken_futures._get", return_value={"history": records}):
        with patch("src.data.fetchers.kraken_futures.time.sleep") as mock_sleep:
            fetch_funding_rates("PF_ATOMUSD", "2022-06-01", "2022-06-01")
    # At least one sleep call for the rate limit
    mock_sleep.assert_called()


# ---------------------------------------------------------------------------
# fetch_ohlcv — basic structure test
# ---------------------------------------------------------------------------

def test_fetch_ohlcv_columns():
    """Result must have the required columns for DataStore upsert."""
    # fetch_ohlcv uses httpx.get directly (Kraken Charts API, different base URL).
    # Candles are dicts with 'time' key (Unix seconds as int), not lists.
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "candles": [
            {"time": 1640995200000, "open": 46000.0, "high": 47000.0,
             "low": 45500.0, "close": 46500.0, "volume": 1234.5},
        ],
        "more_candles": False,
    }
    mock_response.raise_for_status = MagicMock()
    with patch("src.data.fetchers.kraken_futures.httpx.get", return_value=mock_response):
        df = fetch_ohlcv("PF_ATOMUSD", "2022-01-01", "2022-01-01")

    required_cols = {"symbol", "date", "open", "high", "low", "close", "volume", "source"}
    assert required_cols.issubset(set(df.columns)), f"Missing columns: {required_cols - set(df.columns)}"


def test_fetch_ohlcv_empty_response():
    mock_response = MagicMock()
    mock_response.json.return_value = {}
    mock_response.raise_for_status = MagicMock()
    with patch("src.data.fetchers.kraken_futures.httpx.get", return_value=mock_response):
        df = fetch_ohlcv("PF_ATOMUSD", "2022-01-01", "2022-01-01")
    assert df.empty


# ---------------------------------------------------------------------------
# Ticker / OI
# ---------------------------------------------------------------------------

def test_fetch_open_interest_returns_none_for_missing_symbol():
    mock_tickers = {"tickers": [{"symbol": "PF_ETHUSD", "openInterest": 1000.0, "markPrice": 1600.0}]}
    with patch("src.data.fetchers.kraken_futures._get", return_value=mock_tickers):
        result = fetch_open_interest("PF_ATOMUSD")
    assert result is None


def test_fetch_open_interest_returns_float():
    mock_tickers = {"tickers": [{"symbol": "PF_ATOMUSD", "openInterest": 5000.0, "markPrice": 12.50}]}
    with patch("src.data.fetchers.kraken_futures._get", return_value=mock_tickers):
        result = fetch_open_interest("PF_ATOMUSD")
    assert isinstance(result, float)
    assert abs(result - 5000.0 * 12.50) < 1e-6
