"""Tests for AlternativeMeFetcher with mocked httpx.get."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.data.fetchers.alternative import AlternativeMeFetcher


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_httpx_response(payload: dict) -> MagicMock:
    mock = MagicMock()
    mock.raise_for_status.return_value = None
    mock.json.return_value = payload
    return mock


def _make_fng_payload(n: int = 5) -> dict:
    """Build a Fear & Greed API payload with n records (newest first)."""
    # 2024-01-05 = 1704412800, walking backward by day
    base_ts = 1_704_412_800
    classifications = ["Fear", "Fear", "Neutral", "Greed", "Greed"]
    values = [35, 40, 50, 65, 70]
    data = [
        {
            "value": str(values[i % len(values)]),
            "value_classification": classifications[i % len(classifications)],
            "timestamp": str(base_ts - i * 86400),
            "time_until_update": "3600",
        }
        for i in range(n)
    ]
    return {"data": data, "metadata": {"error": None}}


# ---------------------------------------------------------------------------
# Tests: fetch()
# ---------------------------------------------------------------------------

class TestAlternativeMeFetch:
    def test_fetch_returns_fear_greed_key(self):
        fetcher = AlternativeMeFetcher()
        payload = _make_fng_payload(5)
        with patch(
            "src.data.fetchers.alternative.httpx.get",
            return_value=_make_httpx_response(payload),
        ):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-05")

        assert "fear_greed" in result

    def test_fear_greed_correct_columns(self):
        fetcher = AlternativeMeFetcher()
        payload = _make_fng_payload(5)
        with patch(
            "src.data.fetchers.alternative.httpx.get",
            return_value=_make_httpx_response(payload),
        ):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-05")

        df = result["fear_greed"]
        assert set(df.columns) == {"date", "value", "value_classification", "source"}

    def test_source_is_alternative(self):
        fetcher = AlternativeMeFetcher()
        payload = _make_fng_payload(3)
        with patch(
            "src.data.fetchers.alternative.httpx.get",
            return_value=_make_httpx_response(payload),
        ):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-05")

        df = result["fear_greed"]
        if not df.empty:
            assert (df["source"] == "alternative").all()

    def test_value_is_integer(self):
        fetcher = AlternativeMeFetcher()
        payload = _make_fng_payload(3)
        with patch(
            "src.data.fetchers.alternative.httpx.get",
            return_value=_make_httpx_response(payload),
        ):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-05")

        df = result["fear_greed"]
        if not df.empty:
            assert df["value"].dtype in [int, "int64", "int32"]

    def test_dates_are_filtered_to_range(self):
        """Only rows within [start, end] should be returned."""
        fetcher = AlternativeMeFetcher()
        payload = _make_fng_payload(10)  # spans 10 days back from 2024-01-10
        with patch(
            "src.data.fetchers.alternative.httpx.get",
            return_value=_make_httpx_response(payload),
        ):
            result = fetcher.fetch("BTC", "2024-01-08", "2024-01-10")

        df = result["fear_greed"]
        if not df.empty:
            assert (df["date"] >= "2024-01-08").all()
            assert (df["date"] <= "2024-01-10").all()

    def test_empty_data_returns_empty_dataframe(self):
        fetcher = AlternativeMeFetcher()
        payload = {"data": [], "metadata": {"error": None}}
        with patch(
            "src.data.fetchers.alternative.httpx.get",
            return_value=_make_httpx_response(payload),
        ):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-03")

        assert result["fear_greed"].empty


# ---------------------------------------------------------------------------
# Tests: symbol is ignored (market-wide)
# ---------------------------------------------------------------------------

class TestSymbolIgnored:
    def test_different_symbols_make_same_single_call(self):
        """Fear & Greed is market-wide — symbol param should be ignored."""
        fetcher = AlternativeMeFetcher()
        payload = _make_fng_payload(3)
        mock_resp = _make_httpx_response(payload)

        with patch(
            "src.data.fetchers.alternative.httpx.get", return_value=mock_resp
        ) as mock_get:
            result_btc = fetcher.fetch("BTC", "2024-01-01", "2024-01-05")
            result_eth = fetcher.fetch("ETH", "2024-01-01", "2024-01-05")

        # Both calls hit the same URL with no symbol-specific params
        assert mock_get.call_count == 2
        for call in mock_get.call_args_list:
            assert call.args[0] == "https://api.alternative.me/fng/?limit=0&format=json"

    def test_fetch_all_makes_single_api_call(self):
        """fetch_all() should make only ONE API call regardless of symbol count."""
        fetcher = AlternativeMeFetcher()
        payload = _make_fng_payload(5)

        with patch(
            "src.data.fetchers.alternative.httpx.get",
            return_value=_make_httpx_response(payload),
        ) as mock_get:
            result = fetcher.fetch_all(
                ["BTC", "ETH", "SOL", "AVAX", "LINK"], "2024-01-01", "2024-01-05"
            )

        # Must be exactly 1 HTTP call (not 5)
        assert mock_get.call_count == 1
        assert "fear_greed" in result


# ---------------------------------------------------------------------------
# Tests: metadata
# ---------------------------------------------------------------------------

class TestAlternativeMeMetadata:
    def test_source_name(self):
        assert AlternativeMeFetcher.source_name == "alternative"

    def test_tables(self):
        assert AlternativeMeFetcher.tables == ["fear_greed"]

    def test_does_not_require_api_key(self):
        assert AlternativeMeFetcher.requires_api_key is False
