"""Tests for DeribitFetcher with mocked httpx.get."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.data.fetchers.deribit import DeribitFetcher


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_httpx_response(payload: dict) -> MagicMock:
    mock = MagicMock()
    mock.raise_for_status.return_value = None
    mock.json.return_value = payload
    return mock


def _make_dvol_payload(n: int = 3) -> dict:
    """Build a Deribit DVOL API response with n daily bars.

    Each record is [timestamp_ms, open, high, low, close].
    The fetcher uses close (index 4) as the dvol value.
    """
    # 2024-01-01 00:00 UTC = 1704067200000 ms
    base_ms = 1_704_067_200_000
    data = [
        [base_ms + i * 86_400_000, 56.0 - i * 0.5, 57.0 - i * 0.5, 54.0 - i * 0.5, 55.2 - i * 0.5]
        for i in range(n)
    ]
    return {"result": {"data": data}}


# ---------------------------------------------------------------------------
# Tests: fetch()
# ---------------------------------------------------------------------------

class TestDeribitFetch:
    def test_fetch_returns_dvol_key(self):
        fetcher = DeribitFetcher()
        payload = _make_dvol_payload(3)
        with patch(
            "src.data.fetchers.deribit.httpx.get",
            return_value=_make_httpx_response(payload),
        ):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-03")

        assert "dvol" in result

    def test_dvol_correct_columns(self):
        fetcher = DeribitFetcher()
        payload = _make_dvol_payload(3)
        with patch(
            "src.data.fetchers.deribit.httpx.get",
            return_value=_make_httpx_response(payload),
        ):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-03")

        assert set(result["dvol"].columns) == {"symbol", "date", "dvol", "source"}

    def test_dvol_values_are_correct(self):
        """dvol comes from the close (index 4) of each [ts, open, high, low, close] record."""
        fetcher = DeribitFetcher()
        payload = {
            "result": {
                "data": [
                    [1_704_067_200_000, 55.0, 56.0, 54.0, 55.2],
                    [1_704_153_600_000, 53.0, 54.5, 52.5, 53.8],
                ]
            }
        }
        with patch(
            "src.data.fetchers.deribit.httpx.get",
            return_value=_make_httpx_response(payload),
        ):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-02")

        df = result["dvol"]
        assert abs(df["dvol"].iloc[0] - 55.2) < 1e-9
        assert abs(df["dvol"].iloc[1] - 53.8) < 1e-9

    def test_dvol_symbol_set_correctly(self):
        fetcher = DeribitFetcher()
        payload = _make_dvol_payload(2)
        with patch(
            "src.data.fetchers.deribit.httpx.get",
            return_value=_make_httpx_response(payload),
        ):
            result = fetcher.fetch("ETH", "2024-01-01", "2024-01-02")

        assert (result["dvol"]["symbol"] == "ETH").all()

    def test_dvol_source_is_deribit(self):
        fetcher = DeribitFetcher()
        payload = _make_dvol_payload(2)
        with patch(
            "src.data.fetchers.deribit.httpx.get",
            return_value=_make_httpx_response(payload),
        ):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-02")

        assert (result["dvol"]["source"] == "deribit").all()

    def test_fetch_uses_deribit_symbol_map(self):
        """BTC symbol should map to 'BTC' currency param."""
        fetcher = DeribitFetcher()
        payload = _make_dvol_payload(1)

        with patch(
            "src.data.fetchers.deribit.httpx.get",
            return_value=_make_httpx_response(payload),
        ) as mock_get:
            fetcher.fetch("BTC", "2024-01-01", "2024-01-01")

        _, kwargs = mock_get.call_args
        assert kwargs.get("params", {}).get("currency") == "BTC"

    def test_fetch_eth_uses_eth_currency(self):
        fetcher = DeribitFetcher()
        payload = _make_dvol_payload(1)

        with patch(
            "src.data.fetchers.deribit.httpx.get",
            return_value=_make_httpx_response(payload),
        ) as mock_get:
            fetcher.fetch("ETH", "2024-01-01", "2024-01-01")

        _, kwargs = mock_get.call_args
        assert kwargs.get("params", {}).get("currency") == "ETH"

    def test_fetch_resolution_is_daily(self):
        """Resolution parameter must be 86400 seconds (daily)."""
        fetcher = DeribitFetcher()
        payload = _make_dvol_payload(1)

        with patch(
            "src.data.fetchers.deribit.httpx.get",
            return_value=_make_httpx_response(payload),
        ) as mock_get:
            fetcher.fetch("BTC", "2024-01-01", "2024-01-01")

        _, kwargs = mock_get.call_args
        assert kwargs.get("params", {}).get("resolution") == 86400

    def test_empty_data_returns_empty_dataframe(self):
        fetcher = DeribitFetcher()
        payload = {"result": {"data": []}}
        with patch(
            "src.data.fetchers.deribit.httpx.get",
            return_value=_make_httpx_response(payload),
        ):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-03")

        assert result["dvol"].empty


# ---------------------------------------------------------------------------
# Tests: unsupported symbols
# ---------------------------------------------------------------------------

class TestDeribitUnsupportedSymbol:
    def test_sol_returns_empty_dataframe(self):
        fetcher = DeribitFetcher()
        result = fetcher.fetch("SOL", "2024-01-01", "2024-01-03")

        assert result["dvol"].empty

    def test_no_api_call_for_unsupported_symbol(self):
        fetcher = DeribitFetcher()
        with patch("src.data.fetchers.deribit.httpx.get") as mock_get:
            fetcher.fetch("LINK", "2024-01-01", "2024-01-03")

        mock_get.assert_not_called()


# ---------------------------------------------------------------------------
# Tests: metadata
# ---------------------------------------------------------------------------

class TestDeribitFetcherMetadata:
    def test_source_name(self):
        assert DeribitFetcher.source_name == "deribit"

    def test_tables(self):
        assert DeribitFetcher.tables == ["dvol"]

    def test_does_not_require_api_key(self):
        assert DeribitFetcher.requires_api_key is False

    def test_rate_limit_delay(self):
        assert DeribitFetcher.rate_limit_delay == 1.0
