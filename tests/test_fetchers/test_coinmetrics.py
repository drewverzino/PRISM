"""Tests for CoinMetricsFetcher with mocked httpx.get."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.data.fetchers.coinmetrics import CoinMetricsFetcher


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_httpx_response(payload: dict) -> MagicMock:
    mock = MagicMock()
    mock.raise_for_status.return_value = None
    mock.json.return_value = payload
    return mock


def _make_cm_payload(n: int = 3, next_token: str | None = None) -> dict:
    """Build a Coin Metrics API response payload with n rows (CapMVRVCur metric)."""
    data = [
        {
            "time": f"2024-01-0{i + 1}T00:00:00.000000000Z",
            "CapMVRVCur": str(2.125 + i * 0.01),
        }
        for i in range(n)
    ]
    payload: dict = {"data": data}
    if next_token:
        payload["next_page_token"] = next_token
    return payload


# ---------------------------------------------------------------------------
# Tests: basic fetch
# ---------------------------------------------------------------------------

class TestCoinMetricsFetchBasic:
    def test_fetch_returns_both_tables(self):
        fetcher = CoinMetricsFetcher()
        payload = _make_cm_payload(3)
        with patch(
            "src.data.fetchers.coinmetrics.httpx.get",
            return_value=_make_httpx_response(payload),
        ):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-03")

        assert "mvrv" in result
        assert "nupl" in result
        assert not result["mvrv"].empty
        assert not result["nupl"].empty

    def test_mvrv_columns(self):
        fetcher = CoinMetricsFetcher()
        payload = _make_cm_payload(3)
        with patch(
            "src.data.fetchers.coinmetrics.httpx.get",
            return_value=_make_httpx_response(payload),
        ):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-03")

        assert set(result["mvrv"].columns) == {"symbol", "date", "mvrv", "source"}

    def test_nupl_columns(self):
        fetcher = CoinMetricsFetcher()
        payload = _make_cm_payload(3)
        with patch(
            "src.data.fetchers.coinmetrics.httpx.get",
            return_value=_make_httpx_response(payload),
        ):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-03")

        assert set(result["nupl"].columns) == {"symbol", "date", "nupl", "source"}

    def test_source_is_coinmetrics(self):
        fetcher = CoinMetricsFetcher()
        payload = _make_cm_payload(1)
        with patch(
            "src.data.fetchers.coinmetrics.httpx.get",
            return_value=_make_httpx_response(payload),
        ):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-01")

        assert (result["mvrv"]["source"] == "coinmetrics").all()
        assert (result["nupl"]["source"] == "coinmetrics").all()


# ---------------------------------------------------------------------------
# Tests: computation correctness
# ---------------------------------------------------------------------------

class TestMVRVComputation:
    """MVRV = CapMVRVCur (precomputed by Coin Metrics)."""

    def test_mvrv_value(self):
        """CapMVRVCur = 2.125 → mvrv = 2.125."""
        fetcher = CoinMetricsFetcher()
        payload = {
            "data": [
                {
                    "time": "2024-01-01T00:00:00.000000000Z",
                    "CapMVRVCur": "2.125",
                }
            ]
        }
        with patch(
            "src.data.fetchers.coinmetrics.httpx.get",
            return_value=_make_httpx_response(payload),
        ):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-01")

        assert abs(result["mvrv"]["mvrv"].iloc[0] - 2.125) < 1e-9


class TestNUPLComputation:
    """NUPL = (MVRV - 1) / MVRV."""

    def test_nupl_value(self):
        """(2.125 - 1) / 2.125 = 1.125 / 2.125 ≈ 0.529411..."""
        fetcher = CoinMetricsFetcher()
        payload = {
            "data": [
                {
                    "time": "2024-01-01T00:00:00.000000000Z",
                    "CapMVRVCur": "2.125",
                }
            ]
        }
        with patch(
            "src.data.fetchers.coinmetrics.httpx.get",
            return_value=_make_httpx_response(payload),
        ):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-01")

        expected_nupl = (2.125 - 1.0) / 2.125
        assert abs(result["nupl"]["nupl"].iloc[0] - expected_nupl) < 1e-9


# ---------------------------------------------------------------------------
# Tests: unsupported symbol
# ---------------------------------------------------------------------------

class TestUnsupportedSymbol:
    def test_sol_returns_empty_dataframes(self):
        fetcher = CoinMetricsFetcher()
        result = fetcher.fetch("SOL", "2024-01-01", "2024-01-03")

        assert result["mvrv"].empty
        assert result["nupl"].empty

    def test_avax_returns_empty_dataframes(self):
        fetcher = CoinMetricsFetcher()
        result = fetcher.fetch("AVAX", "2024-01-01", "2024-01-03")

        assert result["mvrv"].empty
        assert result["nupl"].empty

    def test_no_api_call_for_unsupported_symbol(self):
        fetcher = CoinMetricsFetcher()
        with patch("src.data.fetchers.coinmetrics.httpx.get") as mock_get:
            fetcher.fetch("SOL", "2024-01-01", "2024-01-03")

        mock_get.assert_not_called()


# ---------------------------------------------------------------------------
# Tests: pagination
# ---------------------------------------------------------------------------

class TestPagination:
    def test_paginate_follows_next_page_token(self):
        """When next_page_token is present, fetcher should make a second request."""
        fetcher = CoinMetricsFetcher()

        page1 = _make_cm_payload(1, next_token="page2token")
        page2 = _make_cm_payload(1, next_token=None)

        responses = [
            _make_httpx_response(page1),
            _make_httpx_response(page2),
        ]

        with patch(
            "src.data.fetchers.coinmetrics.httpx.get", side_effect=responses
        ) as mock_get:
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-02")

        assert mock_get.call_count == 2
        # Two rows (one from each page)
        assert len(result["mvrv"]) == 2

    def test_single_page_makes_one_request(self):
        fetcher = CoinMetricsFetcher()
        payload = _make_cm_payload(3, next_token=None)

        with patch(
            "src.data.fetchers.coinmetrics.httpx.get",
            return_value=_make_httpx_response(payload),
        ) as mock_get:
            fetcher.fetch("BTC", "2024-01-01", "2024-01-03")

        assert mock_get.call_count == 1


# ---------------------------------------------------------------------------
# Tests: metadata
# ---------------------------------------------------------------------------

class TestCoinMetricsFetcherMetadata:
    def test_source_name(self):
        assert CoinMetricsFetcher.source_name == "coinmetrics"

    def test_tables(self):
        assert set(CoinMetricsFetcher.tables) == {"mvrv", "nupl"}

    def test_does_not_require_api_key(self):
        assert CoinMetricsFetcher.requires_api_key is False

    def test_rate_limit_delay(self):
        assert CoinMetricsFetcher.rate_limit_delay == 0.7
