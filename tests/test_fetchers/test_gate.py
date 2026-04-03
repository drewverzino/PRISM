"""Tests for GateFetcher with mocked httpx.get."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.data.fetchers.gate import GateFetcher


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_httpx_response(data: list | dict) -> MagicMock:
    mock = MagicMock()
    mock.raise_for_status.return_value = None
    mock.json.return_value = data
    return mock


def _make_funding_page(n: int = 3, base_ts: int = 1704067200) -> list[dict]:
    """Return n funding rate records, newest-first, spaced 8h apart."""
    return [
        {"t": base_ts - i * 28800, "r": f"{0.0001 + i * 0.00001:.8f}"}
        for i in range(n)
    ]


def _make_stats_page(n: int = 3, base_ts: int = 1704067200) -> list[dict]:
    """Return n contract_stats records, newest-first, spaced 1day apart."""
    return [
        {
            "time": base_ts - i * 86400,
            "open_interest": str(500_000_000 + i * 1_000_000),
            "lsr_account": str(1.25 - i * 0.01),
            "long_liq_usd": str(5_000_000 + i * 100_000),
            "short_liq_usd": str(3_000_000 + i * 100_000),
        }
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Tests: _fetch_funding
# ---------------------------------------------------------------------------

class TestFetchFunding:
    def test_returns_correct_columns(self):
        fetcher = GateFetcher()
        page = _make_funding_page(3)
        with patch("src.data.fetchers.gate.httpx.get", return_value=_make_httpx_response(page)):
            df = fetcher._fetch_funding("BTC", "BTC_USDT", "2024-01-01", "2024-01-03")

        assert set(df.columns) == {"symbol", "date", "funding_rate_8h", "funding_rate_ann", "source"}

    def test_funding_rate_ann_formula(self):
        """funding_rate_ann should equal funding_rate_8h * 3 * 365."""
        fetcher = GateFetcher()
        page = _make_funding_page(3)
        with patch("src.data.fetchers.gate.httpx.get", return_value=_make_httpx_response(page)):
            df = fetcher._fetch_funding("BTC", "BTC_USDT", "2024-01-01", "2024-01-03")

        if not df.empty:
            expected = df["funding_rate_8h"] * 3 * 365
            pd.testing.assert_series_equal(
                df["funding_rate_ann"].reset_index(drop=True),
                expected.reset_index(drop=True),
                check_names=False,
            )

    def test_symbol_set_correctly(self):
        fetcher = GateFetcher()
        page = _make_funding_page(3)
        with patch("src.data.fetchers.gate.httpx.get", return_value=_make_httpx_response(page)):
            df = fetcher._fetch_funding("BTC", "BTC_USDT", "2024-01-01", "2024-01-03")

        if not df.empty:
            assert (df["symbol"] == "BTC").all()

    def test_source_is_gate(self):
        fetcher = GateFetcher()
        page = _make_funding_page(3)
        with patch("src.data.fetchers.gate.httpx.get", return_value=_make_httpx_response(page)):
            df = fetcher._fetch_funding("BTC", "BTC_USDT", "2024-01-01", "2024-01-03")

        if not df.empty:
            assert (df["source"] == "gate").all()

    def test_empty_response_returns_empty_dataframe(self):
        fetcher = GateFetcher()
        with patch("src.data.fetchers.gate.httpx.get", return_value=_make_httpx_response([])):
            df = fetcher._fetch_funding("BTC", "BTC_USDT", "2024-01-01", "2024-01-03")

        assert df.empty

    def test_only_to_param_passed(self):
        """Gate.io: never pass both `from` and `to`."""
        fetcher = GateFetcher()
        page = _make_funding_page(3)
        with patch(
            "src.data.fetchers.gate.httpx.get", return_value=_make_httpx_response(page)
        ) as mock_get:
            fetcher._fetch_funding("BTC", "BTC_USDT", "2024-01-01", "2024-01-03")

        # Inspect every call — none should have "from" in params
        for call in mock_get.call_args_list:
            params = call.kwargs.get("params", call.args[1] if len(call.args) > 1 else {})
            assert "from" not in params, "Gate.io: 'from' param must never be passed"


# ---------------------------------------------------------------------------
# Tests: _fetch_contract_stats
# ---------------------------------------------------------------------------

class TestFetchContractStats:
    def test_returns_all_three_tables(self):
        fetcher = GateFetcher()
        page = _make_stats_page(3)
        with patch("src.data.fetchers.gate.httpx.get", return_value=_make_httpx_response(page)):
            result = fetcher._fetch_contract_stats("BTC", "BTC_USDT", "2024-01-01", "2024-01-03")

        assert "open_interest" in result
        assert "liquidations" in result
        assert "long_short_ratio" in result

    def test_oi_columns(self):
        fetcher = GateFetcher()
        page = _make_stats_page(3)
        with patch("src.data.fetchers.gate.httpx.get", return_value=_make_httpx_response(page)):
            result = fetcher._fetch_contract_stats("BTC", "BTC_USDT", "2024-01-01", "2024-01-03")

        oi = result["open_interest"]
        if not oi.empty:
            assert "open_interest_usd" in oi.columns
            assert "symbol" in oi.columns
            assert "date" in oi.columns
            assert "source" in oi.columns

    def test_liquidations_columns(self):
        fetcher = GateFetcher()
        page = _make_stats_page(3)
        with patch("src.data.fetchers.gate.httpx.get", return_value=_make_httpx_response(page)):
            result = fetcher._fetch_contract_stats("BTC", "BTC_USDT", "2024-01-01", "2024-01-03")

        liq = result["liquidations"]
        if not liq.empty:
            assert "long_liq_usd" in liq.columns
            assert "short_liq_usd" in liq.columns

    def test_ls_ratio_columns(self):
        fetcher = GateFetcher()
        page = _make_stats_page(3)
        with patch("src.data.fetchers.gate.httpx.get", return_value=_make_httpx_response(page)):
            result = fetcher._fetch_contract_stats("BTC", "BTC_USDT", "2024-01-01", "2024-01-03")

        ls = result["long_short_ratio"]
        if not ls.empty:
            assert "lsr_account" in ls.columns

    def test_empty_response_returns_empty_dfs(self):
        fetcher = GateFetcher()
        with patch("src.data.fetchers.gate.httpx.get", return_value=_make_httpx_response([])):
            result = fetcher._fetch_contract_stats("BTC", "BTC_USDT", "2024-01-01", "2024-01-03")

        assert result["open_interest"].empty
        assert result["liquidations"].empty
        assert result["long_short_ratio"].empty


# ---------------------------------------------------------------------------
# Tests: fetch() — symbol mapping and integration
# ---------------------------------------------------------------------------

class TestFetch:
    def test_fetch_uses_gate_symbol_map(self):
        """BTC should map to BTC_USDT in the Gate.io contract param."""
        fetcher = GateFetcher()
        funding_page = _make_funding_page(3)
        stats_page = _make_stats_page(3)

        call_count = [0]

        def side_effect(url, params=None, **kwargs):
            call_count[0] += 1
            if "funding_rate" in url:
                assert params.get("contract") == "BTC_USDT"
                return _make_httpx_response(funding_page)
            else:
                assert params.get("contract") == "BTC_USDT"
                return _make_httpx_response(stats_page)

        with patch("src.data.fetchers.gate.httpx.get", side_effect=side_effect):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-03")

        assert "funding_rate" in result
        assert "open_interest" in result
        assert "liquidations" in result
        assert "long_short_ratio" in result

    def test_fetch_unknown_symbol_returns_empty_dfs(self):
        fetcher = GateFetcher()
        result = fetcher.fetch("UNKNOWN", "2024-01-01", "2024-01-03")

        for table in fetcher.tables:
            assert result[table].empty

    def test_fetch_eth_symbol_map(self):
        """ETH maps to ETH_USDT."""
        fetcher = GateFetcher()
        funding_page = _make_funding_page(1)
        stats_page = _make_stats_page(1)

        def side_effect(url, params=None, **kwargs):
            if "funding_rate" in url:
                assert params.get("contract") == "ETH_USDT"
                return _make_httpx_response(funding_page)
            else:
                assert params.get("contract") == "ETH_USDT"
                return _make_httpx_response(stats_page)

        with patch("src.data.fetchers.gate.httpx.get", side_effect=side_effect):
            fetcher.fetch("ETH", "2024-01-01", "2024-01-01")


# ---------------------------------------------------------------------------
# Tests: metadata
# ---------------------------------------------------------------------------

class TestGateFetcherMetadata:
    def test_source_name(self):
        assert GateFetcher.source_name == "gate"

    def test_tables(self):
        assert set(GateFetcher.tables) == {
            "funding_rate", "open_interest", "liquidations", "long_short_ratio"
        }

    def test_does_not_require_api_key(self):
        assert GateFetcher.requires_api_key is False

    def test_rate_limit_delay(self):
        assert GateFetcher.rate_limit_delay == 0.5
