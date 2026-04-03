"""Tests for FredFetcher and CoinGlassFetcher stubs."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from src.data.fetchers.base import NotConfiguredError
from src.data.fetchers.coinglass import CoinGlassFetcher
from src.data.fetchers.fred import FredFetcher


# ===========================================================================
# FredFetcher tests
# ===========================================================================

class TestFredFetcherNoKey:
    """When FRED_API_KEY is absent the fetcher should return empty DataFrames."""

    def test_fetch_returns_empty_dfs_when_no_key(self):
        with patch("src.data.fetchers.fred.FRED_API_KEY", None):
            fetcher = FredFetcher()
            result = fetcher.fetch("", "2024-01-01", "2024-12-31")

        assert result["tips_10y"].empty
        assert result["recession_prob"].empty

    def test_fetch_all_returns_empty_dfs_when_no_key(self):
        with patch("src.data.fetchers.fred.FRED_API_KEY", None):
            fetcher = FredFetcher()
            result = fetcher.fetch_all(["BTC", "ETH"], "2024-01-01", "2024-12-31")

        assert result["tips_10y"].empty
        assert result["recession_prob"].empty

    def test_no_api_call_when_no_key(self):
        """No HTTP calls should be made when key is missing."""
        with patch("src.data.fetchers.fred.FRED_API_KEY", None):
            import src.data.fetchers.fred as fred_module

            # The stub doesn't import httpx, but ensure no unexpected side effects
            fetcher = FredFetcher()
            result = fetcher.fetch("", "2024-01-01", "2024-12-31")

        # Both tables empty — confirms skip logic
        assert all(df.empty for df in result.values())

    def test_all_tables_returned_when_no_key(self):
        with patch("src.data.fetchers.fred.FRED_API_KEY", None):
            fetcher = FredFetcher()
            result = fetcher.fetch("", "2024-01-01", "2024-12-31")

        assert set(result.keys()) == {"tips_10y", "recession_prob"}


class TestFredFetcherWithKey:
    """When FRED_API_KEY is present the fetcher should raise NotConfiguredError."""

    def test_raises_not_configured_error(self):
        with patch("src.data.fetchers.fred.FRED_API_KEY", "fake_key_abc123"):
            fetcher = FredFetcher()
            with pytest.raises(NotConfiguredError):
                fetcher.fetch("", "2024-01-01", "2024-12-31")


class TestFredFetcherMetadata:
    def test_source_name(self):
        assert FredFetcher.source_name == "fred"

    def test_tables(self):
        assert set(FredFetcher.tables) == {"tips_10y", "recession_prob"}

    def test_requires_api_key(self):
        assert FredFetcher.requires_api_key is True


# ===========================================================================
# CoinGlassFetcher tests
# ===========================================================================

class TestCoinGlassFetcherNoKey:
    """When COINGLASS_API_KEY is absent the fetcher should return empty DataFrames."""

    def test_fetch_returns_empty_df_when_no_key(self):
        with patch("src.data.fetchers.coinglass.COINGLASS_API_KEY", None):
            fetcher = CoinGlassFetcher()
            result = fetcher.fetch("BTC", "2024-01-01", "2024-12-31")

        assert result["leverage_ratio"].empty

    def test_fetch_all_returns_empty_df_when_no_key(self):
        with patch("src.data.fetchers.coinglass.COINGLASS_API_KEY", None):
            fetcher = CoinGlassFetcher()
            result = fetcher.fetch_all(["BTC", "ETH"], "2024-01-01", "2024-12-31")

        assert result["leverage_ratio"].empty

    def test_all_tables_returned_when_no_key(self):
        with patch("src.data.fetchers.coinglass.COINGLASS_API_KEY", None):
            fetcher = CoinGlassFetcher()
            result = fetcher.fetch("BTC", "2024-01-01", "2024-12-31")

        assert set(result.keys()) == {"leverage_ratio"}


class TestCoinGlassFetcherWithKey:
    """When COINGLASS_API_KEY is present the fetcher should raise NotConfiguredError."""

    def test_raises_not_configured_error(self):
        with patch("src.data.fetchers.coinglass.COINGLASS_API_KEY", "cg_fake_key_xyz"):
            fetcher = CoinGlassFetcher()
            with pytest.raises(NotConfiguredError):
                fetcher.fetch("BTC", "2024-01-01", "2024-12-31")


class TestCoinGlassFetcherMetadata:
    def test_source_name(self):
        assert CoinGlassFetcher.source_name == "coinglass"

    def test_tables(self):
        assert CoinGlassFetcher.tables == ["leverage_ratio"]

    def test_requires_api_key(self):
        assert CoinGlassFetcher.requires_api_key is True

    def test_rate_limit_delay(self):
        assert CoinGlassFetcher.rate_limit_delay == 0.5
