"""Tests for KrakenFuturesFetcher class.

Unit tests for the BaseFetcher subclass that wraps kraken_futures.py helper functions.
No live API calls — all network-dependent operations are mocked.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.data.fetchers.kraken import KrakenFuturesFetcher


class TestKrakenFuturesFetcherBasics:
    """Test basic fetcher properties and configuration."""

    def test_has_source_name(self):
        f = KrakenFuturesFetcher()
        assert f.source_name == "kraken"

    def test_has_required_tables(self):
        f = KrakenFuturesFetcher()
        assert "funding_rate" in f.tables
        assert "ohlcv_spot" in f.tables
        assert len(f.tables) == 2

    def test_no_api_key_required(self):
        f = KrakenFuturesFetcher()
        assert f.requires_api_key is False

    def test_rate_limit_delay_set(self):
        f = KrakenFuturesFetcher()
        assert f.rate_limit_delay == 1.1


class TestKrakenFuturesFetcherSymbolMapping:
    """Test symbol mapping from PRISM to Kraken Futures format."""

    def test_maps_known_symbol_atom(self):
        f = KrakenFuturesFetcher()
        assert f._map_symbol("ATOM") == "PF_ATOMUSD"

    def test_maps_known_symbol_fil(self):
        f = KrakenFuturesFetcher()
        assert f._map_symbol("FIL") == "PF_FILUSD"

    def test_maps_known_symbol_near(self):
        f = KrakenFuturesFetcher()
        assert f._map_symbol("NEAR") == "PF_NEARUSD"

    def test_maps_all_phase2_symbols(self):
        """Verify all 15 Phase 2 assets map correctly."""
        f = KrakenFuturesFetcher()
        phase2_assets = {
            "ATOM", "FIL", "NEAR", "TRX", "UNI", "OP", "APT", "ARB", "SUI",
            "BCH", "AAVE", "ETC", "INJ", "RUNE", "ICP",
        }
        for asset in phase2_assets:
            kraken_sym = f._map_symbol(asset)
            assert kraken_sym is not None
            assert kraken_sym.startswith("PF_")
            assert kraken_sym.endswith("USD")

    def test_maps_unknown_symbol_to_none(self):
        f = KrakenFuturesFetcher()
        assert f._map_symbol("UNKNOWN_SYMBOL") is None

    def test_maps_none_to_none(self):
        f = KrakenFuturesFetcher()
        assert f._map_symbol("BTC") is None  # BTC not in Phase 2


class TestKrakenFuturesFetcherFetch:
    """Test the primary fetch() method."""

    def test_fetch_returns_dict_with_two_tables(self):
        """fetch() should always return a dict with funding_rate and ohlcv_spot keys."""
        f = KrakenFuturesFetcher()
        with patch.object(f, "_fetch_funding_rates", return_value=pd.DataFrame()):
            with patch.object(f, "_fetch_ohlcv", return_value=pd.DataFrame()):
                result = f.fetch("ATOM", "2022-01-01", "2022-01-31")

        assert isinstance(result, dict)
        assert "funding_rate" in result
        assert "ohlcv_spot" in result
        assert len(result) == 2

    def test_fetch_unmapped_symbol_returns_empty_dfs(self):
        """Unmapped symbols should return empty DataFrames for both tables."""
        f = KrakenFuturesFetcher()
        result = f.fetch("UNKNOWN_SYMBOL", "2022-01-01", "2022-01-31")

        assert isinstance(result, dict)
        assert "funding_rate" in result
        assert "ohlcv_spot" in result
        assert result["funding_rate"].empty
        assert result["ohlcv_spot"].empty

    def test_fetch_calls_internal_methods_for_mapped_symbol(self):
        """fetch() should call internal methods for mapped symbols."""
        f = KrakenFuturesFetcher()

        mock_funding = pd.DataFrame(
            {"symbol": ["ATOM"], "date": ["2022-01-01"], "rate": [0.5], "source": ["kraken"]}
        )
        mock_ohlcv = pd.DataFrame(
            {
                "symbol": ["ATOM"],
                "date": ["2022-01-01"],
                "open": [10.0],
                "high": [11.0],
                "low": [9.0],
                "close": [10.5],
                "volume": [1000.0],
                "source": ["kraken"],
            }
        )

        with patch.object(f, "_fetch_funding_rates", return_value=mock_funding) as mock_funding_call:
            with patch.object(f, "_fetch_ohlcv", return_value=mock_ohlcv) as mock_ohlcv_call:
                result = f.fetch("ATOM", "2022-01-01", "2022-01-31")

        mock_funding_call.assert_called_once_with("ATOM", "PF_ATOMUSD", "2022-01-01", "2022-01-31")
        mock_ohlcv_call.assert_called_once_with("ATOM", "PF_ATOMUSD", "2022-01-01", "2022-01-31")

        assert result["funding_rate"] is mock_funding
        assert result["ohlcv_spot"] is mock_ohlcv


class TestKrakenFuturesFetcherFundingRates:
    """Test _fetch_funding_rates() method."""

    def test_fetch_funding_rates_returns_dataframe(self):
        """_fetch_funding_rates should return a DataFrame."""
        f = KrakenFuturesFetcher()

        mock_df = pd.DataFrame(
            {"date": ["2022-01-01"], "rate": [0.5], "source": ["kraken_futures"]}
        )

        with patch("src.data.fetchers.kraken_futures.fetch_funding_rates", return_value=mock_df):
            result = f._fetch_funding_rates("ATOM", "PF_ATOMUSD", "2022-01-01", "2022-01-31")

        assert isinstance(result, pd.DataFrame)

    def test_fetch_funding_rates_ensures_correct_columns(self):
        """Result should have symbol, date, rate, source columns."""
        f = KrakenFuturesFetcher()

        mock_df = pd.DataFrame(
            {"date": ["2022-01-01"], "rate": [0.5], "source": ["kraken_futures"]}
        )

        with patch("src.data.fetchers.kraken_futures.fetch_funding_rates", return_value=mock_df):
            result = f._fetch_funding_rates("ATOM", "PF_ATOMUSD", "2022-01-01", "2022-01-31")

        expected_cols = {"symbol", "date", "rate", "source"}
        assert expected_cols == set(result.columns)

    def test_fetch_funding_rates_sets_prism_symbol(self):
        """PRISM symbol should be used in the result, not the Kraken symbol."""
        f = KrakenFuturesFetcher()

        mock_df = pd.DataFrame(
            {"date": ["2022-01-01"], "rate": [0.5], "source": ["kraken_futures"]}
        )

        with patch("src.data.fetchers.kraken_futures.fetch_funding_rates", return_value=mock_df):
            result = f._fetch_funding_rates("ATOM", "PF_ATOMUSD", "2022-01-01", "2022-01-31")

        assert (result["symbol"] == "ATOM").all()

    def test_fetch_funding_rates_empty_input_returns_empty(self):
        """Empty helper DataFrame should return empty DataFrame."""
        f = KrakenFuturesFetcher()

        with patch("src.data.fetchers.kraken_futures.fetch_funding_rates", return_value=pd.DataFrame()):
            result = f._fetch_funding_rates("ATOM", "PF_ATOMUSD", "2022-01-01", "2022-01-31")

        assert result.empty

    def test_fetch_funding_rates_exception_returns_empty(self):
        """Exceptions should be caught and logged, returning empty DataFrame."""
        f = KrakenFuturesFetcher()

        with patch("src.data.fetchers.kraken_futures.fetch_funding_rates", side_effect=Exception("API error")):
            result = f._fetch_funding_rates("ATOM", "PF_ATOMUSD", "2022-01-01", "2022-01-31")

        assert result.empty


class TestKrakenFuturesFetcherOHLCV:
    """Test _fetch_ohlcv() method."""

    def test_fetch_ohlcv_returns_dataframe(self):
        """_fetch_ohlcv should return a DataFrame."""
        f = KrakenFuturesFetcher()

        mock_df = pd.DataFrame(
            {
                "symbol": ["PF_ATOMUSD"],
                "date": ["2022-01-01"],
                "open": [10.0],
                "high": [11.0],
                "low": [9.0],
                "close": [10.5],
                "volume": [1000.0],
                "source": ["kraken_futures"],
            }
        )

        with patch("src.data.fetchers.kraken_futures.fetch_ohlcv", return_value=mock_df):
            result = f._fetch_ohlcv("ATOM", "PF_ATOMUSD", "2022-01-01", "2022-01-31")

        assert isinstance(result, pd.DataFrame)

    def test_fetch_ohlcv_ensures_correct_columns(self):
        """Result should have the expected OHLCV columns."""
        f = KrakenFuturesFetcher()

        mock_df = pd.DataFrame(
            {
                "symbol": ["PF_ATOMUSD"],
                "date": ["2022-01-01"],
                "open": [10.0],
                "high": [11.0],
                "low": [9.0],
                "close": [10.5],
                "volume": [1000.0],
                "source": ["kraken_futures"],
            }
        )

        with patch("src.data.fetchers.kraken_futures.fetch_ohlcv", return_value=mock_df):
            result = f._fetch_ohlcv("ATOM", "PF_ATOMUSD", "2022-01-01", "2022-01-31")

        expected_cols = {"symbol", "date", "open", "high", "low", "close", "volume", "source"}
        assert expected_cols == set(result.columns)

    def test_fetch_ohlcv_sets_prism_symbol(self):
        """PRISM symbol should be used in the result, not the Kraken symbol."""
        f = KrakenFuturesFetcher()

        mock_df = pd.DataFrame(
            {
                "symbol": ["PF_ATOMUSD"],
                "date": ["2022-01-01"],
                "open": [10.0],
                "high": [11.0],
                "low": [9.0],
                "close": [10.5],
                "volume": [1000.0],
                "source": ["kraken_futures"],
            }
        )

        with patch("src.data.fetchers.kraken_futures.fetch_ohlcv", return_value=mock_df):
            result = f._fetch_ohlcv("ATOM", "PF_ATOMUSD", "2022-01-01", "2022-01-31")

        assert (result["symbol"] == "ATOM").all()

    def test_fetch_ohlcv_sets_source_to_kraken(self):
        """Source should be set to 'kraken' (not 'kraken_futures')."""
        f = KrakenFuturesFetcher()

        mock_df = pd.DataFrame(
            {
                "symbol": ["PF_ATOMUSD"],
                "date": ["2022-01-01"],
                "open": [10.0],
                "high": [11.0],
                "low": [9.0],
                "close": [10.5],
                "volume": [1000.0],
                "source": ["kraken_futures"],
            }
        )

        with patch("src.data.fetchers.kraken_futures.fetch_ohlcv", return_value=mock_df):
            result = f._fetch_ohlcv("ATOM", "PF_ATOMUSD", "2022-01-01", "2022-01-31")

        assert (result["source"] == "kraken").all()

    def test_fetch_ohlcv_empty_input_returns_empty(self):
        """Empty helper DataFrame should return empty DataFrame."""
        f = KrakenFuturesFetcher()

        with patch("src.data.fetchers.kraken_futures.fetch_ohlcv", return_value=pd.DataFrame()):
            result = f._fetch_ohlcv("ATOM", "PF_ATOMUSD", "2022-01-01", "2022-01-31")

        assert result.empty

    def test_fetch_ohlcv_exception_returns_empty(self):
        """Exceptions should be caught and logged, returning empty DataFrame."""
        f = KrakenFuturesFetcher()

        with patch("src.data.fetchers.kraken_futures.fetch_ohlcv", side_effect=Exception("API error")):
            result = f._fetch_ohlcv("ATOM", "PF_ATOMUSD", "2022-01-01", "2022-01-31")

        assert result.empty


class TestKrakenFuturesFetcherRegistry:
    """Test that the fetcher is registered in FETCHER_REGISTRY."""

    def test_registered_in_registry(self):
        from src.data.fetchers import FETCHER_REGISTRY

        assert "kraken" in FETCHER_REGISTRY
        assert FETCHER_REGISTRY["kraken"] is KrakenFuturesFetcher

    def test_registry_instantiation(self):
        from src.data.fetchers import FETCHER_REGISTRY

        FetcherClass = FETCHER_REGISTRY["kraken"]
        fetcher = FetcherClass()
        assert isinstance(fetcher, KrakenFuturesFetcher)
        assert fetcher.source_name == "kraken"
