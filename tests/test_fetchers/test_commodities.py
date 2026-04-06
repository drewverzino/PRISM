"""Tests for CommoditiesFetcher with mocked yfinance.download."""

from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest

from src.data.fetchers.commodities import CommoditiesFetcher

# ---------------------------------------------------------------------------
# Helpers — build fake yfinance MultiIndex DataFrames
# ---------------------------------------------------------------------------


def _mock_yf_download(ticker: str, **kwargs) -> pd.DataFrame:
    """Return a MultiIndex DataFrame that mimics yf.download() for copper/gold."""
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    if ticker == "HG=F":
        prices = [3.80, 3.82, 3.85, 3.83, 3.87]
    elif ticker == "GC=F":
        prices = [2050.0, 2055.0, 2060.0, 2045.0, 2070.0]
    else:
        return pd.DataFrame()

    columns = pd.MultiIndex.from_tuples(
        [("Close", ticker)],
        names=["Price", "Ticker"],
    )
    df = pd.DataFrame(
        {("Close", ticker): prices},
        index=dates,
        columns=columns,
    )
    df.index.name = "Date"
    return df


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestCommoditiesFetcherMeta:
    """Metadata / class attribute tests."""

    def test_source_name(self):
        f = CommoditiesFetcher()
        assert f.source_name == "commodities"

    def test_tables(self):
        f = CommoditiesFetcher()
        assert f.tables == ["commodity_prices"]

    def test_requires_no_api_key(self):
        f = CommoditiesFetcher()
        assert f.requires_api_key is False


class TestCommoditiesFetcherFetch:
    """Tests for fetch() — copper and gold close prices."""

    @patch("src.data.fetchers.commodities.yf.download", side_effect=_mock_yf_download)
    def test_fetch_returns_commodity_prices_key(self, mock_dl):
        f = CommoditiesFetcher()
        result = f.fetch("", "2024-01-01", "2024-01-05")
        assert "commodity_prices" in result

    @patch("src.data.fetchers.commodities.yf.download", side_effect=_mock_yf_download)
    def test_fetch_schema_columns(self, mock_dl):
        f = CommoditiesFetcher()
        result = f.fetch("", "2024-01-01", "2024-01-05")
        df = result["commodity_prices"]
        assert set(df.columns) == {"date", "copper", "gold", "source"}

    @patch("src.data.fetchers.commodities.yf.download", side_effect=_mock_yf_download)
    def test_fetch_row_count(self, mock_dl):
        f = CommoditiesFetcher()
        result = f.fetch("", "2024-01-01", "2024-01-05")
        df = result["commodity_prices"]
        assert len(df) == 5

    @patch("src.data.fetchers.commodities.yf.download", side_effect=_mock_yf_download)
    def test_fetch_source_value(self, mock_dl):
        f = CommoditiesFetcher()
        result = f.fetch("", "2024-01-01", "2024-01-05")
        df = result["commodity_prices"]
        assert (df["source"] == "yfinance").all()

    @patch("src.data.fetchers.commodities.yf.download", side_effect=_mock_yf_download)
    def test_fetch_prices_reasonable(self, mock_dl):
        f = CommoditiesFetcher()
        result = f.fetch("", "2024-01-01", "2024-01-05")
        df = result["commodity_prices"]
        assert (df["copper"] > 0).all()
        assert (df["gold"] > 0).all()

    @patch("src.data.fetchers.commodities.yf.download", return_value=pd.DataFrame())
    def test_fetch_empty_on_failure(self, mock_dl):
        f = CommoditiesFetcher()
        result = f.fetch("", "2024-01-01", "2024-01-05")
        assert result["commodity_prices"].empty

    @patch("src.data.fetchers.commodities.yf.download", side_effect=_mock_yf_download)
    def test_fetch_dates_are_strings(self, mock_dl):
        f = CommoditiesFetcher()
        result = f.fetch("", "2024-01-01", "2024-01-05")
        df = result["commodity_prices"]
        assert all(isinstance(d, str) for d in df["date"])
        assert df["date"].iloc[0] == "2024-01-01"


class TestCommoditiesFetcherFetchAll:
    """Tests for fetch_all() — market-wide, symbol-independent."""

    @patch("src.data.fetchers.commodities.yf.download", side_effect=_mock_yf_download)
    def test_fetch_all_ignores_symbols(self, mock_dl):
        f = CommoditiesFetcher()
        result = f.fetch_all(["BTC", "ETH", "SOL"], "2024-01-01", "2024-01-05")
        df = result["commodity_prices"]
        # Should be a single fetch regardless of symbol list
        assert len(df) == 5

    @patch("src.data.fetchers.commodities.yf.download", side_effect=_mock_yf_download)
    def test_fetch_all_calls_fetch_once(self, mock_dl):
        f = CommoditiesFetcher()
        f.fetch_all(["BTC", "ETH"], "2024-01-01", "2024-01-05")
        # yf.download called exactly 2 times (once for copper, once for gold)
        assert mock_dl.call_count == 2
