"""Tests for FredFetcher — credit spread (BAMLH0A0HYM2) support."""

from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest

from src.data.fetchers.fred import FredFetcher


def _mock_fetch_series(series_id: str, start: str, end: str) -> pd.Series:
    """Return synthetic data for each FRED series."""
    if series_id == "BAMLH0A0HYM2":
        dates = pd.bdate_range("2024-01-02", periods=5)
        return pd.Series(
            [4.50, 4.60, 4.55, 4.70, 4.80],
            index=dates.strftime("%Y-%m-%d"),
            name="value",
        )
    if series_id == "DFII10":
        dates = pd.bdate_range("2024-01-02", periods=3)
        return pd.Series(
            [1.50, 1.55, 1.60],
            index=dates.strftime("%Y-%m-%d"),
            name="value",
        )
    if series_id == "RECPROUSM156N":
        return pd.Series(
            [5.0], index=["2023-12-01"], name="value",
        )
    return pd.Series(dtype=float)


class TestFredCreditSpread:
    """Tests for the credit_spread table produced by FredFetcher."""

    def test_tables_include_credit_spread(self):
        f = FredFetcher()
        assert "credit_spread" in f.tables

    @patch("src.data.fetchers.fred._fetch_series", side_effect=_mock_fetch_series)
    @patch("src.data.fetchers.fred.FRED_API_KEY", "test_key")
    def test_fetch_returns_credit_spread(self, mock_fs):
        f = FredFetcher()
        result = f.fetch("", "2024-01-01", "2024-01-10")
        df = result["credit_spread"]
        assert not df.empty
        assert set(df.columns) == {"date", "oas", "source"}
        assert (df["source"] == "fred").all()

    @patch("src.data.fetchers.fred._fetch_series", side_effect=_mock_fetch_series)
    @patch("src.data.fetchers.fred.FRED_API_KEY", "test_key")
    def test_credit_spread_values_are_numeric(self, mock_fs):
        f = FredFetcher()
        result = f.fetch("", "2024-01-01", "2024-01-10")
        df = result["credit_spread"]
        assert df["oas"].dtype == float

    @patch("src.data.fetchers.fred._fetch_series", side_effect=_mock_fetch_series)
    @patch("src.data.fetchers.fred.FRED_API_KEY", "test_key")
    def test_credit_spread_row_count(self, mock_fs):
        f = FredFetcher()
        result = f.fetch("", "2024-01-01", "2024-01-10")
        df = result["credit_spread"]
        assert len(df) == 5  # 5 business days in mock

    @patch("src.data.fetchers.fred._fetch_series", side_effect=_mock_fetch_series)
    @patch("src.data.fetchers.fred.FRED_API_KEY", "test_key")
    def test_credit_spread_date_range_filtering(self, mock_fs):
        """Dates outside the requested range are excluded."""
        f = FredFetcher()
        result = f.fetch("", "2024-01-03", "2024-01-05")
        df = result["credit_spread"]
        for d in df["date"]:
            assert "2024-01-03" <= d <= "2024-01-05"

    @patch("src.data.fetchers.fred.FRED_API_KEY", None)
    def test_no_api_key_returns_empty(self):
        f = FredFetcher()
        result = f.fetch("", "2024-01-01", "2024-01-10")
        assert result["credit_spread"].empty

    @patch("src.data.fetchers.fred._fetch_series", return_value=pd.Series(dtype=float))
    @patch("src.data.fetchers.fred.FRED_API_KEY", "test_key")
    def test_empty_series_returns_empty_df(self, mock_fs):
        """When FRED returns no observations, credit_spread should be empty."""
        f = FredFetcher()
        result = f.fetch("", "2024-01-01", "2024-01-10")
        assert result["credit_spread"].empty

    @patch("src.data.fetchers.fred._fetch_series", side_effect=_mock_fetch_series)
    @patch("src.data.fetchers.fred.FRED_API_KEY", "test_key")
    def test_fetch_all_includes_credit_spread(self, mock_fs):
        """fetch_all should also return credit_spread."""
        f = FredFetcher()
        result = f.fetch_all(["BTC", "ETH"], "2024-01-01", "2024-01-10")
        assert "credit_spread" in result
        assert not result["credit_spread"].empty
