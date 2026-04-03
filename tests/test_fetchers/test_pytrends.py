"""Tests for GoogleTrendsFetcher with mocked TrendReq."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.data.fetchers.pytrends_ import GoogleTrendsFetcher


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_trends_df(n: int = 5, has_partial: bool = True) -> pd.DataFrame:
    """Build a DataFrame that mimics pytrends.interest_over_time() output."""
    dates = pd.date_range("2024-01-07", periods=n, freq="W-SUN")
    data = {"Bitcoin": [45, 52, 60, 55, 70][:n]}
    if has_partial:
        # Last row is partial
        partial_flags = [False] * (n - 1) + [True]
        data["isPartial"] = partial_flags
    df = pd.DataFrame(data, index=dates)
    df.index.name = "date"
    return df


def _make_mock_pytrends(df: pd.DataFrame) -> MagicMock:
    """Build a mock TrendReq instance that returns ``df`` from interest_over_time."""
    instance = MagicMock()
    instance.build_payload.return_value = None
    instance.interest_over_time.return_value = df
    return instance


# ---------------------------------------------------------------------------
# Tests: fetch()
# ---------------------------------------------------------------------------

class TestGoogleTrendsFetch:
    def test_fetch_returns_google_trends_key(self):
        fetcher = GoogleTrendsFetcher()
        df = _make_trends_df(5)
        mock_instance = _make_mock_pytrends(df)

        with patch("src.data.fetchers.pytrends_.TrendReq", return_value=mock_instance):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-02-28")

        assert "google_trends" in result

    def test_google_trends_correct_columns(self):
        fetcher = GoogleTrendsFetcher()
        df = _make_trends_df(5)
        mock_instance = _make_mock_pytrends(df)

        with patch("src.data.fetchers.pytrends_.TrendReq", return_value=mock_instance):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-02-28")

        assert set(result["google_trends"].columns) == {"date", "svi", "source"}

    def test_source_is_pytrends(self):
        fetcher = GoogleTrendsFetcher()
        df = _make_trends_df(5)
        mock_instance = _make_mock_pytrends(df)

        with patch("src.data.fetchers.pytrends_.TrendReq", return_value=mock_instance):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-02-28")

        gt = result["google_trends"]
        if not gt.empty:
            assert (gt["source"] == "pytrends").all()

    def test_svi_values_are_raw_not_zscored(self):
        """SVI should be stored as-is (0-100), not z-scored."""
        fetcher = GoogleTrendsFetcher()
        df = _make_trends_df(5, has_partial=False)
        mock_instance = _make_mock_pytrends(df)

        with patch("src.data.fetchers.pytrends_.TrendReq", return_value=mock_instance):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-02-28")

        gt = result["google_trends"]
        if not gt.empty:
            # Values should be in [0, 100]
            assert (gt["svi"] >= 0).all()
            assert (gt["svi"] <= 100).all()


# ---------------------------------------------------------------------------
# Tests: partial data exclusion
# ---------------------------------------------------------------------------

class TestPartialDataExclusion:
    def test_partial_rows_excluded(self):
        """Rows where isPartial=True must be filtered out."""
        fetcher = GoogleTrendsFetcher()
        # 5 rows, last one is partial
        df = _make_trends_df(5, has_partial=True)
        mock_instance = _make_mock_pytrends(df)

        with patch("src.data.fetchers.pytrends_.TrendReq", return_value=mock_instance):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-06-30")

        gt = result["google_trends"]
        # Should have 4 rows (5 minus 1 partial)
        assert len(gt) == 4

    def test_no_partial_column_still_works(self):
        """If isPartial column is absent, all rows are included."""
        fetcher = GoogleTrendsFetcher()
        df = _make_trends_df(4, has_partial=False)
        mock_instance = _make_mock_pytrends(df)

        with patch("src.data.fetchers.pytrends_.TrendReq", return_value=mock_instance):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-06-30")

        gt = result["google_trends"]
        assert len(gt) == 4

    def test_all_partial_returns_empty(self):
        """If all rows are partial, result should be empty."""
        fetcher = GoogleTrendsFetcher()
        dates = pd.date_range("2024-01-07", periods=3, freq="W-SUN")
        df = pd.DataFrame(
            {"Bitcoin": [45, 52, 60], "isPartial": [True, True, True]},
            index=dates,
        )
        df.index.name = "date"
        mock_instance = _make_mock_pytrends(df)

        with patch("src.data.fetchers.pytrends_.TrendReq", return_value=mock_instance):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-06-30")

        assert result["google_trends"].empty


# ---------------------------------------------------------------------------
# Tests: symbol is ignored / fetch_all
# ---------------------------------------------------------------------------

class TestSymbolIgnored:
    def test_fetch_all_makes_single_call(self):
        """fetch_all() must make only ONE API call for any symbol list."""
        fetcher = GoogleTrendsFetcher()
        df = _make_trends_df(5)
        mock_instance = _make_mock_pytrends(df)

        with patch(
            "src.data.fetchers.pytrends_.TrendReq", return_value=mock_instance
        ) as mock_cls:
            result = fetcher.fetch_all(
                ["BTC", "ETH", "SOL", "AVAX", "LINK"], "2024-01-01", "2024-06-30"
            )

        # TrendReq should be instantiated once
        assert mock_cls.call_count == 1
        assert "google_trends" in result


# ---------------------------------------------------------------------------
# Tests: empty response
# ---------------------------------------------------------------------------

class TestEmptyResponse:
    def test_empty_dataframe_from_pytrends(self):
        fetcher = GoogleTrendsFetcher()
        mock_instance = _make_mock_pytrends(pd.DataFrame())

        with patch("src.data.fetchers.pytrends_.TrendReq", return_value=mock_instance):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-06-30")

        assert result["google_trends"].empty


# ---------------------------------------------------------------------------
# Tests: metadata
# ---------------------------------------------------------------------------

class TestGoogleTrendsFetcherMetadata:
    def test_source_name(self):
        assert GoogleTrendsFetcher.source_name == "pytrends"

    def test_tables(self):
        assert GoogleTrendsFetcher.tables == ["google_trends"]

    def test_does_not_require_api_key(self):
        assert GoogleTrendsFetcher.requires_api_key is False
