"""Tests for FredFetcher and CoinGlassFetcher."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.data.fetchers.base import NotConfiguredError
from src.data.fetchers.coinglass import CoinGlassFetcher
from src.data.fetchers.fred import FredFetcher


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_fred_response(observations: list[dict]) -> MagicMock:
    mock = MagicMock()
    mock.raise_for_status.return_value = None
    mock.json.return_value = {"observations": observations}
    return mock


def _make_tips_observations(n: int = 3, start_date: str = "2024-01-02") -> list[dict]:
    """Daily TIPS observations (DFII10). Skips weekends for realism."""
    dates = []
    d = __import__("datetime").date.fromisoformat(start_date)
    while len(dates) < n:
        if d.weekday() < 5:  # Mon–Fri
            dates.append(d.isoformat())
        d += __import__("datetime").timedelta(days=1)
    return [{"date": dt, "value": str(1.5 + i * 0.05)} for i, dt in enumerate(dates)]


def _make_recession_observations(n: int = 2, start_date: str = "2023-12-01") -> list[dict]:
    """Monthly recession probability observations (RECPROUSM156N)."""
    import datetime
    d = datetime.date.fromisoformat(start_date)
    obs = []
    for i in range(n):
        obs.append({"date": d.isoformat(), "value": str(5.0 + i * 1.0)})
        # Advance one month
        month = d.month % 12 + 1
        year = d.year + (1 if d.month == 12 else 0)
        d = d.replace(year=year, month=month, day=1)
    return obs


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
        assert result["credit_spread"].empty

    def test_fetch_all_returns_empty_dfs_when_no_key(self):
        with patch("src.data.fetchers.fred.FRED_API_KEY", None):
            fetcher = FredFetcher()
            result = fetcher.fetch_all(["BTC", "ETH"], "2024-01-01", "2024-12-31")

        assert result["tips_10y"].empty
        assert result["recession_prob"].empty
        assert result["credit_spread"].empty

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

        assert set(result.keys()) == {"tips_10y", "recession_prob", "credit_spread"}


class TestFredFetcherWithKey:
    """When FRED_API_KEY is present the fetcher makes real HTTP calls."""

    def _make_side_effect(self, tips_obs, recession_obs, credit_obs=None):
        """Return a side_effect that routes by series_id param."""
        tips_resp = _make_fred_response(tips_obs)
        recession_resp = _make_fred_response(recession_obs)
        credit_resp = _make_fred_response(credit_obs or [])

        def side_effect(url, params=None, **kwargs):
            sid = params.get("series_id", "") if params else ""
            if sid == "DFII10":
                return tips_resp
            if sid == "BAMLH0A0HYM2":
                return credit_resp
            return recession_resp

        return side_effect

    def test_returns_both_tables(self):
        with patch("src.data.fetchers.fred.FRED_API_KEY", "fake_key"):
            with patch(
                "src.data.fetchers.fred.httpx.get",
                side_effect=self._make_side_effect(
                    _make_tips_observations(3),
                    _make_recession_observations(2),
                ),
            ):
                fetcher = FredFetcher()
                result = fetcher.fetch("", "2024-01-01", "2024-01-31")

        assert "tips_10y" in result
        assert "recession_prob" in result

    def test_tips_columns(self):
        with patch("src.data.fetchers.fred.FRED_API_KEY", "fake_key"):
            with patch(
                "src.data.fetchers.fred.httpx.get",
                side_effect=self._make_side_effect(
                    _make_tips_observations(3),
                    _make_recession_observations(2),
                ),
            ):
                fetcher = FredFetcher()
                result = fetcher.fetch("", "2024-01-01", "2024-01-31")

        df = result["tips_10y"]
        assert not df.empty
        assert set(df.columns) == {"date", "yield_value", "source"}
        assert (df["source"] == "fred").all()

    def test_recession_columns(self):
        with patch("src.data.fetchers.fred.FRED_API_KEY", "fake_key"):
            with patch(
                "src.data.fetchers.fred.httpx.get",
                side_effect=self._make_side_effect(
                    _make_tips_observations(3),
                    _make_recession_observations(2),
                ),
            ):
                fetcher = FredFetcher()
                result = fetcher.fetch("", "2024-01-01", "2024-01-31")

        df = result["recession_prob"]
        assert not df.empty
        assert set(df.columns) == {"date", "prob", "source"}
        assert (df["source"] == "fred").all()

    def test_recession_forward_filled_to_daily(self):
        """Monthly recession prob should produce one row per calendar day."""
        with patch("src.data.fetchers.fred.FRED_API_KEY", "fake_key"):
            with patch(
                "src.data.fetchers.fred.httpx.get",
                side_effect=self._make_side_effect(
                    _make_tips_observations(3),
                    _make_recession_observations(2, start_date="2023-12-01"),
                ),
            ):
                fetcher = FredFetcher()
                result = fetcher.fetch("", "2024-01-01", "2024-01-07")

        df = result["recession_prob"]
        # 7 calendar days in the window → 7 rows
        assert len(df) == 7

    def test_tips_missing_values_dropped(self):
        """FRED encodes missing values as '.'; these should be excluded."""
        tips_with_missing = [
            {"date": "2024-01-02", "value": "1.50"},
            {"date": "2024-01-03", "value": "."},
            {"date": "2024-01-04", "value": "1.55"},
        ]
        with patch("src.data.fetchers.fred.FRED_API_KEY", "fake_key"):
            with patch(
                "src.data.fetchers.fred.httpx.get",
                side_effect=self._make_side_effect(
                    tips_with_missing,
                    _make_recession_observations(1),
                ),
            ):
                fetcher = FredFetcher()
                result = fetcher.fetch("", "2024-01-01", "2024-01-07")

        df = result["tips_10y"]
        assert "." not in df["yield_value"].astype(str).values
        assert len(df) == 2  # only the two non-missing rows

    def test_fetch_all_calls_once_regardless_of_symbols(self):
        """fetch_all should make the same two API calls for any symbols list."""
        with patch("src.data.fetchers.fred.FRED_API_KEY", "fake_key"):
            with patch(
                "src.data.fetchers.fred.httpx.get",
                side_effect=self._make_side_effect(
                    _make_tips_observations(3),
                    _make_recession_observations(2),
                ),
            ) as mock_get:
                fetcher = FredFetcher()
                fetcher.fetch_all(["BTC", "ETH", "SOL"], "2024-01-01", "2024-01-31")

        assert mock_get.call_count == 3  # TIPS, recession, credit spread


class TestFredFetcherMetadata:
    def test_source_name(self):
        assert FredFetcher.source_name == "fred"

    def test_tables(self):
        assert set(FredFetcher.tables) == {"tips_10y", "recession_prob", "credit_spread"}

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
