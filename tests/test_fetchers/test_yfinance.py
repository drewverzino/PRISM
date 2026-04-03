"""Tests for YFinanceFetcher with mocked yfinance.download."""

from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest

from src.data.fetchers.yfinance import YFinanceFetcher

# ---------------------------------------------------------------------------
# Helpers — build fake yfinance MultiIndex DataFrames
# ---------------------------------------------------------------------------

def _make_ohlcv_raw(ticker: str, n: int = 3) -> pd.DataFrame:
    """Return a MultiIndex DataFrame that mimics yf.download() for a single ticker."""
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    columns = pd.MultiIndex.from_tuples(
        [
            ("Close", ticker),
            ("High", ticker),
            ("Low", ticker),
            ("Open", ticker),
            ("Volume", ticker),
        ],
        names=["Price", "Ticker"],
    )
    data = {
        ("Close", ticker): [44000.0 + i * 500 for i in range(n)],
        ("High", ticker): [44500.0 + i * 500 for i in range(n)],
        ("Low", ticker): [43500.0 + i * 500 for i in range(n)],
        ("Open", ticker): [43800.0 + i * 500 for i in range(n)],
        ("Volume", ticker): [1e9 + i * 1e8 for i in range(n)],
    }
    df = pd.DataFrame(data, index=dates, columns=columns)
    df.index.name = "Date"
    return df


def _make_vix_raw(n: int = 3) -> pd.DataFrame:
    return _make_ohlcv_raw("^VIX", n)


def _make_uup_raw(n: int = 3) -> pd.DataFrame:
    return _make_ohlcv_raw("UUP", n)


def _make_btcf_raw(n: int = 3) -> pd.DataFrame:
    return _make_ohlcv_raw("BTC=F", n)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestYFinanceFetcherFetch:
    """Tests for fetch() — single symbol OHLCV."""

    def test_fetch_returns_ohlcv_key(self):
        fetcher = YFinanceFetcher()
        raw = _make_ohlcv_raw("BTC-USD")
        with patch("src.data.fetchers.yfinance.yf.download", return_value=raw):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-03")
        assert "ohlcv_spot" in result

    def test_fetch_ohlcv_correct_columns(self):
        fetcher = YFinanceFetcher()
        raw = _make_ohlcv_raw("BTC-USD")
        with patch("src.data.fetchers.yfinance.yf.download", return_value=raw):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-03")
        df = result["ohlcv_spot"]
        expected_cols = {"symbol", "date", "open", "high", "low", "close", "volume", "source"}
        assert set(df.columns) == expected_cols

    def test_fetch_ohlcv_correct_symbol_and_source(self):
        fetcher = YFinanceFetcher()
        raw = _make_ohlcv_raw("BTC-USD")
        with patch("src.data.fetchers.yfinance.yf.download", return_value=raw):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-03")
        df = result["ohlcv_spot"]
        assert (df["symbol"] == "BTC").all()
        assert (df["source"] == "yfinance").all()

    def test_fetch_dates_are_normalized_iso_strings(self):
        fetcher = YFinanceFetcher()
        raw = _make_ohlcv_raw("BTC-USD", n=3)
        with patch("src.data.fetchers.yfinance.yf.download", return_value=raw):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-03")
        df = result["ohlcv_spot"]
        # All dates should be YYYY-MM-DD strings
        for date_str in df["date"]:
            assert isinstance(date_str, str)
            assert len(date_str) == 10
            assert date_str[4] == "-" and date_str[7] == "-"

    def test_fetch_correct_row_count(self):
        fetcher = YFinanceFetcher()
        raw = _make_ohlcv_raw("BTC-USD", n=5)
        with patch("src.data.fetchers.yfinance.yf.download", return_value=raw):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-05")
        assert len(result["ohlcv_spot"]) == 5

    def test_fetch_empty_response_returns_empty_dataframe(self):
        fetcher = YFinanceFetcher()
        empty = pd.DataFrame()
        with patch("src.data.fetchers.yfinance.yf.download", return_value=empty):
            result = fetcher.fetch("BTC", "2024-01-01", "2024-01-03")
        assert result["ohlcv_spot"].empty

    def test_fetch_uses_yf_symbol_map(self):
        """Confirm BTC maps to BTC-USD (not BTC-BTC or similar)."""
        fetcher = YFinanceFetcher()
        raw = _make_ohlcv_raw("BTC-USD")
        with patch("src.data.fetchers.yfinance.yf.download", return_value=raw) as mock_dl:
            fetcher.fetch("BTC", "2024-01-01", "2024-01-03")
        args, kwargs = mock_dl.call_args
        assert args[0] == "BTC-USD"


class TestFetchVix:
    """Tests for fetch_vix()."""

    def test_fetch_vix_returns_correct_table(self):
        fetcher = YFinanceFetcher()
        raw = _make_vix_raw()
        with patch("src.data.fetchers.yfinance.yf.download", return_value=raw):
            df = fetcher.fetch_vix("2024-01-01", "2024-01-03")
        assert set(df.columns) == {"date", "close", "source"}
        assert not df.empty

    def test_fetch_vix_source_is_yfinance(self):
        fetcher = YFinanceFetcher()
        raw = _make_vix_raw()
        with patch("src.data.fetchers.yfinance.yf.download", return_value=raw):
            df = fetcher.fetch_vix("2024-01-01", "2024-01-03")
        assert (df["source"] == "yfinance").all()

    def test_fetch_vix_empty_returns_empty(self):
        fetcher = YFinanceFetcher()
        with patch("src.data.fetchers.yfinance.yf.download", return_value=pd.DataFrame()):
            df = fetcher.fetch_vix("2024-01-01", "2024-01-03")
        assert df.empty

    def test_fetch_vix_dates_are_strings(self):
        fetcher = YFinanceFetcher()
        raw = _make_vix_raw(n=3)
        with patch("src.data.fetchers.yfinance.yf.download", return_value=raw):
            df = fetcher.fetch_vix("2024-01-01", "2024-01-03")
        for d in df["date"]:
            assert isinstance(d, str) and len(d) == 10


class TestFetchDxy:
    """Tests for fetch_dxy()."""

    def test_fetch_dxy_returns_correct_columns(self):
        fetcher = YFinanceFetcher()
        raw = _make_uup_raw()
        with patch("src.data.fetchers.yfinance.yf.download", return_value=raw):
            df = fetcher.fetch_dxy("2024-01-01", "2024-01-03")
        assert set(df.columns) == {"date", "close", "source"}
        assert not df.empty

    def test_fetch_dxy_empty_returns_empty(self):
        fetcher = YFinanceFetcher()
        with patch("src.data.fetchers.yfinance.yf.download", return_value=pd.DataFrame()):
            df = fetcher.fetch_dxy("2024-01-01", "2024-01-03")
        assert df.empty


class TestFetchCmeBasis:
    """Tests for fetch_cme_basis()."""

    def test_fetch_cme_basis_returns_correct_columns(self):
        fetcher = YFinanceFetcher()
        raw_futures = _make_btcf_raw()
        raw_spot = _make_ohlcv_raw("BTC-USD")

        def mock_download(ticker, **kwargs):
            if ticker == "BTC=F":
                return raw_futures
            return raw_spot

        with patch("src.data.fetchers.yfinance.yf.download", side_effect=mock_download):
            df = fetcher.fetch_cme_basis("2024-01-01", "2024-01-03")

        assert set(df.columns) == {"date", "basis", "source"}
        assert not df.empty

    def test_fetch_cme_basis_annualised_formula(self):
        """basis_ann should be (futures/spot - 1) * (365/30)."""
        fetcher = YFinanceFetcher()
        # Build aligned raw frames with deterministic prices
        dates = pd.date_range("2024-01-01", periods=2, freq="D")

        def _simple_frame(ticker: str, close_values: list[float]) -> pd.DataFrame:
            columns = pd.MultiIndex.from_tuples(
                [("Close", ticker), ("High", ticker), ("Low", ticker),
                 ("Open", ticker), ("Volume", ticker)],
                names=["Price", "Ticker"],
            )
            data = {
                ("Close", ticker): close_values,
                ("High", ticker): close_values,
                ("Low", ticker): close_values,
                ("Open", ticker): close_values,
                ("Volume", ticker): [0.0, 0.0],
            }
            df = pd.DataFrame(data, index=dates, columns=columns)
            df.index.name = "Date"
            return df

        futures_prices = [45000.0, 46000.0]
        spot_prices = [44000.0, 45000.0]

        raw_futures = _simple_frame("BTC=F", futures_prices)
        raw_spot = _simple_frame("BTC-USD", spot_prices)

        def mock_download(ticker, **kwargs):
            if ticker == "BTC=F":
                return raw_futures
            return raw_spot

        with patch("src.data.fetchers.yfinance.yf.download", side_effect=mock_download):
            df = fetcher.fetch_cme_basis("2024-01-01", "2024-01-02")

        expected_basis_0 = (45000.0 / 44000.0 - 1) * (365.0 / 30.0)
        assert abs(df["basis"].iloc[0] - expected_basis_0) < 1e-9

    def test_fetch_cme_basis_empty_when_futures_empty(self):
        fetcher = YFinanceFetcher()
        raw_spot = _make_ohlcv_raw("BTC-USD")

        def mock_download(ticker, **kwargs):
            if ticker == "BTC=F":
                return pd.DataFrame()
            return raw_spot

        with patch("src.data.fetchers.yfinance.yf.download", side_effect=mock_download):
            df = fetcher.fetch_cme_basis("2024-01-01", "2024-01-03")

        assert df.empty


class TestFetchAll:
    """Tests for fetch_all() override."""

    def test_fetch_all_includes_all_tables(self):
        fetcher = YFinanceFetcher()
        raw_crypto = _make_ohlcv_raw("BTC-USD")
        raw_eth = _make_ohlcv_raw("ETH-USD")
        raw_vix = _make_vix_raw()
        raw_uup = _make_uup_raw()
        raw_futures = _make_btcf_raw()

        ticker_map = {
            "BTC-USD": raw_crypto,
            "ETH-USD": raw_eth,
            "^VIX": raw_vix,
            "UUP": raw_uup,
            "BTC=F": raw_futures,
        }

        def mock_download(ticker, **kwargs):
            return ticker_map.get(ticker, pd.DataFrame())

        with patch("src.data.fetchers.yfinance.yf.download", side_effect=mock_download):
            result = fetcher.fetch_all(["BTC", "ETH"], "2024-01-01", "2024-01-03")

        assert "ohlcv_spot" in result
        assert "vix" in result
        assert "dxy" in result
        assert "cme_basis" in result

    def test_fetch_all_ohlcv_contains_all_symbols(self):
        fetcher = YFinanceFetcher()
        raw_btc = _make_ohlcv_raw("BTC-USD", n=3)
        raw_eth = _make_ohlcv_raw("ETH-USD", n=3)
        raw_vix = _make_vix_raw(n=3)
        raw_uup = _make_uup_raw(n=3)
        raw_futures = _make_btcf_raw(n=3)

        ticker_map = {
            "BTC-USD": raw_btc,
            "ETH-USD": raw_eth,
            "^VIX": raw_vix,
            "UUP": raw_uup,
            "BTC=F": raw_futures,
        }

        def mock_download(ticker, **kwargs):
            return ticker_map.get(ticker, pd.DataFrame())

        with patch("src.data.fetchers.yfinance.yf.download", side_effect=mock_download):
            result = fetcher.fetch_all(["BTC", "ETH"], "2024-01-01", "2024-01-03")

        ohlcv = result["ohlcv_spot"]
        assert set(ohlcv["symbol"].unique()) == {"BTC", "ETH"}


class TestDatesToStr:
    """Unit tests for the static _dates_to_str helper."""

    def test_basic_conversion(self):
        idx = pd.date_range("2024-01-01", periods=3, freq="D")
        result = YFinanceFetcher._dates_to_str(idx)
        assert result == ["2024-01-01", "2024-01-02", "2024-01-03"]

    def test_strips_timezone(self):
        idx = pd.date_range("2024-01-01", periods=2, freq="D", tz="UTC")
        result = YFinanceFetcher._dates_to_str(idx)
        assert result == ["2024-01-01", "2024-01-02"]


class TestFetcherMetadata:
    """Check class-level attributes of YFinanceFetcher."""

    def test_source_name(self):
        assert YFinanceFetcher.source_name == "yfinance"

    def test_tables_list(self):
        assert set(YFinanceFetcher.tables) == {"ohlcv_spot", "vix", "dxy", "cme_basis"}

    def test_does_not_require_api_key(self):
        assert YFinanceFetcher.requires_api_key is False

    def test_is_instantiable(self):
        fetcher = YFinanceFetcher()
        assert fetcher is not None
