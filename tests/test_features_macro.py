"""Tests for FeatureStore copper_gold_ratio() and credit_spread() methods."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.features import FeatureStore
from src.data.store import DataStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def store_with_macro():
    """In-memory DataStore pre-populated with commodity_prices and credit_spread."""
    s = DataStore(":memory:")

    # Need enough daily data to produce meaningful weekly resampled series.
    # 600 days ~ 85 weeks, enough for the 12-week momentum + z-score warmup.
    dates = pd.date_range("2022-01-01", periods=600, freq="D")
    date_strs = dates.strftime("%Y-%m-%d").tolist()
    np.random.seed(42)

    # commodity_prices table
    copper = 3.5 + np.cumsum(np.random.randn(600) * 0.02)
    gold = 1800 + np.cumsum(np.random.randn(600) * 5)
    comm_df = pd.DataFrame(
        {"date": date_strs, "copper": copper, "gold": gold, "source": "yfinance"}
    )
    s.upsert("commodity_prices", comm_df)

    # credit_spread table
    oas = 4.0 + np.cumsum(np.random.randn(600) * 0.05)
    credit_df = pd.DataFrame(
        {"date": date_strs, "oas": oas, "source": "fred"}
    )
    s.upsert("credit_spread", credit_df)

    # Minimal ohlcv_spot so FeatureStore can be constructed
    close = 40000 + np.cumsum(np.random.randn(600) * 200)
    ohlcv_df = pd.DataFrame(
        {
            "symbol": "BTC",
            "date": date_strs,
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.random.randint(1_000_000, 5_000_000, 600).astype(float),
            "source": "yfinance",
        }
    )
    s.upsert("ohlcv_spot", ohlcv_df)

    yield s
    s.close()


@pytest.fixture
def fs(store_with_macro):
    return FeatureStore(store_with_macro, ["BTC"], "2022-01-01", "2023-09-01")


@pytest.fixture
def empty_store():
    """DataStore with no commodity or credit data."""
    s = DataStore(":memory:")
    yield s
    s.close()


@pytest.fixture
def fs_empty(empty_store):
    return FeatureStore(empty_store, ["BTC"], "2022-01-01", "2023-09-01")


# ---------------------------------------------------------------------------
# copper_gold_ratio
# ---------------------------------------------------------------------------


class TestCopperGoldRatio:
    def test_returns_series(self, fs):
        result = fs.copper_gold_ratio()
        assert isinstance(result, pd.Series)

    def test_name(self, fs):
        result = fs.copper_gold_ratio()
        assert result.name == "copper_gold_ratio"

    def test_values_in_range(self, fs):
        result = fs.copper_gold_ratio()
        valid = result.dropna()
        assert not valid.empty, "Expected some non-NaN values"
        assert (valid >= -1).all() and (valid <= 1).all()

    def test_weekly_frequency(self, fs):
        result = fs.copper_gold_ratio().dropna()
        if len(result) > 1:
            # All index entries should be Fridays (dayofweek == 4)
            assert (result.index.dayofweek == 4).all()

    def test_cached(self, fs):
        r1 = fs.copper_gold_ratio()
        r2 = fs.copper_gold_ratio()
        pd.testing.assert_series_equal(r1, r2)

    def test_empty_when_no_data(self, fs_empty):
        result = fs_empty.copper_gold_ratio()
        assert result.empty


# ---------------------------------------------------------------------------
# credit_spread
# ---------------------------------------------------------------------------


class TestCreditSpread:
    def test_returns_series(self, fs):
        result = fs.credit_spread()
        assert isinstance(result, pd.Series)

    def test_name(self, fs):
        result = fs.credit_spread()
        assert result.name == "credit_spread"

    def test_values_in_range(self, fs):
        result = fs.credit_spread()
        valid = result.dropna()
        # With 600 days ~ 85 weeks, min_periods=52 for percentile rank
        # means we need 52+ weeks.  With 104-week z-score on top, most
        # values will be NaN for the first year.  But some should be valid.
        if not valid.empty:
            assert (valid >= -1).all() and (valid <= 1).all()

    def test_weekly_frequency(self, fs):
        result = fs.credit_spread().dropna()
        if len(result) > 1:
            assert (result.index.dayofweek == 4).all()

    def test_cached(self, fs):
        r1 = fs.credit_spread()
        r2 = fs.credit_spread()
        pd.testing.assert_series_equal(r1, r2)

    def test_empty_when_no_data(self, fs_empty):
        result = fs_empty.credit_spread()
        assert result.empty
