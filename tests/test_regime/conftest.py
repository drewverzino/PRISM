"""Shared fixtures for regime layer tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.features import FeatureStore
from src.data.store import DataStore

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
START = "2020-01-01"
END = "2022-12-31"
N = 1096  # 3 years — enough for 504-day HMM window + ~18 months of predictions


@pytest.fixture(scope="module")
def fs():
    """FeatureStore backed by an in-memory DataStore with 3 years of OHLCV data."""
    store = DataStore(":memory:")
    dates = pd.date_range(START, periods=N, freq="D").strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(7)

    for sym, base in [
        ("BTC", 10000.0), ("ETH", 500.0), ("SOL", 5.0),
        ("AVAX", 3.0), ("LINK", 2.0),
    ]:
        close = base * np.cumprod(1 + rng.normal(0, 0.025, N))
        high = close * (1 + np.abs(rng.normal(0, 0.012, N)))
        low = close * (1 - np.abs(rng.normal(0, 0.012, N)))
        ohlcv = pd.DataFrame({
            "symbol": sym, "date": dates,
            "open": close * 0.999, "high": high, "low": low,
            "close": close,
            "volume": rng.uniform(1e8, 5e8, N),
            "source": "yfinance",
        })
        store.upsert("ohlcv_spot", ohlcv)

        # Funding rate needed by rule-based regime (funding stress input)
        fr = pd.DataFrame({
            "symbol": sym, "date": dates,
            "rate": rng.normal(0.0001, 0.0003, N),
            "source": "gate",
        })
        store.upsert("funding_rate", fr)

    yield FeatureStore(store, SYMBOLS, START, END)
    store.close()
