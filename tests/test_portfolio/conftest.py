"""Shared fixtures for portfolio layer tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.features import FeatureStore
from src.data.store import DataStore

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
START = "2022-01-01"
END = "2023-02-08"
N = 400  # ~13 months
BOOKS = ["tfl", "tfs", "ctl", "cts"]


@pytest.fixture(scope="module")
def fs():
    """FeatureStore with 400 days of synthetic OHLCV + funding data."""
    store = DataStore(":memory:")
    dates = pd.date_range(START, periods=N, freq="D").strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(99)

    for sym, base in [
        ("BTC", 30000.0), ("ETH", 2000.0), ("SOL", 80.0),
        ("AVAX", 20.0), ("LINK", 8.0),
    ]:
        close = base * np.cumprod(1 + rng.normal(0, 0.025, N))
        high = close * (1 + np.abs(rng.normal(0, 0.012, N)))
        low = close * (1 - np.abs(rng.normal(0, 0.012, N)))
        store.upsert("ohlcv_spot", pd.DataFrame({
            "symbol": sym, "date": dates,
            "open": close * 0.999, "high": high, "low": low,
            "close": close, "volume": rng.uniform(1e8, 5e8, N),
            "source": "yfinance",
        }))

    yield FeatureStore(store, SYMBOLS, START, END)
    store.close()


@pytest.fixture(scope="module")
def book_scores():
    """Synthetic book score DataFrames for all 4 books."""
    dates = pd.date_range(START, periods=N, freq="D").strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(42)
    scores = {}
    for book in BOOKS:
        data = rng.uniform(-0.5, 0.5, (N, len(SYMBOLS)))
        df = pd.DataFrame(data, index=dates, columns=SYMBOLS)
        if book in ("tfs", "cts"):
            # Short books: clip to <= 0 for BTC/ETH, NaN for alts
            df = df.clip(upper=0)
            for sym in ["SOL", "AVAX", "LINK"]:
                df[sym] = np.nan
        scores[book] = df
    return scores


@pytest.fixture(scope="module")
def regime_weights():
    """Synthetic regime weights DataFrame matching blender output format."""
    dates = pd.date_range(START, periods=N, freq="D").strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(7)
    # Random weights that sum to ~1.0 per row
    raw = rng.dirichlet([2, 1, 2, 1], size=N)
    df = pd.DataFrame(raw, index=dates, columns=BOOKS)
    df["exposure_scalar"] = rng.uniform(0.5, 1.0, N)
    return df
