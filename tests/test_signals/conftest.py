"""Shared fixtures for signal book tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.features import FeatureStore
from src.data.store import DataStore

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
START = "2022-01-01"
END = "2023-12-31"
N = 730  # ~2 years daily


@pytest.fixture(scope="module")
def fs():
    """FeatureStore backed by an in-memory DataStore with 2 years of data."""
    store = DataStore(":memory:")
    dates = pd.date_range(START, periods=N, freq="D").strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(0)

    for sym, base in [("BTC", 30000.0), ("ETH", 2000.0), ("SOL", 80.0),
                      ("AVAX", 20.0), ("LINK", 8.0)]:
        close = base * np.cumprod(1 + rng.normal(0, 0.03, N))
        high = close * (1 + np.abs(rng.normal(0, 0.015, N)))
        low = close * (1 - np.abs(rng.normal(0, 0.015, N)))
        ohlcv = pd.DataFrame({
            "symbol": sym, "date": dates,
            "open": close * 0.999, "high": high, "low": low,
            "close": close,
            "volume": rng.uniform(1e8, 5e8, N),
            "source": "yfinance",
        })
        store.upsert("ohlcv_spot", ohlcv)

        fr = pd.DataFrame({
            "symbol": sym, "date": dates,
            "rate": rng.normal(0.0001, 0.0003, N),
            "source": "gate",
        })
        store.upsert("funding_rate", fr)

        oi = pd.DataFrame({
            "symbol": sym, "date": dates,
            "oi": rng.uniform(1e9, 20e9, N),
            "source": "gate",
        })
        store.upsert("open_interest", oi)

        liq = pd.DataFrame({
            "symbol": sym, "date": dates,
            "liq_long": rng.uniform(1e6, 100e6, N),
            "liq_short": rng.uniform(1e6, 100e6, N),
            "liq_total": rng.uniform(2e6, 200e6, N),
            "source": "gate",
        })
        store.upsert("liquidations", liq)

        lsr = pd.DataFrame({
            "symbol": sym, "date": dates,
            "ratio": rng.uniform(0.8, 1.5, N),
            "source": "gate",
        })
        store.upsert("long_short_ratio", lsr)

    # MVRV / NUPL: BTC and ETH only
    for sym in ["BTC", "ETH"]:
        mvrv_df = pd.DataFrame({
            "symbol": sym, "date": dates,
            "mvrv": rng.uniform(0.5, 4.0, N),
            "source": "coinmetrics",
        })
        store.upsert("mvrv", mvrv_df)

        nupl_df = pd.DataFrame({
            "symbol": sym, "date": dates,
            "nupl": rng.uniform(-0.3, 0.8, N),
            "source": "coinmetrics",
        })
        store.upsert("nupl", nupl_df)

        dvol_df = pd.DataFrame({
            "symbol": sym, "date": dates,
            "dvol": rng.uniform(40, 120, N),
            "source": "deribit",
        })
        store.upsert("dvol", dvol_df)

    # Google Trends: weekly (every 7th date)
    weekly_dates = dates[::7]
    gt = pd.DataFrame({
        "date": weekly_dates,
        "svi": rng.integers(10, 90, len(weekly_dates)),
        "source": "pytrends",
    })
    store.upsert("google_trends", gt)

    feature_store = FeatureStore(store, SYMBOLS, START, END)
    yield feature_store
    store.close()
