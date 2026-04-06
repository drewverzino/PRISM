"""Shared fixtures for signal book tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.features import FeatureStore
from src.data.store import DataStore

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
SYMBOLS_9 = ["BTC", "ETH", "SOL", "AVAX", "LINK", "ATOM", "NEAR", "XRP", "DOT"]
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


def _seed_symbol(store: DataStore, sym: str, base: float, dates: list, rng) -> None:
    """Seed OHLCV, funding, OI, liquidations, long_short_ratio for a symbol."""
    n = len(dates)
    close = base * np.cumprod(1 + rng.normal(0, 0.03, n))
    high = close * (1 + np.abs(rng.normal(0, 0.015, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.015, n)))
    store.upsert("ohlcv_spot", pd.DataFrame({
        "symbol": sym, "date": dates,
        "open": close * 0.999, "high": high, "low": low,
        "close": close, "volume": rng.uniform(1e8, 5e8, n), "source": "yfinance",
    }))
    store.upsert("funding_rate", pd.DataFrame({
        "symbol": sym, "date": dates,
        "rate": rng.normal(0.0001, 0.0003, n), "source": "gate",
    }))
    store.upsert("open_interest", pd.DataFrame({
        "symbol": sym, "date": dates,
        "oi": rng.uniform(1e9, 20e9, n), "source": "gate",
    }))
    store.upsert("liquidations", pd.DataFrame({
        "symbol": sym, "date": dates,
        "liq_long": rng.uniform(1e6, 100e6, n),
        "liq_short": rng.uniform(1e6, 100e6, n),
        "liq_total": rng.uniform(2e6, 200e6, n), "source": "gate",
    }))
    store.upsert("long_short_ratio", pd.DataFrame({
        "symbol": sym, "date": dates,
        "ratio": rng.uniform(0.8, 1.5, n), "source": "gate",
    }))


@pytest.fixture(scope="module")
def fs9():
    """9-asset FeatureStore for per-book gating tests (ATOM, NEAR, XRP, DOT added)."""
    store = DataStore(":memory:")
    dates = pd.date_range(START, periods=N, freq="D").strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(42)

    base_prices = {
        "BTC": 30000.0, "ETH": 2000.0, "SOL": 80.0, "AVAX": 20.0, "LINK": 8.0,
        "ATOM": 12.0, "NEAR": 4.0, "XRP": 0.50, "DOT": 6.0,
    }
    for sym, base in base_prices.items():
        _seed_symbol(store, sym, base, dates, rng)

    # MVRV / NUPL: BTC and ETH only
    for sym in ["BTC", "ETH"]:
        store.upsert("mvrv", pd.DataFrame({
            "symbol": sym, "date": dates,
            "mvrv": rng.uniform(0.5, 4.0, N), "source": "coinmetrics",
        }))
        store.upsert("nupl", pd.DataFrame({
            "symbol": sym, "date": dates,
            "nupl": rng.uniform(-0.3, 0.8, N), "source": "coinmetrics",
        }))
        store.upsert("dvol", pd.DataFrame({
            "symbol": sym, "date": dates,
            "dvol": rng.uniform(40, 120, N), "source": "deribit",
        }))

    weekly_dates = dates[::7]
    store.upsert("google_trends", pd.DataFrame({
        "date": weekly_dates,
        "svi": rng.integers(10, 90, len(weekly_dates)), "source": "pytrends",
    }))

    feature_store = FeatureStore(store, SYMBOLS_9, START, END)
    yield feature_store
    store.close()
