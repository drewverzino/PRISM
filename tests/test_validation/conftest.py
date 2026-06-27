"""Shared fixtures for validation layer tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.features import FeatureStore
from src.data.store import DataStore

N_WEEKS = 200

# ---------------------------------------------------------------------------
# Synthetic FeatureStore — enough data for CT/TF/FC panels + ML pipeline
# ---------------------------------------------------------------------------

_SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
_START = "2022-01-01"
_END = "2022-12-31"
_N = 365  # 1 year daily


# NOTE: This is intentionally a 1-year synthetic window (2022) so the single
# nested-WF fold in test_nested_wf.py fits inside it. Do NOT merge or unify with
# the 2-year `fs` fixture in tests/test_signals/conftest.py — the shorter window
# is deliberate (keeps the single-fold pipeline run fast and self-contained).
@pytest.fixture(scope="module")
def fs():
    """FeatureStore backed by an in-memory DataStore with 1 year of synthetic daily data.

    Provides OHLCV, funding rate, open interest, liquidations, long/short ratio,
    MVRV, NUPL, DVOL (BTC/ETH), and Google Trends — the full set required for
    CT/TF/FC book compute_panels() and the nested WF harness.
    """
    store = DataStore(":memory:")
    dates = pd.date_range(_START, periods=_N, freq="D").strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(42)

    for sym, base in [
        ("BTC", 30000.0), ("ETH", 2000.0), ("SOL", 80.0),
        ("AVAX", 20.0), ("LINK", 8.0),
    ]:
        close = base * np.cumprod(1 + rng.normal(0, 0.03, _N))
        high = close * (1 + np.abs(rng.normal(0, 0.015, _N)))
        low = close * (1 - np.abs(rng.normal(0, 0.015, _N)))
        store.upsert("ohlcv_spot", pd.DataFrame({
            "symbol": sym, "date": dates,
            "open": close * 0.999, "high": high, "low": low,
            "close": close,
            "volume": rng.uniform(1e8, 5e8, _N),
            "source": "yfinance",
        }))
        store.upsert("funding_rate", pd.DataFrame({
            "symbol": sym, "date": dates,
            "rate": rng.normal(0.0001, 0.0003, _N),
            "source": "gate",
        }))
        store.upsert("open_interest", pd.DataFrame({
            "symbol": sym, "date": dates,
            "oi": rng.uniform(1e9, 20e9, _N),
            "source": "gate",
        }))
        store.upsert("liquidations", pd.DataFrame({
            "symbol": sym, "date": dates,
            "liq_long": rng.uniform(1e6, 100e6, _N),
            "liq_short": rng.uniform(1e6, 100e6, _N),
            "liq_total": rng.uniform(2e6, 200e6, _N),
            "source": "gate",
        }))
        store.upsert("long_short_ratio", pd.DataFrame({
            "symbol": sym, "date": dates,
            "ratio": rng.uniform(0.8, 1.5, _N),
            "source": "gate",
        }))

    for sym in ["BTC", "ETH"]:
        store.upsert("mvrv", pd.DataFrame({
            "symbol": sym, "date": dates,
            "mvrv": rng.uniform(0.5, 4.0, _N),
            "source": "coinmetrics",
        }))
        store.upsert("nupl", pd.DataFrame({
            "symbol": sym, "date": dates,
            "nupl": rng.uniform(-0.3, 0.8, _N),
            "source": "coinmetrics",
        }))
        store.upsert("dvol", pd.DataFrame({
            "symbol": sym, "date": dates,
            "dvol": rng.uniform(40, 120, _N),
            "source": "deribit",
        }))

    weekly_dates = dates[::7]
    store.upsert("google_trends", pd.DataFrame({
        "date": weekly_dates,
        "svi": rng.integers(10, 90, len(weekly_dates)),
        "source": "pytrends",
    }))

    feature_store = FeatureStore(store, _SYMBOLS, _START, _END)
    yield feature_store
    store.close()


@pytest.fixture(scope="module")
def weekly_returns():
    """Synthetic weekly portfolio returns with slight positive drift."""
    rng = np.random.default_rng(11)
    dates = pd.date_range("2022-01-07", periods=N_WEEKS, freq="W-FRI").strftime("%Y-%m-%d")
    rets = rng.normal(0.002, 0.03, N_WEEKS)  # ~10% annual return, ~21% annual vol
    return pd.Series(rets, index=dates, name="portfolio_return")


@pytest.fixture(scope="module")
def positive_returns():
    """Returns with a strong positive Sharpe (~2.0 annualized)."""
    rng = np.random.default_rng(22)
    dates = pd.date_range("2022-01-07", periods=N_WEEKS, freq="W-FRI").strftime("%Y-%m-%d")
    rets = rng.normal(0.008, 0.03, N_WEEKS)  # ~40% annual / ~21% vol
    return pd.Series(rets, index=dates, name="portfolio_return")


@pytest.fixture(scope="module")
def random_returns():
    """Pure noise returns — zero expected Sharpe."""
    rng = np.random.default_rng(33)
    dates = pd.date_range("2022-01-07", periods=N_WEEKS, freq="W-FRI").strftime("%Y-%m-%d")
    rets = rng.normal(0.0, 0.03, N_WEEKS)
    return pd.Series(rets, index=dates, name="portfolio_return")


@pytest.fixture(scope="module")
def vol_series():
    """Synthetic BTC 30d Parkinson vol aligned to weekly dates."""
    rng = np.random.default_rng(44)
    dates = pd.date_range("2022-01-07", periods=N_WEEKS, freq="W-FRI").strftime("%Y-%m-%d")
    return pd.Series(rng.uniform(0.3, 0.9, N_WEEKS), index=dates, name="vol_30d")


@pytest.fixture(scope="module")
def adx_series():
    """Synthetic ADX(14) aligned to weekly dates."""
    rng = np.random.default_rng(55)
    dates = pd.date_range("2022-01-07", periods=N_WEEKS, freq="W-FRI").strftime("%Y-%m-%d")
    return pd.Series(rng.uniform(10, 40, N_WEEKS), index=dates, name="adx_14")
