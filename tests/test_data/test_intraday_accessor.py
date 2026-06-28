"""Tests for FeatureStore.intraday_daily accessor (Task 5).

Verifies:
- Reads a seeded intraday_daily cache built by build_intraday_daily.
- Returns an empty DataFrame when the partition directory is absent.
- Index is string-typed (matches DataStore.query convention).
- Drops partition/metadata columns (symbol, year, source).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.features import FeatureStore
from src.data.lake.intraday_features import build_intraday_daily
from src.data.store import DataStore


def _seed_5m(tmp_path, symbol, day):
    closes = list(100.0 * np.cumprod(1 + np.full(288, 0.0003)))
    open_time = pd.date_range(f"{day} 00:00:00", periods=288, freq="5min")
    df = pd.DataFrame({
        "open_time": open_time, "open": closes, "high": [c * 1.001 for c in closes],
        "low": [c * 0.999 for c in closes], "close": closes, "volume": [1.0] * 288,
        "quote_volume": [c for c in closes], "trade_count": [10] * 288,
        "taker_buy_base": [0.5] * 288, "symbol": symbol, "year": pd.Timestamp(day).year,
    })
    d = tmp_path / f"spot_klines_5m/symbol={symbol}/year={pd.Timestamp(day).year}"
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(d / "part.parquet", index=False)


def _seed_5m_perp(tmp_path, symbol, day):
    n = 288
    oi_values = list(np.linspace(100.0, 105.0, n))
    ct = pd.date_range(f"{day} 00:00:00", periods=n, freq="5min")
    df = pd.DataFrame({
        "create_time": ct,
        "sum_open_interest": oi_values,
        "sum_open_interest_value": oi_values,
        "count_toptrader_long_short_ratio": np.linspace(1.0, 1.4, n),
        "sum_toptrader_long_short_ratio": np.linspace(1.0, 1.4, n),
        "count_long_short_ratio": np.linspace(0.9, 1.1, n),
        "sum_taker_long_short_vol_ratio": np.linspace(0.8, 1.2, n),
        "symbol": symbol, "year": pd.Timestamp(day).year,
    })
    d = tmp_path / f"perp_metrics_5m/symbol={symbol}/year={pd.Timestamp(day).year}"
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(d / "part.parquet", index=False)


def test_intraday_daily_accessor_reads_cache(tmp_path):
    _seed_5m(tmp_path, "BTC", "2023-01-01")
    _seed_5m_perp(tmp_path, "BTC", "2023-01-01")
    build_intraday_daily(lake_dir=tmp_path)
    fs = FeatureStore(DataStore(":memory:"), ["BTC"], "2023-01-01", "2023-12-31")
    df = fs.intraday_daily("BTC", lake_dir=tmp_path)
    assert not df.empty
    assert df.index.name == "date"
    assert isinstance(df.index[0], str)
    assert "rv" in df.columns and "symbol" not in df.columns


def test_intraday_daily_accessor_empty_when_no_cache(tmp_path):
    fs = FeatureStore(DataStore(":memory:"), ["BTC"], "2023-01-01", "2023-12-31")
    assert fs.intraday_daily("BTC", lake_dir=tmp_path).empty
