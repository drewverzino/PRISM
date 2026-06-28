# tests/test_data/test_intraday_features.py
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.data.lake.intraday_features import compute_spot_intraday_daily


def _write_5m_spot(tmp_path, symbol, day, closes, *, vol=1.0, qv=None, tbb=None, tc=10):
    """Write one UTC day of 5m spot bars (288 bars) to a hive-partitioned parquet.

    Each (symbol, day) pair writes to a unique filename so multiple calls for
    the same symbol/year do not overwrite each other.
    """
    n = len(closes)
    open_time = pd.date_range(f"{day} 00:00:00", periods=n, freq="5min")
    qv = qv if qv is not None else [vol * c for c in closes]
    tbb = tbb if tbb is not None else [vol * 0.5] * n
    df = pd.DataFrame({
        "open_time": open_time,
        "open": closes, "high": [c * 1.001 for c in closes],
        "low": [c * 0.999 for c in closes], "close": closes,
        "volume": [vol] * n, "quote_volume": qv,
        "trade_count": [tc] * n, "taker_buy_base": tbb,
        "symbol": symbol, "year": pd.Timestamp(day).year,
    })
    d = tmp_path / f"spot_klines_5m/symbol={symbol}/year={pd.Timestamp(day).year}"
    d.mkdir(parents=True, exist_ok=True)
    # Use day-specific filename to avoid overwriting when multiple days share a partition
    df.to_parquet(d / f"part_{day}.parquet", index=False)


def test_spot_intraday_daily_basic_shape(tmp_path):
    # Monotone-up day: drawdown ~0, directional_efficiency high, signed_jump > 0.
    closes = list(100.0 * np.cumprod(1 + np.full(288, 0.0005)))
    _write_5m_spot(tmp_path, "BTC", "2023-01-01", closes)
    con = duckdb.connect()
    out = compute_spot_intraday_daily(con, f"{tmp_path}/spot_klines_5m/**/*.parquet")
    assert len(out) == 1
    row = out.iloc[0]
    assert row["symbol"] == "BTC" and row["date"] == "2023-01-01"
    assert row["n_bars"] == 288
    assert row["rv"] > 0
    assert row["signed_jump"] > 0          # all up-moves
    assert row["intraday_drawdown"] <= 1e-9
    assert 0.0 <= row["close_position_in_range"] <= 1.0
    assert np.isfinite(row["realized_skew"]) and np.isfinite(row["realized_kurt"])


def test_spot_intraday_daily_is_causal_per_day(tmp_path):
    # Two independent days: each day's stats use only that day's bars.
    closes1 = list(100.0 * np.cumprod(1 + np.full(288, 0.0005)))
    closes2 = list(120.0 * np.cumprod(1 + np.full(288, -0.0005)))
    _write_5m_spot(tmp_path, "BTC", "2023-01-01", closes1)
    _write_5m_spot(tmp_path, "BTC", "2023-01-02", closes2)
    con = duckdb.connect()
    out = compute_spot_intraday_daily(con, f"{tmp_path}/spot_klines_5m/**/*.parquet")
    out = out.set_index("date").sort_index()
    assert out.loc["2023-01-01", "signed_jump"] > 0
    assert out.loc["2023-01-02", "signed_jump"] < 0
