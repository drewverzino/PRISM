# tests/test_data/test_intraday_features.py
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from src.data.lake.intraday_features import (
    build_intraday_daily,
    compute_perp_intraday_daily,
    compute_spot_intraday_daily,
)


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


def test_spot_intraday_microstructure_columns(tmp_path):
    closes = list(100.0 * np.cumprod(1 + np.random.default_rng(1).normal(0, 0.001, 288)))
    _write_5m_spot(tmp_path, "BTC", "2023-03-01", closes, vol=2.0, tc=25)
    con = duckdb.connect()
    out = compute_spot_intraday_daily(con, f"{tmp_path}/spot_klines_5m/**/*.parquet")
    row = out.iloc[0]
    for col in ("ret_autocorr_5m", "amihud_5m", "avg_trade_size", "trade_intensity",
                "taker_imbalance_vol", "volume_hhi", "session_share_asia",
                "session_share_eu", "session_share_us"):
        assert col in out.columns, col
        assert np.isfinite(row[col]), col
    # 288 bars * 25 trades
    assert row["trade_intensity"] == pytest.approx(288 * 25)
    # equal volume across bars => HHI = 1/288
    assert row["volume_hhi"] == pytest.approx(1.0 / 288, rel=1e-6)
    # three equal 8h UTC sessions => each share ~1/3
    assert row["session_share_us"] == pytest.approx(1.0 / 3, rel=1e-6)


# ---------------------------------------------------------------------------
# Task 3: perp positioning features
# ---------------------------------------------------------------------------


def _write_5m_perp(tmp_path, symbol, day, oi_values):
    n = len(oi_values)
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


def test_perp_intraday_daily(tmp_path):
    _write_5m_perp(tmp_path, "BTC", "2023-01-01", list(np.linspace(100.0, 110.0, 288)))
    con = duckdb.connect()
    out = compute_perp_intraday_daily(con, f"{tmp_path}/perp_metrics_5m/**/*.parquet")
    row = out.iloc[0]
    assert row["oi_intraday_change"] == pytest.approx(0.10, rel=1e-6)   # 100 -> 110
    assert row["oi_range"] == pytest.approx(0.10, rel=1e-6)
    assert row["toptrader_ls_change"] == pytest.approx(0.4, rel=1e-6)   # 1.0 -> 1.4
    assert row["taker_ls_vol_ratio_last"] == pytest.approx(1.2, rel=1e-6)


# ---------------------------------------------------------------------------
# Task 4: build_intraday_daily orchestrator + cache writer
# ---------------------------------------------------------------------------


def test_build_intraday_daily_writes_partitions(tmp_path):
    closes = list(100.0 * np.cumprod(1 + np.full(288, 0.0003)))
    _write_5m_spot(tmp_path, "BTC", "2023-01-01", closes)
    _write_5m_perp(tmp_path, "BTC", "2023-01-01", list(np.linspace(100.0, 105.0, 288)))
    rows = build_intraday_daily(lake_dir=tmp_path)
    assert rows == 1
    out_dir = Path(tmp_path) / "intraday_daily" / "symbol=BTC"
    files = list(out_dir.rglob("*.parquet"))
    assert files, "no partition written"
    df = pd.read_parquet(out_dir)
    assert {"rv", "oi_intraday_change", "realized_skew"} <= set(df.columns)
    # idempotent re-run does not duplicate
    assert build_intraday_daily(lake_dir=tmp_path) == 1
    assert len(pd.read_parquet(out_dir)) == 1
