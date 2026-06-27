"""Tests for DuckDB refinement of the intraday lake into daily rows."""

from __future__ import annotations

import math

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.data.lake import refine


@pytest.fixture()
def spot_lake(tmp_path):
    """Two UTC days of 5m bars for one symbol, written Hive-partitioned."""
    times = pd.date_range("2024-01-01 00:00", "2024-01-02 23:55", freq="5min")
    n = len(times)
    rng = np.random.default_rng(7)
    close = 100.0 + np.cumsum(rng.normal(0, 0.05, n))
    df = pd.DataFrame({
        "open_time": times,
        "open": close - 0.01,
        "high": close + 0.10,
        "low": close - 0.10,
        "close": close,
        "volume": 1.0,
        "quote_volume": 100.0,
        "trade_count": 5,
        "taker_buy_base": 0.5,
    })
    for year, grp in df.assign(symbol="BTC").groupby(df["open_time"].dt.year):
        d = tmp_path / "spot_klines_5m" / "symbol=BTC" / f"year={year}"
        d.mkdir(parents=True, exist_ok=True)
        grp.drop(columns="open_time").assign(open_time=grp["open_time"]).to_parquet(d / "part.parquet", index=False)
    return tmp_path, df


def test_refine_daily_ohlcv(spot_lake):
    tmp_path, df = spot_lake
    con = duckdb.connect()
    out = refine.refine_daily_ohlcv(con, f"{tmp_path}/spot_klines_5m/**/*.parquet")
    assert set(out["date"]) == {"2024-01-01", "2024-01-02"}
    day1 = df[df["open_time"].dt.date == pd.Timestamp("2024-01-01").date()]
    row = out[out["date"] == "2024-01-01"].iloc[0]
    assert row["open"] == pytest.approx(day1["open"].iloc[0])
    assert row["close"] == pytest.approx(day1["close"].iloc[-1])
    assert row["high"] == pytest.approx(day1["high"].max())
    assert row["low"] == pytest.approx(day1["low"].min())
    assert row["volume"] == pytest.approx(day1["volume"].sum())
    assert row["source"] == "binance_global"


def test_refine_realized_vol_window1(spot_lake):
    tmp_path, df = spot_lake
    con = duckdb.connect()
    out = refine.refine_realized_vol(con, f"{tmp_path}/spot_klines_5m/**/*.parquet", window=1)
    # Hand-compute day-2 realized vol: sum of squared intraday log returns * 365, sqrt.
    s = df.sort_values("open_time").copy()
    s["r"] = np.log(s["close"] / s["close"].shift(1))
    day2 = s[s["open_time"].dt.date == pd.Timestamp("2024-01-02").date()]
    expected = math.sqrt(day2["r"].pow(2).sum() * 365)
    got = out[out["date"] == "2024-01-02"]["rv_5m"].iloc[0]
    assert got == pytest.approx(expected, rel=1e-9)
    # n_bars for a full day of 5m bars = 288.
    assert out[out["date"] == "2024-01-02"]["n_bars"].iloc[0] == 288


def test_refine_daily_funding(tmp_path):
    times = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 08:00", "2024-01-01 16:00",
                            "2024-01-02 00:00"])
    df = pd.DataFrame({"calc_time": times, "funding_interval_hours": 8,
                       "last_funding_rate": [0.0001, 0.0003, -0.0001, 0.0005], "symbol": "BTC"})
    d = tmp_path / "perp_funding" / "symbol=BTC" / "year=2024"
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(d / "part.parquet", index=False)
    con = duckdb.connect()
    out = refine.refine_daily_funding(con, f"{tmp_path}/perp_funding/**/*.parquet")
    r1 = out[out["date"] == "2024-01-01"]["rate"].iloc[0]
    assert r1 == pytest.approx((0.0001 + 0.0003 - 0.0001) / 3)
    assert out[out["date"] == "2024-01-02"]["rate"].iloc[0] == pytest.approx(0.0005)


def test_refine_daily_oi_takes_last(tmp_path):
    times = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 23:55", "2024-01-02 00:00"])
    df = pd.DataFrame({"create_time": times, "symbol": "BTC",
                       "sum_open_interest": [1, 2, 3],
                       "sum_open_interest_value": [1000.0, 2000.0, 3000.0],
                       "count_long_short_ratio": [0.9, 1.1, 1.2]})
    d = tmp_path / "perp_metrics_5m" / "symbol=BTC" / "year=2024"
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(d / "part.parquet", index=False)
    con = duckdb.connect()
    glob = f"{tmp_path}/perp_metrics_5m/**/*.parquet"
    oi = refine.refine_daily_oi(con, glob)
    assert oi[oi["date"] == "2024-01-01"]["oi"].iloc[0] == 2000.0  # last of day
    lsr = refine.refine_daily_lsr(con, glob)
    assert lsr[lsr["date"] == "2024-01-01"]["ratio"].iloc[0] == 1.1
