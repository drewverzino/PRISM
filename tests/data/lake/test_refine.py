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


def _write(tmp_path, dataset, sym, df, year=2024):
    d = tmp_path / dataset / f"symbol={sym}" / f"year={year}"
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(d / "part.parquet", index=False)


def test_refine_order_flow(tmp_path):
    # 2 bars on 2024-01-01: taker_buy_base 0.8 and 0.2 of volume 1.0 each.
    df = pd.DataFrame({
        "open_time": pd.to_datetime(["2024-01-01 00:00", "2024-01-01 00:05"]),
        "open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0,
        "volume": [1.0, 1.0], "quote_volume": [100.0, 100.0],
        "trade_count": [10, 20], "taker_buy_base": [0.8, 0.2],
    })
    _write(tmp_path, "spot_klines_5m", "BTC", df)
    con = duckdb.connect()
    out = refine.refine_order_flow(con, f"{tmp_path}/spot_klines_5m/**/*.parquet")
    row = out.iloc[0]
    assert row["taker_buy_ratio"] == pytest.approx((0.8 + 0.2) / 2.0)   # 0.5
    assert row["net_taker_base"] == pytest.approx(2 * 1.0 - 2.0)         # 2*sum(tbb)-sum(vol)=0
    assert row["n_trades"] == 30
    assert row["quote_volume"] == pytest.approx(200.0)


def test_refine_perp_basis(tmp_path):
    spot = pd.DataFrame({
        "open_time": pd.to_datetime(["2024-01-01 23:55", "2024-01-02 23:55"]),
        "open": 100.0, "high": 100.0, "low": 100.0,
        "close": [100.0, 200.0], "volume": 1.0, "quote_volume": 100.0,
        "trade_count": 5, "taker_buy_base": 0.5,
    })
    perp = pd.DataFrame({
        "open_time": pd.to_datetime(["2024-01-01", "2024-01-02"]),
        "open": 100.0, "high": 100.0, "low": 100.0,
        "close": [101.0, 199.0], "volume": 1.0, "quote_volume": 100.0,
        "trade_count": 5, "taker_buy_base": 0.5,
    })
    _write(tmp_path, "spot_klines_5m", "BTC", spot)
    _write(tmp_path, "perp_klines_1d", "BTC", perp)
    con = duckdb.connect()
    out = refine.refine_perp_basis(con, f"{tmp_path}/perp_klines_1d/**/*.parquet",
                                   f"{tmp_path}/spot_klines_5m/**/*.parquet")
    d1 = out[out["date"] == "2024-01-01"].iloc[0]
    assert d1["basis"] == pytest.approx((101.0 - 100.0) / 100.0)   # +1%
    d2 = out[out["date"] == "2024-01-02"].iloc[0]
    assert d2["basis"] == pytest.approx((199.0 - 200.0) / 200.0)   # -0.5%


def test_refine_book_depth(tmp_path):
    # one snapshot: bids (pct<0) notional 300, asks (pct>0) notional 100 -> imbalance 0.5
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(["2024-01-02 00:00:09"] * 4),
        "percentage": [-2, -1, 1, 2],
        "depth": [1.0, 1.0, 1.0, 1.0],
        "notional": [200.0, 100.0, 60.0, 40.0],
    })
    _write(tmp_path, "book_depth_raw", "BTC", df)
    con = duckdb.connect()
    out = refine.refine_book_depth(con, f"{tmp_path}/book_depth_raw/**/*.parquet")
    row = out.iloc[0]
    assert row["bid_notional"] == pytest.approx(300.0)
    assert row["ask_notional"] == pytest.approx(100.0)
    assert row["depth_imbalance"] == pytest.approx((300 - 100) / (300 + 100))  # 0.5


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
