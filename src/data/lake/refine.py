"""DuckDB refinement: intraday Parquet lake -> daily rows for the SQLite store.

All aggregations are causal by construction: a daily value at UTC date D uses
only intraday bars whose timestamp falls within D. Output DataFrames have columns
matching the target ``prism.db`` tables exactly, ready for ``DataStore.upsert``.

The realized-variance estimator follows Andersen & Bollerslev (1998): daily
realized variance is the sum of squared intraday (5-minute) log returns; the
annualized realized volatility over a *window* of days is
``sqrt(mean(daily_variance, window) * 365)`` on the 24/7 crypto calendar.
"""

from __future__ import annotations

import logging

import duckdb
import numpy as np
import pandas as pd

from src.config import BINANCE_GLOBAL_TAG

log = logging.getLogger(__name__)

ANNUALIZATION_DAYS = 365  # crypto trades 365 days/year (matches features.parkinson_vol)


def _glob(lake_dir, dataset: str) -> str:
    return f"{lake_dir}/{dataset}/**/*.parquet"


def refine_daily_ohlcv(con: duckdb.DuckDBPyConnection, glob: str) -> pd.DataFrame:
    """Aggregate 5m klines to daily OHLCV. Columns: symbol,date,open,high,low,close,volume,source.

    A dedup CTE collapses any duplicate (symbol, open_time) bars first, so an
    overlap between monthly and trailing-daily archives never double-counts volume.
    """
    q = f"""
        WITH bars AS (
            SELECT symbol, open_time,
                   any_value(open) AS open, any_value(high) AS high,
                   any_value(low) AS low, any_value(close) AS close,
                   any_value(volume) AS volume
            FROM read_parquet('{glob}', hive_partitioning=true)
            GROUP BY symbol, open_time
        )
        SELECT symbol,
               CAST(open_time AS DATE)         AS date,
               arg_min(open,  open_time)       AS open,
               max(high)                       AS high,
               min(low)                        AS low,
               arg_max(close, open_time)       AS close,
               sum(volume)                     AS volume
        FROM bars
        GROUP BY symbol, CAST(open_time AS DATE)
        ORDER BY symbol, date
    """
    df = con.execute(q).fetch_df()
    if df.empty:
        return df
    df["date"] = df["date"].astype(str)
    df["source"] = BINANCE_GLOBAL_TAG
    return df


def refine_realized_vol(con: duckdb.DuckDBPyConnection, glob: str, window: int = 21) -> pd.DataFrame:
    """Annualized realized vol from 5m returns. Columns: symbol,date,rv_5m,n_bars,source."""
    q = f"""
        WITH dedup AS (
            SELECT symbol, open_time, any_value(close) AS close
            FROM read_parquet('{glob}', hive_partitioning=true)
            GROUP BY symbol, open_time
        ),
        bars AS (
            SELECT symbol, open_time, close,
                   ln(close / lag(close) OVER (PARTITION BY symbol ORDER BY open_time)) AS r
            FROM dedup
        )
        SELECT symbol,
               CAST(open_time AS DATE) AS date,
               sum(r * r)             AS dvar,
               count(*)               AS n_bars
        FROM bars
        GROUP BY symbol, CAST(open_time AS DATE)
        ORDER BY symbol, date
    """
    daily = con.execute(q).fetch_df()
    if daily.empty:
        return pd.DataFrame(columns=["symbol", "date", "rv_5m", "n_bars", "source"])

    out_frames: list[pd.DataFrame] = []
    for sym, grp in daily.groupby("symbol"):
        grp = grp.sort_values("date").copy()
        ann_var = grp["dvar"].rolling(window, min_periods=window).mean() * ANNUALIZATION_DAYS
        grp["rv_5m"] = np.sqrt(ann_var)
        out_frames.append(grp[["symbol", "date", "rv_5m", "n_bars"]])
    out = pd.concat(out_frames, ignore_index=True)
    out = out.dropna(subset=["rv_5m"])
    out["date"] = out["date"].astype(str)
    out["n_bars"] = out["n_bars"].astype(int)
    out["source"] = BINANCE_GLOBAL_TAG
    return out


def refine_order_flow(con: duckdb.DuckDBPyConnection, glob: str) -> pd.DataFrame:
    """Daily taker imbalance / CVD-delta from 5m spot klines.

    Columns: symbol, date, taker_buy_ratio, net_taker_base, quote_volume, n_trades, source.
    ``net_taker_base`` = 2*taker_buy_base - volume (the day's CVD increment in base units;
    cumulative CVD is a cumsum of this at feature time).
    """
    q = f"""
        WITH bars AS (
            SELECT symbol, open_time,
                   any_value(volume) AS volume, any_value(quote_volume) AS qv,
                   any_value(taker_buy_base) AS tbb, any_value(trade_count) AS tc
            FROM read_parquet('{glob}', hive_partitioning=true)
            GROUP BY symbol, open_time
        )
        SELECT symbol,
               CAST(open_time AS DATE)                         AS date,
               sum(tbb) / nullif(sum(volume), 0)              AS taker_buy_ratio,
               2 * sum(tbb) - sum(volume)                      AS net_taker_base,
               sum(qv)                                         AS quote_volume,
               sum(tc)                                         AS n_trades
        FROM bars
        GROUP BY symbol, CAST(open_time AS DATE)
        ORDER BY symbol, date
    """
    df = con.execute(q).fetch_df()
    if df.empty:
        return df
    df = df.dropna(subset=["taker_buy_ratio"])
    df["date"] = df["date"].astype(str)
    df["n_trades"] = df["n_trades"].fillna(0).astype("int64")
    df["source"] = BINANCE_GLOBAL_TAG
    return df


def refine_perp_basis(con: duckdb.DuckDBPyConnection, perp_glob: str, spot_glob: str) -> pd.DataFrame:
    """Daily perp-spot basis. Columns: symbol, date, perp_close, spot_close, basis, source.

    Perp daily close from perp 1d klines; spot daily close from 5m spot klines
    (last 5m close of the UTC day). basis = (perp_close - spot_close) / spot_close.
    """
    perp = con.execute(f"""
        SELECT symbol, CAST(open_time AS DATE) AS date, arg_max(close, open_time) AS perp_close
        FROM read_parquet('{perp_glob}', hive_partitioning=true)
        GROUP BY symbol, CAST(open_time AS DATE)
    """).fetch_df()
    spot = con.execute(f"""
        WITH b AS (SELECT symbol, open_time, any_value(close) AS close
                   FROM read_parquet('{spot_glob}', hive_partitioning=true) GROUP BY symbol, open_time)
        SELECT symbol, CAST(open_time AS DATE) AS date, arg_max(close, open_time) AS spot_close
        FROM b GROUP BY symbol, CAST(open_time AS DATE)
    """).fetch_df()
    if perp.empty or spot.empty:
        return pd.DataFrame(columns=["symbol", "date", "perp_close", "spot_close", "basis", "source"])
    m = perp.merge(spot, on=["symbol", "date"], how="inner")
    m = m[m["spot_close"] > 0].copy()
    m["basis"] = (m["perp_close"] - m["spot_close"]) / m["spot_close"]
    m["date"] = m["date"].astype(str)
    m["source"] = BINANCE_GLOBAL_TAG
    return m[["symbol", "date", "perp_close", "spot_close", "basis", "source"]].sort_values(["symbol", "date"]).reset_index(drop=True)


def refine_book_depth(con: duckdb.DuckDBPyConnection, glob: str) -> pd.DataFrame:
    """Daily order-book depth imbalance from bookDepth snapshots.

    Columns: symbol, date, bid_notional, ask_notional, depth_imbalance, source.
    Per snapshot: bid = sum notional at percentage<0, ask = sum at percentage>0;
    daily values are the mean across snapshots.
    """
    q = f"""
        WITH per_ts AS (
            SELECT symbol, timestamp,
                   sum(CASE WHEN percentage < 0 THEN notional ELSE 0 END) AS bid,
                   sum(CASE WHEN percentage > 0 THEN notional ELSE 0 END) AS ask
            FROM read_parquet('{glob}', hive_partitioning=true)
            GROUP BY symbol, timestamp
        )
        SELECT symbol,
               CAST(timestamp AS DATE)               AS date,
               avg(bid)                              AS bid_notional,
               avg(ask)                              AS ask_notional,
               (avg(bid) - avg(ask)) / nullif(avg(bid) + avg(ask), 0) AS depth_imbalance
        FROM per_ts
        GROUP BY symbol, CAST(timestamp AS DATE)
        ORDER BY symbol, date
    """
    df = con.execute(q).fetch_df()
    if df.empty:
        return df
    df = df.dropna(subset=["depth_imbalance"])
    df["date"] = df["date"].astype(str)
    df["source"] = BINANCE_GLOBAL_TAG
    return df


def refine_daily_funding(con: duckdb.DuckDBPyConnection, glob: str) -> pd.DataFrame:
    """Mean of the (<=3) 8h funding events per UTC day. Columns: symbol,date,rate,source."""
    q = f"""
        SELECT symbol,
               CAST(calc_time AS DATE) AS date,
               avg(last_funding_rate)  AS rate
        FROM read_parquet('{glob}', hive_partitioning=true)
        GROUP BY symbol, CAST(calc_time AS DATE)
        ORDER BY symbol, date
    """
    df = con.execute(q).fetch_df()
    if df.empty:
        return df
    df["date"] = df["date"].astype(str)
    df["source"] = BINANCE_GLOBAL_TAG
    return df


def refine_daily_oi(con: duckdb.DuckDBPyConnection, glob: str) -> pd.DataFrame:
    """Last sum_open_interest_value (USD notional) per UTC day. Columns: symbol,date,oi,source."""
    q = f"""
        SELECT symbol,
               CAST(create_time AS DATE)                   AS date,
               arg_max(sum_open_interest_value, create_time) AS oi
        FROM read_parquet('{glob}', hive_partitioning=true)
        GROUP BY symbol, CAST(create_time AS DATE)
        ORDER BY symbol, date
    """
    df = con.execute(q).fetch_df()
    if df.empty:
        return df
    df = df.dropna(subset=["oi"])
    df["date"] = df["date"].astype(str)
    df["source"] = BINANCE_GLOBAL_TAG
    return df


def refine_daily_lsr(con: duckdb.DuckDBPyConnection, glob: str) -> pd.DataFrame:
    """Last count_long_short_ratio per UTC day. Columns: symbol,date,ratio,source."""
    q = f"""
        SELECT symbol,
               CAST(create_time AS DATE)                AS date,
               arg_max(count_long_short_ratio, create_time) AS ratio
        FROM read_parquet('{glob}', hive_partitioning=true)
        GROUP BY symbol, CAST(create_time AS DATE)
        ORDER BY symbol, date
    """
    df = con.execute(q).fetch_df()
    if df.empty:
        return df
    df = df.dropna(subset=["ratio"])
    df["date"] = df["date"].astype(str)
    df["source"] = BINANCE_GLOBAL_TAG
    return df
