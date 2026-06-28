"""DuckDB precompute: 5m intraday lake -> rich daily feature rows.

Each daily row at UTC date D uses ONLY intraday bars whose timestamp falls in D
(causal by construction). The SQL emits per-day "sufficient statistics" over 5m
log returns; pandas turns them into realized moments, jump/semivariance, and
intraday-path features. Cached downstream by build_intraday_daily().

References: Andersen & Bollerslev (1998) realized variance; Barndorff-Nielsen &
Shephard (2004) bipower variation / jumps; Amaya et al. (2015) realized skewness
predicts the cross-section of returns.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import duckdb as _duckdb
import numpy as np
import pandas as pd

from src.config import BINANCE_GLOBAL_TAG, LAKE_DIR

def _spot_stats_sql(glob: str) -> str:
    """Per-(symbol, date) sufficient statistics over 5m bars."""
    return f"""
        WITH dedup AS (
            SELECT symbol, open_time,
                   any_value(open) AS o, any_value(high) AS h, any_value(low) AS l,
                   any_value(close) AS c, any_value(volume) AS v,
                   any_value(quote_volume) AS qv,
                   any_value(trade_count) AS trade_count,
                   any_value(taker_buy_base) AS taker_buy_base
            FROM read_parquet('{glob}', hive_partitioning=true)
            GROUP BY symbol, open_time
        ),
        bars AS (
            SELECT symbol, open_time, CAST(open_time AS DATE) AS d, o, h, l, c, v, qv,
                   trade_count, taker_buy_base,
                   ln(c / lag(c) OVER (PARTITION BY symbol, CAST(open_time AS DATE)
                                       ORDER BY open_time)) AS r
            FROM dedup
        ),
        bars2 AS (
            SELECT *,
                   lag(r) OVER (PARTITION BY symbol, d ORDER BY open_time) AS r_lag,
                   max(c) OVER (PARTITION BY symbol, d ORDER BY open_time
                                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS run_max,
                   min(c) OVER (PARTITION BY symbol, d ORDER BY open_time
                                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS run_min
            FROM bars
        )
        SELECT symbol,
               CAST(d AS VARCHAR)                                   AS date,
               count(*)                                             AS n_bars,
               count(r)                                             AS n_returns,
               sum(r)                                               AS sum_r,
               sum(r*r)                                             AS sum_r2,
               sum(r*r*r)                                           AS sum_r3,
               sum(r*r*r*r)                                         AS sum_r4,
               sum(abs(r) * abs(r_lag))                             AS sum_bipower,
               sum(CASE WHEN r > 0 THEN r*r ELSE 0 END)            AS rs_up,
               sum(CASE WHEN r < 0 THEN r*r ELSE 0 END)            AS rs_down,
               arg_min(o, open_time)                               AS day_open,
               max(h)                                              AS day_high,
               min(l)                                              AS day_low,
               arg_max(c, open_time)                               AS day_close,
               sum(qv)                                             AS sum_qv,
               sum(v)                                              AS sum_v,
               min(c / run_max - 1)                                AS intraday_drawdown,
               max(c / run_min - 1)                                AS intraday_drawup,
               arg_max(CASE WHEN hour(open_time) = 0 THEN c END, open_time) AS close_first_hour,
               arg_max(CASE WHEN hour(open_time) < 12 THEN c END, open_time) AS close_first_half,
               arg_max(CASE WHEN (hour(open_time)*100 + minute(open_time)) <= 2325 THEN c END, open_time) AS close_2325,
               corr(r, r_lag)                                      AS autocorr_5m,
               sum(abs(r) / nullif(qv, 0))                         AS sum_amihud,
               sum(qv)                                             AS qv_total,
               sum(CAST(trade_count AS DOUBLE))                    AS n_trades,
               stddev_pop((2 * taker_buy_base - v) / nullif(v, 0)) AS taker_imb_vol,
               sum(v * v)                                          AS sum_v2,
               sum(CASE WHEN hour(open_time) < 8 THEN v ELSE 0 END)                              AS vol_asia,
               sum(CASE WHEN hour(open_time) >= 8 AND hour(open_time) < 16 THEN v ELSE 0 END)   AS vol_eu,
               sum(CASE WHEN hour(open_time) >= 16 THEN v ELSE 0 END)                            AS vol_us
        FROM bars2
        GROUP BY symbol, d
        ORDER BY symbol, d
    """


def compute_spot_intraday_daily(con: duckdb.DuckDBPyConnection, glob: str) -> pd.DataFrame:
    """Return-distribution + intraday-path daily features from 5m spot klines."""
    s = con.execute(_spot_stats_sql(glob)).fetch_df()
    if s.empty:
        return s
    rv = s["sum_r2"]
    # n_bars = total 5m bars; n_returns = bars with a valid log-return (first bar is NULL).
    # Use n_returns as the divisor in all realized-moment formulas to avoid a ~0.35%/day bias.
    n_bars = s["n_bars"]
    n_returns = s["n_returns"]
    out = pd.DataFrame({"symbol": s["symbol"], "date": s["date"].astype(str)})
    out["n_bars"] = n_bars.astype(int)
    out["n_returns"] = n_returns.astype(int)
    out["rv"] = rv
    out["rs_up"] = s["rs_up"]
    out["rs_down"] = s["rs_down"]
    denom = (s["rs_up"] + s["rs_down"]).replace(0, np.nan)
    out["semivar_ratio"] = s["rs_up"] / denom
    out["signed_jump"] = s["rs_up"] - s["rs_down"]
    out["bipower_var"] = (np.pi / 2.0) * s["sum_bipower"]
    out["jump_var"] = (rv - out["bipower_var"]).clip(lower=0.0)
    rv_safe = rv.replace(0, np.nan)
    out["realized_skew"] = np.sqrt(n_returns) * s["sum_r3"] / rv_safe.pow(1.5)
    out["realized_kurt"] = n_returns * s["sum_r4"] / rv_safe.pow(2)
    out["realized_quarticity"] = (n_returns / 3.0) * s["sum_r4"]
    out["directional_efficiency"] = s["sum_r"].pow(2) / (n_returns * rv_safe)
    vwap = s["sum_qv"] / s["sum_v"].replace(0, np.nan)
    out["vwap_deviation"] = s["day_close"] / vwap - 1.0
    rng = (s["day_high"] - s["day_low"]).replace(0, np.nan)
    out["close_position_in_range"] = (s["day_close"] - s["day_low"]) / rng
    out["intraday_drawup"] = s["intraday_drawup"]
    out["intraday_drawdown"] = s["intraday_drawdown"]
    out["ret_first_hour"] = np.log(s["close_first_hour"] / s["day_open"])
    out["ret_last_30m"] = np.log(s["day_close"] / s["close_2325"])
    out["ret_first_half"] = np.log(s["close_first_half"] / s["day_open"])
    out["ret_second_half"] = np.log(s["day_close"] / s["close_first_half"])
    # --- Task 2: microstructure, flow, and volume/session features ---
    n = n_returns  # reuse existing alias (number of valid log-return bars)
    out["ret_autocorr_5m"] = s["autocorr_5m"]
    out["amihud_5m"] = (s["sum_amihud"] / n) * 1e9
    out["avg_trade_size"] = s["qv_total"] / s["n_trades"].replace(0, np.nan)
    out["trade_intensity"] = s["n_trades"]
    out["taker_imbalance_vol"] = s["taker_imb_vol"]
    out["volume_hhi"] = s["sum_v2"] / s["sum_v"].pow(2).replace(0, np.nan)
    sv = s["sum_v"].replace(0, np.nan)
    out["session_share_asia"] = s["vol_asia"] / sv
    out["session_share_eu"] = s["vol_eu"] / sv
    out["session_share_us"] = s["vol_us"] / sv
    out["source"] = BINANCE_GLOBAL_TAG
    return out


def compute_perp_intraday_daily(con: duckdb.DuckDBPyConnection, glob: str) -> pd.DataFrame:
    """Intraday positioning dynamics from 5m perp metrics (collapsed to a daily snapshot).

    Each daily row uses ONLY that day's 5m snapshots (causal by construction via
    GROUP BY date). Produces OI intraday change/range/vol, top-trader L/S change,
    taker volume L/S ratio, and account-level L/S close.

    Parameters
    ----------
    con : duckdb.DuckDBPyConnection
        In-memory or file-backed DuckDB connection.
    glob : str
        Glob pattern resolving to the hive-partitioned perp_metrics_5m parquet files.
        Expected columns: create_time, sum_open_interest, sum_open_interest_value,
        count_toptrader_long_short_ratio, sum_toptrader_long_short_ratio,
        count_long_short_ratio, sum_taker_long_short_vol_ratio, symbol, year.

    Returns
    -------
    pd.DataFrame
        Columns: symbol, date (str YYYY-MM-DD), oi_intraday_change, oi_intraday_vol,
        oi_range, toptrader_ls_change, taker_ls_vol_ratio_mean, taker_ls_vol_ratio_last,
        account_ls_close, source.
    """
    q = f"""
        SELECT symbol,
               CAST(CAST(create_time AS DATE) AS VARCHAR)             AS date,
               arg_min(sum_open_interest_value, create_time)          AS oi_open,
               arg_max(sum_open_interest_value, create_time)          AS oi_close,
               max(sum_open_interest_value)                           AS oi_high,
               min(sum_open_interest_value)                           AS oi_low,
               stddev_pop(sum_open_interest_value)                    AS oi_std,
               avg(sum_open_interest_value)                           AS oi_mean,
               arg_min(sum_toptrader_long_short_ratio, create_time)   AS tt_open,
               arg_max(sum_toptrader_long_short_ratio, create_time)   AS tt_close,
               avg(sum_taker_long_short_vol_ratio)                    AS taker_ls_mean,
               arg_max(sum_taker_long_short_vol_ratio, create_time)   AS taker_ls_last,
               arg_max(count_long_short_ratio, create_time)           AS account_ls_close
        FROM read_parquet('{glob}', hive_partitioning=true)
        GROUP BY symbol, CAST(create_time AS DATE)
        ORDER BY symbol, date
    """
    s = con.execute(q).fetch_df()
    if s.empty:
        return pd.DataFrame(columns=["symbol", "date"])
    open_safe = s["oi_open"].replace(0, np.nan)
    mean_safe = s["oi_mean"].replace(0, np.nan)
    out = pd.DataFrame({"symbol": s["symbol"], "date": s["date"].astype(str)})
    out["oi_intraday_change"] = s["oi_close"] / open_safe - 1.0
    out["oi_intraday_vol"] = s["oi_std"] / mean_safe
    out["oi_range"] = (s["oi_high"] - s["oi_low"]) / open_safe
    out["toptrader_ls_change"] = s["tt_close"] - s["tt_open"]
    out["taker_ls_vol_ratio_mean"] = s["taker_ls_mean"]
    out["taker_ls_vol_ratio_last"] = s["taker_ls_last"]
    out["account_ls_close"] = s["account_ls_close"]
    out["source"] = BINANCE_GLOBAL_TAG
    return out


def build_intraday_daily(lake_dir: Path | str | None = None) -> int:
    """Compute spot+perp intraday daily features and write the cached parquet lake.

    Output: <lake_dir>/intraday_daily/symbol=<S>/year=<Y>/part.parquet (overwrites
    each symbol-year partition — safe to re-run).

    Parameters
    ----------
    lake_dir : Path | str | None
        Root of the flat-file lake. Defaults to ``src.config.LAKE_DIR``.

    Returns
    -------
    int
        Total (symbol, date) rows written across all partitions.
    """
    lake = Path(lake_dir) if lake_dir is not None else Path(LAKE_DIR)
    con = _duckdb.connect()
    spot = compute_spot_intraday_daily(con, f"{lake}/spot_klines_5m/**/*.parquet")
    perp = compute_perp_intraday_daily(con, f"{lake}/perp_metrics_5m/**/*.parquet")
    if spot.empty:
        return 0
    spot = spot.drop(columns=["source"], errors="ignore")
    if not perp.empty:
        perp = perp.drop(columns=["source"], errors="ignore")
        merged = spot.merge(perp, on=["symbol", "date"], how="left")
    else:
        merged = spot
    merged["year"] = merged["date"].str.slice(0, 4).astype(int)

    written = 0
    out_root = lake / "intraday_daily"
    for (sym, year), grp in merged.groupby(["symbol", "year"]):
        part_dir = out_root / f"symbol={sym}" / f"year={year}"
        part_dir.mkdir(parents=True, exist_ok=True)
        grp.drop(columns=["symbol", "year"]).to_parquet(part_dir / "part.parquet", index=False)
        written += len(grp)
    return written
