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

import duckdb
import numpy as np
import pandas as pd

from src.config import BINANCE_GLOBAL_TAG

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
