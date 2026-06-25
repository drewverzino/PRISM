"""Macro sleeve signals + sleeve weekly-return construction. Pure functions, no I/O.

TF: Hurst-Ooi-Pedersen multi-horizon trend (mean of sign of 1/3/12-month returns).
Carry (equity only): trailing-12m dividend yield minus 3m T-bill, causal z-scored, tanh.

All signals are computed through bar t and applied to the NEXT period's return (causal);
the lag is applied in :func:`build_sleeve_weekly_returns`.

References
----------
Hurst, Ooi, Pedersen (2017), "A Century of Evidence on Trend-Following Investing."
Koijen, Moskowitz, Pedersen, Vrugt (2018), "Carry," JFE.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TF_LOOKBACKS = (21, 63, 252)  # trading days ~ 1/3/12 months (FROZEN, spec §5.1)


def compute_tf_signal(close: pd.Series, lookbacks: tuple[int, ...] = TF_LOOKBACKS) -> pd.Series:
    """Average of sign(cumulative return) over ``lookbacks`` -> {-1, -1/3, 1/3, 1}.

    NaN until the longest lookback is available. Causal: value at t uses close[t-L..t].
    """
    close = close.sort_index()
    signs = [np.sign(close / close.shift(L) - 1.0) for L in lookbacks]
    tf = sum(signs) / len(lookbacks)
    return tf.rename("tf_signal")


CARRY_Z_WINDOW_WEEKS = 104  # FROZEN (spec §5.2)


def trailing_dividend_yield(
    close: pd.Series, dividends: pd.Series, window_days: int = 252
) -> pd.Series:
    """Sum of dividends over trailing ``window_days`` divided by current close. Causal."""
    close = close.sort_index()
    div_daily = dividends.reindex(close.index, fill_value=0.0).sort_index()
    ttm = div_daily.rolling(window_days, min_periods=1).sum()
    return (ttm / close).rename("div_yield_ttm")


def compute_equity_carry_signal(
    div_yield_ttm: pd.Series,
    tbill_3m: pd.Series,
    z_window_weeks: int = CARRY_Z_WINDOW_WEEKS,
) -> pd.Series:
    """Equity-carry signal: ``tanh(z(div_yield - tbill))`` over a trailing causal window.

    The z-window length is interpreted in the series' own observation units (weekly here,
    so ``z_window_weeks`` == observations). Guards against ~0 std (returns ~0, never inf/NaN).
    """
    df = pd.concat(
        [div_yield_ttm.rename("dy"), tbill_3m.rename("tb")], axis=1
    ).sort_index()
    df["tb"] = df["tb"].ffill()
    df = df.dropna()
    raw = df["dy"] - df["tb"]
    win = max(int(z_window_weeks), 10)
    mean = raw.rolling(win, min_periods=win // 2).mean()
    std = raw.rolling(win, min_periods=win // 2).std()
    z = (raw - mean) / std.where(std > 1e-8)
    z = z.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return np.tanh(z).rename("carry_signal")


def to_weekly_close(daily_close: pd.Series, rule: str = "W-FRI") -> pd.Series:
    """Last close of each Friday-anchored weekly bucket."""
    return daily_close.sort_index().resample(rule).last().dropna()


def build_sleeve_weekly_returns(
    weekly_close: pd.Series, weekly_signal: pd.Series, cost_bps: float
) -> pd.Series:
    """Weekly net sleeve return = position(t-1) * simple_return(t) - turnover_cost(t).

    ``position`` is the signal in [-1, 1] lagged one week (causal: the signal known at the
    end of week t-1 sets the position held through week t). Turnover cost is charged on the
    *position* delta when the trade executes, ``|pos_t - pos_{t-1}| * cost_bps/1e4``; the
    single initial entry is treated as free (one ramp-in trade, immaterial over the backtest).
    """
    weekly_close = weekly_close.sort_index()
    sig = weekly_signal.reindex(weekly_close.index).ffill().fillna(0.0)
    inst_ret = weekly_close.pct_change()
    pos = sig.shift(1)
    turnover = (pos - pos.shift(1)).abs().fillna(0.0)
    cost = turnover * (cost_bps / 1e4)
    return (pos * inst_ret - cost).rename("sleeve_return")
