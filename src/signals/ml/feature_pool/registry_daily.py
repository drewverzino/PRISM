"""DAILY_REGISTRY: next-day-horizon recipes (intraday + short-horizon + cross-asset).

Separate namespace from the weekly REGISTRY. Every recipe is causal: a feature
value at date t is a complete-day-t statistic; ts_standardize lags only the
normalization baseline. book='daily' tags the pooled namespace.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.ml.feature_pool.recipes import (
    RecipeSpec, panel_xs, per_symbol_ts, ts_standardize,
)

# Intraday columns produced by intraday_features.build_intraday_daily (Tasks 1-3).
_INTRADAY_COLS: list[str] = [
    "rv", "semivar_ratio", "signed_jump", "jump_var", "realized_skew",
    "realized_kurt", "realized_quarticity", "directional_efficiency",
    "vwap_deviation", "close_position_in_range", "intraday_drawup",
    "intraday_drawdown", "ret_first_hour", "ret_last_30m", "ret_first_half",
    "ret_second_half", "ret_autocorr_5m", "amihud_5m", "avg_trade_size",
    "trade_intensity", "taker_imbalance_vol", "volume_hhi",
    "session_share_asia", "session_share_eu", "session_share_us",
    "oi_intraday_change", "oi_intraday_vol", "oi_range", "toptrader_ls_change",
    "taker_ls_vol_ratio_mean", "taker_ls_vol_ratio_last", "account_ls_close",
]


def _col(col: str):
    """Per-symbol raw intraday Series accessor (empty Series if missing)."""
    def fn(fs, s):
        df = fs.intraday_daily(s)
        if df.empty or col not in df.columns:
            return pd.Series(dtype=float)
        return df[col]
    return fn


def _ts_spec(col: str) -> RecipeSpec:
    return RecipeSpec(
        name=f"id_{col}_ts", book="daily", kind="ts", coverage="full18",
        build=lambda fs, c=col: per_symbol_ts(fs, lambda f, s, cc=c: ts_standardize(_col(cc)(f, s))),
    )


def _xs_spec(col: str) -> RecipeSpec:
    return RecipeSpec(
        name=f"id_{col}_xs", book="daily", kind="xs", coverage="full18",
        build=lambda fs, c=col: panel_xs(fs, _col(c)),
    )


DAILY_REGISTRY: list[RecipeSpec] = (
    [_ts_spec(c) for c in _INTRADAY_COLS] + [_xs_spec(c) for c in _INTRADAY_COLS]
)

# ---------------------------------------------------------------------------
# Short-horizon momentum / reversal / flow recipes (h in 1/2/3/5 days)
# ---------------------------------------------------------------------------

_SHORT_HORIZONS = (1, 2, 3, 5)
_BTC = "BTC"
_BETA_WIN = 60


def _mom_fn(h: int):
    """Per-symbol log-return over h days, TS-standardized."""
    def fn(fs, s):
        c = fs.close(s)
        if c.empty:
            return pd.Series(dtype=float)
        return ts_standardize(np.log(c / c.shift(h)))
    return fn


def _rev_fn(h: int):
    """Short-horizon reversal signal: negative recent log-return (XS-ranked)."""
    def fn(fs, s):
        c = fs.close(s)
        if c.empty:
            return pd.Series(dtype=float)
        return -np.log(c / c.shift(h))
    return fn


def _funding_chg_fn(h: int):
    """Change in funding rate over h days, TS-standardized."""
    def fn(fs, s):
        r = fs.funding_rate(s)
        if r.empty:
            return pd.Series(dtype=float)
        return ts_standardize(r - r.shift(h))
    return fn


def _oi_chg_fn(h: int):
    """Log-change in open interest over h days, TS-standardized."""
    def fn(fs, s):
        oi = fs.open_interest(s)
        if oi.empty:
            return pd.Series(dtype=float)
        # Replace non-positive OI with NaN before log to avoid log(0) = -inf.
        oi = oi.where(oi > 0)
        return ts_standardize(np.log(oi / oi.shift(h)))
    return fn


def _beta_btc(fs, s: str) -> pd.Series:
    """Rolling 60-day OLS beta of asset vs BTC, TS-standardized."""
    rp = fs.log_returns_panel(1)
    if rp.empty or _BTC not in rp.columns or s not in rp.columns:
        return pd.Series(dtype=float)
    a, b = rp[s], rp[_BTC]
    cov = a.rolling(_BETA_WIN, min_periods=_BETA_WIN // 2).cov(b)
    var = b.rolling(_BETA_WIN, min_periods=_BETA_WIN // 2).var()
    return ts_standardize(cov / var.clip(lower=1e-12))


def _corr_btc(fs, s: str) -> pd.Series:
    """Rolling 60-day Pearson correlation with BTC, TS-standardized."""
    rp = fs.log_returns_panel(1)
    if rp.empty or _BTC not in rp.columns or s not in rp.columns:
        return pd.Series(dtype=float)
    return ts_standardize(
        rp[s].rolling(_BETA_WIN, min_periods=_BETA_WIN // 2).corr(rp[_BTC])
    )


# Momentum TS recipes: mom_{h}d_ts
DAILY_REGISTRY += [
    RecipeSpec(
        name=f"mom_{h}d_ts", book="daily", kind="ts", coverage="full18",
        build=lambda fs, hh=h: per_symbol_ts(fs, _mom_fn(hh)),
    )
    for h in _SHORT_HORIZONS
]

# Reversal XS recipes: rev_{h}d_xs (cross-sectional rank of negative return)
DAILY_REGISTRY += [
    RecipeSpec(
        name=f"rev_{h}d_xs", book="daily", kind="xs", coverage="full18",
        build=lambda fs, hh=h: panel_xs(fs, _rev_fn(hh)),
    )
    for h in _SHORT_HORIZONS
]

# Funding-rate change TS recipes: funding_chg_{h}d_ts
DAILY_REGISTRY += [
    RecipeSpec(
        name=f"funding_chg_{h}d_ts", book="daily", kind="ts", coverage="full18",
        build=lambda fs, hh=h: per_symbol_ts(fs, _funding_chg_fn(hh)),
    )
    for h in _SHORT_HORIZONS
]

# OI log-change TS recipes: oi_chg_{h}d_ts
DAILY_REGISTRY += [
    RecipeSpec(
        name=f"oi_chg_{h}d_ts", book="daily", kind="ts", coverage="full18",
        build=lambda fs, hh=h: per_symbol_ts(fs, _oi_chg_fn(hh)),
    )
    for h in _SHORT_HORIZONS
]

# Cross-asset BTC beta + correlation
DAILY_REGISTRY += [
    RecipeSpec(
        name="beta_btc_60d_ts", book="daily", kind="ts", coverage="full18",
        build=lambda fs: per_symbol_ts(fs, _beta_btc),
    ),
    RecipeSpec(
        name="corr_btc_60d_ts", book="daily", kind="ts", coverage="full18",
        build=lambda fs: per_symbol_ts(fs, _corr_btc),
    ),
]
