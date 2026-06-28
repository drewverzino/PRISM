"""DAILY_REGISTRY: next-day-horizon recipes (intraday + short-horizon + cross-asset).

Separate namespace from the weekly REGISTRY. Every recipe is causal: a feature
value at date t is a complete-day-t statistic; ts_standardize lags only the
normalization baseline. book='daily' tags the pooled namespace.
"""
from __future__ import annotations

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
