"""Optimization-free risk-parity combination of sleeve return series. No I/O.

``vol_match``    — scale a sleeve's returns to a common target using trailing (shifted) vol.
``combine_equal_risk``   — equal-weight the vol-matched sleeves (equal risk budget). HEADLINE.
``combine_inverse_vol``  — inverse-vol weights (labeled robustness, spec §6).
``combine_crypto_tilt``  — crypto gets a chosen risk fraction, macro splits the rest (robustness).

No mean-variance optimization anywhere (that is error-maximization on estimated crypto
covariances — Michaud). All weighting schemes are causal: vol estimates are trailing + shifted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def vol_match(returns: pd.Series, target_weekly_vol: float, lookback: int = 63) -> pd.Series:
    """Scale ``returns`` by ``target / trailing_vol(shifted)`` so realized vol ~ target. Causal."""
    returns = returns.sort_index()
    trailing = returns.rolling(lookback, min_periods=lookback // 2).std().shift(1)
    scale = (target_weekly_vol / trailing).replace([np.inf, -np.inf], np.nan)
    return (returns * scale).rename(returns.name)


def _align(sleeves: dict[str, pd.Series]) -> pd.DataFrame:
    return pd.concat({k: v for k, v in sleeves.items()}, axis=1).sort_index()


def combine_equal_risk(
    sleeves: dict[str, pd.Series], target_weekly_vol: float, lookback: int = 63
) -> pd.Series:
    """Equal risk budget: vol-match each sleeve, then equal-weight (row-mean, NaN-skipping)."""
    matched = {k: vol_match(v, target_weekly_vol, lookback) for k, v in sleeves.items()}
    df = _align(matched)
    return df.mean(axis=1, skipna=True).rename("combined_equal_risk")


def combine_inverse_vol(sleeves: dict[str, pd.Series], lookback: int = 63) -> pd.Series:
    """Inverse-vol weights across sleeves (trailing, shifted)."""
    df = _align(sleeves)
    inv = 1.0 / df.rolling(lookback, min_periods=lookback // 2).std().shift(1)
    w = inv.div(inv.sum(axis=1), axis=0)
    return (df * w).sum(axis=1, min_count=1).rename("combined_inverse_vol")


def combine_crypto_tilt(
    crypto: pd.Series,
    macro_sleeves: dict[str, pd.Series],
    target_weekly_vol: float,
    crypto_risk_frac: float = 0.5,
    lookback: int = 63,
) -> pd.Series:
    """Crypto gets ``crypto_risk_frac`` of the risk budget; macro sleeves split the rest equally."""
    c = vol_match(crypto, target_weekly_vol, lookback) * crypto_risk_frac
    n = max(len(macro_sleeves), 1)
    macro = {
        k: vol_match(v, target_weekly_vol, lookback) * ((1 - crypto_risk_frac) / n)
        for k, v in macro_sleeves.items()
    }
    df = _align({"crypto": c, **macro})
    return df.sum(axis=1, min_count=1).rename("combined_crypto_tilt")
