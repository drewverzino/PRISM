# src/validation/beta_hedge.py
"""Causal market-beta hedge overlay (Pass 3).

Estimates the strategy's market beta with a CAUSAL trailing window — lagged so the hedge sized for
period t uses only information through t-1 — and removes that exposure. This is the *tradeable*
version of the Pass-2 factor neutralization; it measures how much of the in-sample beta-hedge
benefit survives causality. Post-hoc overlay on realized returns; does not touch the pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def causal_beta(strat: pd.Series, market: pd.Series, window: int = 90,
                min_obs: int = 60, lag: int = 1) -> pd.Series:
    """Rolling causal market beta aligned to `strat`.

    At each date the beta is cov(strat, market) / var(market) over the trailing `window`
    observations (min `min_obs`), then shifted by `lag` so the hedge entering period t uses only
    data through t-lag (no contemporaneous information). Returns NaN until enough history exists.
    """
    df = pd.concat([strat.rename("s"), market.rename("m")], axis=1).dropna()
    cov = df["s"].rolling(window, min_periods=min_obs).cov(df["m"])
    var = df["m"].rolling(window, min_periods=min_obs).var().replace(0.0, np.nan)
    beta = (cov / var).shift(lag)
    return beta.reindex(strat.index)


def apply_beta_hedge(strat: pd.Series, market: pd.Series, beta: pd.Series) -> pd.Series:
    """Hedged return = strat_t - beta_t * market_t.

    `beta_t` is the causal estimate; `market_t` is the realized market return over period t (the
    hedge PnL). Dates with no valid causal beta fall back to the unhedged return (beta treated 0).
    """
    df = pd.concat([strat.rename("s"), market.rename("m"), beta.rename("b")], axis=1)
    df = df.dropna(subset=["s", "m"])
    df["b"] = df["b"].fillna(0.0)
    return (df["s"] - df["b"] * df["m"]).rename("hedged")
