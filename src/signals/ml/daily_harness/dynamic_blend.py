"""Dynamic blend weighting between two return sleeves (books vs ML overlay).

The deployable form of the ML work is a books + orthogonal-ML *blend*. A fixed
50/50 or inverse-vol blend is the baseline. This module asks whether a *causal,
time-varying* weight — leaning toward whichever sleeve is currently more reliable,
optionally regime-conditional — beats the fixed blend OOS. All weights at date t use
only information available through t-1 (rolling/expanding stats then ``.shift(1)``),
so the blended return at t is tradable.

Honest caveat: with ~1700 daily obs and two streams, a time-varying weight is highly
prone to overfit; the fixed inverse-vol blend is a strong, hard-to-beat baseline. A
dynamic scheme is only credible if it beats the fixed blend OOS *and* its
regime-shuffled / lagged-random placebo does not.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def apply_blend(r_a: pd.Series, r_b: pd.Series, w_a: pd.Series) -> pd.Series:
    """Blended return = w_a·r_a + (1-w_a)·r_b on the common index (w_a already causal)."""
    df = pd.concat({"a": r_a, "b": r_b, "w": w_a}, axis=1).dropna()
    return df["w"] * df["a"] + (1.0 - df["w"]) * df["b"]


def static_weight(value: float, index: pd.Index) -> pd.Series:
    """Constant weight series (for the fixed-blend baselines)."""
    return pd.Series(float(value), index=index)


def inv_vol_weight(r_a: pd.Series, r_b: pd.Series, window: int = 63) -> pd.Series:
    """Causal inverse-volatility weight on sleeve A (rolling std, lagged one day)."""
    df = pd.concat({"a": r_a, "b": r_b}, axis=1).dropna()
    va = df["a"].rolling(window, min_periods=max(5, window // 4)).std()
    vb = df["b"].rolling(window, min_periods=max(5, window // 4)).std()
    ia, ib = 1.0 / va, 1.0 / vb
    w = (ia / (ia + ib)).shift(1).fillna(0.5)
    return w.clip(0.0, 1.0)


def rolling_sharpe_weight(
    r_a: pd.Series, r_b: pd.Series, window: int = 63, shrink: float = 0.5
) -> pd.Series:
    """Causal weight on A from the ratio of trailing (floored) rolling Sharpes, shrunk to 0.5.

    w_raw = S_a / (S_a + S_b) with S = max(0, rolling mean/std); both zero -> 0.5.
    Final weight = shrink·0.5 + (1-shrink)·w_raw, lagged one day. ``shrink`` in [0,1]
    controls how far the weight may move from the neutral 50/50 (1.0 = always 0.5).
    """
    df = pd.concat({"a": r_a, "b": r_b}, axis=1).dropna()
    mp = max(5, window // 4)
    sa = (df["a"].rolling(window, min_periods=mp).mean()
          / df["a"].rolling(window, min_periods=mp).std()).clip(lower=0)
    sb = (df["b"].rolling(window, min_periods=mp).mean()
          / df["b"].rolling(window, min_periods=mp).std()).clip(lower=0)
    denom = (sa + sb).replace(0.0, np.nan)
    w_raw = (sa / denom).fillna(0.5)
    w = shrink * 0.5 + (1.0 - shrink) * w_raw
    return w.shift(1).fillna(0.5).clip(0.0, 1.0)


def regime_conditional_weight(
    r_a: pd.Series, r_b: pd.Series, regime: pd.Series, *, shrink: float = 0.5, min_periods: int = 20
) -> pd.Series:
    """Causal regime-conditional weight on A from expanding in-regime Sharpes, shrunk to 0.5.

    Within each regime state's own time-subsequence, compute the expanding (past-only,
    lagged) Sharpe of each sleeve, floor at 0, form w_raw = S_a/(S_a+S_b), and shrink to
    0.5. A date keeps 0.5 until its regime has ``min_periods`` prior observations. This
    lets the blend lean toward the sleeve that has historically worked in the *current*
    regime (mirroring the books' regime routing) without peeking ahead.
    """
    df = pd.concat({"a": r_a, "b": r_b, "s": regime}, axis=1).dropna()
    w = pd.Series(0.5, index=df.index)
    for s in pd.unique(df["s"]):
        idx = df.index[df["s"] == s]
        a, b = df.loc[idx, "a"], df.loc[idx, "b"]
        sa = (a.expanding(min_periods=min_periods).mean()
              / a.expanding(min_periods=min_periods).std()).shift(1).clip(lower=0)
        sb = (b.expanding(min_periods=min_periods).mean()
              / b.expanding(min_periods=min_periods).std()).shift(1).clip(lower=0)
        denom = (sa + sb).replace(0.0, np.nan)
        w_raw = (sa / denom).fillna(0.5)
        w.loc[idx] = (shrink * 0.5 + (1.0 - shrink) * w_raw).to_numpy()
    return w.clip(0.0, 1.0)
