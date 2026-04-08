"""Pooled panel IC estimator for PRISM v4.

Replaces the v3 cross-sectional Spearman IC (N=5 obs per estimate, SE≈0.71)
with a pooled panel estimator that uses N×W observations per estimate,
reducing SE by a factor of √W ≈ 8 for a 63-day window.

IC horizon and estimation window are book-specific:
  TF: h=5d,  W=63d  → ~630 pooled obs at N=10
  CT: h=21d, W=84d  → ~840 pooled obs at N=10
  FC: h=7d,  W=70d  → ~700 pooled obs at N=10
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def compute_pooled_ic(
    z_panel: pd.DataFrame,
    returns: pd.DataFrame,
    t: pd.Timestamp,
    h: int,
    W: int,
) -> float:
    """Pooled panel Spearman IC estimate at rebalance date t.

    Parameters
    ----------
    z_panel:
        Feature z-scores, shape (dates × assets). Values should already be
        standardized (ts_standardize or xs_standardize output).
    returns:
        Forward log returns, shape (dates × assets).
        r_{i,t→t+h} = ln(price_{i,t+h} / price_{i,t}).
        Use spot close prices (not perp mark prices) for return calculation.
    t:
        Rebalance date. All data used is strictly prior to t.
    h:
        IC horizon in trading days. Defines the prediction timescale.
        TF=5, CT=21, FC=7.
    W:
        Estimation window in trading days. May be adaptive (BOCPD-derived)
        or the fixed default: TF=63, CT=84, FC=70.

    Returns
    -------
    float
        Spearman rank correlation across all valid (asset, date) pairs in
        the estimation window. Returns 0.0 if fewer than 30 pairs are
        available (insufficient data guard).

    Window alignment (no lookahead):
        signal window: [t - W - h,  t - h - 1]   (signal dates)
        return window: [t - W,      t - 1]         (return dates)

    The most recent pair uses the signal at t-h-1 paired with the h-day
    return ending at t-1. No pair touches data from t onward.
    Do not change the window alignment — it is the correct lag.
    """
    signal_end = t - pd.Timedelta(days=h + 1)
    signal_start = t - pd.Timedelta(days=W + h)
    return_end = t - pd.Timedelta(days=1)
    return_start = t - pd.Timedelta(days=W)

    z_window = z_panel.loc[signal_start:signal_end]
    r_window = returns.loc[return_start:return_end]

    # Stack to flat (asset, date) pairs, dropping any NaN
    z_flat = z_window.stack().dropna()
    r_flat = r_window.stack().dropna()

    # Align on the common (date, asset) index — inner join drops unmatched pairs
    aligned = pd.concat([z_flat, r_flat], axis=1, keys=["z", "r"]).dropna()

    if len(aligned) < 30:
        return 0.0  # insufficient data — return neutral IC

    ic, _ = spearmanr(aligned["z"], aligned["r"])
    return float(ic) if not np.isnan(ic) else 0.0
