"""Absorption ratio -- systemic risk concentration indicator.

The absorption ratio (first eigenvalue / total eigenvalue sum of the return
correlation matrix) measures how much of the return variance is explained
by a single factor.  High absorption = systemic risk = reduce exposure.
Low absorption = differentiated market = more independent signals.

Kritzman et al. (2011) for equities; James (2022, Physica D) applied to
crypto and found fewer non-random eigenvalues, making regime shifts more
detectable and tradeable.

This is a POSITION-SIZING MODIFIER, not a directional signal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.features import z_score_normalize


def compute_absorption_ratio(
    returns_df: pd.DataFrame,
    window: int = 30,
    long_window: int = 90,
) -> pd.Series:
    """Compute rolling absorption ratio from a returns panel.

    Parameters
    ----------
    returns_df:
        Daily returns, shape (dates x assets).  At least 2 assets required.
    window:
        Rolling window for the correlation matrix (default 30 days).
    long_window:
        Z-score baseline window (default 90 days).

    Returns
    -------
    pd.Series
        Z-scored absorption ratio in (-1, +1) via tanh squashing.
        NaN for the first ``window`` rows (insufficient data for correlation).
    """
    n_assets = returns_df.shape[1]
    if n_assets < 2:
        return pd.Series(np.nan, index=returns_df.index, name="absorption_ratio")

    results: list[float] = []
    indices: list = []
    for i in range(window, len(returns_df)):
        chunk = returns_df.iloc[i - window : i]
        C = chunk.corr().values
        if np.isnan(C).any():
            results.append(np.nan)
        else:
            eigenvalues = np.linalg.eigvalsh(C)
            total = eigenvalues.sum()
            ar = eigenvalues[-1] / total if total > 0 else np.nan
            results.append(ar)
        indices.append(returns_df.index[i])

    ar_series = pd.Series(results, index=indices, name="absorption_ratio")
    return z_score_normalize(ar_series, window=long_window)


def apply_absorption_scaling(
    weights: pd.Series,
    ar_z: float,
) -> pd.Series:
    """Scale portfolio weights by absorption ratio z-score.

    Parameters
    ----------
    weights:
        Target weights per asset (from constructor).
    ar_z:
        Current absorption ratio z-score (from compute_absorption_ratio).

    Returns
    -------
    pd.Series
        Scaled weights.  Same index as input.

    Scaling rules (from first principles, no optimization):
    - ar_z > 1.5:  extreme correlation -> scale by 0.3x (systemic risk)
    - ar_z in [0, 1.5]:  linear from 1.0 to 0.3
    - ar_z in [-0.5, 0]:  linear from 1.3 to 1.0
    - ar_z < -0.5:  differentiated market -> scale by 1.3x
    """
    if np.isnan(ar_z):
        return weights

    if ar_z > 1.5:
        scale = 0.3
    elif ar_z < -0.5:
        scale = 1.3
    elif ar_z >= 0:
        # Linear from 1.0 at ar_z=0 to 0.3 at ar_z=1.5
        scale = 1.0 - (ar_z / 1.5) * 0.7
    else:
        # Linear from 1.3 at ar_z=-0.5 to 1.0 at ar_z=0
        scale = 1.0 + (-ar_z / 0.5) * 0.3

    return weights * scale
