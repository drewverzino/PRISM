"""Hand-engineered conviction scorer (v1 baseline).

Conviction scales position SIZE, not direction. A conviction of 0.8 means
"take 80% of the position the vol-targeting formula suggests." It captures
how confident the system is that the current forecast will be profitable,
based on three factors:

1. **Regime alignment** — exposure_scalar from blender (higher in trending regime)
2. **Vol stability** — positions are larger when vol is stable (30d ≈ 90d)

NOTE: Forecast magnitude is NOT included in conviction. The Carver sizing
formula already scales weight linearly by forecast — including |f|^0.5 here
created a quadratic penalty (weight ∝ f^1.5) that suppressed positions to
near-zero when net forecasts are ~0.06 after regime-weighting.

This scorer is the v1 baseline. The v2 spec replaces it with meta-labeling
(logistic regression P(success)) if that model passes PBO < 0.30.
The fallback_conviction function is preserved as the revert target.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_vol_stability(vol_30d: pd.Series, vol_90d: pd.Series) -> pd.Series:
    """Ratio-based vol stability: 1.0 when 30d vol equals 90d vol, 0.0 at extremes.

    Parameters
    ----------
    vol_30d:
        30-day Parkinson vol (annualised).
    vol_90d:
        90-day Parkinson vol (annualised).

    Returns
    -------
    pd.Series
        Values in [0, 1]. High = stable vol environment.
    """
    ratio = vol_30d / (vol_90d + 1e-8)
    return (1.0 - (ratio - 1.0).abs()).clip(0.0, 1.0)


def fallback_conviction_scalar(
    regime_alignment: float,
    vol_stability: float,
) -> float:
    """Compute conviction for a single asset on a single date.

    Conviction captures ONLY regime quality and vol stability.
    Forecast magnitude is NOT included — the Carver sizing formula already
    scales weight linearly by forecast, so including |f|^0.5 here would
    create a quadratic penalty.

    Parameters
    ----------
    regime_alignment:
        Exposure scalar from blender (0.4–1.0).
    vol_stability:
        Vol stability score (0–1).

    Returns
    -------
    float
        Conviction in [0, 1].
    """
    return float(np.clip(
        (regime_alignment ** 0.3) * (vol_stability ** 0.2),
        0.0,
        1.0,
    ))


def compute_conviction(
    net_forecast: pd.DataFrame,
    regime_weights: pd.DataFrame,
    fs,
) -> pd.DataFrame:
    """Vectorised conviction scorer across all dates and assets.

    Parameters
    ----------
    net_forecast:
        Output of :func:`~src.portfolio.combiner.compute_net_forecast`.
        Shape ``(dates × symbols)``.
    regime_weights:
        Blender output. Uses the ``exposure_scalar`` column as the
        regime-alignment proxy.
    fs:
        :class:`~src.data.features.FeatureStore` — used for Parkinson vol.

    Returns
    -------
    pd.DataFrame
        Shape ``(dates × symbols)``, values in ``[0, 1]``.
    """
    alignment = regime_weights["exposure_scalar"]  # Series indexed by date
    symbols = net_forecast.columns.tolist()

    # Precompute vol stability per symbol
    vol_stab: dict[str, pd.Series] = {}
    for sym in symbols:
        v30 = fs.parkinson_vol(sym, window=30)
        v90 = fs.parkinson_vol(sym, window=90)
        vol_stab[sym] = compute_vol_stability(v30, v90)

    vol_stab_df = pd.DataFrame(vol_stab).reindex(net_forecast.index).fillna(0.5)

    # Vectorised computation.
    # NOTE: forecast magnitude is NOT included in conviction. The Carver sizing
    # formula already scales weight linearly by forecast — including |f|^0.5 here
    # created a quadratic penalty (weight ∝ f^1.5) that suppressed positions to
    # near-zero when net forecasts are small (~0.06 after regime-weighting).
    # Conviction captures ONLY regime quality and vol stability.
    alignment_2d = alignment.reindex(net_forecast.index).fillna(0.5)

    # alignment^0.3 × vol_stab^0.2
    result = (
        np.power(alignment_2d.values[:, np.newaxis], 0.3)
        * np.power(vol_stab_df.values, 0.2)
    )
    return pd.DataFrame(result, index=net_forecast.index, columns=symbols).clip(0.0, 1.0)
