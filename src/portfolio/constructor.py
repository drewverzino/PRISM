"""Portfolio construction: vol-targeting, correlation adjustment, granularity filter.

Implements the Carver (ex-Man AHL) position sizing framework:
    raw_weight = forecast × conviction × vol_target / (inst_vol × sqrt(N))

Then applies:
1. Per-asset cap (±30% of NAV)
2. Gross leverage cap (2.0×)
3. Exposure scalar from regime blender
4. Ledoit-Wolf correlation adjustment (scale down when avg pairwise > 0.85)
5. Granularity filter ($150 minimum position, 2% minimum rebalance delta)

Reference: CLAUDE.md §Portfolio layer, PRISM_spec_v2 §8.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Core sizing
# ---------------------------------------------------------------------------

def compute_target_weights(
    forecasts: pd.Series,
    conviction: pd.Series,
    realized_vol: pd.Series,
    nav: float,
    vol_target: float = 0.15,
    exposure_scalar: float = 1.0,
    max_per_asset: float = 0.30,
    max_gross_leverage: float = 2.0,
) -> pd.Series:
    """Compute target portfolio weights for a single date.

    The Carver formula: raw = forecast x conviction x vol_target / (vol x sqrt(N))

    exposure_scalar is applied AFTER the Carver formula as a regime-level
    total-exposure multiplier. It is NOT embedded in conviction — conviction
    captures trade-level confidence (bet sizing), while exposure_scalar
    captures regime-level risk appetite.

    Parameters
    ----------
    forecasts:
        Net signed forecast per asset (from combiner).
    conviction:
        Conviction multiplier per asset, in [0, 1].
    realized_vol:
        Annualised Parkinson vol per asset.
    nav:
        Current portfolio NAV in USD.
    vol_target:
        Annualised portfolio vol target (default 15%).
    exposure_scalar:
        Regime-conditional exposure multiplier (0.4-1.0).
    max_per_asset:
        Maximum absolute weight per asset (default 30% of NAV).
    max_gross_leverage:
        Maximum sum of |weights| (default 2.0x).

    Returns
    -------
    pd.Series
        Target weights as fraction of NAV. Positive = long, negative = short.
    """
    n = len(forecasts)
    if n == 0:
        return pd.Series(dtype=float)

    raw = pd.Series(0.0, index=forecasts.index)
    for asset in forecasts.index:
        vol = realized_vol.get(asset, 0.0)
        if vol < 1e-6:
            continue
        raw[asset] = (
            forecasts[asset] * conviction[asset] * vol_target
            / (vol * np.sqrt(n))
        )

    # Apply exposure scalar
    raw = raw * exposure_scalar

    # Per-asset cap
    raw = raw.clip(-max_per_asset, max_per_asset)

    # Gross leverage cap
    gross = raw.abs().sum()
    if gross > max_gross_leverage:
        raw = raw * (max_gross_leverage / gross)

    return raw


# ---------------------------------------------------------------------------
# Correlation adjustment
# ---------------------------------------------------------------------------

def ledoit_wolf_correlation_adjust(
    weights: pd.Series,
    returns_df: pd.DataFrame,
    corr_cap: float = 0.85,
) -> pd.Series:
    """Scale down positions when average pairwise correlation exceeds *corr_cap*.

    Uses Ledoit-Wolf shrinkage estimator on the last 30 rows of *returns_df*
    for a well-conditioned covariance estimate with N=5–7 assets and T=30.

    Parameters
    ----------
    weights:
        Target weights per asset (from ``compute_target_weights``).
    returns_df:
        Daily log-return DataFrame (dates × symbols). Uses last 30 rows.
    corr_cap:
        Average pairwise correlation threshold (default 0.85).

    Returns
    -------
    pd.Series
        Possibly scaled-down weights. Minimum scale factor is 0.50
        (50% reduction per spec).
    """
    from sklearn.covariance import LedoitWolf

    if len(returns_df) < 30:
        return weights

    tail = returns_df.tail(30).dropna(axis=1, how="all").dropna()
    if tail.shape[0] < 10 or tail.shape[1] < 2:
        return weights

    lw = LedoitWolf().fit(tail)
    cov = pd.DataFrame(lw.covariance_, index=tail.columns, columns=tail.columns)
    vd = np.sqrt(np.diag(cov.values))
    # Avoid division by zero
    vd = np.where(vd < 1e-10, 1.0, vd)
    corr = cov.values / np.outer(vd, vd)
    np.fill_diagonal(corr, 0)

    n = corr.shape[0]
    avg_corr = corr.sum() / (n * (n - 1))

    if avg_corr > corr_cap:
        scale = max(1.0 - (avg_corr - corr_cap) / (1 - corr_cap), 0.5)
        return weights * scale

    return weights


# ---------------------------------------------------------------------------
# Granularity filter
# ---------------------------------------------------------------------------

def apply_granularity_filter(
    weights: pd.Series,
    nav: float,
    min_position_usd: float = 50.0,
) -> pd.Series:
    """Zero out positions smaller than *min_position_usd*.

    The default $50 is calibrated for $10-25K accounts. At $20K NAV with
    typical 1-2% weights, positions are $200-400 — comfortably above $50.
    The prior $150 default zeroed 55-85% of positions, leaving the portfolio
    with only 1.3 active positions on average.

    Parameters
    ----------
    weights:
        Target weights (fraction of NAV).
    nav:
        Current NAV in USD.
    min_position_usd:
        Minimum position notional. Default $50.

    Returns
    -------
    pd.Series
        Weights with sub-minimum positions zeroed out.
    """
    return weights.where(weights.abs() * nav >= min_position_usd, 0.0)
