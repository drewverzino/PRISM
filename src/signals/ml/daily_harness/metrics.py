"""Net-of-cost evaluation: dollar-neutral LS book, turnover, Sharpe, bootstrap CI.

Design notes
------------
* ``long_short_weights`` demeanes raw predictions cross-sectionally and scales so
  gross exposure = 1 (∑|w|=1, ∑w=0 by construction).
* ``book_pnl`` accepts a LOG-return panel (``returns_panel``), converts each leg to a
  simple return via ``np.expm1`` before computing the weight-sum, and aggregates on the
  simple basis per PRISM's project convention (simple returns are cross-sectionally
  additive; weighting-and-summing log returns is only a small-horizon approximation).
  Cost basis is PRISM's canonical ``compute_tiered_cost`` convention — per-asset
  ``DEFAULT_COST_BPS`` (round-trip bps as decimal) applied to one-way turnover ``|Δw|``
  — so the harness net Sharpe is directly comparable to the pipeline's net-of-cost results.
* Crypto annualisation uses 365 calendar days throughout.
* Bootstrap CI uses a fixed ``np.random.default_rng(seed)`` for reproducibility.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.portfolio.costs import DEFAULT_COST_BPS, _FALLBACK_COST


def long_short_weights(pred_panel: pd.DataFrame) -> pd.DataFrame:
    """Return per-date dollar-neutral weights from a prediction panel.

    Parameters
    ----------
    pred_panel:
        ``(dates × assets)`` DataFrame of raw model predictions (any scale).

    Returns
    -------
    pd.DataFrame
        Same shape as *pred_panel*. Each row satisfies:
        - ∑ w = 0  (market-neutral)
        - ∑|w| = 1 (gross exposure = 1)
    """
    demeaned = pred_panel.sub(pred_panel.mean(axis=1), axis=0)
    gross = demeaned.abs().sum(axis=1).replace(0, np.nan)
    return demeaned.div(gross, axis=0).fillna(0.0)


def book_pnl(
    weights: pd.DataFrame,
    returns_panel: pd.DataFrame,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute daily gross return, turnover, and net return for a LS book.

    Weights set at ``close_t`` earn ``returns_panel`` at ``t+1``.

    **Return convention:** ``returns_panel`` is a LOG-return panel.  Each leg is
    converted to a simple return via ``np.expm1`` before the weight-sum so that PnL
    is aggregated on the simple basis: ``gross = Σ wᵢ · (exp(ℓᵢ) − 1)``.  This
    matches PRISM's project convention: simple returns are cross-sectionally additive
    (portfolio return = Σ wᵢ · rᵢ); weighting-and-summing log returns is only a
    small-horizon approximation.

    Cost basis is PRISM's canonical ``compute_tiered_cost`` convention:
    per-asset ``DEFAULT_COST_BPS`` (round-trip bps as decimal, already in decimal
    form — NOT divided by 1e4 again) applied to one-way turnover ``|Δw|`` per asset
    per day. Unknown assets fall back to ``_FALLBACK_COST`` (same as costs.py).
    This makes the harness net Sharpe directly comparable to the pipeline's
    net-of-cost results.

    Parameters
    ----------
    weights:
        ``(dates × assets)`` dollar-neutral weight DataFrame from
        ``long_short_weights``.
    returns_panel:
        ``(dates × assets)`` LOG return panel (same index/columns as *weights*).
        Values are log returns (ln(P_t+1 / P_t)); converted to simple internally.

    Returns
    -------
    gross_ret : pd.Series
        Daily gross P&L (pre-cost), indexed by date.
    turnover : pd.Series
        Daily sum of absolute weight changes (∑|Δw|), indexed by date.
    net_ret : pd.Series
        Daily net P&L after transaction costs, indexed by date.
    """
    idx = weights.index
    cols = weights.columns

    # Forward return: weight at t earns return at t+1.
    # Convert log returns to simple returns (expm1) before weight-sum so that
    # PnL aggregates on the simple basis per PRISM's project convention.
    fwd_log = returns_panel.reindex(index=idx, columns=cols).shift(-1)
    fwd = np.expm1(fwd_log)
    gross = (weights * fwd).sum(axis=1)

    # Turnover: absolute weight change; first row uses full absolute weight
    dw = weights.diff().abs()
    dw.iloc[0] = weights.abs().iloc[0]

    # Per-asset round-trip cost sourced from PRISM's single source of truth.
    # DEFAULT_COST_BPS is ALREADY in decimal — do NOT divide by 1e4.
    cost_bps = pd.Series(
        {c: DEFAULT_COST_BPS.get(c, _FALLBACK_COST) for c in cols},
        dtype=float,
    )

    cost = dw.mul(cost_bps, axis=1).sum(axis=1)
    turnover = dw.sum(axis=1)
    net = gross - cost

    # Drop the last date — it has NaN gross (no t+1 return available)
    valid = gross.dropna().index
    return gross.loc[valid], turnover.reindex(valid), net.loc[valid]


def sharpe(returns: pd.Series, periods_per_year: int = 365) -> float:
    """Annualised Sharpe ratio using sample std (ddof=1).

    Parameters
    ----------
    returns:
        Daily net-return series.
    periods_per_year:
        365 for crypto (calendar days), 252 for equity.

    Returns
    -------
    float
        Annualised Sharpe, or ``nan`` if fewer than 2 observations or zero std.
    """
    r = returns.dropna().to_numpy()
    if r.size < 2:
        return float("nan")
    std = r.std(ddof=1)
    if std < 1e-12:
        return float("nan")
    return float(r.mean() / std * np.sqrt(periods_per_year))


def bootstrap_sharpe_ci(
    returns: pd.Series,
    n: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the annualised Sharpe ratio.

    Uses ``np.random.default_rng(seed)`` for reproducibility.

    Parameters
    ----------
    returns:
        Daily net-return series.
    n:
        Number of bootstrap resamples.
    seed:
        RNG seed for reproducibility.
    alpha:
        Significance level; returns ``(alpha/2, 1-alpha/2)`` quantiles.

    Returns
    -------
    tuple[float, float]
        ``(lower_bound, upper_bound)`` of the (1-alpha) CI, or ``(nan, nan)``
        if fewer than 10 observations.
    """
    r = returns.dropna().to_numpy()
    if r.size < 10:
        return (float("nan"), float("nan"))

    rng = np.random.default_rng(seed)
    stats = np.empty(n)
    for i in range(n):
        sample = rng.choice(r, size=r.size, replace=True)
        sd = sample.std(ddof=1)
        stats[i] = sample.mean() / sd * np.sqrt(365) if sd > 1e-12 else 0.0

    return (float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2)))
