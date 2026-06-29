"""ML targets: cross-sectionally demeaned forward return + causal winsorization.

The model predicts the *idiosyncratic* component of forward return (the market
factor is ~66% of variance and is not forecastable per-asset), so the target is
demeaned across the cross-section at each date. Winsorization bounds are fit on
the training mask only — never the full sample — to stay causal.
"""
from __future__ import annotations

import pandas as pd

from src.validation.ic_diagnostics import forward_returns


def demeaned_forward_return(returns_panel: pd.DataFrame, h: int) -> pd.DataFrame:
    """Forward h-day log return (t+1..t+h), demeaned across assets per date.

    Reuses the causal ``forward_returns`` helper (rolling(h).sum().shift(-h)),
    then subtracts the per-date cross-sectional mean so rows sum to ~0.
    """
    fwd = forward_returns(returns_panel, h)
    return fwd.sub(fwd.mean(axis=1), axis=0)


def vol_scaled_demeaned_forward_return(
    returns_panel: pd.DataFrame, vol_panel: pd.DataFrame, h: int = 1
) -> pd.DataFrame:
    """Risk-adjusted, cross-sectionally demeaned forward h-day return.

    ``forward_returns(returns_panel, h) / vol_panel`` (vol as-of-t, causal), then
    subtract the per-date cross-sectional mean so rows sum to ~0. Normalizing by
    volatility aligns the training objective with a risk-weighted book (mitigates the
    rank-IC≠PnL low-vol tilt documented in the PRISM meta-labeling NULL findings).
    ``vol_panel`` must be aligned to ``returns_panel`` (same dates × assets);
    non-positive / NaN vols propagate as NaN (no fill).
    """
    fwd = forward_returns(returns_panel, h)
    vol = vol_panel.reindex(index=fwd.index, columns=fwd.columns)
    vol = vol.where(vol > 0)
    risk_adj = fwd / vol
    return risk_adj.sub(risk_adj.mean(axis=1), axis=0)


def winsorize_causal(
    s: pd.Series, train_mask: pd.Series, q: float = 0.05
) -> tuple[pd.Series, float, float]:
    """Clip *s* to the [q, 1-q] quantiles computed on the training rows only.

    Returns (clipped_series, lo, hi). ``train_mask`` is a boolean Series aligned
    to ``s.index`` selecting the in-train observations whose quantiles define the
    bounds. Applying train bounds to the whole series introduces no lookahead.

    ``train_mask`` must share ``s``'s index (label-aligned); a positional boolean
    array with a different index will not align correctly.
    """
    train = s[train_mask]
    lo = float(train.quantile(q))
    hi = float(train.quantile(1.0 - q))
    return s.clip(lo, hi), lo, hi
