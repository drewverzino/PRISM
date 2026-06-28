"""Cross-sectional factor neutralization for the pooled ML target and signal.

The diagnosed cause of every prior ML net-of-cost null was a *direction* failure: the
fitted score carried a cross-sectional low-vol / high-beta tilt (``corr(signal, vol) ≈
-0.63..-0.70`` every year) which inverse-vol sizing amplified into shorting the high-vol
winners. This module removes that by making the target — and, belt-and-suspenders, the
predicted signal — orthogonal to a set of cross-sectional factor characteristics
(``β_BTC``, ``log-vol``) at each date.

This is a *cross-sectional* residualization (per-date OLS across assets), which generalizes
the existing equal-weight ``demeaned_forward_return`` (intercept-only ≡ demeaning) and is
distinct from the *time-series* ``factor_model.residualize_panel``. Cross-sectional
residualization keeps BTC as an ordinary regression point (β ≈ 1) rather than degenerating
its target to zero as a time-series BTC hedge would.

Causality (Rule 5): every factor characteristic is trailing/known at *t* (β via the causal
trailing window in ``beta_hedge.causal_beta``; log-vol via rolling Parkinson). The forward
return is only ever a training label. The residualization is a pure per-date operation —
row *t* of the output depends only on row *t* of the inputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.validation.beta_hedge import causal_beta
from src.validation.ic_diagnostics import forward_returns


def rolling_beta_panel(
    returns_panel: pd.DataFrame,
    market: str = "BTC",
    window: int = 90,
    min_obs: int = 60,
    lag: int = 1,
) -> pd.DataFrame:
    """Per-asset causal trailing beta to the *market* column.

    For each asset, ``β_{i,t} = Cov_W(r_i, r_mkt) / Var_W(r_mkt)`` over the trailing
    ``window`` (min ``min_obs`` obs), lagged by ``lag`` so β entering period *t* uses only
    data through *t-lag* (reuses :func:`src.validation.beta_hedge.causal_beta`). The market
    column's beta against itself is identically 1.
    """
    if market not in returns_panel.columns:
        raise ValueError(f"market column {market!r} not in returns panel")
    mkt = returns_panel[market]
    out = {
        asset: causal_beta(returns_panel[asset], mkt, window=window, min_obs=min_obs, lag=lag)
        for asset in returns_panel.columns
    }
    return pd.DataFrame(out).reindex(index=returns_panel.index, columns=returns_panel.columns)


def cross_sectional_residualize(
    panel: pd.DataFrame, factors: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Per-date cross-sectional residual of *panel* against ``[1] + factors``.

    At each date, regress the row of *panel* (across assets) on an intercept plus each
    factor's row, and return the residual. With ``factors == {}`` this reduces exactly to
    subtracting the per-date cross-sectional mean (i.e. equal-weight demeaning). Assets that
    are NaN in *panel* or in any factor at a given date are excluded from that date's
    regression and receive NaN. Dates with too few valid assets to fit (``< n_factors + 2``)
    fall back to plain demeaning over the valid assets.
    """
    if not factors:
        return panel.sub(panel.mean(axis=1), axis=0)

    factor_names = list(factors)
    min_pts = len(factor_names) + 2
    out = pd.DataFrame(np.nan, index=panel.index, columns=panel.columns)

    for date in panel.index:
        y = panel.loc[date]
        valid = y.notna()
        cols = {}
        for name in factor_names:
            frow = factors[name].loc[date]
            cols[name] = frow
            valid &= frow.notna()
        if valid.sum() == 0:
            continue
        yv = y[valid].to_numpy(dtype=float)
        if valid.sum() < min_pts:  # not enough points to fit — degrade to demeaning
            out.loc[date, valid.index[valid]] = yv - yv.mean()
            continue
        design = [np.ones(valid.sum())]
        design += [cols[name][valid].to_numpy(dtype=float) for name in factor_names]
        X = np.column_stack(design)
        coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
        out.loc[date, valid.index[valid]] = yv - X @ coef
    return out


def factor_neutral_forward_return(
    returns_panel: pd.DataFrame, factors: dict[str, pd.DataFrame], h: int
) -> pd.DataFrame:
    """Forward h-day return, cross-sectionally residualized against ``factors``.

    Generalizes :func:`src.signals.ml.target.demeaned_forward_return`: with ``factors == {}``
    the result is identical (intercept-only residual ≡ demeaning). The forward return is a
    training label only; the factors are causal characteristics known at *t*.
    """
    fwd = forward_returns(returns_panel, h)
    return cross_sectional_residualize(fwd, factors)
