# src/validation/factor_model.py
"""PCA crypto factor model + factor/idiosyncratic attribution (Pass-2).

Builds a statistical factor model on the asset return panel (Avellaneda-Lee style): PC1 ≈ the
crypto market factor (all-positive loadings), PC2..k ≈ style. Plus a robust full-period
equal-weight market proxy, and OLS attribution of any return series into a common-factor part
and an idiosyncratic part (Paleologo, *Advanced Portfolio Management*).

Decisive use: regress strategy returns on the market factor WITHIN each regime to test whether
the cross-regime dispersion is a time-varying market beta. All statistics are DESCRIPTIVE.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.decomposition import PCA

_PPY = 365.0  # assumes DAILY returns; do not pass weekly series (would annualize by sqrt(365), not sqrt(52))
_REGIMES = {0: "trending", 1: "choppy", 2: "stress"}


@dataclass
class FactorModel:
    factor_returns: pd.DataFrame          # dates × [PC1..PCk] (standardized PCA scores)
    loadings: pd.DataFrame                # assets × [PC1..PCk]
    explained_variance_ratio: np.ndarray  # length k
    n_factors: int
    window: tuple[str, str]               # (start, end) of the common-history window used


def build_factor_model(returns_panel: pd.DataFrame, n_factors: int = 3,
                       min_obs: int = 252) -> FactorModel:
    """Full-sample PCA on the standardized daily return panel (common-history window).

    Restricts to dates where ALL assets have data (PCA needs a complete matrix); standardizes
    each asset to unit variance so high-vol alts don't dominate PC1; fixes PC1's sign so its
    average loading is positive ("market"). DESCRIPTIVE / in-sample.
    """
    panel = returns_panel.dropna(how="any")
    if len(panel) < min_obs:
        raise ValueError(f"need >= {min_obs} complete rows, got {len(panel)}")
    sd = panel.std(ddof=1).replace(0.0, 1.0)
    Z = (panel - panel.mean()) / sd
    pca = PCA(n_components=n_factors)
    scores = pca.fit_transform(Z.values)
    cols = [f"PC{i + 1}" for i in range(n_factors)]
    factor_returns = pd.DataFrame(scores, index=panel.index, columns=cols)
    loadings = pd.DataFrame(pca.components_.T, index=panel.columns, columns=cols)
    if loadings["PC1"].mean() < 0:                # sign convention: PC1 = market (positive)
        loadings["PC1"] *= -1.0
        factor_returns["PC1"] *= -1.0
    return FactorModel(factor_returns=factor_returns, loadings=loadings,
                       explained_variance_ratio=pca.explained_variance_ratio_,
                       n_factors=n_factors,
                       window=(str(panel.index[0].date()), str(panel.index[-1].date())))


def market_factor(returns_panel: pd.DataFrame, min_assets: int = 3) -> pd.Series:
    """Equal-weight crypto market factor: cross-sectional mean daily return across available
    assets each date. Full-period, robust to staggered listings (~ PC1 in crypto)."""
    valid = returns_panel.count(axis=1) >= min_assets
    return returns_panel.mean(axis=1).where(valid).dropna().rename("MKT")


def _ann_sharpe(s: pd.Series) -> float:
    s = s.dropna()
    sd = s.std(ddof=1)
    return float(s.mean() / sd * np.sqrt(_PPY)) if sd > 1e-12 else float("nan")


def factor_attribution(target_returns: pd.Series, factors: pd.DataFrame | pd.Series,
                       hac_lags: int = 5) -> dict:
    """OLS of a return series on one or more factor return series (HAC errors).

    Returns per-factor betas + NW t-stats, factor R^2 (fraction of target variance explained),
    daily alpha, the idiosyncratic (residual) Sharpe, and the total Sharpe. The idiosyncratic
    series = alpha + residual = what remains after removing factor exposure.
    """
    F = factors.to_frame() if isinstance(factors, pd.Series) else factors
    df = pd.concat([target_returns.rename("y"), F], axis=1).dropna()
    if len(df) < 30:
        return {"n": int(len(df)), "error": "insufficient observations"}
    if df[F.columns].std(ddof=1).min() < 1e-12:
        return {"n": int(len(df)), "error": "degenerate factor (zero variance)"}
    y = df["y"].values
    X = sm.add_constant(df[F.columns].values)
    res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    resid = pd.Series(res.resid, index=df.index)
    betas = {name: float(b) for name, b in zip(F.columns, res.params[1:])}
    tstats = {name: float(t) for name, t in zip(F.columns, res.tvalues[1:])}
    return {"n": int(res.nobs), "alpha_daily": float(res.params[0]), "betas": betas,
            "beta_tstats_nw": tstats, "factor_r2": float(res.rsquared),
            # idiosyncratic return = alpha + residual; mean(resid)≈0 by OLS, so this ≈ alpha / std(resid) * sqrt(365)
            "idio_sharpe": _ann_sharpe(resid + res.params[0]), "total_sharpe": _ann_sharpe(df["y"]),
            "idio_mean_daily": float(resid.mean() + res.params[0])}


def attribution_by_regime(target_returns: pd.Series, market: pd.Series,
                          rule_states: pd.Series) -> dict:
    """Per-regime market-factor attribution: regress strategy returns on the single market factor
    within each regime {trending, choppy, stress}. Reveals whether the strategy's market beta is
    large / sign-flipping across regimes (the conditional-beta hypothesis for the dispersion)."""
    states = rule_states.copy()
    states.index = pd.to_datetime(states.index)
    mkt = market.rename("MKT")
    out = {}
    for code, name in _REGIMES.items():
        idx = states[states == code].index
        seg_y = target_returns.reindex(idx).dropna()
        out[name] = factor_attribution(seg_y, mkt.reindex(seg_y.index))
    return out


def residualize_panel(returns_panel: pd.DataFrame, factors: pd.DataFrame,
                      min_obs: int = 30) -> pd.DataFrame:
    """Regress each asset's returns on the factor panel; return the residual (idiosyncratic)
    return panel. Used to recompute cross-sectional IC on idiosyncratic returns.

    Assets with fewer than ``min_obs`` overlapping dates appear as all-NaN columns in the
    output; downstream callers must use NaN-aware rank/correlation routines.
    """
    out = {}
    for asset in returns_panel.columns:
        df = pd.concat([returns_panel[asset].rename("y"), factors], axis=1).dropna()
        if len(df) < min_obs:
            out[asset] = pd.Series(dtype=float)
            continue
        X = sm.add_constant(df[factors.columns].values)
        res = sm.OLS(df["y"].values, X).fit()
        out[asset] = pd.Series(res.resid, index=df.index)
    return pd.DataFrame(out)
