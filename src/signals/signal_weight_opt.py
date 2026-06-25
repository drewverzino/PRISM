"""Causal within-book signal-weight optimizer (WS2).

Learns per-feature weights that maximize out-of-sample predictive content, via a
panel ridge regression of forward returns on the standardized sub-signal panels,
refit on an expanding monthly window. Coefficients are clipped non-negative,
normalized, and shrunk toward the hand-set prior weights (lambda=1 recovers the
prior). Negative coefficients -> weight 0: a signal cannot earn negative weight
(that would re-derive it); an anti-predictive signal is simply dropped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge


def _normalize(vec: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    s = vec.sum()
    return vec / s if s > 0 else fallback


def learn_signal_weights_at(
    panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    prior_weights: dict[str, float],
    cutoff,
    ic_horizon: int = 14,
    shrinkage_lambda: float = 0.3,
    ridge_alpha: float = 1.0,
    min_obs: int = 200,
) -> dict[str, float]:
    """Learn normalized, prior-shrunk feature weights using only data <= cutoff.

    Causality: trains on (date, asset) rows where the forward return over
    (date, date+ic_horizon] is realized by `cutoff` (i.e. date+ic_horizon <= cutoff).
    """
    feats = list(prior_weights.keys())
    prior_vec = np.array([prior_weights[f] for f in feats], dtype=float)
    prior_norm = _normalize(prior_vec, np.ones(len(feats)) / len(feats))

    ref = next(iter(panels.values()))
    dates = ref.index
    # returns_panel uses period-END dating convention: returns_panel[t] = return
    # realized at bar t (the return over (t-1, t]).  The forward return over
    # (t, t+ic_horizon] is the rolling ic_horizon-bar sum of returns shifted
    # -ic_horizon so that fwd[t] looks ic_horizon bars AHEAD of t.
    # Causality: at cutoff index cut_pos, only dates d <= cut_pos - ic_horizon
    # have their full forward-return window realized (returns_panel[d+ic_horizon]
    # is observable at cutoff).
    fwd = returns_panel.rolling(ic_horizon).sum().shift(-ic_horizon)

    pos = dates.get_indexer([cutoff])
    cut_pos = int(pos[0]) if pos[0] != -1 else len(dates) - 1
    last_train_pos = cut_pos - ic_horizon
    if last_train_pos < 0:
        return dict(zip(feats, prior_norm))
    train_dates = dates[: last_train_pos + 1]

    cols = {f: panels[f].reindex(index=dates, columns=ref.columns).loc[train_dates].stack()
            for f in feats}
    long = pd.DataFrame(cols)
    long["__y__"] = fwd.reindex(index=dates, columns=ref.columns).loc[train_dates].stack()
    long = long.dropna()

    if len(long) < min_obs:
        return dict(zip(feats, prior_norm))

    X = long[feats].to_numpy()
    y = long["__y__"].to_numpy()
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-8
    Xs = (X - mu) / sd
    beta = Ridge(alpha=ridge_alpha, fit_intercept=True).fit(Xs, y).coef_

    w_learned = _normalize(np.clip(beta, 0.0, None), prior_norm)
    w = (1.0 - shrinkage_lambda) * w_learned + shrinkage_lambda * prior_norm
    w = _normalize(w, prior_norm)
    return dict(zip(feats, w))


def rolling_signal_weights(
    panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    prior_weights: dict[str, float],
    ic_horizon: int = 14,
    refit_freq: int = 21,
    shrinkage_lambda: float = 0.3,
    ridge_alpha: float = 1.0,
    min_obs: int = 200,
) -> pd.DataFrame:
    """Time-varying feature weights, expanding window refit every ``refit_freq`` days.

    Returns a DataFrame (index = panel dates, columns = feature names). Weights are
    forward-filled between refits; the pre-min_obs period uses the prior. Causal by
    construction (each refit calls ``learn_signal_weights_at`` with that cutoff).
    """
    feats = list(prior_weights.keys())
    ref = next(iter(panels.values()))
    dates = ref.index
    W = pd.DataFrame(np.nan, index=dates, columns=feats)

    for i in range(0, len(dates), refit_freq):
        cutoff = dates[i]
        w = learn_signal_weights_at(
            panels, returns_panel, prior_weights, cutoff,
            ic_horizon=ic_horizon, shrinkage_lambda=shrinkage_lambda,
            ridge_alpha=ridge_alpha, min_obs=min_obs,
        )
        W.iloc[i] = [w[f] for f in feats]
    return W.ffill().bfill()


def _composite_with_row_weights(panels: dict[str, pd.DataFrame], W: pd.DataFrame) -> pd.DataFrame:
    """NaN-aware composite where each DATE uses that date's weight row (from W)."""
    feats = list(W.columns)
    ref = next(iter(panels.values()))
    num = pd.DataFrame(0.0, index=ref.index, columns=ref.columns)
    den = pd.DataFrame(0.0, index=ref.index, columns=ref.columns)
    for f in feats:
        a = panels[f].reindex(index=ref.index, columns=ref.columns)
        wf = W[f].reindex(ref.index)
        valid = a.notna()
        num = num.add(a.fillna(0.0).mul(wf, axis=0))
        den = den.add(valid.astype(float).mul(wf, axis=0))
    out = num / den.clip(lower=1e-12)
    out[den == 0] = np.nan
    return out


def _pooled_ic(composite: pd.DataFrame, returns_panel: pd.DataFrame,
               ic_horizon: int, oos_mask: pd.Series) -> tuple[float, int]:
    fwd = returns_panel.rolling(ic_horizon).sum().shift(-ic_horizon)
    fwd = fwd.reindex(index=composite.index, columns=composite.columns)
    s = composite[oos_mask].stack()
    y = fwd[oos_mask].stack()
    df = pd.DataFrame({"s": s, "y": y}).dropna()
    if len(df) < 30:
        return float("nan"), len(df)
    rho, _ = spearmanr(df["s"], df["y"])
    return float(rho), len(df)


def evaluate_learned_weights(
    panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    prior_weights: dict[str, float],
    ic_horizon: int = 14,
    refit_freq: int = 21,
    shrinkage_lambda: float = 0.3,
    ridge_alpha: float = 1.0,
    min_obs: int = 200,
) -> dict:
    """Compare OOS pooled rank-IC of the learned-weight vs prior-weight composite.

    OOS = dates after the learner departs from the burn-in prior. Both composites
    are scored on the same OOS dates.
    """
    W = rolling_signal_weights(panels, returns_panel, prior_weights, ic_horizon=ic_horizon,
                               refit_freq=refit_freq, shrinkage_lambda=shrinkage_lambda,
                               ridge_alpha=ridge_alpha, min_obs=min_obs)
    feats = list(prior_weights.keys())
    prior_vec = np.array([prior_weights[f] for f in feats], dtype=float)
    prior_norm = prior_vec / prior_vec.sum()
    Wp = pd.DataFrame(np.tile(prior_norm, (len(W), 1)), index=W.index, columns=feats)

    learned_comp = _composite_with_row_weights(panels, W)
    prior_comp = _composite_with_row_weights(panels, Wp)

    departed = (W.sub(prior_norm, axis=1).abs().sum(axis=1) > 1e-6)
    oos_mask = departed

    l_ic, n = _pooled_ic(learned_comp, returns_panel, ic_horizon, oos_mask)
    p_ic, _ = _pooled_ic(prior_comp, returns_panel, ic_horizon, oos_mask)
    return {"learned_oos_ic": l_ic, "prior_oos_ic": p_ic, "n_obs": n}
