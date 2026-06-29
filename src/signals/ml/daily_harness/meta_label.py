"""Meta-labeling (López de Prado, *Advances in Financial ML* Ch. 3 & 10).

The PRIMARY model (the IC-filtered regime forecast) sets the *side* of each
cross-sectional bet (sign of the per-date demeaned forecast). A SECONDARY
("meta") binary model predicts ``P(the primary's side is correct)`` from
confidence/regime/vol/dispersion features, and we **bet-size** each position by
that probability — down-weighting (or dropping) low-confidence bets. Meta-labeling
cannot raise the gross IC ceiling; it improves *precision / risk-adjusted return*
by acting only where the primary is reliable.

Causality: everything is computed on a primary OOS panel that is already causal
(per-fold nested WF), and the meta model itself is fit with a purged walk-forward
over the meta dataset (train on past primary-OOS rows, predict future). The meta
layer therefore needs its own train burn-in, so the meta-sized OOS window starts
later than the primary OOS window — compare primary vs sized on the SAME window.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.signals.ml.daily_harness.cv import purged_walk_forward_folds
from src.signals.ml.target import demeaned_forward_return

_REGIMES = ["p_trending", "p_choppy", "p_stress"]


def _to_ts_index(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a DatetimeIndex (posterior is stored str-indexed)."""
    out = df.copy()
    out.index = pd.to_datetime(out.index)
    return out


def make_meta_labels(
    forecast_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    h: int = 1,
) -> pd.Series:
    """Binary meta-label: was the primary's cross-sectional side correct?

    label[t, asset] = 1 if sign(forecast) == sign(demeaned forward h-day return),
    else 0. Rows where the forecast is exactly 0 (no side), or where forecast/forward
    is NaN, are dropped. Returns a (date, asset) MultiIndex int Series.
    """
    fwd = demeaned_forward_return(returns_panel, h)
    f = forecast_panel.reindex_like(fwd)
    side = np.sign(f)
    correct = (side == np.sign(fwd)).astype(float)
    # invalidate no-side / missing rows
    correct = correct.where((side != 0) & f.notna() & fwd.notna())
    out = correct.stack().dropna()  # pandas-3 stack keeps NaN; drop invalid (no-side/missing)
    out.index = out.index.set_names(["date", "asset"])
    return out.astype(int)


def build_meta_features(
    forecast_panel: pd.DataFrame,
    posterior: pd.DataFrame,
    vol_panel: pd.DataFrame,
) -> pd.DataFrame:
    """Causal meta-feature matrix, (date, asset) MultiIndex.

    Columns: ``conf`` (|forecast| — the primary's per-bet confidence), ``fc`` (signed
    forecast), ``conf_rank`` (within-date rank of |forecast| in [0,1]), ``disp``
    (per-date cross-sectional std of the forecast, broadcast), ``vol`` (Parkinson vol
    as-of-t), and the three regime posteriors (broadcast across assets). All inputs are
    as-of-t, so no lookahead is introduced.
    """
    f = forecast_panel
    conf = f.abs()
    disp = f.std(axis=1)
    conf_rank = conf.rank(axis=1, pct=True)
    post = _to_ts_index(posterior).reindex(f.index).ffill()
    vol = vol_panel.reindex_like(f)

    cols: dict[str, pd.Series] = {
        "conf": conf.stack(),
        "fc": f.stack(),
        "conf_rank": conf_rank.stack(),
        "vol": vol.stack(),
    }
    feat = pd.DataFrame(cols)
    feat.index = feat.index.set_names(["date", "asset"])
    # broadcast per-date scalars onto (date, asset) rows
    dates = feat.index.get_level_values("date")
    feat["disp"] = disp.reindex(dates).to_numpy()
    for r in _REGIMES:
        feat[r] = post[r].reindex(dates).to_numpy() if r in post.columns else np.nan
    return feat


def bet_size(p: np.ndarray | pd.Series, mode: str = "dprado") -> np.ndarray:
    """Map P(side correct) -> position-size multiplier in [0, 1].

    - ``dprado``: de Prado Ch. 10 sizing from probability — ``z = (p-0.5)/sqrt(p(1-p))``,
      ``size = 2*Phi(z) - 1``, clipped to [0, 1] (p<=0.5 -> 0: don't act, per meta-labeling
      semantics where the secondary model only decides act/size, never flips the side).
    - ``linear``: ``max(0, 2p-1)`` (same shape, simpler).
    - ``prob``: ``p`` (raw confidence weighting; always positive).
    """
    p = np.asarray(p, dtype=float)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    if mode == "prob":
        return p
    if mode == "linear":
        return np.clip(2.0 * p - 1.0, 0.0, 1.0)
    if mode == "dprado":
        z = (p - 0.5) / np.sqrt(p * (1.0 - p))
        return np.clip(2.0 * norm.cdf(z) - 1.0, 0.0, 1.0)
    raise ValueError(f"unknown bet-size mode {mode!r}; expected 'dprado', 'linear', or 'prob'")


def apply_meta_sizing(
    forecast_panel: pd.DataFrame,
    p_series: pd.Series,
    mode: str = "dprado",
) -> pd.DataFrame:
    """Scale each forecast by its meta bet-size; rows without a meta probability keep
    the original forecast (so the pre-meta-OOS region is identical to the primary,
    making primary-vs-sized comparable on the meta window). Side (sign) is preserved.
    """
    sized = forecast_panel.copy()
    if p_series.empty:
        return sized
    size = pd.Series(bet_size(p_series.to_numpy(), mode), index=p_series.index)
    size_panel = size.unstack("asset").reindex(index=sized.index, columns=sized.columns)
    mask = size_panel.notna()
    sized = sized.where(~mask, forecast_panel * size_panel)
    return sized


def _fit_meta(model: str, Xtr: pd.DataFrame, ytr: pd.Series, Xte: pd.DataFrame) -> np.ndarray:
    """Fit a binary meta-classifier on train, return P(class=1) on test."""
    if model == "logit":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        est = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
        est.fit(Xtr.fillna(0.0).to_numpy(), ytr.to_numpy())
        return est.predict_proba(Xte.fillna(0.0).to_numpy())[:, 1]
    if model == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        est = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
        )
        est.fit(Xtr.to_numpy(), ytr.to_numpy())  # NaN handled natively
        return est.predict_proba(Xte.to_numpy())[:, 1]
    raise ValueError(f"unknown meta model {model!r}; expected 'logit' or 'hgb'")


def meta_oos(
    meta_X: pd.DataFrame,
    meta_y: pd.Series,
    *,
    model: str = "logit",
    n_folds: int = 4,
    embargo_days: int = 2,
    h: int = 1,
    shuffle: bool = False,
    seed: int = 0,
) -> tuple[pd.Series, list[float]]:
    """Purged walk-forward OOS meta probabilities P(side correct), per (date, asset).

    For each fold: fit the meta classifier on the train rows and predict P(class=1) on
    the test rows. ``shuffle=True`` permutes the TRAIN labels (placebo — destroys any
    real meta signal while preserving class balance, so a placebo that still "helps"
    flags an artifact). Returns (probability Series over OOS rows, per-fold test AUC list).

    ``embargo_days`` MUST be >= the label horizon ``h`` used in ``make_meta_labels``: the
    label at a train date reads returns out to t+h, so the purge must drop at least h days
    before the test boundary or the meta model would train on labels that peek into the
    test fold (the C-1 leak class). Asserted below.
    """
    from sklearn.metrics import roc_auc_score

    if embargo_days < h:
        raise ValueError(
            f"embargo_days ({embargo_days}) must be >= label horizon h ({h}) to avoid "
            "meta-label leakage across the fold boundary"
        )
    X = meta_X.reindex(meta_y.index)
    dates = sorted({d for d, _ in X.index})
    folds = purged_walk_forward_folds(dates, n_folds=n_folds, embargo_days=embargo_days)
    rng = np.random.default_rng(seed)
    preds: list[pd.Series] = []
    aucs: list[float] = []
    for train_dates, test_dates in folds:
        tr = X.index.get_level_values("date").isin(train_dates)
        te = X.index.get_level_values("date").isin(test_dates)
        if tr.sum() == 0 or te.sum() == 0:
            continue
        ytr = meta_y[tr]
        if ytr.nunique() < 2:  # single-class train -> uninformative
            continue
        if shuffle:
            ytr = pd.Series(rng.permutation(ytr.to_numpy()), index=ytr.index)
        p = _fit_meta(model, X[tr], ytr, X[te])
        ps = pd.Series(p, index=X[te].index)
        preds.append(ps)
        yte = meta_y[te]
        aucs.append(float(roc_auc_score(yte.to_numpy(), p)) if yte.nunique() == 2 else float("nan"))
    if not preds:
        return pd.Series(dtype=float), aucs
    return pd.concat(preds).sort_index(), aucs
