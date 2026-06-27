"""Linear model menu for Phase-1 per-book ML.

A bake-off of linear estimators that ``selection.select_model`` competes head-to-head
per fold (highest OOS rank IC, turnover tiebreak):

elastic_net: ElasticNetCV — L1+L2 with internal CV over the l1_ratio/alpha grid,
    correct for the pool's deliberately near-collinear families.
ridge:       RidgeCV — pure L2. Never zeros all coefficients, so unlike L1-capable
    models it cannot collapse to a constant cross-sectional score (it always yields a
    computable IC) — a useful floor candidate when the signal is weak.
lasso:       LassoCV — pure L1 (sparse selection).
pls:         PLSRegression — supervised dimensionality reduction + regression;
    components chosen to covary with the target (does not project the signal away
    like PCA).

All are deterministic (fixed/efficient CV, no randomness) and expose the sklearn
fit/predict interface. GBT is intentionally absent — it is Phase 3 only.
"""
from __future__ import annotations

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV

MODEL_NAMES = ("elastic_net", "ridge", "lasso", "pls")


class _PLSWrapper:
    """PLSRegression with a 1-D predict() (sklearn returns (n, 1))."""

    def __init__(self, n_components: int = 2) -> None:
        # scale=False: the MLBookPipeline standardizes X upstream (StandardScaler);
        # PLS is scale-sensitive, so the caller must standardize X before fitting.
        self._pls = PLSRegression(n_components=n_components, scale=False)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_PLSWrapper":
        self._pls.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._pls.predict(X).ravel()


def make_model(name: str):
    """Return a fresh sklearn-compatible regressor for *name*.

    Parameters
    ----------
    name:
        One of MODEL_NAMES. Raises ValueError for any other string so callers
        get an explicit error rather than a silent no-op.
    """
    if name == "elastic_net":
        # Deterministic: no random_state needed (coordinate descent on a fixed
        # cv grid). l1_ratio grid spans ridge-like (.1) to lasso-like (.9).
        # cv=3 uses sklearn KFold for the alpha/l1_ratio search. This is HP
        # selection WITHIN a training window only — it never touches post-train
        # (OOS) data, so the nested walk-forward headline metric stays causal.
        # KFold does not respect temporal order across the grouped (date, asset)
        # rows; the rigorous fix is a group-aware temporal CV (TimeSeriesSplit with
        # groups=dates), which ElasticNetCV cannot express. Deferred (Phase 2);
        # impact is small (HP selection only). See plan Task 5 review.
        return ElasticNetCV(
            l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95],
            alphas=50,
            cv=3,
            max_iter=5000,
            fit_intercept=True,
        )
    if name == "ridge":
        # Pure L2. RidgeCV uses efficient leave-one-out generalized CV (cv=None);
        # deterministic. L2 never zeros all coefficients, so this candidate cannot
        # produce a cross-sectionally constant (nan-IC) score.
        return RidgeCV(alphas=np.logspace(-3, 2, 30))
    if name == "lasso":
        # Pure L1 sparse selection. Cyclic coordinate descent is deterministic.
        return LassoCV(alphas=50, cv=3, max_iter=5000)
    if name == "pls":
        return _PLSWrapper(n_components=2)
    raise ValueError(f"unknown model: {name!r}")
