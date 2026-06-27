"""Per-fold PCA in RegimeHMM: runs, outputs 3 regimes, and stays causal."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.regime.hmm import RegimeHMM


def _panel(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="D").strftime("%Y-%m-%d").tolist()
    return pd.DataFrame(
        rng.standard_normal((n, 7)), index=dates, columns=[f"f{i}" for i in range(7)]
    )


def test_pca_hmm_runs_and_outputs_3_regimes():
    """pca_components reduces 7 emissions -> k PCs; still a 3-state regime posterior."""
    X = _panel(560, 0)
    hmm = RegimeHMM(n_restarts=2, n_restarts_subsequent=1, n_iter=30, pca_components=3)
    states, post, _ = hmm.fit_predict(X)
    assert post.shape[1] == 3              # 3 regime posteriors regardless of k PCs
    assert post.dropna().shape[0] > 0
    assert states.dropna().nunique() >= 1


def test_pca_fit_is_train_only_first_window_identical():
    """The per-fold PCA fits on the train window ONLY, so the first prediction window
    (whose block is NOT extended by appending future data) is bit-identical with vs
    without future rows.

    NB: *later* windows legitimately differ when future data is appended — not because
    of any PCA leak, but because the HMM's forward-backward `predict_proba` smooths each
    date over the whole (now-longer) prediction block. That block-smoothing is
    pre-existing RegimeHMM behavior, independent of PCA (a non-PCA HMM behaves the same).
    Restricting to the first, non-extended window isolates the PCA-causality claim.
    """
    X = _panel(560, 1)
    cfg = dict(n_restarts=2, n_restarts_subsequent=1, n_iter=30, pca_components=3)
    _, post_a, _ = RegimeHMM(**cfg).fit_predict(X)

    future = pd.DataFrame(
        np.random.default_rng(2).standard_normal((42, 7)),
        index=pd.date_range("2021-07-15", periods=42, freq="D").strftime("%Y-%m-%d").tolist(),
        columns=X.columns,
    )
    X2 = pd.concat([X, future])
    _, post_b, _ = RegimeHMM(**cfg).fit_predict(X2)

    # First 18 predicted dates fall inside the first refit's window [504:525), whose
    # prediction block is identical in X and X2 -> bit-identical iff PCA is train-only.
    first = list(post_a.dropna().index[:18])
    assert len(first) == 18
    assert np.allclose(
        post_a.loc[first].values, post_b.loc[first].values, atol=1e-12
    )
