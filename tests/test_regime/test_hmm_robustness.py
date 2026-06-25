import numpy as np
import pandas as pd
import pytest
from src.regime.hmm import RegimeHMM, regime_scorecard


def test_regimehmm_stores_prior_params():
    m = RegimeHMM(
        covars_prior=0.5, covars_weight=2.0,
        means_prior=0.0, means_weight=1e-3,
        sticky_kappa=10.0,
    )
    assert m.covars_prior == 0.5
    assert m.covars_weight == 2.0
    assert m.means_prior == 0.0
    assert m.means_weight == 1e-3
    assert m.sticky_kappa == 10.0


def test_regimehmm_prior_defaults_are_robust():
    # Defaults must be MAP-on (non-trivial regularization), not MLE.
    m = RegimeHMM()
    assert m.covars_prior > 0.0
    assert m.covars_weight >= 1.0
    assert m.sticky_kappa > 0.0


def test_sticky_transmat_prior_shape_and_diagonal():
    m = RegimeHMM(n_states=3, sticky_kappa=10.0)
    prior = m._sticky_transmat_prior()
    assert prior.shape == (3, 3)
    # Off-diagonal pseudo-counts are 1.0; diagonal is 1 + kappa.
    assert np.allclose(np.diag(prior), 1.0 + 10.0)
    off = prior[~np.eye(3, dtype=bool)]
    assert np.allclose(off, 1.0)


def test_sticky_kappa_zero_is_uniform_prior():
    m = RegimeHMM(n_states=3, sticky_kappa=0.0)
    prior = m._sticky_transmat_prior()
    assert np.allclose(prior, 1.0)  # uniform Dirichlet == hmmlearn default


def _degenerate_dataset(seed=0):
    """3 'regimes' where regime 2 is near-constant -> MLE wants ~0 covariance."""
    rng = np.random.default_rng(seed)
    a = rng.normal(0.0, 1.0, size=(200, 5))
    b = rng.normal(3.0, 1.0, size=(200, 5))
    c = rng.normal(-3.0, 1e-4, size=(15, 5))   # rare + near-constant
    X = np.vstack([a, b, c])
    return X


def test_priors_prevent_singular_covariance():
    m = RegimeHMM(n_states=3, n_restarts=5, covars_prior=0.5, covars_weight=2.0)
    X = m._standardize(_degenerate_dataset())
    model = m._fit_single(X, feature_names=None)
    assert model is not None
    diag = np.array([np.diag(model.covars_[i]) for i in range(model.n_components)])
    # No emission variance collapses toward zero under the prior.
    assert diag.min() > 1e-3, f"covariance collapsed: min diag {diag.min()}"


def _two_regime_sequence(seed=1):
    """Two well-separated regimes in long contiguous blocks (should rarely flip)."""
    rng = np.random.default_rng(seed)
    blocks = []
    for _ in range(6):
        blocks.append(rng.normal(0.0, 1.5, size=(60, 5)))
        blocks.append(rng.normal(4.0, 1.5, size=(60, 5)))
    return np.vstack(blocks)


def _flip_count(model, X):
    s = model.predict(X)
    return int(np.sum(s[1:] != s[:-1]))


def test_stickiness_reduces_flips():
    X = RegimeHMM._standardize(_two_regime_sequence())
    loose = RegimeHMM(n_states=3, n_restarts=8, sticky_kappa=0.0)._fit_single(X, None)
    sticky = RegimeHMM(n_states=3, n_restarts=8, sticky_kappa=25.0)._fit_single(X, None)
    assert loose is not None and sticky is not None
    assert _flip_count(sticky, X) <= _flip_count(loose, X)


def test_regime_scorecard_metrics():
    # states with a known flip count and occupancy
    idx = pd.date_range("2022-01-01", periods=10, freq="D").astype(str)
    states = pd.Series([0, 0, 0, 1, 1, 2, 2, 2, 0, 0], index=idx, dtype="Int64")
    card = regime_scorecard(states, n_states=3, crisis_windows=[("2022-01-06", "2022-01-08")])
    assert card["flip_count"] == 3            # 0->1, 1->2, 2->0
    assert card["flip_rate"] == 3 / 9
    assert card["min_occupancy"] == pytest.approx(2 / 10)  # state 1 appears twice
    # stress (state 2) is present in the crisis window -> aligned
    assert card["crisis_alignment"]["2022-01-06:2022-01-08"] is True


@pytest.mark.slow
def test_daily_hmm_is_not_degenerate(caplog):
    """Guard: the production DAILY-path HMM is healthy (not degenerate).

    Exercises the exact settings used in pipeline_v4._run_daily_mode —
    ``RegimeHMM(n_restarts=20, n_restarts_subsequent=8)`` — NOT the class
    defaults. Encodes the 2026-06 HMM-health finding so the audit's "33
    degenerate refits" claim (which was the throttled legacy weekly path) cannot
    silently return. Canonical reproduction: scripts/diagnostic_hmm_health.py.

    Thresholds are deliberately tolerance-based, not ``== 0``: the HMM is
    stochastic and the real daily run legitimately retains a stale model on ~2
    of ~91 refits. The health criterion is "staleness negligible + no state
    collapse", not "exactly zero".
    """
    import logging
    from src.config import DB_PATH, DEFAULT_SYMBOLS
    from src.data.store import DataStore
    from src.data.features import FeatureStore
    from src.regime.hmm import build_hmm_features, RegimeHMM, regime_scorecard

    store = DataStore(DB_PATH)
    fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start="2019-11-01", end="2026-06-13")
    feats = build_hmm_features(fs)
    hmm = RegimeHMM(n_restarts=20, n_restarts_subsequent=8)  # production daily settings
    n_refits = len(range(hmm.window_days, len(feats), hmm.refit_freq))
    with caplog.at_level(logging.WARNING, logger="src.regime.hmm"):
        states, post, _trans = hmm.fit_predict(feats)
    store.close()

    stale = sum("sanity FAIL" in r.message for r in caplog.records)
    assert stale / max(n_refits, 1) < 0.15, (
        f"{stale}/{n_refits} stale refits = {stale / max(n_refits, 1):.1%} "
        "(> 15% would indicate real degeneracy)"
    )

    card = regime_scorecard(
        states, crisis_windows=[("2022-05-09", "2022-05-20"),   # LUNA
                                ("2022-11-08", "2022-11-21")],  # FTX
    )
    assert card["min_occupancy"] > 0.05, "a regime state collapsed (occupancy < 5%)"
    assert post.dropna().max(axis=1).mean() > 0.5, "posterior is near-uninformative"
    assert any(card["crisis_alignment"].values()), "stress never lit up in a known crisis"
