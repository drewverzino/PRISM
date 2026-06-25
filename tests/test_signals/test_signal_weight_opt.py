import numpy as np
import pandas as pd
import pytest
from src.signals.signal_weight_opt import learn_signal_weights_at, evaluate_learned_weights


def _toy(n_dates=400, n_assets=6, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-01", periods=n_dates, freq="D")
    cols = [f"A{i}" for i in range(n_assets)]
    good = pd.DataFrame(rng.normal(size=(n_dates, n_assets)), index=dates, columns=cols)
    noise = pd.DataFrame(rng.normal(size=(n_dates, n_assets)), index=dates, columns=cols)
    # The return realized at t is driven by good_{t-1}; equivalently good_t predicts
    # the return realized at t+1 = the forward return over (t, t+1]. This is causal.
    eps = pd.DataFrame(rng.normal(scale=1.0, size=(n_dates, n_assets)), index=dates, columns=cols)
    returns = (0.5 * good).shift(1) + eps
    panels = {"good": good, "noise": noise}
    prior = {"good": 1.0, "noise": 1.0}
    return panels, returns, prior, dates


def test_learner_upweights_predictive_signal():
    panels, returns, prior, dates = _toy()
    w = learn_signal_weights_at(panels, returns, prior, cutoff=dates[-1],
                                ic_horizon=1, shrinkage_lambda=0.0, ridge_alpha=1.0)
    assert set(w) == {"good", "noise"}
    assert abs(sum(w.values()) - 1.0) < 1e-9
    assert w["good"] > w["noise"]
    assert all(v >= 0 for v in w.values())


def test_learner_burn_in_returns_prior():
    panels, returns, prior, dates = _toy(n_dates=20)
    w = learn_signal_weights_at(panels, returns, prior, cutoff=dates[5],
                                ic_horizon=1, min_obs=500)
    assert w["good"] == pytest.approx(0.5)
    assert w["noise"] == pytest.approx(0.5)


from src.signals.signal_weight_opt import rolling_signal_weights


def test_rolling_weights_shape_and_causality():
    panels, returns, prior, dates = _toy(n_dates=400)
    W = rolling_signal_weights(panels, returns, prior, ic_horizon=1, refit_freq=30,
                               shrinkage_lambda=0.0, min_obs=100)
    assert list(W.columns) == ["good", "noise"]
    assert W.index.equals(dates)
    assert np.allclose(W.sum(axis=1).dropna(), 1.0)
    assert W.iloc[0]["good"] == pytest.approx(0.5)        # burn-in prior
    assert W.iloc[-1]["good"] > W.iloc[-1]["noise"]        # learner tilts to predictive signal


def test_shrinkage_endpoints():
    panels, returns, prior, dates = _toy()
    w_prior = learn_signal_weights_at(panels, returns, prior, cutoff=dates[-1],
                                      ic_horizon=1, shrinkage_lambda=1.0)
    assert w_prior["good"] == pytest.approx(0.5) and w_prior["noise"] == pytest.approx(0.5)
    w_pure = learn_signal_weights_at(panels, returns, prior, cutoff=dates[-1],
                                     ic_horizon=1, shrinkage_lambda=0.0)
    w_half = learn_signal_weights_at(panels, returns, prior, cutoff=dates[-1],
                                     ic_horizon=1, shrinkage_lambda=0.5)
    assert w_pure["good"] >= w_half["good"] >= 0.5


def test_evaluate_returns_both_ics_and_learned_wins_on_toy():
    panels, returns, prior, dates = _toy(n_dates=500)
    out = evaluate_learned_weights(panels, returns, prior, ic_horizon=1,
                                   refit_freq=30, shrinkage_lambda=0.0, min_obs=100)
    assert set(out) >= {"prior_oos_ic", "learned_oos_ic", "n_obs"}
    assert np.isfinite(out["prior_oos_ic"]) and np.isfinite(out["learned_oos_ic"])
    assert out["learned_oos_ic"] >= out["prior_oos_ic"] - 1e-3


@pytest.mark.slow
def test_tf_book_learned_vs_prior_oos():
    from src.config import DB_PATH, DEFAULT_SYMBOLS
    from src.data.store import DataStore
    from src.data.features import FeatureStore
    from src.signals.books.tf import TFBook, TF_PRIOR_WEIGHTS
    from src.signals.signal_weight_opt import evaluate_learned_weights

    store = DataStore(DB_PATH)
    fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start="2019-11-01", end="2026-06-13")
    panels = TFBook().compute_panels(fs)
    returns_panel = fs.log_returns_panel(horizon=1)

    # Restrict to features with positive prior weight AND >=20% non-null coverage.
    # On this Mac (fresh re-backfill, options data and macro feeds unavailable),
    # gex, options_call_put_volume, copper_gold, and credit_spread are all or nearly
    # all NaN. Including them causes learn_signal_weights_at to drop all rows in the
    # panel stack (dropna on the wide DataFrame requires every column to be non-null).
    # Filtering to covered features gives the learner valid training signal.
    MIN_COVERAGE = 0.20
    covered_panels = {
        fname: panel
        for fname, panel in panels.items()
        if TF_PRIOR_WEIGHTS.get(fname, 0.0) > 0.0
        and panel.notna().mean().mean() >= MIN_COVERAGE
    }
    covered_prior = {f: TF_PRIOR_WEIGHTS[f] for f in covered_panels}

    out = evaluate_learned_weights(covered_panels, returns_panel, covered_prior,
                                   ic_horizon=14, refit_freq=21, shrinkage_lambda=0.3, min_obs=200)
    store.close()
    print(f"\nTF OOS IC -- prior {out['prior_oos_ic']:.4f} | learned {out['learned_oos_ic']:.4f} (n={out['n_obs']})")
    print(f"  features used: {list(covered_panels.keys())}")
    print(f"  verdict: {'learned BEATS prior' if out['learned_oos_ic'] > out['prior_oos_ic'] else 'prior BEATS or TIES learned'}")
    assert np.isfinite(out["prior_oos_ic"]) and np.isfinite(out["learned_oos_ic"])
