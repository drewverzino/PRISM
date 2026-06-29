"""E11 — fixed a-priori REGIME blend of books + ML (lean ML in trend, books in stress).

Distinct from E6 (which LEARNED the weight from past in-regime Sharpe and was null) and E10
(which gated ML toward CASH). Here a FIXED, theory-set schedule routes the blend weight by the
HMM regime posterior — ML favored in Trending, books favored in Stress — reallocating ML->BOOKS
(not ->cash), which should beat going to cash since books earn positive in bear. Mirrors PRISM's
own locked regime-scalar-matrix philosophy. Weight is causal (posterior as-of-t, lagged 1d).

Compares vs fixed 50/50, fixed inv-vol, and a SHUFFLED-posterior placebo. Honest bar: the regime
blend must beat the fixed inv-vol blend AND the placebo, in both regimes, fold-consistently.
(Reallocation is between two already-running sleeves — low turnover vs re-trading positions — so
return-stream blending is a reasonable approximation; gross sleeve cost is already in each stream.)

Usage: uv run python scripts/exp_regime_blend.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.portfolio.idle_cash import add_idle_cash  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline  # noqa: E402
from src.signals.ml.daily_harness.cv import purged_walk_forward_folds  # noqa: E402
from src.signals.ml.daily_harness.dataset import build_pooled_dataset  # noqa: E402
from src.signals.ml.daily_harness.dynamic_blend import apply_blend, inv_vol_weight, static_weight  # noqa: E402
from src.signals.ml.daily_harness.metrics import bootstrap_sharpe_ci, sharpe  # noqa: E402
from src.signals.ml.daily_harness.nested_wf import nested_wf_oos  # noqa: E402
from src.signals.ml.daily_harness.pipeline_eval import predictions_to_forecast  # noqa: E402
from src.signals.ml.daily_harness.regime_features import augment_with_regime, regime_posterior_panel  # noqa: E402
from src.signals.ml.feature_pool.library import build_combined_feature_library  # noqa: E402

EVAL_KW = dict(sizer="cvx", cost_model="empirical", cost_nav=25_000, participation_cap=0.10)
SPANS = [1, 5, 10, 21, 42]
K_GRID = (50, 150, None)
# fixed a-priori ML-weight schedule by regime (ML = momentum sleeve: favored in trend, cut in stress)
W_TREND, W_CHOP, W_STRESS = 0.75, 0.50, 0.25
_REG = ["p_trending", "p_choppy", "p_stress"]


def main() -> None:
    fs = FeatureStore(DataStore(str(DB_PATH)), DEFAULT_SYMBOLS, "2020-09-01", "2026-06-26")
    rp = fs.log_returns_panel(1)
    vp = fs.parkinson_vol_panel(21)
    post = regime_posterior_panel(fs, DEFAULT_SYMBOLS)
    base = build_combined_feature_library(fs)
    lib = augment_with_regime(base, post, DEFAULT_SYMBOLS, interactions=True)
    X, y = build_pooled_dataset(lib, rp, h=1, target="vol_scaled", vol_panel=vp)
    oos, _ = nested_wf_oos(X, y, rp, model="linear", spans=SPANS, n_outer=5, k_grid=K_GRID)
    F = predictions_to_forecast(oos)
    oos_start = F.index.min()

    def econ(ov):
        r = run_v4_pipeline(fs, DEFAULT_SYMBOLS, enable_daily_mode=True, net_forecast_override=ov, **EVAL_KW)
        e = add_idle_cash(r.daily_returns, r.daily_weights, rf_series=fs.risk_free_rate())
        e.index = pd.to_datetime(e.index)
        return e[e.index >= pd.Timestamp(oos_start)]

    r_ml, r_books = econ(F), econ(None)
    idx = r_ml.index.intersection(r_books.index)
    r_ml, r_books = r_ml.reindex(idx), r_books.reindex(idx)

    # causal regime posterior aligned to idx (lag 1d)
    pp = post.copy(); pp.index = pd.to_datetime(pp.index).normalize()
    P = pp[_REG].reindex(pd.to_datetime(idx).normalize()).ffill()
    P.index = idx
    sched = np.array([W_TREND, W_CHOP, W_STRESS])
    w_regime = pd.Series((P.to_numpy() * sched).sum(axis=1), index=idx).shift(1).fillna(0.5).clip(0, 1)

    # placebo: shuffle the posterior rows in time, recompute weight
    rng = np.random.default_rng(0)
    Pp = P.to_numpy().copy(); rng.shuffle(Pp)
    w_placebo = pd.Series((Pp * sched).sum(axis=1), index=idx).shift(1).fillna(0.5).clip(0, 1)

    # BTC up/down split + folds
    bt = rp["BTC"].copy(); bt.index = pd.to_datetime(bt.index).normalize()
    trend = bt.rolling(50).sum()
    up = pd.Series((trend.reindex(pd.to_datetime(idx).normalize()) > 0).to_numpy(), index=idx)
    folds = purged_walk_forward_folds(sorted({d for d, _ in X.index}), n_folds=5, embargo_days=2)

    def fpos(r):
        return sum(1 for _, t in folds
                   if (len(s := r.reindex(idx[(idx >= pd.Timestamp(min(t))) & (idx <= pd.Timestamp(max(t)))]).dropna())
                       and sharpe(s) > 0))

    schemes = {
        "fixed 50/50": static_weight(0.5, idx),
        "fixed inv-vol": inv_vol_weight(r_ml, r_books, 63),
        "REGIME blend (a-priori)": w_regime,
        "PLACEBO regime-shuffle": w_placebo,
    }
    print(f"\n## E11 fixed a-priori regime blend @ $25K ({len(idx)} OOS days from {pd.Timestamp(oos_start).date()})")
    print(f"schedule w_ML = trend {W_TREND} / chop {W_CHOP} / stress {W_STRESS}")
    print(f"books {sharpe(r_books):.3f} (up {sharpe(r_books[up]):.3f}/dn {sharpe(r_books[~up]):.3f}, {fpos(r_books)}/5); "
          f"ML {sharpe(r_ml):.3f} (up {sharpe(r_ml[up]):.3f}/dn {sharpe(r_ml[~up]):.3f})\n")
    print(f"{'blend scheme':<26}{'Sharpe':>8}{'up':>8}{'dn':>8}{'folds+':>8}{'meanW_ml':>10}   95% CI")
    for n, w in schemes.items():
        bl = apply_blend(r_ml, r_books, w).reindex(idx)
        print(f"{n:<26}{sharpe(bl):>8.3f}{sharpe(bl[up]):>8.3f}{sharpe(bl[~up]):>8.3f}{fpos(bl):>8d}"
              f"{float(w.reindex(idx).mean()):>10.3f}   {bootstrap_sharpe_ci(bl)}")


if __name__ == "__main__":
    main()
