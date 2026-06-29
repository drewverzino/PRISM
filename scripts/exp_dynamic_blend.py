"""Overnight E6 — dynamic (time-varying, causal) books+ML blend weighting.

The deployable form is a books + orthogonal-ML blend. Static 50/50 and inverse-vol are
the baselines (E1/E2). This asks whether a *causal* time-varying weight — leaning toward
whichever sleeve is currently more reliable, or regime-conditional — beats the fixed blend
OOS. Placebos (shuffled-regime and random weight) MUST NOT beat the fixed blend; if a
dynamic scheme only matches the placebo, the apparent edge is overfit, not signal.

Computes the two sleeves (books, primary IC-filtered ridge) once, then evaluates blend
schemes on the common OOS window. Light after the two pipeline runs.

Usage: uv run python scripts/exp_dynamic_blend.py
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
from src.signals.ml.daily_harness.dataset import build_pooled_dataset  # noqa: E402
from src.signals.ml.daily_harness.dynamic_blend import (  # noqa: E402
    apply_blend,
    inv_vol_weight,
    regime_conditional_weight,
    rolling_sharpe_weight,
    static_weight,
)
from src.signals.ml.daily_harness.metrics import bootstrap_sharpe_ci, sharpe  # noqa: E402
from src.signals.ml.daily_harness.nested_wf import nested_wf_oos  # noqa: E402
from src.signals.ml.daily_harness.pipeline_eval import predictions_to_forecast  # noqa: E402
from src.signals.ml.daily_harness.regime_features import augment_with_regime, regime_posterior_panel  # noqa: E402
from src.signals.ml.feature_pool.library import build_combined_feature_library  # noqa: E402

EVAL_KW = dict(sizer="cvx", cost_model="empirical", cost_nav=25_000, participation_cap=0.10)
SPANS = [1, 5, 10, 21, 42]
K_GRID = (50, 150, None)
_REGIMES = ["p_trending", "p_choppy", "p_stress"]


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

    r_ml = econ(F)       # sleeve A
    r_books = econ(None)  # sleeve B
    idx = r_ml.index.intersection(r_books.index)
    r_ml, r_books = r_ml.reindex(idx), r_books.reindex(idx)

    # causal dominant-regime label aligned to the blend index
    pp = post.copy()
    pp.index = pd.to_datetime(pp.index)
    dom = pp[_REGIMES].reindex(idx).ffill().idxmax(axis=1).fillna("p_choppy")

    rng = np.random.default_rng(0)
    dom_shuf = pd.Series(rng.permutation(dom.to_numpy()), index=dom.index)
    w_rand = pd.Series(rng.random(len(idx)), index=idx).shift(1).fillna(0.5)

    schemes = {
        "static 50/50": static_weight(0.5, idx),
        "static inv-vol": inv_vol_weight(r_ml, r_books, window=63),
        "roll-sharpe(shrink.5)": rolling_sharpe_weight(r_ml, r_books, window=63, shrink=0.5),
        "roll-sharpe(shrink.3)": rolling_sharpe_weight(r_ml, r_books, window=63, shrink=0.3),
        "regime-cond(shrink.3)": regime_conditional_weight(r_ml, r_books, dom, shrink=0.3),
        "PLACEBO regime-shuf": regime_conditional_weight(r_ml, r_books, dom_shuf, shrink=0.3),
        "PLACEBO random-w": w_rand,
    }

    print(f"\n## E6 dynamic blend @ $25K  (OOS from {pd.Timestamp(oos_start).date()}, {len(idx)} days)\n")
    print(f"sleeves: ML std={sharpe(r_ml):.3f}  books std={sharpe(r_books):.3f}  "
          f"corr={r_ml.corr(r_books):.3f}\n")
    print(f"{'blend scheme':<24}{'Sharpe':>8}{'meanW_ml':>10}  95% CI")
    for name, w in schemes.items():
        blended = apply_blend(r_ml, r_books, w)
        print(f"{name:<24}{sharpe(blended):>8.3f}{float(w.reindex(idx).mean()):>10.3f}  "
              f"{bootstrap_sharpe_ci(blended)}")


if __name__ == "__main__":
    main()
