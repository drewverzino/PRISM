"""Overnight E8 — per-fold / regime decomposition of the DEPLOYABLE blend (the trust anchor).

The deployable artifact is books + the IC-filtered regime ridge ML sleeve, combined with a
fixed causal inverse-vol weight (E6). A pooled OOS Sharpe can hide a one-sub-period result, so
this decomposes the OOS into the 5 expanding walk-forward test windows and reports, per fold:
books / sleeve / blend Sharpe, fold date range + length, and regime composition (% trending /
choppy / stress). Answers the questions that decide whether the ~0.96 blend is believable:
how many folds are positive, is it one-fold-driven, and does it cover both regimes/market phases?
Per CLAUDE.md Rule 3 (regime coverage) + Rule 9 (fold distribution, not a point estimate).

Usage: uv run python scripts/exp_fold_decomposition.py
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
from src.signals.ml.daily_harness.dynamic_blend import apply_blend, inv_vol_weight  # noqa: E402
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

    r_ml, r_books = econ(F), econ(None)
    idx = r_ml.index.intersection(r_books.index)
    r_ml, r_books = r_ml.reindex(idx), r_books.reindex(idx)
    w = inv_vol_weight(r_ml, r_books, window=63)  # deployable fixed causal inv-vol rule
    r_blend = apply_blend(r_ml, r_books, w)

    # regime label per day
    pp = post.copy(); pp.index = pd.to_datetime(pp.index)
    dom = pp[_REGIMES].reindex(idx).ffill().idxmax(axis=1).fillna("p_choppy")

    # 5 expanding WF test windows over the model's training dates (same split family as nested_wf)
    model_dates = sorted({d for d, _ in X.index})
    folds = purged_walk_forward_folds(model_dates, n_folds=5, embargo_days=2)

    print(f"\n## E8 per-fold / regime decomposition of the deployable blend @ $25K\n")
    print(f"pooled OOS ({len(idx)} days from {pd.Timestamp(oos_start).date()}):")
    print(f"  books  Sharpe {sharpe(r_books):.3f}   sleeve {sharpe(r_ml):.3f}   "
          f"blend {sharpe(r_blend):.3f}  CI {bootstrap_sharpe_ci(r_blend)}\n")
    print(f"{'fold':<6}{'dates':<26}{'days':>5}{'books':>8}{'sleeve':>8}{'blend':>8}"
          f"{'%trend':>8}{'%chop':>7}{'%stress':>8}")
    pos = 0
    for i, (_, test) in enumerate(folds, 1):
        seg = idx[(idx >= pd.Timestamp(min(test))) & (idx <= pd.Timestamp(max(test)))]
        if len(seg) == 0:
            continue
        rb, rm, rbl = r_books.reindex(seg), r_ml.reindex(seg), r_blend.reindex(seg)
        ds = dom.reindex(seg)
        n = len(ds)
        pt = 100 * (ds == "p_trending").mean()
        pc = 100 * (ds == "p_choppy").mean()
        psr = 100 * (ds == "p_stress").mean()
        sb = sharpe(rbl)
        pos += int(pd.notna(sb) and sb > 0)
        rng = f"{seg.min().date()}..{seg.max().date()}"
        print(f"{i:<6}{rng:<26}{len(seg):>5}{sharpe(rb):>8.2f}{sharpe(rm):>8.2f}{sb:>8.2f}"
              f"{pt:>8.0f}{pc:>7.0f}{psr:>8.0f}")
    print(f"\nblend folds positive: {pos}/5")


if __name__ == "__main__":
    main()
