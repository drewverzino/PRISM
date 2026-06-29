"""Reconcile the ML coda to the deck's $1MM cost basis.

Recomputes every number the coda prints — books / ML sleeve / regime-routed blend (overall +
BTC up/down + folds), ML-books correlation, the noise-overlay orthogonality control, and the
regime-shuffle placebo — at cost_nav=$1,000,000 so the coda is consistent with the deck headline.

Usage: uv run python scripts/exp_coda_1mm.py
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

EVAL_KW = dict(sizer="cvx", cost_model="empirical", cost_nav=1_000_000, participation_cap=0.10)
SPANS = [1, 5, 10, 21, 42]
K_GRID = (50, 150, None)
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
    rng = np.random.default_rng(0)
    r_noise = econ(predictions_to_forecast(
        pd.DataFrame(rng.normal(0, 1, F.shape), index=F.index, columns=F.columns)))
    idx = r_ml.index.intersection(r_books.index)
    r_ml, r_books, r_noise = r_ml.reindex(idx), r_books.reindex(idx), r_noise.reindex(idx)

    pp = post.copy(); pp.index = pd.to_datetime(pp.index).normalize()
    P = pp[_REG].reindex(pd.to_datetime(idx).normalize()).ffill()
    P.index = idx
    sched = np.array([W_TREND, W_CHOP, W_STRESS])
    w_reg = pd.Series((P.to_numpy() * sched).sum(axis=1), index=idx).shift(1).fillna(0.5).clip(0, 1)
    Pp = P.to_numpy().copy(); rng.shuffle(Pp)
    w_plac = pd.Series((Pp * sched).sum(axis=1), index=idx).shift(1).fillna(0.5).clip(0, 1)

    bt = rp["BTC"].copy(); bt.index = pd.to_datetime(bt.index).normalize()
    up = pd.Series((bt.rolling(50).sum().reindex(pd.to_datetime(idx).normalize()) > 0).to_numpy(), index=idx)
    folds = purged_walk_forward_folds(sorted({d for d, _ in X.index}), n_folds=5, embargo_days=2)

    def fpos(r):
        return sum(1 for _, t in folds
                   if (len(s := r.reindex(idx[(idx >= pd.Timestamp(min(t))) & (idx <= pd.Timestamp(max(t)))]).dropna())
                       and sharpe(s) > 0))

    def line(name, r):
        r = r.reindex(idx)
        return f"{name:<22}{sharpe(r):>8.3f}{sharpe(r[up]):>8.3f}{sharpe(r[~up]):>8.3f}{fpos(r):>7d}"

    blend_reg = apply_blend(r_ml, r_books, w_reg)
    blend_plac = apply_blend(r_ml, r_books, w_plac)
    blend_iv = apply_blend(r_ml, r_books, inv_vol_weight(r_ml, r_books, 63))
    blend_noise = apply_blend(r_noise, r_books, inv_vol_weight(r_noise, r_books, 63))

    print(f"\n## CODA NUMBERS @ $1MM ({len(idx)} OOS days from {pd.Timestamp(oos_start).date()})\n")
    print(f"{'series':<22}{'Sharpe':>8}{'up':>8}{'down':>8}{'fld+':>7}")
    print(line("books", r_books))
    print(line("ML sleeve", r_ml))
    print(line("regime blend", blend_reg))
    print(line("regime placebo", blend_plac))
    print(line("inv-vol blend", blend_iv))
    print(f"\nML-books corr rho       = {r_ml.corr(r_books):.3f}")
    print(f"noise-overlay blend Sh  = {sharpe(blend_noise):.3f}  (orthogonality control)")
    print(f"regime blend 95% CI     = {bootstrap_sharpe_ci(blend_reg)}")


if __name__ == "__main__":
    main()
