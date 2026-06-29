"""E10c — crash gate applied at the SLEEVE-EXPOSURE (return) level, not the forecast.

E10b showed forecast-gating is swallowed by the pipeline's no-trade band (a zeroed forecast
doesn't flatten the book until the next CUSUM/interval rebalance), so the gate couldn't act.
The fair test of "if we gate correctly, does it help?" is to stand the sleeve down directly —
scale the sleeve's daily RETURN by a causal calm-multiplier (decided from info through t-1).
This is how you'd run an overlay you control. (Caveat: the flatten/re-enter transaction cost
is not modeled here, so this is an optimistic upper bound on what gating can achieve.)

Compares ungated vs trend-gate vs soft-composite vs SHUFFLED placebo, by per-fold positivity,
BTC up/down Sharpe, and the books+ML blend. Bar: the gated blend must beat the ungated blend
AND books in BOTH regimes, be fold-consistent, and beat the placebo.

Usage: uv run python scripts/exp_crash_gate_overlay.py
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

    # causal market-state signals on full history, normalized index
    def full(s):
        s = s.copy(); s.index = pd.to_datetime(s.index).normalize(); return s

    def exp_z(s):
        mu = s.expanding(min_periods=60).mean()
        sd = s.expanding(min_periods=60).std().replace(0.0, np.nan)
        return (s - mu) / sd

    idxn = pd.to_datetime(idx).normalize()
    btc_trend = full(rp["BTC"]).rolling(50).sum()
    risk_off = pd.concat([-exp_z(btc_trend), exp_z(full(fs.realized_vol("BTC", 21))),
                          exp_z(full(fs.dvol("BTC"))), -exp_z(full(fs.breadth(50)))], axis=1).mean(axis=1)

    def on_idx(s):  # align a full-history signal onto idx, lag 1 day (decide at t-1, hold day t)
        return pd.Series(s.reindex(idxn).to_numpy(), index=idx).shift(1)

    g_trend = (on_idx(btc_trend) > 0).astype(float)
    g_soft = (0.5 - 0.5 * np.tanh(on_idx(risk_off))).clip(0.0, 1.0).fillna(1.0)
    rng = np.random.default_rng(0)
    g_placebo = pd.Series(rng.permutation(g_soft.to_numpy()), index=idx)
    up = on_idx(btc_trend) > 0

    folds = purged_walk_forward_folds(sorted({d for d, _ in X.index}), n_folds=5, embargo_days=2)

    def fold_pos(r):
        c = 0
        for _, test in folds:
            seg = r.reindex(idx[(idx >= pd.Timestamp(min(test))) & (idx <= pd.Timestamp(max(test)))]).dropna()
            if len(seg) and sharpe(seg) > 0:
                c += 1
        return c

    sleeves = {"ungated": r_ml, "trend-gate": g_trend * r_ml,
               "soft-composite": g_soft * r_ml, "PLACEBO(shuf)": g_placebo * r_ml}

    print(f"\n## E10c overlay-level crash gate @ $25K ({len(idx)} OOS days from {pd.Timestamp(oos_start).date()})\n")
    print(f"books: Sharpe {sharpe(r_books):.3f}  up {sharpe(r_books[up]):.3f}  down {sharpe(r_books[~up]):.3f}  folds+ {fold_pos(r_books)}/5\n")
    print("STANDALONE gated sleeve:")
    print(f"{'gate':<18}{'Sharpe':>8}{'up':>8}{'down':>8}{'folds+':>8}")
    for n, r in sleeves.items():
        r = r.reindex(idx)
        print(f"{n:<18}{sharpe(r):>8.3f}{sharpe(r[up]):>8.3f}{sharpe(r[~up]):>8.3f}{fold_pos(r):>8d}")
    print("\nBOOKS+SLEEVE blend (fixed causal inv-vol):")
    print(f"{'gate':<18}{'Sharpe':>8}{'up':>8}{'down':>8}{'folds+':>8}   95% CI")
    for n, r in sleeves.items():
        rm = r.reindex(idx)
        bl = apply_blend(rm, r_books, inv_vol_weight(rm, r_books, 63)).reindex(idx)
        print(f"{n:<18}{sharpe(bl):>8.3f}{sharpe(bl[up]):>8.3f}{sharpe(bl[~up]):>8.3f}{fold_pos(bl):>8d}   {bootstrap_sharpe_ci(bl)}")


if __name__ == "__main__":
    main()
