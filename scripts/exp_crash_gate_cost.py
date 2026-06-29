"""E10d — cost-realistic crash-gate overlay (the decisive deployable test).

E10c showed an overlay crash-gate lifts the blend (1.11->1.33) but did NOT charge the cost of
standing the sleeve down/up. E10b (cost-modeled via the pipeline) showed no gain because the
no-trade band blocked the gate. The truth hinges on how often each gate FLIPS: standing the
whole sleeve book down (1->0) is a full one-way liquidation; re-entering (0->1) is another.

Cost drag on day t = |g_t - g_{t-1}| * gross * c_oneway, where gross = sleeve gross-notional
fraction and c_oneway = one-way cost. We report the gate's implied annual flip-turnover and the
cost-adjusted blend across realistic and pessimistic cost levels. A gate whose improvement
survives a pessimistic cost is deployable; one that evaporates was a cost mirage.

Usage: uv run python scripts/exp_crash_gate_cost.py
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
GROSS = 1.5           # sleeve gross-notional fraction liquidated/restored on a flip (mid estimate)
COST_LEVELS = {"realistic 10bps": 0.0010, "pessimistic 25bps": 0.0025}  # one-way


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

    def full(s):
        s = s.copy(); s.index = pd.to_datetime(s.index).normalize(); return s

    def exp_z(s):
        mu = s.expanding(min_periods=60).mean(); sd = s.expanding(min_periods=60).std().replace(0.0, np.nan)
        return (s - mu) / sd

    idxn = pd.to_datetime(idx).normalize()
    btc_trend = full(rp["BTC"]).rolling(50).sum()
    risk_off = pd.concat([-exp_z(btc_trend), exp_z(full(fs.realized_vol("BTC", 21))),
                          exp_z(full(fs.dvol("BTC"))), -exp_z(full(fs.breadth(50)))], axis=1).mean(axis=1)

    def on_idx(s):
        return pd.Series(s.reindex(idxn).to_numpy(), index=idx).shift(1)

    g_trend = (on_idx(btc_trend) > 0).astype(float)
    g_soft = (0.5 - 0.5 * np.tanh(on_idx(risk_off))).clip(0.0, 1.0).fillna(1.0)
    up = on_idx(btc_trend) > 0
    folds = purged_walk_forward_folds(sorted({d for d, _ in X.index}), n_folds=5, embargo_days=2)

    def fold_pos(r):
        return sum(1 for _, t in folds
                   if (len(s := r.reindex(idx[(idx >= pd.Timestamp(min(t))) & (idx <= pd.Timestamp(max(t)))]).dropna())
                       and sharpe(s) > 0))

    def gated_return(g, c):
        dg = g.diff().abs().fillna(0.0)
        cost = dg * GROSS * c
        return g * r_ml - cost

    gates = {"trend-gate": g_trend, "soft-composite": g_soft}
    print(f"\n## E10d cost-realistic crash-gate overlay @ $25K ({len(idx)} OOS days, GROSS={GROSS})\n")
    for n, g in gates.items():
        flips = float(g.diff().abs().sum())
        ann_flips = flips / (len(idx) / 365)
        print(f"{n}: total |Δgate| = {flips:.1f}  (~{ann_flips:.1f}/yr round-trip-equivalent)")
    print(f"\nreference: books {sharpe(r_books):.3f} (down {sharpe(r_books[~up]):.3f}, folds+ {fold_pos(r_books)}/5); "
          f"ungated blend {sharpe(apply_blend(r_ml, r_books, inv_vol_weight(r_ml, r_books, 63))):.3f}\n")
    print(f"{'gate / cost':<28}{'sleeveSh':>9}{'blendSh':>9}{'bl down':>9}{'folds+':>8}   blend 95% CI")
    for n, g in gates.items():
        for clabel, c in COST_LEVELS.items():
            rg = gated_return(g, c).reindex(idx)
            bl = apply_blend(rg, r_books, inv_vol_weight(rg, r_books, 63)).reindex(idx)
            print(f"{n+' / '+clabel:<28}{sharpe(rg):>9.3f}{sharpe(bl):>9.3f}{sharpe(bl[~up]):>9.3f}"
                  f"{fold_pos(bl):>8d}   {bootstrap_sharpe_ci(bl)}")


if __name__ == "__main__":
    main()
