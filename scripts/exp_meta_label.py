"""Overnight E3 — meta-labeling (AFML Ch. 3 & 10) on the best config.

Primary = regime-augmented, per-fold IC-filtered ridge (the E1/E2 winner) → sets the
per-asset cross-sectional SIDE. Secondary (meta) binary model predicts P(side correct)
from confidence/regime/vol/dispersion; we BET-SIZE each position by that probability.

Reported on the SAME (meta) OOS window for fairness:
  - primary (no meta)        — the 0.642 sleeve, restricted to the meta window
  - meta-sized {logit,hgb} × {dprado, prob} sizing
  - placebo: meta with SHUFFLED train labels (must NOT help)
Each with standalone net Sharpe + CI, corr to books, and books+ML blend (50/50 + inv-vol).
Honest framing: meta-labeling improves precision/sizing, not the gross ceiling — judge by
whether the meta-sized BLEND beats the primary BLEND, with the placebo as the control.

Usage: uv run python scripts/exp_meta_label.py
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
from src.signals.ml.daily_harness.metrics import bootstrap_sharpe_ci, sharpe  # noqa: E402
from src.signals.ml.daily_harness.meta_label import (  # noqa: E402
    apply_meta_sizing,
    build_meta_features,
    make_meta_labels,
    meta_oos,
)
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

    def econ(ov, oos_start):
        r = run_v4_pipeline(fs, DEFAULT_SYMBOLS, enable_daily_mode=True, net_forecast_override=ov, **EVAL_KW)
        e = add_idle_cash(r.daily_returns, r.daily_weights, rf_series=fs.risk_free_rate())
        e.index = pd.to_datetime(e.index)
        return e[e.index >= pd.Timestamp(oos_start)]

    # --- primary (E1/E2 winner) ---
    lib = augment_with_regime(base, post, DEFAULT_SYMBOLS, interactions=True)
    X, y = build_pooled_dataset(lib, rp, h=1, target="vol_scaled", vol_panel=vp)
    oos, choices = nested_wf_oos(X, y, rp, model="linear", spans=SPANS, n_outer=5, k_grid=K_GRID)
    F = predictions_to_forecast(oos)

    # --- meta layer ---
    meta_y = make_meta_labels(F, rp, h=1)
    meta_X = build_meta_features(F, post, vp).reindex(meta_y.index)

    runs = {
        "logit": meta_oos(meta_X, meta_y, model="logit", n_folds=4, h=1),
        "hgb": meta_oos(meta_X, meta_y, model="hgb", n_folds=4, h=1),
        "placebo(logit,shuf)": meta_oos(meta_X, meta_y, model="logit", n_folds=4, h=1, shuffle=True),
    }
    # common meta-OOS window = first date any meta model produced a prob
    meta_start = min(p.index.get_level_values("date").min() for p, _ in runs.values() if not p.empty)

    r_books = econ(None, meta_start)
    r_primary = econ(F, meta_start)

    def line(name, rml, auc):
        df = pd.concat({"b": r_books, "m": rml}, axis=1).dropna()
        c = df["m"].corr(df["b"])
        b50 = 0.5 * df["m"] + 0.5 * df["b"]
        va, vb = df["m"].std(), df["b"].std()
        wa = (1 / va) / ((1 / va) + (1 / vb)) if va > 0 and vb > 0 else 0.5
        biv = wa * df["m"] + (1 - wa) * df["b"]
        aucstr = f"{np.nanmean(auc):.3f}" if auc else "  -  "
        print(f"{name:<26}{sharpe(df['m']):>8.3f}{c:>8.3f}{sharpe(b50):>8.3f}{sharpe(biv):>8.3f}"
              f"{aucstr:>8}  {bootstrap_sharpe_ci(b50)}")

    print(f"\n## E3 meta-labeling @ $25K  (meta-OOS from {pd.Timestamp(meta_start).date()}, "
          f"{len(r_books)} days)\n")
    print(f"books standalone   = {sharpe(r_books):.3f}  CI {bootstrap_sharpe_ci(r_books)}")
    print(f"primary (no meta)  = {sharpe(r_primary):.3f}  CI {bootstrap_sharpe_ci(r_primary)}")
    print(f"per-fold (K,span): {choices}\n")
    print(f"{'config':<26}{'ML std':>8}{'corr':>8}{'50/50':>8}{'inv-v':>8}{'AUC':>8}  blend50 CI")
    # primary reference line through the same blend math
    line("primary", r_primary, [])
    for name, (p, auc) in runs.items():
        if p.empty:
            print(f"{name:<26}  (no OOS folds)")
            continue
        for mode in ("dprado", "prob"):
            sized = apply_meta_sizing(F, p, mode=mode)
            rml = econ(sized, meta_start)
            line(f"{name}/{mode}", rml, auc)


if __name__ == "__main__":
    main()
