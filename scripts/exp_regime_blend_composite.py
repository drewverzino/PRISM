"""E12 — regime blend routed by the TARGETED crash composite (not the HMM posterior).

E11 routed the books+ML blend with the HMM posterior (5-feature: apmem/autocorr/dispersion/
funding/breadth) and matched-but-didn't-beat the fixed inv-vol blend. E10a found the cleanest
ML-crash separators are BTC trend + breadth + realized vol + DVOL. This routes the blend weight
by THAT targeted composite (calm -> more ML, stress -> more books; reallocate ML<->books, not to
cash), to test whether a better-aimed regime signal lifts the regime blend above the fixed blend.
Placebo = shuffled composite. Honest bar: beat fixed inv-vol (1.107) AND the placebo, both regimes,
fold-consistent. Prior: bounded by the same tradeoff (cutting ML sacrifices its up-market alpha).

Usage: uv run python scripts/exp_regime_blend_composite.py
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
FLOOR, CAP = 0.25, 0.75  # ML weight bounds (calm -> CAP, stress -> FLOOR)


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

    # targeted crash composite (E10a separators), causal, on idx (lag 1)
    def full(s):
        s = s.copy(); s.index = pd.to_datetime(s.index).normalize(); return s

    def exp_z(s):
        mu = s.expanding(min_periods=60).mean(); sd = s.expanding(min_periods=60).std().replace(0.0, np.nan)
        return (s - mu) / sd

    idxn = pd.to_datetime(idx).normalize()
    btc_trend = full(rp["BTC"]).rolling(50).sum()
    risk_off = pd.concat([-exp_z(btc_trend), exp_z(full(fs.realized_vol("BTC", 21))),
                          exp_z(full(fs.dvol("BTC"))), -exp_z(full(fs.breadth(50)))], axis=1).mean(axis=1)
    calm = (0.5 - 0.5 * np.tanh(risk_off))  # 1 calm, 0 stress

    def on_idx(s):
        return pd.Series(s.reindex(idxn).to_numpy(), index=idx).shift(1)

    w_comp = (FLOOR + (CAP - FLOOR) * on_idx(calm)).clip(FLOOR, CAP).fillna(0.5)
    rng = np.random.default_rng(0)
    w_plac = pd.Series(rng.permutation(w_comp.to_numpy()), index=idx)

    bt = full(rp["BTC"]).rolling(50).sum()
    up = pd.Series((bt.reindex(idxn) > 0).to_numpy(), index=idx)
    folds = purged_walk_forward_folds(sorted({d for d, _ in X.index}), n_folds=5, embargo_days=2)

    def fpos(r):
        return sum(1 for _, t in folds
                   if (len(s := r.reindex(idx[(idx >= pd.Timestamp(min(t))) & (idx <= pd.Timestamp(max(t)))]).dropna())
                       and sharpe(s) > 0))

    schemes = {
        "fixed inv-vol": inv_vol_weight(r_ml, r_books, 63),
        "regime blend (composite)": w_comp,
        "PLACEBO (shuffle composite)": w_plac,
    }
    print(f"\n## E12 regime blend routed by targeted crash composite @ $25K "
          f"({len(idx)} OOS days from {pd.Timestamp(oos_start).date()})")
    print(f"ML weight bounds: stress {FLOOR} <-> calm {CAP}")
    print(f"books {sharpe(r_books):.3f} (up {sharpe(r_books[up]):.3f}/dn {sharpe(r_books[~up]):.3f}, {fpos(r_books)}/5); "
          f"ML {sharpe(r_ml):.3f} (up {sharpe(r_ml[up]):.3f}/dn {sharpe(r_ml[~up]):.3f})")
    print(f"  [reference E11 HMM-routed regime blend was 1.003]\n")
    print(f"{'scheme':<30}{'Sharpe':>8}{'up':>8}{'dn':>8}{'folds+':>8}{'meanW':>9}   95% CI")
    for n, w in schemes.items():
        bl = apply_blend(r_ml, r_books, w).reindex(idx)
        print(f"{n:<30}{sharpe(bl):>8.3f}{sharpe(bl[up]):>8.3f}{sharpe(bl[~up]):>8.3f}{fpos(bl):>8d}"
              f"{float(w.reindex(idx).mean()):>9.3f}   {bootstrap_sharpe_ci(bl)}")


if __name__ == "__main__":
    main()
