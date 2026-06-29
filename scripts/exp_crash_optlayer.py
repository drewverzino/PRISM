"""E10e — crash signal INSIDE the cost-aware optimization layer (the right way).

E10c (return overlay, no cost) was a mirage; E10d (overlay + hand-rolled cost) showed the dumb
gate whipsaws. The correct approach (user's point): feed the crash signal into the pipeline's
exposure/optimization layer and let the REAL machinery handle it — the cvx MVO sizer (cost-aware),
the empirical cost model (Almgren sqrt-impact), and event-driven CUSUM rebalancing. A continuous
crash de-risk multiplier scales the target exposure; the cvx sizer only re-trades when the benefit
beats the cost, so whipsaw is controlled and every trade is charged at the empirical rate.

Compares ungated vs crash-exposure vs SHUFFLED placebo, by per-fold positivity, BTC up/down Sharpe,
mean turnover, and the books+ML blend. Honest bar: the crash-aware blend must beat the ungated blend
net of the REAL cost, in both regimes, fold-consistently, and beat the placebo.

Usage: uv run python scripts/exp_crash_optlayer.py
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
FLOOR = 0.30  # crash multiplier floor (don't fully exit; regime layer already cuts stress to ~0.4)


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

    def econ(ov, crash=None):
        r = run_v4_pipeline(fs, DEFAULT_SYMBOLS, enable_daily_mode=True, net_forecast_override=ov,
                            crash_exposure_override=crash, **EVAL_KW)
        e = add_idle_cash(r.daily_returns, r.daily_weights, rf_series=fs.risk_free_rate())
        e.index = pd.to_datetime(e.index)
        tpr = r.turnover_per_rebal
        mt = float(tpr.mean()) if tpr is not None and len(tpr) else float("nan")
        return e[e.index >= pd.Timestamp(oos_start)], mt

    # crash de-risk multiplier on rp.index (matches the pipeline's dt keys), as-of-t, causal
    def s_on(x):
        x = x.copy(); x.index = pd.to_datetime(x.index)
        return x.reindex(rp.index)

    def exp_z(s):
        mu = s.expanding(min_periods=60).mean(); sd = s.expanding(min_periods=60).std().replace(0.0, np.nan)
        return (s - mu) / sd

    btc_trend = rp["BTC"].rolling(50).sum()
    risk_off = pd.concat([-exp_z(btc_trend), exp_z(s_on(fs.realized_vol("BTC", 21))),
                          exp_z(s_on(fs.dvol("BTC"))), -exp_z(s_on(fs.breadth(50)))], axis=1).mean(axis=1)
    calm = (0.5 - 0.5 * np.tanh(risk_off)).clip(0.0, 1.0)
    g_crash = (FLOOR + (1 - FLOOR) * calm).fillna(1.0)            # in [FLOOR, 1], 1=calm
    rng = np.random.default_rng(0)
    N_PLACEBO = 4
    g_placebos = [pd.Series(rng.permutation(g_crash.to_numpy()), index=g_crash.index)
                  for _ in range(N_PLACEBO)]

    r_books, t_books = econ(None)
    r_ung, t_ung = econ(F)
    r_crash, t_crash = econ(F, g_crash)
    placebo_runs = [econ(F, gp) for gp in g_placebos]  # robust: distribution, not one shuffle

    idx = r_ung.index.intersection(r_books.index)
    _bt = btc_trend.copy(); _bt.index = pd.to_datetime(_bt.index).normalize()
    up = pd.Series((_bt.reindex(pd.to_datetime(idx).normalize()) > 0).to_numpy(), index=idx)
    folds = purged_walk_forward_folds(sorted({d for d, _ in X.index}), n_folds=5, embargo_days=2)

    def fpos(r):
        return sum(1 for _, t in folds
                   if (len(s := r.reindex(idx[(idx >= pd.Timestamp(min(t))) & (idx <= pd.Timestamp(max(t)))]).dropna())
                       and sharpe(s) > 0))

    rb = r_books.reindex(idx)

    def blend(rm):
        rm = rm.reindex(idx)
        return apply_blend(rm, rb, inv_vol_weight(rm, rb, 63)).reindex(idx)

    print(f"\n## E10e crash signal in the cost-aware optimization layer @ $25K "
          f"({len(idx)} OOS days from {pd.Timestamp(oos_start).date()}, empirical cost, cvx)\n")
    print(f"{'stream':<24}{'Sharpe':>8}{'up':>8}{'down':>8}{'folds+':>8}{'turnover':>10}")
    for n, (r, t) in {"books": (r_books, t_books), "sleeve ungated": (r_ung, t_ung),
                      "sleeve crash-exposure": (r_crash, t_crash)}.items():
        r = r.reindex(idx)
        print(f"{n:<24}{sharpe(r):>8.3f}{sharpe(r[up]):>8.3f}{sharpe(r[~up]):>8.3f}{fpos(r):>8d}{t:>10.3f}")
    plac_std = [sharpe(rp_.reindex(idx)) for rp_, _ in placebo_runs]
    print(f"{'sleeve PLACEBO x'+str(N_PLACEBO):<24}{np.mean(plac_std):>8.3f}{'':>8}{'':>8}{'':>8}"
          f"   [{min(plac_std):.3f}, {max(plac_std):.3f}] mean±range")

    print("\nBOOKS+SLEEVE blend (fixed causal inv-vol):")
    print(f"{'blend with…':<24}{'Sharpe':>8}{'up':>8}{'down':>8}{'folds+':>8}   95% CI")
    for n, rm in [("sleeve ungated", r_ung), ("sleeve crash-exposure", r_crash)]:
        bl = blend(rm)
        print(f"{n:<24}{sharpe(bl):>8.3f}{sharpe(bl[up]):>8.3f}{sharpe(bl[~up]):>8.3f}{fpos(bl):>8d}"
              f"   {bootstrap_sharpe_ci(bl)}")
    plac_bl = [sharpe(blend(rp_)) for rp_, _ in placebo_runs]
    plac_dn = [sharpe(blend(rp_)[~up]) for rp_, _ in placebo_runs]
    print(f"{'PLACEBO blend x'+str(N_PLACEBO):<24}{np.mean(plac_bl):>8.3f}{'':>8}{np.mean(plac_dn):>8.3f}"
          f"   mean; range [{min(plac_bl):.3f}, {max(plac_bl):.3f}]")
    print(f"\nVERDICT: crash-exposure blend {sharpe(blend(r_crash)):.3f} vs placebo mean "
          f"{np.mean(plac_bl):.3f} (range [{min(plac_bl):.3f},{max(plac_bl):.3f}]) — "
          f"timing skill only if crash >> placebo distribution.")


if __name__ == "__main__":
    main()
