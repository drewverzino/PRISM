"""Overnight E4a — target-variable design (AFML Ch. 3 triple-barrier) on the best config.

Holds the primary fixed (regime-augmented, per-fold IC-filtered ridge) and swaps ONLY the
training target, comparing:
  - vol_scaled        : the current best target (cross-sectionally demeaned risk-adj fwd ret)
  - triple_barrier(*) : first-touch realized return (vol-scaled, demeaned) under symmetric /
                        asymmetric barriers and horizons

A small PRE-SPECIFIED barrier grid (not selected from — all reported) tests whether a
path-aware target beats fixed-horizon. Judged by the books+ML BLEND on a common OOS window,
with the books baseline as reference. If a TB target wins robustly, E4b adds Ch. 4 sample
uniqueness (overlapping-label weighting); otherwise uniqueness is a no-op and skipped.

Usage: uv run python scripts/exp_target_variable.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.portfolio.idle_cash import add_idle_cash  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline  # noqa: E402
from src.signals.ml.daily_harness.dataset import build_pooled_dataset  # noqa: E402
from src.signals.ml.daily_harness.metrics import bootstrap_sharpe_ci, sharpe  # noqa: E402
from src.signals.ml.daily_harness.nested_wf import nested_wf_oos  # noqa: E402
from src.signals.ml.daily_harness.pipeline_eval import predictions_to_forecast  # noqa: E402
from src.signals.ml.daily_harness.regime_features import augment_with_regime, regime_posterior_panel  # noqa: E402
from src.signals.ml.daily_harness.triple_barrier import triple_barrier_target  # noqa: E402
from src.signals.ml.feature_pool.library import build_combined_feature_library  # noqa: E402

EVAL_KW = dict(sizer="cvx", cost_model="empirical", cost_nav=25_000, participation_cap=0.10)
SPANS = [1, 5, 10, 21, 42]
K_GRID = (50, 150, None)
# pre-specified barrier grid (pt, sl, max_h, barrier_scale). Wider barriers + sqrt scaling
# give the multi-day PATH room to matter (with flat pt=sl=1 a ~1σ daily move touches at k=1,
# collapsing TB to a noisy 1-day signal). embargo is set to max_h per config (C-1 fix: the
# label reads out to t+max_h, so the purge must cover it or train labels peek into the test).
TB_GRID = [
    (1.0, 1.0, 5, "flat"),
    (2.0, 2.0, 5, "flat"),
    (1.0, 1.0, 5, "sqrt"),
    (1.5, 1.5, 10, "sqrt"),
]


def main() -> None:
    fs = FeatureStore(DataStore(str(DB_PATH)), DEFAULT_SYMBOLS, "2020-09-01", "2026-06-26")
    rp = fs.log_returns_panel(1)
    vp = fs.parkinson_vol_panel(21)
    post = regime_posterior_panel(fs, DEFAULT_SYMBOLS)
    base = build_combined_feature_library(fs)
    lib = augment_with_regime(base, post, DEFAULT_SYMBOLS, interactions=True)
    X, y_vs = build_pooled_dataset(lib, rp, h=1, target="vol_scaled", vol_panel=vp)

    def forecast_for(y: pd.Series, embargo: int = 1) -> pd.DataFrame:
        m = y.notna()
        oos, _ = nested_wf_oos(X[m.to_numpy()], y[m], rp, model="linear",
                               spans=SPANS, n_outer=5, k_grid=K_GRID, embargo_days=embargo)
        return predictions_to_forecast(oos)

    def econ(ov, oos_start):
        r = run_v4_pipeline(fs, DEFAULT_SYMBOLS, enable_daily_mode=True, net_forecast_override=ov, **EVAL_KW)
        e = add_idle_cash(r.daily_returns, r.daily_weights, rf_series=fs.risk_free_rate())
        e.index = pd.to_datetime(e.index)
        return e[e.index >= pd.Timestamp(oos_start)]

    # build all forecasts. vol_scaled is h=1 (embargo 1 ok); each TB uses embargo=max_h (C-1 fix).
    fcs: dict[str, pd.DataFrame] = {"vol_scaled": forecast_for(y_vs, embargo=1)}
    for pt, sl, mh, scale in TB_GRID:
        tb, _ = triple_barrier_target(rp, vp, pt=pt, sl=sl, max_h=mh, demean=True, barrier_scale=scale)
        fcs[f"TB({scale},pt{pt},h{mh})"] = forecast_for(tb.stack().reindex(X.index), embargo=mh)

    common_start = max(f.index.min() for f in fcs.values())
    r_books = econ(None, common_start)

    print(f"\n## E4a target-variable design @ $25K  (common OOS from "
          f"{pd.Timestamp(common_start).date()}, {len(r_books)} days)\n")
    print(f"books standalone = {sharpe(r_books):.3f}  CI {bootstrap_sharpe_ci(r_books)}\n")
    print(f"{'target':<24}{'ML std':>8}{'corr':>8}{'50/50':>8}{'inv-v':>8}  blend50 CI")
    for name, f in fcs.items():
        rml = econ(f, common_start)
        df = pd.concat({"b": r_books, "m": rml}, axis=1).dropna()
        c = df["m"].corr(df["b"])
        b50 = 0.5 * df["m"] + 0.5 * df["b"]
        va, vb = df["m"].std(), df["b"].std()
        wa = (1 / va) / ((1 / va) + (1 / vb)) if va > 0 and vb > 0 else 0.5
        biv = wa * df["m"] + (1 - wa) * df["b"]
        print(f"{name:<24}{sharpe(df['m']):>8.3f}{c:>8.3f}{sharpe(b50):>8.3f}{sharpe(biv):>8.3f}"
              f"  {bootstrap_sharpe_ci(b50)}")


if __name__ == "__main__":
    main()
