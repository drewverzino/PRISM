"""E10b — crash-gated momentum sleeve (Daniel-Moskowitz dynamic momentum).

E10a showed the sleeve's losses concentrate in bear/high-vol states (negative BTC trend,
low breadth, high realized/implied vol) — and, surprisingly, the sleeve does BEST when its
OWN vol is high, so the textbook Barroso-Santa-Clara own-vol scaling would backfire. So the
gate is a MARKET-STATE risk-off score, not an own-vol scaler.

Gate the forecast (scale all assets by a causal calm-multiplier each day) and run it through
the real pipeline so turnover/cost of gating in/out is charged. Compare ungated vs gated vs a
SHUFFLED-gate placebo, judged by the honest lens: per-fold positivity, BTC up/down Sharpe, and
the books+ML blend in BOTH regimes. A gate that only helps pooled, or fails the placebo, or
only fixes 2022 in-sample, is rejected.

Honesty: the gate idea was informed by E9/E10a (seen on this OOS), so even a clean result here
is DEVELOPMENT-data optimistic and would need the untouched holdout / forward test to confirm.

Usage: uv run python scripts/exp_crash_gate.py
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

    # --- causal market-state risk-off composite, computed on FULL history (correct rolling/
    # expanding normalization) with a normalized DatetimeIndex, then sliced. ---
    def full(s):
        s = s.copy(); s.index = pd.to_datetime(s.index).normalize(); return s

    def exp_z(s):
        mu = s.expanding(min_periods=60).mean()
        sd = s.expanding(min_periods=60).std().replace(0.0, np.nan)
        return ((s - mu) / sd)

    btc_trend = full(rp["BTC"]).rolling(50).sum()
    realvol = full(fs.realized_vol("BTC", 21))
    dvol = full(fs.dvol("BTC"))
    breadth = full(fs.breadth(50))
    risk_off = pd.concat([-exp_z(btc_trend), exp_z(realvol), exp_z(dvol), -exp_z(breadth)],
                         axis=1).mean(axis=1)
    Fn = pd.to_datetime(F.index).normalize()  # normalized keys to align signals onto F

    # gates (calm multiplier in [0,1]) on F's dates (via normalized keys)
    g_trend = pd.Series((btc_trend.reindex(Fn) > 0).astype(float).to_numpy(), index=F.index)
    g_soft = (0.5 - 0.5 * np.tanh(risk_off.reindex(Fn))).clip(0.0, 1.0)
    g_soft = pd.Series(g_soft.fillna(1.0).to_numpy(), index=F.index)
    rng = np.random.default_rng(0)
    g_placebo = pd.Series(rng.permutation(g_soft.to_numpy()), index=F.index)  # time-shuffled

    def gate_forecast(g):
        return F.mul(g.reindex(F.index), axis=0)

    streams = {
        "books": econ(None),
        "sleeve (ungated)": econ(F),
        "sleeve x trend-gate": econ(gate_forecast(g_trend)),
        "sleeve x soft-composite": econ(gate_forecast(g_soft)),
        "sleeve x PLACEBO(shuf)": econ(gate_forecast(g_placebo)),
    }
    idx = streams["books"].index
    r_books = streams["books"].reindex(idx)
    up = pd.Series((btc_trend.reindex(pd.to_datetime(idx).normalize()) > 0).to_numpy(), index=idx)
    model_dates = sorted({d for d, _ in X.index})
    folds = purged_walk_forward_folds(model_dates, n_folds=5, embargo_days=2)

    def fold_pos(r):
        c = 0
        for _, test in folds:
            seg = r.reindex(idx[(idx >= pd.Timestamp(min(test))) & (idx <= pd.Timestamp(max(test)))]).dropna()
            if len(seg) and sharpe(seg) > 0:
                c += 1
        return c

    print(f"\n## E10b crash-gated sleeve @ $25K  ({len(idx)} OOS days from {pd.Timestamp(oos_start).date()})\n")
    print("STANDALONE sleeve streams:")
    print(f"{'stream':<26}{'Sharpe':>8}{'BTCup':>8}{'BTCdn':>8}{'folds+':>8}{'meanGate':>10}")
    gates = {"books": None, "sleeve (ungated)": pd.Series(1.0, index=F.index),
             "sleeve x trend-gate": g_trend, "sleeve x soft-composite": g_soft,
             "sleeve x PLACEBO(shuf)": g_placebo}
    for name, r in streams.items():
        r = r.reindex(idx)
        g = gates[name]
        mg = float(g.mean()) if g is not None else float("nan")  # mean calm multiplier over OOS
        print(f"{name:<26}{sharpe(r):>8.3f}{sharpe(r[up]):>8.3f}{sharpe(r[~up]):>8.3f}"
              f"{fold_pos(r):>8d}{mg:>10.2f}")

    print("\nBOOKS+SLEEVE blend (fixed causal inv-vol), the deployable form:")
    print(f"{'blend with…':<26}{'Sharpe':>8}{'BTCup':>8}{'BTCdn':>8}{'folds+':>8}   95% CI")
    for name in ["sleeve (ungated)", "sleeve x trend-gate", "sleeve x soft-composite", "sleeve x PLACEBO(shuf)"]:
        rm = streams[name].reindex(idx)
        bl = apply_blend(rm, r_books, inv_vol_weight(rm, r_books, 63)).reindex(idx)
        print(f"{name:<26}{sharpe(bl):>8.3f}{sharpe(bl[up]):>8.3f}{sharpe(bl[~up]):>8.3f}"
              f"{fold_pos(bl):>8d}   {bootstrap_sharpe_ci(bl)}")
    print(f"\nreference: books alone  Sharpe {sharpe(r_books):.3f}  BTCup {sharpe(r_books[up]):.3f}  "
          f"BTCdn {sharpe(r_books[~up]):.3f}  folds+ {fold_pos(r_books)}/5")


if __name__ == "__main__":
    main()
