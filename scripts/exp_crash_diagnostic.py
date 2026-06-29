"""E10a — momentum-crash diagnostic (understand before fixing).

E9 showed the ML sleeve (cross-sectional momentum) loses in BTC downtrends — a classic
momentum crash. Before building any crash-robust sizing, test the necessary precondition:
does a CAUSAL stress signal separate the sleeve's losing days from its winning days, and
does the sleeve's own realized vol spike on the bad days (the precondition for risk-managed
momentum to work)? If stress signals don't separate good/bad days, no causal fix is possible
and we stop. Purely descriptive — nothing is tuned or selected on this.

For each causal stress signal, split OOS days into terciles and report the sleeve's Sharpe +
mean bps in each. A signal that makes the sleeve's high-stress tercile strongly negative and
low-stress tercile positive is a candidate gate.

Usage: uv run python scripts/exp_crash_diagnostic.py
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
from src.signals.ml.daily_harness.metrics import sharpe  # noqa: E402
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

    r_ml = econ(F)
    idx = r_ml.index

    def ser(s):
        s = s.copy(); s.index = pd.to_datetime(s.index); return s.reindex(idx)

    # causal stress signals (all known at t-1)
    btc = ser(rp["BTC"])
    sig = {
        "BTC_trend_50d": btc.rolling(50).sum().shift(1),
        "BTC_realvol_21d": ser(fs.realized_vol("BTC", 21)).shift(1),
        "BTC_dvol": ser(fs.dvol("BTC")).shift(1),
        "VIX": ser(fs.vix()).shift(1),
        "fear_greed": ser(fs.fear_greed()).shift(1),
        "breadth_50": ser(fs.breadth(50)).shift(1),
        "sleeve_ownvol_21d": r_ml.rolling(21).std().shift(1),
    }

    print(f"\n## E10a momentum-crash diagnostic — sleeve Sharpe by stress tercile "
          f"({len(idx)} OOS days from {pd.Timestamp(oos_start).date()})\n")
    print(f"overall sleeve Sharpe {sharpe(r_ml):.3f}, mean {1e4*r_ml.mean():.2f} bps/d\n")
    print(f"{'signal':<20}{'low Sh':>9}{'mid Sh':>9}{'high Sh':>9}   {'low/mid/high mean bps':>24}")
    for name, s in sig.items():
        df = pd.concat({"r": r_ml, "s": s}, axis=1).dropna()
        if len(df) < 90:
            print(f"{name:<20}  (insufficient data: {len(df)})")
            continue
        q = pd.qcut(df["s"], 3, labels=["low", "mid", "high"], duplicates="drop")
        out = []
        means = []
        for lab in ["low", "mid", "high"]:
            seg = df["r"][q == lab]
            out.append(sharpe(seg) if len(seg) else float("nan"))
            means.append(1e4 * seg.mean() if len(seg) else float("nan"))
        print(f"{name:<20}{out[0]:>9.2f}{out[1]:>9.2f}{out[2]:>9.2f}   "
              f"{means[0]:>7.1f}{means[1]:>8.1f}{means[2]:>8.1f}")
    print("\n(high tercile strongly negative + low positive => that signal is a candidate gate)")


if __name__ == "__main__":
    main()
