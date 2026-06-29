"""Overlay/orthogonality test: does the regime ML diversify the books?

Measures corr(ML returns, books returns) and whether a FIXED (pre-specified) blend
beats the books' net Sharpe, WITH a noise-placebo control. Prior PRISM ML-overlay
results were a mirage (cvx-demeaning artifact; even noise "won") — so a blend only
counts as real diversification if the ML blend beats the books AND the noise blend
does NOT. Run at $25K retail scale (where both strategies have net signal).

All return series are total-economic (idle cash added), restricted to the ML OOS window.
Usage: uv run python scripts/run_overlay_test.py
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
from src.signals.ml.daily_harness.regime_features import (  # noqa: E402
    augment_with_regime,
    regime_posterior_panel,
)
from src.signals.ml.feature_pool.library import build_combined_feature_library  # noqa: E402

EVAL_KW = dict(sizer="cvx", cost_model="empirical", cost_nav=25_000, participation_cap=0.10)


def main() -> None:
    fs = FeatureStore(DataStore(str(DB_PATH)), DEFAULT_SYMBOLS, "2020-09-01", "2026-06-26")
    rp = fs.log_returns_panel(1)
    vp = fs.parkinson_vol_panel(21)

    # ML OOS forecast: combined+regime pool, linear, nested-WF per-fold span (the validated model)
    post = regime_posterior_panel(fs, DEFAULT_SYMBOLS)
    lib = augment_with_regime(build_combined_feature_library(fs), post, DEFAULT_SYMBOLS, interactions=True)
    X, y = build_pooled_dataset(lib, rp, h=1, target="vol_scaled", vol_panel=vp)
    ml_oos, _ = nested_wf_oos(X, y, rp, model="linear", spans=[1, 5, 10, 21, 42], n_outer=5)
    ml_fc = predictions_to_forecast(ml_oos)
    oos_start = ml_oos.index.min()

    # noise placebo: same shape/dates, seeded
    rng = np.random.default_rng(0)
    noise = pd.DataFrame(rng.normal(0, 1, ml_oos.shape), index=ml_oos.index, columns=ml_oos.columns)
    noise_fc = predictions_to_forecast(noise)

    def econ(override):
        res = run_v4_pipeline(fs, DEFAULT_SYMBOLS, enable_daily_mode=True,
                              net_forecast_override=override, **EVAL_KW)
        e = add_idle_cash(res.daily_returns, res.daily_weights, rf_series=fs.risk_free_rate())
        e.index = pd.to_datetime(e.index)
        return e[e.index >= pd.Timestamp(oos_start)]

    df = pd.concat({"books": econ(None), "ml": econ(ml_fc), "noise": econ(noise_fc)}, axis=1).dropna()

    def blend5050(a):
        return 0.5 * df[a] + 0.5 * df["books"]

    def ivol(a):
        va, vb = df[a].std(), df["books"].std()
        wa = (1 / va) / ((1 / va) + (1 / vb))
        return wa * df[a] + (1 - wa) * df["books"]

    print(f"\n## Overlay/orthogonality test @ $25K  (OOS {oos_start} .. {df.index.max().date()}, {len(df)} days)\n")
    print(f"standalone Sharpe   books={sharpe(df['books']):.3f}   ml={sharpe(df['ml']):.3f}   noise={sharpe(df['noise']):.3f}")
    print(f"corr to books       ml={df['ml'].corr(df['books']):+.3f}   noise={df['noise'].corr(df['books']):+.3f}")
    print(f"50/50 blend Sharpe  ml+books={sharpe(blend5050('ml')):.3f}   noise+books={sharpe(blend5050('noise')):.3f}")
    print(f"inv-vol blend Sharpe ml+books={sharpe(ivol('ml')):.3f}   noise+books={sharpe(ivol('noise')):.3f}")
    print("\n> Real diversification iff ML-blend > books AND noise-blend does NOT exceed books.")


if __name__ == "__main__":
    main()
