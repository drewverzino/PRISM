"""Overnight E2 — model selection by BLEND Sharpe (the deployable metric).

For each model {linear(ridge), elastic_net, gbt}: regime-augmented + per-fold ICIR filter
(nested-WF), then measure ML standalone, corr to books, and the books+ML blend (50/50 + inv-vol)
at $25K (cvx + empirical). Books + noise placebo computed once. The winner is the model whose
orthogonal sleeve maximizes the BLEND, not the standalone.

Usage: uv run python scripts/exp_blend_by_model.py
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
from src.signals.ml.daily_harness.nested_wf import nested_wf_oos  # noqa: E402
from src.signals.ml.daily_harness.pipeline_eval import predictions_to_forecast  # noqa: E402
from src.signals.ml.daily_harness.regime_features import augment_with_regime, regime_posterior_panel  # noqa: E402
from src.signals.ml.feature_pool.library import build_combined_feature_library  # noqa: E402

EVAL_KW = dict(sizer="cvx", cost_model="empirical", cost_nav=25_000, participation_cap=0.10)
SPANS = [1, 5, 10, 21, 42]
K_GRID = (50, 150, None)
MODELS = ["linear", "elastic_net", "gbt"]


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

    # Compute each model's OOS forecast first to fix a common oos_start
    forecasts = {}
    for m in MODELS:
        lib = augment_with_regime(base, post, DEFAULT_SYMBOLS, interactions=(m != "gbt"))
        X, y = build_pooled_dataset(lib, rp, h=1, target="vol_scaled", vol_panel=vp)
        oos, choices = nested_wf_oos(X, y, rp, model=m, spans=SPANS, n_outer=5, k_grid=K_GRID)
        if not oos.empty:
            forecasts[m] = (predictions_to_forecast(oos), choices)
    oos_start = min(f.index.min() for f, _ in forecasts.values())

    r_books = econ(None, oos_start)
    rng = np.random.default_rng(0)
    any_fc = next(iter(forecasts.values()))[0]
    r_noise = econ(predictions_to_forecast(
        pd.DataFrame(rng.normal(0, 1, any_fc.shape), index=any_fc.index, columns=any_fc.columns)), oos_start)

    print(f"\n## E2 model selection by BLEND @ $25K ({len(r_books)} OOS days from {oos_start})\n")
    print(f"books standalone = {sharpe(r_books):.3f}  CI {bootstrap_sharpe_ci(r_books)}")
    print(f"noise 50/50 blend = {sharpe(0.5*r_noise.reindex(r_books.index)+0.5*r_books):.3f} (placebo)\n")
    print(f"{'model':<14}{'ML std':>9}{'corr':>8}{'50/50':>9}{'inv-vol':>9}{'blend CI':>22}")
    for m in MODELS:
        if m not in forecasts:
            continue
        rm = econ(forecasts[m][0], oos_start)
        df = pd.concat({"b": r_books, "m": rm}, axis=1).dropna()
        c = df["m"].corr(df["b"])
        b50 = 0.5 * df["m"] + 0.5 * df["b"]
        va, vb = df["m"].std(), df["b"].std()
        wa = (1 / va) / ((1 / va) + (1 / vb))
        biv = wa * df["m"] + (1 - wa) * df["b"]
        print(f"{m:<14}{sharpe(df['m']):>9.3f}{c:>8.3f}{sharpe(b50):>9.3f}{sharpe(biv):>9.3f}"
              f"{str(bootstrap_sharpe_ci(b50)):>22}")
        print(f"   per-fold (K,span): {forecasts[m][1]}")


if __name__ == "__main__":
    main()
