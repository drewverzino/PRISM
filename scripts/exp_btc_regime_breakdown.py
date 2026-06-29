"""Overnight E9 — BTC up/down market-conditional breakdown (DIAGNOSTIC, no tuning).

E8 showed the blend fails 2021-2022. This asks the structural question: is the edge only
present in up-markets (fair-weather long-beta) or is it all-weather with one bad patch? Splits
OOS days by the sign of BTC's trailing 50-day return (causal, lagged), and reports books /
sleeve / blend mean daily return and Sharpe in each market state. Purely descriptive — nothing
is selected or tuned on this. Answers whether pursuing new data (options/IV) could plausibly fix
a *structural* bear weakness vs. the edge simply being long-beta.

Usage: uv run python scripts/exp_btc_regime_breakdown.py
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
from src.signals.ml.daily_harness.dynamic_blend import apply_blend, inv_vol_weight  # noqa: E402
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

    r_ml, r_books = econ(F), econ(None)
    idx = r_ml.index.intersection(r_books.index)
    r_ml, r_books = r_ml.reindex(idx), r_books.reindex(idx)
    r_blend = apply_blend(r_ml, r_books, inv_vol_weight(r_ml, r_books, window=63))

    # causal BTC trailing 50d trend sign (lagged 1d)
    btc = rp["BTC"].copy()
    btc.index = pd.to_datetime(btc.index)
    trend = btc.rolling(50).sum().shift(1).reindex(idx)
    up = trend > 0

    def block(mask, label):
        sub = {"books": r_books[mask], "sleeve": r_ml[mask], "blend": r_blend.reindex(idx)[mask]}
        n = int(mask.sum())
        print(f"\n{label}  (n={n} days, {100*n/len(idx):.0f}%)")
        print(f"{'stream':<10}{'Sharpe':>9}{'mean bps/d':>12}{'hit%':>8}")
        for k, s in sub.items():
            s = s.dropna()
            hit = 100 * (s > 0).mean() if len(s) else float("nan")
            print(f"{k:<10}{sharpe(s):>9.3f}{1e4*s.mean():>12.2f}{hit:>8.1f}")

    print(f"\n## E9 BTC up/down market-conditional breakdown @ $25K "
          f"({len(idx)} OOS days from {pd.Timestamp(oos_start).date()})")
    block(up.fillna(False), "BTC UP (50d trend > 0)")
    block((~up).fillna(False) & trend.notna(), "BTC DOWN (50d trend <= 0)")


if __name__ == "__main__":
    main()
