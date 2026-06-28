"""DECISIVE CADENCE TEST (2026-06-28): does deciding DAILY (vs weekly) on the SAME 7-day book
signal add net-of-cost Sharpe? Tests the Garleanu-Pedersen "glide toward a 7-day aim portfolio"
framework directly. Everything fixed (signal, regime, IC routing, empirical $1M cost, daily-mode
MTM machinery) — ONLY the rebalance cadence and the sizer vary.

2x2 + production reference:
  weekly (max_interval=7, cusum off) x {carver, cvx}
  daily  (max_interval=1, cusum off) x {carver, cvx}
  prod_default (cusum + 14d, carver)  -- reference

Framework claim: daily+cvx-glide > weekly+carver. Prior (from Exp D / h=1): it won't.
Decision rule: only a clear net-of-cost win for daily+cvx (gate AND CI-lower AND not-worse turnover)
justifies the whole daily program (and the 12-family feature mapping). A tie/loss => it's a cadence
problem, not a feature problem; stay weekly.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.pipeline_v4 import run_v4_pipeline

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]
OOS_START, OOS_END = "2022-01-01", "2026-06-30"
GATE_YEARS = [2022, 2023, 2024]
ALL_YEARS = [2022, 2023, 2024, 2025, 2026]
NAV = 1_000_000.0


def _weekly(d):
    return d.resample("W-FRI").sum()


def _sharpe(d):
    w = _weekly(d)
    return float(w.mean() / w.std() * math.sqrt(52)) if len(w) > 2 and w.std() else 0.0


def _maxdd(d):
    eq = d.cumsum()
    return float((eq - eq.cummax()).min())


def _bootstrap_ci(weekly_ret, n=2000, block=4, seed=0):
    w = np.asarray(weekly_ret.dropna(), dtype=float)
    if len(w) < 2 * block:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(len(w) / block))
    sh = []
    for _ in range(n):
        starts = rng.integers(0, len(w), nb)
        idx = np.concatenate([(np.arange(s, s + block) % len(w)) for s in starts])[: len(w)]
        s = w[idx]
        sh.append(s.mean() / s.std() * math.sqrt(52) if s.std() > 1e-12 else 0.0)
    return (float(np.percentile(sh, 2.5)), float(np.percentile(sh, 97.5)))


# NOTE: enable_cusum_gating=False hardcodes a 7-day rebalance (pipeline_v4.py:1219), ignoring
# max_rebal_interval_days. Genuine DAILY decision => enable_cusum_gating=True + max_rebal_interval_days=1
# (the time-elapsed branch fires every day). The crude no-trade band rebal_threshold=0.02 is dropped to 0
# for the cvx-glide arms so the cvx turnover penalty is the SOLE turnover control (the GP glide).
CONFIGS = [
    ("prod_weekly(bench)", dict(sizer="carver")),  # cusum + 14d = the real production book
    ("weekly_7d_nocusum", dict(max_rebal_interval_days=7, enable_cusum_gating=False,
                               regime_conditional_cusum=None, sizer="carver")),
    ("daily_cvx_glide", dict(max_rebal_interval_days=1, enable_cusum_gating=True,
                             rebal_threshold=0.0, sizer="cvx")),
    ("daily_cvx_band", dict(max_rebal_interval_days=1, enable_cusum_gating=True,
                            rebal_threshold=0.02, sizer="cvx")),
    ("daily_carver_churn", dict(max_rebal_interval_days=1, enable_cusum_gating=True,
                                rebal_threshold=0.0, sizer="carver")),
]


def main():
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", OOS_END)
    common = dict(enable_daily_mode=True, cost_model="empirical", cost_nav=NAV, participation_cap=0.10)

    def oosret(res):
        d = res.daily_returns.copy()
        d.index = pd.to_datetime(d.index)
        return d[(d.index >= pd.Timestamp(OOS_START)) & (d.index <= pd.Timestamp(OOS_END))]

    def turn(res):
        t = res.turnover_per_rebal
        if t is None or t.empty:
            return float("nan")
        t = t.copy(); t.index = pd.to_datetime(t.index)
        o = t[(t.index >= pd.Timestamp(OOS_START)) & (t.index <= pd.Timestamp(OOS_END))]
        # annualize turnover: per-rebal mean x rebals/yr (approximate via count over span)
        n_yr = max(1e-9, (o.index.max() - o.index.min()).days / 365.0)
        return float(o.sum() / n_yr) if len(o) else float("nan")

    g = lambda d, yrs: _sharpe(d[d.index.year.isin(yrs)])

    print("=" * 104)
    print(f"CADENCE TEST — same 7-day book signal, vary cadence x sizer, net-of-cost ${NAV:,.0f} weekly Sharpe")
    print("=" * 104)
    print(f"{'config':16} {'gate2224':>9} {'full2226':>9} {'CI(full)':>15} {'maxDD':>7} {'turn/yr':>8} | "
          + " ".join(f"{y:>6}" for y in ALL_YEARS))
    rows = {}
    for name, cfg in CONFIGS:
        print(f"  running {name} ...", flush=True)
        res = run_v4_pipeline(fs, SYMBOLS, **{**common, **cfg})
        dm = oosret(res)
        ci = _bootstrap_ci(_weekly(dm))
        rows[name] = (g(dm, GATE_YEARS), g(dm, ALL_YEARS), ci, _maxdd(dm), turn(res),
                      [g(dm, [y]) for y in ALL_YEARS])
    print("-" * 104)
    for name in [c[0] for c in CONFIGS]:
        gate, full, ci, dd, tn, py = rows[name]
        print(f"{name:16} {gate:>9.3f} {full:>9.3f} [{ci[0]:>5.2f},{ci[1]:>5.2f}] {dd:>7.3f} {tn:>8.2f} | "
              + " ".join(f"{v:>6.2f}" for v in py))
    print("=" * 104)
    wk = rows["prod_weekly(bench)"]; dc = rows["daily_cvx_glide"]
    verdict = ("DAILY+CVX-GLIDE BEATS THE PRODUCTION WEEKLY BOOK" if (dc[0] > wk[0] and dc[2][0] >= wk[2][0])
               else "production weekly book wins -> daily cadence does not pay; it's cadence, not features")
    print(f"VERDICT: {verdict}")
    print(f"  daily_cvx_glide gate {dc[0]:.3f} (CI-lo {dc[2][0]:.2f}, turn/yr {dc[4]:.1f}) vs "
          f"prod_weekly gate {wk[0]:.3f} (CI-lo {wk[2][0]:.2f}, turn/yr {wk[4]:.1f})")
    print("=" * 104)


if __name__ == "__main__":
    main()
