"""HEAD-TO-HEAD (2026-06-28): the REAL books through the ACTUAL pipeline, Carver inverse-vol
(current default) vs the new optional cvx MVO sizer, net-of-cost at $1M weekly. Apples-to-apples:
identical signals/regime/IC-routing/cost machinery — ONLY the sizing block changes.

Decision rule (pre-registered): adopt cvx as default ONLY if it matches-or-beats Carver on the
gate Sharpe with comparable/lower turnover AND a bootstrap CI lower bound that isn't worse. A tie
favors KEEPING Carver (simpler, no solver/cov-estimation failure modes).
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


def main():
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", OOS_END)
    common = dict(enable_daily_mode=True, cost_model="empirical", cost_nav=NAV, participation_cap=0.10)

    print("running books with sizer=carver (current default) ...", flush=True)
    res_carver = run_v4_pipeline(fs, SYMBOLS, sizer="carver", **common)
    print("running books with sizer=cvx (optional MVO) ...", flush=True)
    res_cvx = run_v4_pipeline(fs, SYMBOLS, sizer="cvx", **common)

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
        return float(o.mean()) if len(o) else float("nan")

    g = lambda d, yrs: _sharpe(d[d.index.year.isin(yrs)])

    print("=" * 100)
    print(f"PIPELINE HEAD-TO-HEAD — REAL books, Carver vs cvx, net-of-cost, NAV=${NAV:,.0f}, weekly")
    print("=" * 100)
    print(f"{'sizer':10} {'gate2224':>9} {'full2226':>9} {'CI(full)':>15} {'maxDD':>7} {'turn':>6} | "
          + " ".join(f"{y:>6}" for y in ALL_YEARS))
    for name, res in [("carver", res_carver), ("cvx", res_cvx)]:
        dm = oosret(res)
        ci = _bootstrap_ci(_weekly(dm))
        print(f"{name:10} {g(dm, GATE_YEARS):>9.3f} {g(dm, ALL_YEARS):>9.3f} [{ci[0]:>5.2f},{ci[1]:>5.2f}] "
              f"{_maxdd(dm):>7.3f} {turn(res):>6.3f} | " + " ".join(f"{g(dm, [y]):>6.2f}" for y in ALL_YEARS),
              flush=True)
    print("=" * 100)
    print("DECISION: adopt cvx as default ONLY if it matches-or-beats carver gate + CI-lower with")
    print("          comparable/lower turnover. A tie keeps carver (simpler, no solver/cov failure modes).")
    print("=" * 100)


if __name__ == "__main__":
    main()
