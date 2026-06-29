"""Honest books baseline (combined_e2_bv26) over 2020-2026 at retail/$1M cost.

Reports the canonical pipeline's net-of-cost WFE picture for two cost models:
  - flat  : flat per-asset retail bps (NAV-independent; the $1M / low-impact regime)
  - emp1M : empirical size-aware market impact at cost_nav=$1,000,000

This is the actual 'most optimal realistic setup' per CLAUDE.md (combined_e2_bv26,
the BOOKS), NOT the ML-on-signals ensemble. Run for comparison against the ensemble.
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
FS_START, FS_END = "2020-01-01", "2026-06-30"
GATE = [2022, 2023, 2024]
DAY = 365.0


def summ(res, label):
    r = res.daily_returns.copy(); r.index = pd.to_datetime(r.index); r = r.dropna()
    nav = (1 + r).cumprod(); n = len(r)
    cagr = float(nav.iloc[-1] ** (DAY / n) - 1)
    maxdd = float((nav / nav.cummax() - 1).min())
    vol = float(r.std() * math.sqrt(DAY))
    shr = float(r.mean() / r.std() * math.sqrt(DAY)) if r.std() else float("nan")
    # geometric (log) Sharpe for honesty alongside arithmetic
    lr = np.log1p(r)
    gshr = float(lr.mean() / lr.std() * math.sqrt(DAY)) if lr.std() else float("nan")
    g = r[r.index.year.isin(GATE)]
    gate = float(g.mean() / g.std() * math.sqrt(DAY)) if len(g) > 5 and g.std() else float("nan")
    py = {y: float((1 + r[r.index.year == y]).prod() - 1) for y in sorted(set(r.index.year))}
    psh = {y: (float(r[r.index.year == y].mean() / r[r.index.year == y].std() * math.sqrt(DAY))
               if r[r.index.year == y].std() else float("nan")) for y in sorted(set(r.index.year))}
    turn = float(res.turnover_per_rebal.mean()) if getattr(res, "turnover_per_rebal", None) is not None and len(res.turnover_per_rebal) else float("nan")
    # weekly bootstrap CI of Sharpe
    wk = (1 + r).resample("W-FRI").prod() - 1
    a = wk.values; rng = np.random.default_rng(0); m = len(a)
    boots = [float(np.mean(s := a[rng.integers(0, m, m)]) / np.std(s) * math.sqrt(52)) for _ in range(3000)]
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    return dict(label=label, cagr=cagr, maxdd=maxdd, vol=vol, sharpe=shr, geo_sharpe=gshr,
                gate=gate, turn=turn, ci_lo=lo, ci_hi=hi, per_year=py, per_year_sharpe=psh, n=n)


def main() -> None:
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, FS_START, FS_END)
    out = []
    print("running canonical books, flat retail bps ...", flush=True)
    out.append(summ(run_v4_pipeline(fs, SYMBOLS), "books/flat(retail)"))
    print("running canonical books, empirical impact @ cost_nav=$1,000,000 ...", flush=True)
    out.append(summ(run_v4_pipeline(fs, SYMBOLS, cost_model="empirical", cost_nav=1_000_000.0,
                                    participation_cap=0.10), "books/emp@$1M"))
    print("running canonical books, empirical impact @ cost_nav=$10,000,000 (reference) ...", flush=True)
    out.append(summ(run_v4_pipeline(fs, SYMBOLS, cost_model="empirical", cost_nav=10_000_000.0,
                                    participation_cap=0.10), "books/emp@$10M"))

    yrs = sorted(set().union(*[set(o["per_year"]) for o in out]))
    print("\n" + "=" * 104)
    print("CANONICAL BOOKS (combined_e2_bv26) — net-of-cost, 2020-2026, 18 assets")
    print("=" * 104)
    print(f"{'config':20} {'CAGR':>7} {'maxDD':>7} {'realVol':>7} {'Shrp(ar)':>8} {'Shrp(geo)':>9} {'gateShr':>7} {'turn':>6} {'boot95CI':>16}")
    for o in out:
        print(f"{o['label']:20} {o['cagr']:>7.3f} {o['maxdd']:>7.3f} {o['vol']:>7.3f} {o['sharpe']:>8.3f} "
              f"{o['geo_sharpe']:>9.3f} {o['gate']:>7.3f} {o['turn']:>6.3f} [{o['ci_lo']:>+5.2f},{o['ci_hi']:>+5.2f}]")
    print("\nper-year total return:")
    print(f"{'config':20} " + " ".join(f"{y:>7}" for y in yrs))
    for o in out:
        print(f"{o['label']:20} " + " ".join(f"{o['per_year'].get(y, float('nan')):>7.2f}" for y in yrs))
    print("\nper-year Sharpe (arith):")
    print(f"{'config':20} " + " ".join(f"{y:>7}" for y in yrs))
    for o in out:
        print(f"{o['label']:20} " + " ".join(f"{o['per_year_sharpe'].get(y, float('nan')):>7.2f}" for y in yrs))
    print("=" * 104)
    print(f"n_days={out[0]['n']}.  flat bps is NAV-independent -> the $1M retail number.  emp@$1M shows")
    print("size-aware impact at $1M AUM (≈ negligible vs $10M).  This is the BOOKS, not the ML ensemble.")
    print("=" * 104)


if __name__ == "__main__":
    main()
