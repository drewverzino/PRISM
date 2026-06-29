"""Leverage / vol-target frontier: sweep base_vol_target on the canonical combined_e2_bv26 pipeline
and map CAGR / maxDD / Sharpe / realized-vol / gross-leverage / turnover.

The strategy currently runs at mean ~0.29x gross (spec) of a 2.0x budget — very under-levered. Since
CAGR ~= Sharpe x vol, raising the vol target is the most direct CAGR lever, bounded by drawdown
tolerance and by where vol-drag / the convex drawdown-delever / position caps start eroding Sharpe.
This finds the CAGR-optimal point and the CAGR-at-each-maxDD-budget. Net-of-cost (flat per-asset bps,
retail). All other knobs = the canonical defaults.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.pipeline_v4 import run_v4_pipeline

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]
FS_START, FS_END = "2020-01-01", "2026-06-30"
GATE = [2022, 2023, 2024]
VOL_TARGETS = [0.10, 0.15, 0.20, 0.26, 0.35, 0.45, 0.60, 0.80, 1.00]
DAY = 365.0  # crypto clock


def metrics(res):
    r = res.daily_returns.copy()
    r.index = pd.to_datetime(r.index)
    r = r.dropna()
    nav = (1 + r).cumprod()
    n = len(r)
    cagr = float(nav.iloc[-1] ** (DAY / n) - 1) if n > 5 and nav.iloc[-1] > 0 else float("nan")
    maxdd = float((nav / nav.cummax() - 1).min())
    vol = float(r.std() * math.sqrt(DAY))
    shr = float(r.mean() / r.std() * math.sqrt(DAY)) if r.std() else float("nan")
    # gross leverage from daily weights
    gl_mean = gl_max = float("nan")
    if res.daily_weights is not None and not res.daily_weights.empty:
        g = res.daily_weights.abs().sum(axis=1)
        gl_mean, gl_max = float(g.mean()), float(g.max())
    turn = float(res.turnover_per_rebal.mean()) if res.turnover_per_rebal is not None and len(res.turnover_per_rebal) else float("nan")
    # gate-only Sharpe
    g_r = r[r.index.year.isin(GATE)]
    gate_shr = float(g_r.mean() / g_r.std() * math.sqrt(DAY)) if len(g_r) > 5 and g_r.std() else float("nan")
    # per-year CAGR
    py = {}
    for y in sorted(set(r.index.year)):
        ry = r[r.index.year == y]
        py[y] = float((1 + ry).prod() - 1)
    return dict(cagr=cagr, maxdd=maxdd, vol=vol, sharpe=shr, gate_sharpe=gate_shr,
                gl_mean=gl_mean, gl_max=gl_max, turn=turn, calmar=cagr / abs(maxdd) if maxdd else float("nan"),
                per_year=py)


def main() -> None:
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, FS_START, FS_END)
    rows = []
    for bv in VOL_TARGETS:
        print(f"running base_vol_target={bv} ...", flush=True)
        res = run_v4_pipeline(fs, SYMBOLS, base_vol_target=bv)  # all else = canonical defaults
        m = metrics(res)
        rows.append((bv, m))
        print(f"  bv={bv}: CAGR {m['cagr']:.3f}  maxDD {m['maxdd']:.3f}  vol {m['vol']:.3f}  "
              f"Sharpe {m['sharpe']:.3f}  grossLev {m['gl_mean']:.2f}/{m['gl_max']:.2f}  turn {m['turn']:.3f}", flush=True)

    yrs = sorted(set().union(*[set(m['per_year']) for _, m in rows]))
    print("\n" + "=" * 110)
    print("LEVERAGE / VOL-TARGET FRONTIER — canonical combined_e2_bv26, net-of-cost (flat bps), 2020-present")
    print("=" * 110)
    print(f"{'volTgt':>6} {'CAGR':>7} {'maxDD':>7} {'realVol':>7} {'Sharpe':>7} {'gateShr':>7} "
          f"{'grossLev(mean/max)':>18} {'turn':>6} {'Calmar':>7}")
    for bv, m in rows:
        print(f"{bv:>6.2f} {m['cagr']:>7.3f} {m['maxdd']:>7.3f} {m['vol']:>7.3f} {m['sharpe']:>7.3f} "
              f"{m['gate_sharpe']:>7.3f} {m['gl_mean']:>8.2f}/{m['gl_max']:<8.2f} {m['turn']:>6.3f} {m['calmar']:>7.3f}")
    print("\nper-year CAGR:")
    print(f"{'volTgt':>6} " + " ".join(f"{y:>7}" for y in yrs))
    for bv, m in rows:
        print(f"{bv:>6.2f} " + " ".join(f"{m['per_year'].get(y, float('nan')):>7.2f}" for y in yrs))
    print("\n" + "=" * 110)
    print("READ: CAGR rises ~linearly with vol target until vol-drag / drawdown-delever / caps bite,")
    print("then flattens/declines while maxDD keeps growing. Pick the highest vol target whose maxDD is")
    print("within your tolerance (Calmar peak ~ the risk-adjusted-CAGR optimum). gross-lev shows headroom")
    print("vs the 2.0x cap. If realVol << volTgt, the sizer isn't hitting its own target (a separate fix).")
    print("=" * 110)


if __name__ == "__main__":
    main()
