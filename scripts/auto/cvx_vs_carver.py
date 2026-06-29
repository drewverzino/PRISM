"""Faithful cvx-vs-Carver sizing comparison: swap ONLY the cross-sectional sizer inside the
production pipeline (all regime/CUSUM/drawdown/cost machinery identical), sweep vol targets, compare
frontiers. The carver column must reproduce scripts/auto/lev_sweep.py exactly (bit-exactness check on
the non-breaking default). cvx = cost-aware convex (turnover penalized in objective, same risk model).
Net-of-cost (flat per-asset bps, retail). Realistic expectation: cvx improves turnover/drawdown, not
return.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.pipeline_v4 import run_v4_pipeline
from scripts.auto.lev_sweep import SYMBOLS, FS_START, FS_END, metrics

VOL_TARGETS = [0.15, 0.20, 0.26, 0.35, 0.45]


def main() -> None:
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, FS_START, FS_END)
    rows = {"carver": [], "cvx": []}
    for sizer in ["carver", "cvx"]:
        for bv in VOL_TARGETS:
            print(f"running sizer={sizer} base_vol_target={bv} ...", flush=True)
            res = run_v4_pipeline(fs, SYMBOLS, base_vol_target=bv, sizer=sizer)
            m = metrics(res)
            rows[sizer].append((bv, m))
            print(f"  {sizer} bv={bv}: CAGR {m['cagr']:.3f} maxDD {m['maxdd']:.3f} Sharpe {m['sharpe']:.3f} "
                  f"turn {m['turn']:.3f} grossLev {m['gl_mean']:.2f}", flush=True)

    print("\n" + "=" * 100)
    print("CVX vs CARVER SIZER — same pipeline, swept vol target, net-of-cost, 2020-present")
    print("(carver column should match scripts/auto/lev_sweep.py exactly = bit-exact non-breaking default)")
    print("=" * 100)
    print(f"{'volTgt':>6} | {'CARVER: CAGR  maxDD  Shrp  Calmar turn':>40} | {'CVX: CAGR  maxDD  Shrp  Calmar turn':>40}")
    for i, bv in enumerate(VOL_TARGETS):
        c = rows["carver"][i][1]; x = rows["cvx"][i][1]
        print(f"{bv:>6.2f} | {c['cagr']:>6.3f} {c['maxdd']:>6.3f} {c['sharpe']:>5.2f} {c['calmar']:>6.3f} {c['turn']:>5.3f}"
              f"      | {x['cagr']:>6.3f} {x['maxdd']:>6.3f} {x['sharpe']:>5.2f} {x['calmar']:>6.3f} {x['turn']:>5.3f}")
    print("\nΔ (cvx - carver) at each vol target:")
    print(f"{'volTgt':>6} {'ΔCAGR':>7} {'ΔmaxDD':>7} {'ΔSharpe':>8} {'ΔCalmar':>8} {'Δturn':>7}")
    for i, bv in enumerate(VOL_TARGETS):
        c = rows["carver"][i][1]; x = rows["cvx"][i][1]
        print(f"{bv:>6.2f} {x['cagr']-c['cagr']:>+7.3f} {x['maxdd']-c['maxdd']:>+7.3f} "
              f"{x['sharpe']-c['sharpe']:>+8.3f} {x['calmar']-c['calmar']:>+8.3f} {x['turn']-c['turn']:>+7.3f}")
    print("=" * 100)
    print("READ: does cvx dominate the carver frontier (higher Calmar / lower turn / better maxDD at")
    print("each vol target)? If Δturn strongly negative + ΔCalmar/ΔmaxDD positive at ~no ΔCAGR cost,")
    print("cost-aware sizing is a real risk/cost win. If ~flat or worse, Carver is already efficient.")
    print("=" * 100)


if __name__ == "__main__":
    main()
