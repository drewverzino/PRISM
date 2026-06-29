"""Two deployable, ML-free levers quantified together on the production pipeline (vt=0.26, current):

(1) rebal_threshold (no-trade band) sweep — Carver sizer. Higher threshold => fewer rebalances =>
    lower turnover/cost, at the cost of more tracking drift (stale positions). Finds the cost-saving
    sweet spot.
(2) idle-cash yield — at mean ~0.6x gross and ~10% perp margin, ~94% of NAV sits idle as collateral.
    Modeled (spec sec 8.2/8.3): idle_frac_t = 1 - gross_t * margin_rate; idle earns (DFF - 10bps)/365.
    DFF = annual-average effective fed funds (public; productionize via a real FRED DFF fetch).

Reports CAGR/maxDD/Sharpe/turnover for each rebal_threshold, WITHOUT and WITH idle-cash yield, so the
net deployable CAGR is explicit. Net-of-cost (flat per-asset bps, retail), 2020-present.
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
from scripts.auto.lev_sweep import SYMBOLS, FS_START, FS_END

VT = 0.26
REBAL_THRESH = [0.02, 0.04, 0.06, 0.08, 0.10, 0.15]
MARGIN_RATE = 0.10
DAY = 365.0
# annual-average effective fed funds rate (public; idle cash earns DFF - 10bps spread)
DFF = {2020: 0.0036, 2021: 0.0008, 2022: 0.0168, 2023: 0.0503,
       2024: 0.0513, 2025: 0.0430, 2026: 0.0430}
SPREAD = 0.0010


def met(r):
    r = r.dropna(); nav = (1 + r).cumprod(); n = len(r)
    return (float(nav.iloc[-1] ** (DAY / n) - 1), float((nav / nav.cummax() - 1).min()),
            float(r.mean() / r.std() * math.sqrt(DAY)) if r.std() else 0.0)


def main() -> None:
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, FS_START, FS_END)
    rows = []
    for rt in REBAL_THRESH:
        print(f"running rebal_threshold={rt} ...", flush=True)
        res = run_v4_pipeline(fs, SYMBOLS, base_vol_target=VT, rebal_threshold=rt)
        r = res.daily_returns.copy(); r.index = pd.to_datetime(r.index); r = r.dropna()
        gross = res.daily_weights.abs().sum(axis=1)
        gross.index = pd.to_datetime(gross.index)
        gross = gross.reindex(r.index).ffill().fillna(0.0)
        idle_frac = (1.0 - gross * MARGIN_RATE).clip(0.0, 1.0)
        rf_daily = pd.Series([(DFF.get(d.year, 0.043) - SPREAD) / DAY for d in r.index], index=r.index)
        r_idle = r + idle_frac * rf_daily
        turn = float(res.turnover_per_rebal.mean()) if res.turnover_per_rebal is not None and len(res.turnover_per_rebal) else float("nan")
        n_rebal = int(len(res.turnover_per_rebal)) if res.turnover_per_rebal is not None else 0
        rows.append((rt, met(r), met(r_idle), turn, n_rebal, float(idle_frac.mean())))
        c0 = met(r); ci = met(r_idle)
        print(f"  rt={rt}: CAGR {c0[0]:.3f}->(+idle){ci[0]:.3f}  maxDD {c0[1]:.3f}  Sharpe {c0[2]:.2f}->{ci[2]:.2f}  "
              f"turn {turn:.3f}  rebals {n_rebal}", flush=True)

    print("\n" + "=" * 104)
    print(f"REBAL_THRESHOLD (no-trade band) + IDLE-CASH YIELD — production Carver, vt={VT}, 2020-present")
    print("=" * 104)
    print(f"{'rebalThr':>8} {'rebals':>6} {'turn':>6} {'idleFrac':>8} | "
          f"{'CAGR':>6} {'maxDD':>7} {'Sharpe':>7} || {'CAGR+idle':>9} {'Sharpe+idle':>11}")
    base = None
    for rt, m0, mi, turn, nreb, idlef in rows:
        if rt == 0.02: base = (m0, mi, turn)
        print(f"{rt:>8.2f} {nreb:>6} {turn:>6.3f} {idlef:>8.3f} | "
              f"{m0[0]:>6.3f} {m0[1]:>7.3f} {m0[2]:>7.2f} || {mi[0]:>9.3f} {mi[2]:>11.2f}")
    if base:
        print(f"\nidle-cash uplift @ current (rebal 0.02): CAGR {base[0][0]:.3f} -> {base[1][0]:.3f} "
              f"(+{(base[1][0]-base[0][0])*100:.1f}pp), Sharpe {base[0][2]:.2f} -> {base[1][2]:.2f}")
    print("=" * 104)
    print("READ: raising rebal_threshold cuts turnover/cost (CAGR up until tracking-drift dominates).")
    print("idle-cash adds a near-free CAGR uplift (front-loaded to high-rate 2023-26). Combine the two.")
    print("Idle uplift is approximate (annual-avg DFF); productionize with a real FRED DFF series.")
    print("=" * 104)


if __name__ == "__main__":
    main()
