"""Validate the cvx-vs-carver Sharpe edge (vt=0.20, the risk-adjusted optimum): realized vol, per-year,
gate, 0-cost decomposition (cost-savings vs allocation), and bootstrap CI of the Sharpe difference.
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

VT = 0.20
GATE = [2022, 2023, 2024]
DAY = 365.0


def series(res):
    r = res.daily_returns.copy(); r.index = pd.to_datetime(r.index); return r.dropna()


def summ(r):
    nav = (1 + r).cumprod(); n = len(r)
    return dict(cagr=float(nav.iloc[-1] ** (DAY / n) - 1), maxdd=float((nav / nav.cummax() - 1).min()),
                vol=float(r.std() * math.sqrt(DAY)), sharpe=float(r.mean() / r.std() * math.sqrt(DAY)),
                gate=float((lambda g: g.mean() / g.std() * math.sqrt(DAY))(r[r.index.year.isin(GATE)])),
                per_year={y: float((1 + r[r.index.year == y]).prod() - 1) for y in sorted(set(r.index.year))})


def main() -> None:
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, FS_START, FS_END)
    zero = {s: 0.0 for s in SYMBOLS}
    runs = {}
    for sizer in ["carver", "cvx"]:
        for cost, ov in [("netcost", None), ("0cost", zero)]:
            print(f"running {sizer} {cost} ...", flush=True)
            res = run_v4_pipeline(fs, SYMBOLS, base_vol_target=VT, sizer=sizer, cost_bps_overrides=ov)
            runs[(sizer, cost)] = series(res)

    print("\n" + "=" * 96)
    print(f"CVX vs CARVER VALIDATION @ vol_target={VT} (net-of-cost, 2020-present)")
    print("=" * 96)
    print(f"{'config':16} {'CAGR':>6} {'maxDD':>7} {'realVol':>7} {'Sharpe':>7} {'gateShr':>7}")
    for k in [("carver", "netcost"), ("cvx", "netcost"), ("carver", "0cost"), ("cvx", "0cost")]:
        s = summ(runs[k])
        print(f"{k[0]+'/'+k[1]:16} {s['cagr']:>6.3f} {s['maxdd']:>7.3f} {s['vol']:>7.3f} {s['sharpe']:>7.3f} {s['gate']:>7.3f}")

    print("\ncost-savings vs allocation decomposition (Sharpe):")
    for cost in ["netcost", "0cost"]:
        ds = summ(runs[("cvx", cost)])['sharpe'] - summ(runs[("carver", cost)])['sharpe']
        print(f"  {cost:8}  cvx-carver ΔSharpe = {ds:+.3f}")
    print("  (if ΔSharpe at 0cost ~ 0 -> the edge is PURE cost savings; if still >0 -> allocation too)")

    print("\nper-year CAGR:")
    yrs = sorted(set(runs[("carver", "netcost")].index.year))
    print(f"{'config':16} " + " ".join(f"{y:>7}" for y in yrs))
    for k in [("carver", "netcost"), ("cvx", "netcost")]:
        s = summ(runs[k])
        print(f"{k[0]+'/'+k[1]:16} " + " ".join(f"{s['per_year'].get(y, float('nan')):>7.2f}" for y in yrs))

    # bootstrap CI of weekly Sharpe difference (cvx - carver), net-of-cost, paired by week
    rc = runs[("carver", "netcost")]; rx = runs[("cvx", "netcost")]
    wc = (1 + rc).resample("W-FRI").prod() - 1
    wx = (1 + rx).resample("W-FRI").prod() - 1
    idx = wc.index.intersection(wx.index)
    wc, wx = wc.reindex(idx).values, wx.reindex(idx).values
    gmask = pd.DatetimeIndex(idx).year.isin(GATE)

    def shr(a): return float(np.mean(a) / np.std(a) * math.sqrt(52)) if np.std(a) else 0.0
    def boot(a, b, n=3000, seed=0):
        rng = np.random.default_rng(seed); m = len(a)
        d = [shr(a[ix := rng.integers(0, m, m)]) - shr(b[ix]) for _ in range(n)]
        return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(np.mean([x > 0 for x in d]))
    lo_w, hi_w, p_w = boot(wx, wc)
    lo_g, hi_g, p_g = boot(wx[gmask], wc[gmask])
    print("\nbootstrap ΔSharpe (cvx - carver), net-of-cost:")
    print(f"  whole  {shr(wx)-shr(wc):+.3f}  95% [{lo_w:+.3f}, {hi_w:+.3f}]  P(cvx>carver)={p_w:.3f}")
    print(f"  gate   {shr(wx[gmask])-shr(wc[gmask]):+.3f}  95% [{lo_g:+.3f}, {hi_g:+.3f}]  P(cvx>carver)={p_g:.3f}")
    print("=" * 96)


if __name__ == "__main__":
    main()
