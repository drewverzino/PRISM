"""Univariate cross-sectional IC scan of every IMPLEMENTED feature vs forward 7d return.

Answers "are we leaving signal in unused features?" The 378-feature pool is a CATALOG; only 21
are wired (build_feature_library) + the 37 book panels = 56 implemented, and those 21 already
sample every data family (incl. all new-data sources). This ranks each feature's own OOS rank-IC
over the gate (2022-2024). If NO feature (esp. new-data) clears the ~0.03-0.05 noise band, more
features off the same 8 data families won't help.
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.signals.books.tf import TFBook
from src.signals.books.ct import CTBook
from src.signals.books.fc import FCBook
from src.signals.ml.feature_pool import build_feature_library

SYMBOLS = ["BTC","ETH","SOL","AVAX","LINK","XRP","DOT","DOGE","LTC","ADA",
           "BCH","UNI","NEAR","RUNE","ICP","AAVE","FIL","INJ"]
H = 7
GATE = ("2022-01-01", "2024-12-31")
# 21-registry features sourced from NEW data families (order-flow / perp / depth / RV / spread /
# exchange-flow / stablecoin / macro) — the "is there new information?" subset.
NEWDATA = {"taker_buy_ratio_trend_7d","perp_basis_level_14d","depth_imbalance_trend_7d",
           "rv_level_21d","spread_bps_z_7d","exchange_netflow_z_21d","stablecoin_growth_28d",
           "vix_momentum_21d","liq_net_z_7d","dvol_z_504","mvrv_z_504"}


def _to_grid(df, grid):
    out = df.copy(); out.index = pd.Index([str(d)[:10] for d in out.index], name="date")
    return out.reindex(grid)


def _ic(feat_panel, fwd_dm, dates):
    f = feat_panel.reindex(index=dates); r = fwd_dm.reindex(index=dates)
    ics = []
    for d in dates:
        a, b = f.loc[d], r.loc[d]
        m = a.notna() & b.notna()
        if m.sum() > 3 and a[m].nunique() > 2:
            ics.append(spearmanr(a[m], b[m]).statistic)
    return float(np.nanmean(ics)) if ics else float("nan")


def main():
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", "2025-03-31")
    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index

    panels = {}
    for src_name, src in [("lib", build_feature_library(fs)), ("tf", TFBook().compute_panels(fs)),
                          ("ct", CTBook().compute_panels(fs)), ("fc", FCBook().compute_panels(fs))]:
        for name, df in src.items():
            panels.setdefault(name, (_to_grid(df, grid), src_name))

    fwd = rets.rolling(H).sum().shift(-H)
    fwd_dm = fwd.sub(fwd.mean(axis=1), axis=0)
    gate_dates = grid[(grid >= GATE[0]) & (grid <= GATE[1])]

    rows = []
    for name, (panel, src_name) in panels.items():
        ic = _ic(panel, fwd_dm, gate_dates)
        tag = "NEW-DATA" if (name in NEWDATA or src_name == "lib" and name in NEWDATA) else \
              ("new?" if name in NEWDATA else "")
        rows.append((name, src_name, ic, "NEW-DATA" if name in NEWDATA else ""))
    rows.sort(key=lambda r: -abs(r[2]) if np.isfinite(r[2]) else 0)

    print("="*74)
    print(f"UNIVARIATE FEATURE IC SCAN — {len(rows)} implemented features vs fwd-{H}d XS return")
    print(f"gate {GATE[0]}..{GATE[1]} | noise band |IC|~0.02-0.03 | book IC ref ~0.02-0.05")
    print("="*74)
    print(f"{'rank':>4} {'feature':30} {'src':4} {'IC':>8}  {'newdata?':>9}")
    for i, (name, src_name, ic, tag) in enumerate(rows[:24], 1):
        print(f"{i:>4} {name:30} {src_name:4} {ic:>+8.4f}  {tag:>9}")
    print("    ...")
    finite = [r for r in rows if np.isfinite(r[2])]
    n_above = sum(1 for r in finite if abs(r[2]) > 0.03)
    nd = [r for r in finite if r[3] == "NEW-DATA"]
    print(f"\n  features with |IC| > 0.03: {n_above}/{len(finite)}")
    print(f"  max |IC| overall:        {max(abs(r[2]) for r in finite):.4f} ({max(finite,key=lambda r:abs(r[2]))[0]})")
    if nd:
        nd_best = max(nd, key=lambda r: abs(r[2]))
        print(f"  best NEW-DATA feature:   {nd_best[2]:+.4f} ({nd_best[0]})")
        print(f"  new-data |IC| range:     {min(abs(r[2]) for r in nd):.4f} .. {max(abs(r[2]) for r in nd):.4f}")
    print("\n  Read: the 270 un-transcribed features are MORE horizons of these SAME data families.")
    print("  If the best feature here is a momentum/funding feature ~0.05 and new-data ones sit in")
    print("  the noise band, transcribing the full pool adds collinear views, not information.")
    print("="*74)


if __name__ == "__main__":
    main()
