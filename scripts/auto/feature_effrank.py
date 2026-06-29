"""Effective rank of the 292-feature pool — how many INDEPENDENT dimensions are really there?

Resolves "it feels wrong not to use all the features": estimates the feature-feature correlation
structure CAUSALLY (past-only windows, NO forward returns ever enter — this is purely about feature
redundancy) and reports the effective rank (# PCs for 90/95/99% of the variance) + the participation
ratio. If 292 features collapse to ~12-15 dimensions, the feature COUNT is redundancy, not information
— and the hand-built books already tap those dimensions.

Causal by construction:
  - features are causal (build_feature_library; ts_standardize applies shift(1)).
  - correlation/PCA estimated on PAST-ONLY windows (frozen 2020-21 like partition.py; + expanding
    windows ending earlier than 'now'), so the redundancy claim uses only information available then.
  - reported across windows to show it is a STABLE structural property, not a full-sample artifact.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.signals.ml.feature_pool import build_feature_library
from scripts.ensemble_families import FAMILIES, partition_specs

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]
# PAST-ONLY windows (each uses data available at/before its end date).
WINDOWS = [
    ("frozen 2020-2021", "2020-01-01", "2021-12-31"),
    ("expanding ->2022", "2018-01-01", "2022-12-31"),
    ("expanding ->2024", "2018-01-01", "2024-12-31"),
]
COV_MIN = 0.80  # require dense coverage on the window so the correlation is well estimated (no fill)


def _to_grid(df, grid):
    out = df.copy(); out.index = pd.Index([str(d)[:10] for d in out.index], name="date"); return out.reindex(grid)


def eff_rank(corr: np.ndarray):
    """Effective-rank metrics from a (features x features) correlation matrix."""
    eig = np.linalg.eigvalsh(corr)
    eig = np.sort(eig)[::-1]
    eig = eig[eig > 1e-10]
    tot = eig.sum()
    cum = np.cumsum(eig) / tot
    k = lambda q: int(np.searchsorted(cum, q) + 1)
    p = eig / tot
    participation = float(tot ** 2 / np.sum(eig ** 2))          # (Σλ)²/Σλ² — effective # factors
    entropy = float(np.exp(-np.sum(p * np.log(p))))             # spectral-entropy effective rank
    return k(0.90), k(0.95), k(0.99), participation, entropy, eig


def main() -> None:
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2018-01-01", "2026-06-30")
    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index
    pool = {n: _to_grid(df, grid) for n, df in build_feature_library(fs).items()}
    from src.signals.ml.feature_pool.registry import REGISTRY
    fam = partition_specs(REGISTRY)
    fam_of = {f: g for g in FAMILIES for f in fam[g]}

    print("=" * 96)
    print("EFFECTIVE RANK OF THE 292-FEATURE POOL — causal, past-only windows")
    print(f"({len(pool)} features total; correlation = Spearman on stacked asset-dates; no forward returns)")
    print("=" * 96)
    print(f"{'window':18} {'nFeat':>6} | {'PCs@90%':>8} {'PCs@95%':>8} {'PCs@99%':>8} "
          f"{'particip.':>10} {'entropy':>8}")
    last_eig = None
    last_feats = None
    for name, lo, hi in WINDOWS:
        win = grid[(grid >= lo) & (grid <= hi)]
        feats = [f for f in pool if pool[f].reindex(win).notna().mean().mean() >= COV_MIN]
        long = pd.DataFrame({f: pool[f].reindex(win).stack() for f in feats})
        long.index = long.index.set_names(["date", "asset"])
        R = np.array(long.rank().corr(method="pearson", min_periods=100).fillna(0.0).to_numpy(), copy=True)
        np.fill_diagonal(R, 1.0)
        k90, k95, k99, part, ent, eig = eff_rank(R)
        print(f"{name:18} {len(feats):>6} | {k90:>8} {k95:>8} {k99:>8} {part:>10.1f} {ent:>8.1f}")
        last_eig, last_feats = eig, feats

    # variance concentration on the most recent window
    cum = np.cumsum(last_eig) / last_eig.sum()
    print(f"\nVariance explained (expanding ->2024, {len(last_feats)} dense features):")
    for k in [1, 2, 3, 5, 10, 15, 20, 30, 50]:
        if k <= len(cum):
            print(f"  first {k:>2} PCs -> {cum[k-1]*100:>5.1f}% of total feature variance")

    # economic-family sizes for reference (the ~5 families / ~12 data families the books already use)
    sizes = {g: sum(1 for f in last_feats if fam_of.get(f) == g) for g in FAMILIES}
    print(f"\ndense-feature counts by economic family: {sizes}")
    print("=" * 96)
    print("READ: PCs@95% is the # of INDEPENDENT dimensions. If ~10-20 << 292, the feature COUNT is")
    print("redundancy (correlated re-expressions of the same ~12 data families), not new information —")
    print("and the hand-built books already tap those dimensions. The only way to ADD a dimension is a")
    print("genuinely NEW data family (e.g. options IV/skew), not more features of the existing data.")
    print("=" * 96)


if __name__ == "__main__":
    main()
