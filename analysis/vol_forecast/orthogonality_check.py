"""Orthogonality check for the candidate HMM regime emissions.

Computes the Pearson correlation matrix of all emission columns produced by
``build_hmm_features`` with the four extra emissions appended, on the real
aligned feature frame (full history). The project's orthogonality gate rejects
any new emission whose |corr| >= 0.70 with an existing one (CLAUDE.md: the
0.70 rule is "not negotiable"). This is a pre-condition for adopting
``cross_asset_corr`` / ``vix_stress`` even if WFCV ticks up.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.store import DataStore
from src.data.features import FeatureStore
from src.regime.hmm import build_hmm_features
from scripts.run_cost_revalidation import DEFAULT_SYMBOLS, START, END, DB_PATH

BASE = ["apmem_innovation", "autocorr_lag5", "xs_dispersion",
        "funding_level", "signed_breadth"]
EXTRAS = ("vol_of_vol", "order_flow_imbalance", "cross_asset_corr", "vix_stress")

store = DataStore(DB_PATH)
fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start=START, end=END)

feats = build_hmm_features(fs, extra_features=EXTRAS)
print(f"feature frame: {feats.shape[0]} rows x {feats.shape[1]} cols, "
      f"{feats.index.min()} -> {feats.index.max()}")

corr = feats.corr(method="pearson")
pd.set_option("display.width", 200, "display.max_columns", 20,
              "display.float_format", lambda v: f"{v:+.3f}")
print("\n=== Pearson correlation matrix (all emissions) ===")
print(corr.round(3))

print("\n=== New-emission vs existing |corr| (gate = 0.70) ===")
existing = BASE + ["vol_of_vol", "order_flow_imbalance"]  # C_micro_regime base
for new in ("cross_asset_corr", "vix_stress"):
    sub = corr.loc[new, existing].drop(labels=[new], errors="ignore").abs()
    worst_name = sub.idxmax()
    worst = sub.max()
    verdict = "PASS" if worst < 0.70 else "FAIL (redundant)"
    print(f"  {new:20s} max|corr|={worst:+.3f} vs {worst_name:20s} -> {verdict}")
    for nm, v in sub.sort_values(ascending=False).head(3).items():
        print(f"      {nm:22s} {v:+.3f}")

store.close()
