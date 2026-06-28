"""Horizon test: is CT per-trade correctness predictable at LONGER horizons (h=21/63) even though
it's ~random at h=7? PRISM's signals are slow (MVRV/funding/fear-greed) so a slow outcome may be
more learnable than a noisy weekly one.

Honest design:
  - Label overlap deflates effective n by ~h, so OOS AUC variance GROWS with h -> report eff-n SE.
  - Late-2022 labels need forward room to realize at h=63 -> FeatureStore extended to mid-2023
    (classifier stays causal: trained <=2021).
  - Detector = LINEAR on CT's OWN covered panels (apples-to-apples with the h=7 baseline AUC 0.504;
    GBT just overfits — diag_gbt_interactions.py).
"""
from __future__ import annotations
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.signals.books.ct import CTBook
from src.signals.ml.meta_label import triple_barrier_label_matrix, label_from_path
from src.signals.ml.coverage import select_covered_columns, zero_impute

SYMBOLS = ["BTC","ETH","SOL","AVAX","LINK","XRP","DOT","DOGE","LTC","ADA",
           "BCH","UNI","NEAR","RUNE","ICP","AAVE","FIL","INJ"]
K, EMBARGO = 1.0, 14
TR_END, TE_START, TE_END = "2021-12-31", "2022-01-01", "2022-12-31"
HORIZONS = [7, 21, 63]


def _to_grid(df, grid):
    out = df.copy(); out.index = pd.Index([str(d)[:10] for d in out.index], name="date")
    return out.reindex(grid)


def _outcome_mix(s_b, rets, vol, h, k, dates):
    arr = rets.to_numpy(); pos = {d: i for i, d in enumerate(rets.index)}; cols = list(rets.columns)
    scale = math.sqrt(h / 365.0); mix = {"PT": 0, "SL": 0, "timeout": 0}
    for d in dates:
        i = pos.get(d)
        if i is None or i + 1 + h > len(rets.index):
            continue
        for j, a in enumerate(cols):
            s = s_b.at[d, a] if a in s_b.columns else np.nan
            v = vol.at[d, a] if a in vol.columns else np.nan
            if not np.isfinite(s) or s == 0 or not np.isfinite(v) or v <= 0:
                continue
            path = arr[i+1:i+1+h, j]
            if np.isnan(path).any():
                continue
            cum = (1.0 if s > 0 else -1.0) * np.cumsum(path); b = k * v * scale
            hit = next((c for c in cum if c >= b or c <= -b), None)
            mix["PT" if (hit is not None and hit >= b) else "SL" if hit is not None else "timeout"] += 1
    return mix


def main():
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", "2023-06-30")   # extended for h=63 realization
    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index
    vol = _to_grid(fs.parkinson_vol_panel(window=21), grid)
    s_ct = _to_grid(CTBook().compute(fs), grid)
    own_all = {k: _to_grid(v, grid) for k, v in CTBook().compute_panels(fs).items()}

    end_pos = int(grid.get_indexer([TR_END])[0])
    test_dates = grid[(grid >= TE_START) & (grid <= TE_END)]

    print("="*86)
    print("HORIZON TEST — CT correctness predictability vs label horizon h  (linear, own features)")
    print("="*86)
    print(f"{'h(days)':>7} {'base':>6} {'PT/SL/TO mix (train)':>26} {'maxCorr':>8} "
          f"{'trAUC':>6} {'oosAUC':>7} {'effN':>6} {'AUC_SE':>7} {'z(vs.5)':>8}")
    results = []
    for h in HORIZONS:
        train_dates = grid[: end_pos - h - EMBARGO + 1]
        y_tr = pd.Series(triple_barrier_label_matrix(s_ct, rets, vol, h, K, train_dates))
        y_te = pd.Series(triple_barrier_label_matrix(s_ct, rets, vol, h, K, test_dates))
        y_tr.index = y_tr.index.set_names(["date","asset"]); y_te.index = y_te.index.set_names(["date","asset"])

        mask = pd.Series(grid.isin(train_dates), index=grid)
        names = select_covered_columns(own_all, mask, 0.60)

        def stack(dates):
            X = pd.DataFrame({f: own_all[f].reindex(index=dates).stack() for f in names})
            X.index = X.index.set_names(["date","asset"]); return zero_impute(X)

        jtr = stack(train_dates).join(y_tr.rename("y"), how="inner").dropna(subset=["y"])
        jte = stack(test_dates).join(y_te.rename("y"), how="inner").dropna(subset=["y"])
        Xtr, ytr = jtr[names].to_numpy(), jtr["y"].astype(int).to_numpy()
        Xte, yte = jte[names].to_numpy(), jte["y"].astype(int).to_numpy()

        # univariate max |corr|
        yv = ytr.astype(float)
        maxcorr = max((0.0 if np.std(jtr[f]) < 1e-12 else abs(np.corrcoef(jtr[f].to_numpy(), yv)[0,1]))
                      for f in names)

        sc = StandardScaler().fit(Xtr)
        lin = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", solver="lbfgs").fit(sc.transform(Xtr), ytr)
        tr_auc = roc_auc_score(ytr, lin.predict_proba(sc.transform(Xtr))[:,1])
        oos_auc = roc_auc_score(yte, lin.predict_proba(sc.transform(Xte))[:,1])

        eff_n = len(jte) / h
        se = math.sqrt(0.25 / max(eff_n / 2, 1))
        z = (oos_auc - 0.5) / se
        mix = _outcome_mix(s_ct, rets, vol, h, K, train_dates)
        tot = sum(mix.values()) or 1
        mixstr = f"{mix['PT']/tot:.0%}/{mix['SL']/tot:.0%}/{mix['timeout']/tot:.0%}"
        print(f"{h:>7} {ytr.mean():>6.3f} {mixstr:>26} {maxcorr:>8.3f} "
              f"{tr_auc:>6.3f} {oos_auc:>7.3f} {int(eff_n):>6} {se:>7.3f} {z:>+8.1f}")
        results.append((h, oos_auc, se, z))

    print("-"*86)
    sig = [h for h, a, se, z in results if z > 2.0]
    if sig:
        print(f"SIGNAL at h={sig}: OOS AUC > 2 SE above 0.50. Correctness IS more predictable at that")
        print("horizon -> worth a proper nested-WF build (but it changes PRISM's holding period).")
    else:
        print("NO horizon rescues it: OOS AUC stays within ~2 SE of 0.50 at every h. Per-trade")
        print("correctness is unpredictable from these features regardless of horizon -> the null is")
        print("HORIZON-ROBUST. (Caveat: 1 book, 1 fold; effective n shrinks ~h so power falls with h.)")
    print("="*86)


if __name__ == "__main__":
    main()
