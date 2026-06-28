"""Why is meta-label AUC ~= 0.50? Diagnose: labels vs autocorrelation vs feature-orthogonality.

Runs on CT (cleanest book), fit window <=2021, eval 2022 — the demo fold from notebook 14.
Five diagnostics, each answering a specific sub-question:

  A. TRAIN vs TEST AUC      -> overfit gap? (train>>test => autocorrelation/small-sample;
                               train~test~0.5 => labels not learnable from these features)
  B. Label autocorrelation  -> overlapping h=7 windows => low uniqueness (the AFML concurrency issue)
  C. Cross-sectional degeneracy -> are labels mostly a single market-wide series, not 18 asset bets?
  D. Univariate feature->label  -> do the book's own features carry ANY marginal info about correctness?
  E. Positive control (leaky)   -> signed fwd return should give AUC~1 (proves pipeline detects signal)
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
from src.signals.ml.meta_label import triple_barrier_label_matrix
from src.signals.ml.coverage import select_covered_columns, zero_impute

SYMBOLS = ["BTC","ETH","SOL","AVAX","LINK","XRP","DOT","DOGE","LTC","ADA",
           "BCH","UNI","NEAR","RUNE","ICP","AAVE","FIL","INJ"]
H, K, EMBARGO = 7, 1.0, 14
TR_END, TE_START, TE_END = "2021-12-31", "2022-01-01", "2022-12-31"


def _to_grid(df, grid):
    out = df.copy(); out.index = pd.Index([str(d)[:10] for d in out.index], name="date")
    return out.reindex(grid)


def _stack(panels, names, dates):
    return pd.DataFrame({f: panels[f].reindex(index=dates).stack() for f in names})


def main():
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", TE_END)
    ct = CTBook()
    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index
    vol = _to_grid(fs.parkinson_vol_panel(window=21), grid)
    s_b = _to_grid(ct.compute(fs), grid)
    panels = {k: _to_grid(v, grid) for k, v in ct.compute_panels(fs).items()}

    end_pos = int(grid.get_indexer([TR_END])[0])
    train_dates = grid[: end_pos - H - EMBARGO + 1]
    test_dates = grid[(grid >= TE_START) & (grid <= TE_END)]

    # Labels
    y_tr = pd.Series(triple_barrier_label_matrix(s_b, rets, vol, H, K, train_dates))
    y_tr.index = y_tr.index.set_names(["date", "asset"])
    y_te = pd.Series(triple_barrier_label_matrix(s_b, rets, vol, H, K, test_dates))
    y_te.index = y_te.index.set_names(["date", "asset"])

    mask = pd.Series(grid.isin(train_dates), index=grid)
    names = select_covered_columns(panels, mask, 0.60)

    Xtr = zero_impute(_stack(panels, names, train_dates)); Xtr.index = Xtr.index.set_names(["date","asset"])
    Xte = zero_impute(_stack(panels, names, test_dates));  Xte.index = Xte.index.set_names(["date","asset"])
    jtr = Xtr.join(y_tr.rename("y"), how="inner").dropna(subset=["y"])
    jte = Xte.join(y_te.rename("y"), how="inner").dropna(subset=["y"])

    sc = StandardScaler().fit(jtr[names].to_numpy())
    model = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", solver="lbfgs")
    model.fit(sc.transform(jtr[names].to_numpy()), jtr["y"].astype(int).to_numpy())
    p_tr = model.predict_proba(sc.transform(jtr[names].to_numpy()))[:, 1]
    p_te = model.predict_proba(sc.transform(jte[names].to_numpy()))[:, 1]

    print("="*72)
    print("CT meta-label diagnostics  (fit <=2021, eval 2022; H=7)")
    print("="*72)
    print(f"train labels n={len(jtr)}, base_rate={jtr['y'].mean():.3f} | "
          f"test labels n={len(jte)}, base_rate={jte['y'].mean():.3f} | n_features={len(names)}")

    # --- A. TRAIN vs TEST AUC ---
    auc_tr = roc_auc_score(jtr["y"], p_tr)
    auc_te = roc_auc_score(jte["y"], p_te)
    print("\n[A] TRAIN vs TEST AUC (the discriminating test)")
    print(f"    train AUC = {auc_tr:.3f}   test AUC = {auc_te:.3f}   gap = {auc_tr-auc_te:+.3f}")
    if auc_tr < 0.55:
        print("    -> TRAIN AUC ~0.5: the features barely fit the labels even IN-SAMPLE.")
        print("       Cause is FEATURE<->LABEL ORTHOGONALITY ('it's the labels'), NOT overfitting.")
    elif auc_tr - auc_te > 0.10:
        print("    -> TRAIN high, TEST ~0.5: model fits but does not generalize.")
        print("       Cause is SMALL EFFECTIVE SAMPLE / AUTOCORRELATION ('it's the autocorrelation').")
    else:
        print("    -> modest fit, modest generalization gap; see B-D for the dominant cause.")

    # --- B. Label autocorrelation / uniqueness ---
    print("\n[B] Label autocorrelation (overlapping h=7 windows -> low uniqueness?)")
    lab_panel = y_tr.unstack()  # date x asset
    acf = []
    for lag in range(1, 11):
        cors = []
        for a in lab_panel.columns:
            s = lab_panel[a].dropna()
            if len(s) > lag + 20:
                cors.append(s.autocorr(lag))
        acf.append(np.nanmean(cors))
    print("    mean per-asset label autocorr by lag (days):")
    print("    " + "  ".join(f"L{l}:{v:+.2f}" for l, v in zip(range(1, 11), acf)))
    # crude average-uniqueness proxy: 1 / mean run-length implied by lag-1 acf is messy;
    # report the AFML-style upper bound: with daily labels of span h, max avg uniqueness ~ 1/h.
    print(f"    triple-barrier span h={H} => AFML max avg-uniqueness ~ 1/h = {1/H:.2f} "
          f"(effective n ~ {int(len(jtr)/H)} of {len(jtr)})")

    # --- C. Cross-sectional degeneracy ---
    print("\n[C] Cross-sectional label degeneracy (one market series, or 18 asset bets?)")
    lp = lab_panel.dropna(how="all")
    daily_mean = lp.mean(axis=1)
    # share of total label variance explained by the cross-sectional daily mean
    total_var = np.nanvar(lp.to_numpy())
    resid = lp.sub(daily_mean, axis=0)
    resid_var = np.nanvar(resid.to_numpy())
    share_market = 1 - resid_var / total_var if total_var > 0 else float("nan")
    # mean pairwise correlation of per-asset label series
    pw = lp.corr().to_numpy()
    mean_pw = np.nanmean(pw[np.triu_indices_from(pw, k=1)])
    print(f"    variance share from market-wide daily mean = {share_market:.2f}")
    print(f"    mean pairwise label correlation across assets = {mean_pw:.2f}")
    if share_market > 0.5 or mean_pw > 0.5:
        print("    -> labels are largely MARKET-WIDE; per-asset features can't encode a common binary.")

    # --- D. Univariate feature -> label association ---
    print("\n[D] Univariate feature->label association (point-biserial corr, train)")
    yv = jtr["y"].astype(float).to_numpy()
    rows = []
    for f in names:
        xv = jtr[f].to_numpy()
        if np.std(xv) < 1e-12:
            r = 0.0
        else:
            r = float(np.corrcoef(xv, yv)[0, 1])
        rows.append((f, r))
    for f, r in sorted(rows, key=lambda t: -abs(t[1])):
        print(f"    {f:24s} corr(feature, label) = {r:+.3f}")
    print(f"    max |corr| = {max(abs(r) for _, r in rows):.3f}  "
          f"(near 0 => features carry no marginal info about correctness)")

    # --- E. Positive control: leaky signed forward return ---
    print("\n[E] Positive control — leaky feature (signed h-day fwd return); expect AUC ~ 1.0")
    arr = rets.to_numpy(); pos_of = {d: i for i, d in enumerate(grid)}; cols = list(rets.columns)
    def signed_fwd(idx):
        out = {}
        for (d, a) in idx:
            i = pos_of[d]; j = cols.index(a)
            s = s_b.at[d, a]
            out[(d, a)] = (1.0 if s > 0 else -1.0) * float(np.nansum(arr[i+1:i+1+H, j]))
        return pd.Series(out)
    fwd_tr = signed_fwd(jtr.index); fwd_te = signed_fwd(jte.index)
    m2 = LogisticRegression(max_iter=2000).fit(fwd_tr.to_numpy().reshape(-1,1), jtr["y"].astype(int))
    a_tr = roc_auc_score(jtr["y"], m2.predict_proba(fwd_tr.to_numpy().reshape(-1,1))[:,1])
    a_te = roc_auc_score(jte["y"], m2.predict_proba(fwd_te.to_numpy().reshape(-1,1))[:,1])
    print(f"    leaky train AUC = {a_tr:.3f}   leaky test AUC = {a_te:.3f}")
    print("    -> if ~1.0, the label is well-formed and the pipeline DOES detect signal when present;")
    print("       so the causal-feature AUC~0.5 is a REAL null, not a broken measurement.")
    print("="*72)


if __name__ == "__main__":
    main()
