"""Smarter feature selection vs univariate top-K. Same causal walk-forward + XS return-sign target.
Methods (all selection fit on TRAIN only, per fold):
  univ_top25  : univariate |IC| top-25 -> L2                 (current baseline, redundancy-blind)
  elasticnet  : elastic-net on full pool (l1 zeros redundant, l2 handles collinearity) -> sparse
  cluster_rep : correlation-cluster the pool, keep best-IC representative per cluster -> L2
  pls         : supervised PLS latent factors (absorb collinearity) -> score
Reports OOS rank-IC (whole + per year), train-vs-OOS gap (overfit), and n_features used.
Ceiling note: selection reduces overfit / recovers the existing thin edge; it cannot create signal.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.signals.ml.feature_pool import build_feature_library

SYMBOLS = ["BTC","ETH","SOL","AVAX","LINK","XRP","DOT","DOGE","LTC","ADA",
           "BCH","UNI","NEAR","RUNE","ICP","AAVE","FIL","INJ"]
H, EMBARGO = 7, 14
OOS_START, OOS_END = "2022-01-01", "2026-06-30"
ALL_Y = [2022, 2023, 2024, 2025, 2026]


def _to_grid(df, grid):
    out = df.copy(); out.index = pd.Index([str(d)[:10] for d in out.index], name="date"); return out.reindex(grid)


def _rank_ic(score, fwd):
    df = pd.DataFrame({"s": score, "f": fwd}).dropna()
    ics = [spearmanr(g["s"], g["f"]).statistic for _, g in df.groupby(level="date")
           if g["s"].nunique() > 2 and g["f"].nunique() > 2]
    return float(np.nanmean(ics)) if ics else float("nan")


def main():
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", OOS_END)
    rets = fs.log_returns_panel(horizon=1).copy(); rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index
    fwd = rets.rolling(H).sum().shift(-H); fwd_dm = fwd.sub(fwd.mean(axis=1), axis=0)
    y = (fwd_dm > 0).astype(float).where(fwd_dm.notna())
    pool = {n: _to_grid(df, grid) for n, df in build_feature_library(fs).items()}

    oos = grid[(grid >= OOS_START) & (grid <= OOS_END)]
    refits = [str(d)[:10] for d in pd.Series(oos).groupby(pd.to_datetime(oos).to_period("M")).min().tolist()]

    def stack(names, dates):
        X = pd.DataFrame({f: pool[f].reindex(dates).stack() for f in names}); X.index = X.index.set_names(["date","asset"])
        return X.replace([np.inf,-np.inf], np.nan).fillna(0.0)

    METHODS = ["univ_top25", "elasticnet", "cluster_rep", "pls"]
    Pc = {m: pd.DataFrame(np.nan, index=grid, columns=rets.columns) for m in METHODS}
    tr_ic = {m: [] for m in METHODS}; nfe = {m: [] for m in METHODS}

    for i, r in enumerate(refits):
        seg_end = refits[i+1] if i+1 < len(refits) else None
        tr = grid[grid <= r]; tr = tr[: len(tr) - H - EMBARGO]
        names = [f for f in pool if pool[f].reindex(tr).notna().mean().mean() >= 0.50]
        ytr = y.reindex(tr).stack(); ytr.index = ytr.index.set_names(["date","asset"])
        J = stack(names, tr).join(ytr.rename("y"), how="inner").dropna(subset=["y"])
        yv = J["y"].astype(int).to_numpy(); Xall = J[names]
        seg = grid[(grid >= r) & ((grid < seg_end) if seg_end else (grid <= OOS_END))]
        Xseg = stack(names, seg)
        corr_uni = np.array([abs(np.corrcoef(Xall[f].to_numpy(), yv)[0,1]) if np.std(Xall[f])>1e-9 else 0 for f in names])

        for m in METHODS:
            if m == "univ_top25":
                sel = [names[j] for j in np.argsort(-corr_uni)[:25]]
                Xt, Xs = Xall[sel].to_numpy(), Xseg[sel].to_numpy()
                sc = StandardScaler().fit(Xt)
                clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(sc.transform(Xt), yv)
                ptr, pse = clf.predict_proba(sc.transform(Xt))[:,1], clf.predict_proba(sc.transform(Xs))[:,1]
                nfe[m].append(len(sel))
            elif m == "elasticnet":
                Xt, Xs = Xall.to_numpy(), Xseg.to_numpy()
                sc = StandardScaler().fit(Xt)
                clf = LogisticRegression(penalty="elasticnet", l1_ratio=0.5, C=0.05, solver="saga",
                                         max_iter=1500).fit(sc.transform(Xt), yv)
                ptr, pse = clf.predict_proba(sc.transform(Xt))[:,1], clf.predict_proba(sc.transform(Xs))[:,1]
                nfe[m].append(int((clf.coef_ != 0).sum()))
            elif m == "cluster_rep":
                C = np.corrcoef(Xall.to_numpy().T); C = np.nan_to_num(C)
                D = 1 - np.abs(C); np.fill_diagonal(D, 0.0)
                Z = linkage(squareform(D, checks=False), method="average")
                labels = fcluster(Z, t=0.5, criterion="distance")   # |corr|>0.5 => same cluster
                sel = []
                for cl in np.unique(labels):
                    idx = np.where(labels == cl)[0]
                    sel.append(names[idx[np.argmax(corr_uni[idx])]])
                Xt, Xs = Xall[sel].to_numpy(), Xseg[sel].to_numpy()
                sc = StandardScaler().fit(Xt)
                clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(sc.transform(Xt), yv)
                ptr, pse = clf.predict_proba(sc.transform(Xt))[:,1], clf.predict_proba(sc.transform(Xs))[:,1]
                nfe[m].append(len(sel))
            else:  # pls
                Xt, Xs = Xall.to_numpy(), Xseg.to_numpy()
                sc = StandardScaler().fit(Xt)
                pls = PLSRegression(n_components=5).fit(sc.transform(Xt), yv - yv.mean())
                ptr = pls.predict(sc.transform(Xt)).ravel(); pse = pls.predict(sc.transform(Xs)).ravel()
                nfe[m].append(5)
            tr_ic[m].append(_rank_ic(pd.Series(ptr, index=Xall.index), fwd_dm.reindex(tr).stack().reindex(Xall.index)))
            Pc[m].loc[seg] = pd.Series(pse, index=Xseg.index).unstack().reindex(index=seg, columns=rets.columns).values

    print("="*82)
    print("SMARTER FEATURE SELECTION vs univariate top-K (XS return-sign, walk-forward)")
    print("="*82)
    print(f"{'method':12} {'nfeat':>6} {'wholeIC':>8} | {'2022':>6} {'2023':>6} {'2024':>6} {'2025':>6} {'2026':>6} | {'trainIC':>8} {'gap':>6}")
    for m in METHODS:
        P = Pc[m]
        def ic_for(dates):
            s = P.reindex(dates).stack(); s.index = s.index.set_names(["date","asset"])
            return _rank_ic(s, fwd_dm.reindex(dates).stack().reindex(s.index))
        whole = ic_for(oos); per = {yr: ic_for(grid[grid.str[:4]==str(yr)]) for yr in ALL_Y}
        tic = float(np.nanmean(tr_ic[m]))
        print(f"{m:12} {int(np.mean(nfe[m])):>6} {whole:>8.4f} | " + " ".join(f"{per[yr]:>6.3f}" for yr in ALL_Y) +
              f" | {tic:>8.3f} {tic-whole:>6.3f}")
    print("="*82)
    print("Read: smaller gap = less overfit. If a smarter method lifts OOS IC AND shrinks the gap vs")
    print("univ_top25 (0.071, gap 0.04), redundancy-aware selection helps. None will create new signal.")
    print("="*82)


if __name__ == "__main__":
    main()
