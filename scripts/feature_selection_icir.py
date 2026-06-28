"""IC vs ICIR feature selection + parsimony sweep + properly-sparse elastic-net.

ICIR = mean(per-date IC)/std(per-date IC) selects CONSISTENT predictors (not high-but-fragile),
directly targeting the regime-fragility (2024 collapse). Compares IC-top-K vs ICIR-top-K across
K in {5,10,15,25,40}, plus a properly-sparse elastic-net (C=0.01, l1_ratio=0.8). Causal walk-forward,
XS return-sign target; reports OOS IC (whole + per year) + train-vs-OOS gap + n features.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.signals.ml.feature_pool import build_feature_library

SYMBOLS = ["BTC","ETH","SOL","AVAX","LINK","XRP","DOT","DOGE","LTC","ADA",
           "BCH","UNI","NEAR","RUNE","ICP","AAVE","FIL","INJ"]
H, EMBARGO = 7, 14
OOS_START, OOS_END = "2022-01-01", "2026-06-30"
ALL_Y = [2022, 2023, 2024, 2025, 2026]
KS = [5, 10, 15, 25, 40]


def _to_grid(df, grid):
    out = df.copy(); out.index = pd.Index([str(d)[:10] for d in out.index], name="date"); return out.reindex(grid)


def _rank_ic(score, fwd):
    df = pd.DataFrame({"s": score, "f": fwd}).dropna()
    ics = [spearmanr(g["s"], g["f"]).statistic for _, g in df.groupby(level="date")
           if g["s"].nunique() > 2 and g["f"].nunique() > 2]
    return float(np.nanmean(ics)) if ics else float("nan")


def _rowcorr(rF, rY):  # per-date Pearson corr of cross-sectional ranks = Spearman IC series
    a = rF.sub(rF.mean(axis=1), axis=0); b = rY.sub(rY.mean(axis=1), axis=0)
    num = (a * b).sum(axis=1); den = np.sqrt((a**2).sum(axis=1) * (b**2).sum(axis=1))
    return num / den.replace(0, np.nan)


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

    configs = [f"IC_top{k}" for k in KS] + [f"ICIR_top{k}" for k in KS] + ["sparse_EN"]
    Pc = {c: pd.DataFrame(np.nan, index=grid, columns=rets.columns) for c in configs}
    tr_ic = {c: [] for c in configs}; nfe = {c: [] for c in configs}

    def fit_pred(sel, Xall, Xseg, yv, tr, seg, key):
        Xt, Xs = Xall[sel].to_numpy(), Xseg[sel].to_numpy()
        sc = StandardScaler().fit(Xt)
        clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(sc.transform(Xt), yv)
        ptr, pse = clf.predict_proba(sc.transform(Xt))[:,1], clf.predict_proba(sc.transform(Xs))[:,1]
        tr_ic[key].append(_rank_ic(pd.Series(ptr, index=Xall.index), fwd_dm.reindex(tr).stack().reindex(Xall.index)))
        Pc[key].loc[seg] = pd.Series(pse, index=Xseg.index).unstack().reindex(index=seg, columns=rets.columns).values
        nfe[key].append(len(sel))

    for i, r in enumerate(refits):
        seg_end = refits[i+1] if i+1 < len(refits) else None
        tr = grid[grid <= r]; tr = tr[: len(tr) - H - EMBARGO]
        names = [f for f in pool if pool[f].reindex(tr).notna().mean().mean() >= 0.50]
        ytr = y.reindex(tr).stack(); ytr.index = ytr.index.set_names(["date","asset"])
        J = stack(names, tr).join(ytr.rename("y"), how="inner").dropna(subset=["y"])
        yv = J["y"].astype(int).to_numpy(); Xall = J[names]
        seg = grid[(grid >= r) & ((grid < seg_end) if seg_end else (grid <= OOS_END))]
        Xseg = stack(names, seg)

        # per-feature IC mean & std over train (for IC and ICIR selection)
        rY = fwd_dm.reindex(tr).rank(axis=1)
        ic_mean, ic_std = {}, {}
        for f in names:
            ics = _rowcorr(pool[f].reindex(tr).rank(axis=1), rY).dropna()
            ic_mean[f] = ics.mean() if len(ics) else 0.0
            ic_std[f] = ics.std() if len(ics) > 1 else 1e9
        icir = {f: abs(ic_mean[f]) / (ic_std[f] + 1e-9) for f in names}

        by_ic = sorted(names, key=lambda f: -abs(ic_mean[f]))
        by_icir = sorted(names, key=lambda f: -icir[f])
        for k in KS:
            fit_pred(by_ic[:k], Xall, Xseg, yv, tr, seg, f"IC_top{k}")
            fit_pred(by_icir[:k], Xall, Xseg, yv, tr, seg, f"ICIR_top{k}")

        # properly-sparse elastic-net on the full pool
        Xt, Xs = Xall.to_numpy(), Xseg.to_numpy(); sc = StandardScaler().fit(Xt)
        en = LogisticRegression(penalty="elasticnet", l1_ratio=0.8, C=0.01, solver="saga",
                                max_iter=2000).fit(sc.transform(Xt), yv)
        ptr, pse = en.predict_proba(sc.transform(Xt))[:,1], en.predict_proba(sc.transform(Xs))[:,1]
        tr_ic["sparse_EN"].append(_rank_ic(pd.Series(ptr, index=Xall.index), fwd_dm.reindex(tr).stack().reindex(Xall.index)))
        Pc["sparse_EN"].loc[seg] = pd.Series(pse, index=Xseg.index).unstack().reindex(index=seg, columns=rets.columns).values
        nfe["sparse_EN"].append(int((en.coef_ != 0).sum()))

    print("="*84)
    print("IC vs ICIR selection + parsimony sweep + sparse elastic-net (XS return-sign, walk-forward)")
    print("="*84)
    print(f"{'config':12} {'nfeat':>6} {'wholeIC':>8} | {'2022':>6} {'2023':>6} {'2024':>6} {'2025':>6} {'2026':>6} | {'trainIC':>8} {'gap':>6}")
    for c in configs:
        P = Pc[c]
        def ic_for(dates):
            s = P.reindex(dates).stack(); s.index = s.index.set_names(["date","asset"])
            return _rank_ic(s, fwd_dm.reindex(dates).stack().reindex(s.index))
        whole = ic_for(oos); per = {yr: ic_for(grid[grid.str[:4]==str(yr)]) for yr in ALL_Y}
        tic = float(np.nanmean(tr_ic[c]))
        print(f"{c:12} {int(np.mean(nfe[c])):>6} {whole:>8.4f} | " + " ".join(f"{per[yr]:>6.3f}" for yr in ALL_Y) +
              f" | {tic:>8.3f} {tic-whole:>6.3f}")
        if c in ("IC_top40", "ICIR_top40"): print()
    print("="*84)
    print("Read: does ICIR-selection lift OOS IC AND fix 2024 (regime-robust) vs IC-selection at same K?")
    print("Parsimony: where does IC peak / gap minimize across K? sparse_EN: does real sparsity help?")
    print("="*84)


if __name__ == "__main__":
    main()
