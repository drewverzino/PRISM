"""Run linear + regularized-nonlinear models on the REGISTRY feature pool (build_feature_library),
i.e. the literal transcribed 378-feature catalog (post Task-A6 expansion) — NOT a programmatic proxy.

Same causal walk-forward + cross-sectional return-sign target + rank-IC metric as
full_pool_regularized.py, so results are directly comparable to the 142-feature proxy (+0.054).
Reports the live feature count so it's unambiguous how many of the 378 are actually wired.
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
from sklearn.metrics import roc_auc_score

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.signals.ml.feature_pool import build_feature_library

SYMBOLS = ["BTC","ETH","SOL","AVAX","LINK","XRP","DOT","DOGE","LTC","ADA",
           "BCH","UNI","NEAR","RUNE","ICP","AAVE","FIL","INJ"]
H = 7
FOLDS = [("2021-12-31","2022-01-01","2022-12-31"),
         ("2022-12-31","2023-01-01","2023-12-31"),
         ("2023-12-31","2024-01-01","2024-12-31")]


def _to_grid(df, grid):
    out = df.copy(); out.index = pd.Index([str(d)[:10] for d in out.index], name="date")
    return out.reindex(grid)


def _rank_ic(score, fwd):
    df = pd.DataFrame({"s": score, "f": fwd}).dropna()
    ics = [spearmanr(g["s"], g["f"]).statistic for _, g in df.groupby(level="date")
           if g["s"].nunique() > 2 and g["f"].nunique() > 2]
    return float(np.nanmean(ics)) if ics else float("nan")


def _xgb_reg():
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.02, subsample=0.7,
                         colsample_bytree=0.5, reg_lambda=5.0, reg_alpha=1.0, gamma=1.0,
                         min_child_weight=30, eval_metric="logloss", n_jobs=4, tree_method="hist")


def main():
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", "2025-03-31")
    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index
    lib = build_feature_library(fs)
    pool = {name: _to_grid(df, grid) for name, df in lib.items()}

    fwd = rets.rolling(H).sum().shift(-H); fwd_dm = fwd.sub(fwd.mean(axis=1), axis=0)
    y = (fwd_dm > 0).astype(float).where(fwd_dm.notna())

    print("="*90)
    print(f"REGISTRY POOL MODELS — build_feature_library() = {len(pool)} features (the transcribed catalog)")
    print("metric = OOS cross-sectional rank-IC vs fwd-7d demeaned return")
    print("="*90)

    def assemble(dates, names):
        X = pd.DataFrame({f: pool[f].reindex(index=dates).stack() for f in names})
        X.index = X.index.set_names(["date","asset"]); X = X.replace([np.inf,-np.inf], np.nan)
        yy = y.reindex(index=dates).stack(); yy.index = yy.index.set_names(["date","asset"])
        ff = fwd_dm.reindex(index=dates).stack(); ff.index = ff.index.set_names(["date","asset"])
        return X.join(yy.rename("y"), how="inner").join(ff.rename("f"), how="inner").dropna(subset=["y"])

    print(f"{'model':12} | {'2022':>7} {'2023':>7} {'2024':>7} | {'MEAN':>7} {'trainIC':>8} {'gap':>6} {'nfeat':>6}")
    for mname in ["linear-L2", "xgb-reg", "xgb-top30"]:
        ics, tr_ics, ncov = [], [], []
        for tr_end, te_s, te_e in FOLDS:
            tr_dates = grid[grid <= tr_end]; tr_dates = tr_dates[: len(tr_dates) - H - 14]
            te_dates = grid[(grid >= te_s) & (grid <= te_e)]
            cov = {f: pool[f].reindex(tr_dates).notna().mean().mean() for f in pool}
            names = [f for f, c in cov.items() if c >= 0.50]; ncov.append(len(names))
            jtr, jte = assemble(tr_dates, names), assemble(te_dates, names)
            Xtr = jtr[names].fillna(0.0).to_numpy(); ytr = jtr["y"].astype(int).to_numpy()
            Xte = jte[names].fillna(0.0).to_numpy(); yte = jte["y"].astype(int).to_numpy()
            sc = StandardScaler().fit(Xtr); Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
            if mname == "linear-L2":
                clf = LogisticRegression(C=1.0, max_iter=3000, solver="lbfgs").fit(Xtr_s, ytr)
                ptr, pte = clf.predict_proba(Xtr_s)[:,1], clf.predict_proba(Xte_s)[:,1]
            elif mname == "xgb-reg":
                clf = _xgb_reg().fit(Xtr, ytr)
                ptr, pte = clf.predict_proba(Xtr)[:,1], clf.predict_proba(Xte)[:,1]
            else:
                corrs = np.array([abs(np.corrcoef(Xtr[:,j], ytr)[0,1]) if np.std(Xtr[:,j])>1e-9 else 0.0
                                  for j in range(Xtr.shape[1])])
                top = np.argsort(-corrs)[:30]
                clf = _xgb_reg().fit(Xtr[:,top], ytr)
                ptr, pte = clf.predict_proba(Xtr[:,top])[:,1], clf.predict_proba(Xte[:,top])[:,1]
            ics.append(_rank_ic(pd.Series(pte, index=jte.index), jte["f"]))
            tr_ics.append(_rank_ic(pd.Series(ptr, index=jtr.index), jtr["f"]))
        print(f"{mname:12} | {ics[0]:>+7.3f} {ics[1]:>+7.3f} {ics[2]:>+7.3f} | "
              f"{np.mean(ics):>+7.4f} {np.mean(tr_ics):>+8.3f} {np.mean(tr_ics)-np.mean(ics):>+6.3f} {int(np.mean(ncov)):>6}")
    print("\n  Reference: 142-feature proxy linear OOS IC = +0.054. Book XS IC ~0.02-0.05.")
    print("="*90)


if __name__ == "__main__":
    main()
