"""Full pool + (1) REGULARIZED nonlinear, feature reduction (top-K) & transformation (PCA),
and (2) the TRIPLE-BARRIER target (primary, vol-scaled path-aware label) vs raw return-sign.

Reuses build_pool from full_pool_models (142 causal features across all data families). Every
preprocessing step (scaler, PCA, top-K selection) is fit on TRAIN ONLY per fold. Metric is the
cross-sectional rank-IC of the model score vs fwd-7d demeaned return — identical across targets,
so the only thing that changes is the training label / model.
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))   # import sibling script

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.signals.ml.meta_label import triple_barrier_label_matrix
from full_pool_models import build_pool, _rank_ic, SYMBOLS, H

FOLDS = [("2021-12-31","2022-01-01","2022-12-31"),
         ("2022-12-31","2023-01-01","2023-12-31"),
         ("2023-12-31","2024-01-01","2024-12-31")]


def _xgb(reg=True):
    from xgboost import XGBClassifier
    if reg:   # HEAVILY regularized: shallow, big leaves, gamma, L1+L2 on weights
        return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.02, subsample=0.7,
                             colsample_bytree=0.5, reg_lambda=5.0, reg_alpha=1.0, gamma=1.0,
                             min_child_weight=30, eval_metric="logloss", n_jobs=4, tree_method="hist")
    return XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.03, reg_lambda=2.0,
                         min_child_weight=5, eval_metric="logloss", n_jobs=4, tree_method="hist")


def main():
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", "2025-03-31")
    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index
    vol = fs.parkinson_vol_panel(window=21).copy()
    vol.index = pd.Index([str(d)[:10] for d in vol.index], name="date"); vol = vol.reindex(grid)
    pool = build_pool(fs, grid)

    fwd = rets.rolling(H).sum().shift(-H); fwd_dm = fwd.sub(fwd.mean(axis=1), axis=0)
    # Target A: cross-sectional return sign. Target B: primary triple-barrier (side=long, vol-scaled).
    y_rs = (fwd_dm > 0).astype(float).where(fwd_dm.notna())
    ones = pd.DataFrame(1.0, index=grid, columns=rets.columns)
    tb = pd.Series(triple_barrier_label_matrix(ones, rets, vol, H, 1.0, grid))
    tb.index = tb.index.set_names(["date","asset"]); y_tb = tb.unstack().reindex(index=grid, columns=rets.columns)
    targets = {"return_sign": y_rs, "triple_barrier": y_tb}

    print("="*92)
    print(f"FULL POOL ({len(pool)} feats) — regularized nonlinear + PCA/top-K + triple-barrier target")
    print("metric = OOS cross-sectional rank-IC vs fwd-7d demeaned return (consistent across targets)")
    print("="*92)
    print(f"{'target':14} {'model':12} | {'2022':>7} {'2023':>7} {'2024':>7} | {'MEAN':>7} {'trainIC':>8} {'gap':>6}")

    def assemble(y, dates, names):
        X = pd.DataFrame({f: pool[f].reindex(index=dates).stack() for f in names})
        X.index = X.index.set_names(["date","asset"]); X = X.replace([np.inf,-np.inf], np.nan)
        yy = y.reindex(index=dates).stack(); yy.index = yy.index.set_names(["date","asset"])
        ff = fwd_dm.reindex(index=dates).stack(); ff.index = ff.index.set_names(["date","asset"])
        return X.join(yy.rename("y"), how="inner").join(ff.rename("f"), how="inner").dropna(subset=["y"])

    for tname, y in targets.items():
        for mname in ["linear-L2", "xgb-reg", "xgb-PCA20", "xgb-top30"]:
            ics, tr_ics, ncov = [], [], []
            for tr_end, te_s, te_e in FOLDS:
                tr_dates = grid[grid <= tr_end]; tr_dates = tr_dates[: len(tr_dates) - H - 14]
                te_dates = grid[(grid >= te_s) & (grid <= te_e)]
                cov = {f: pool[f].reindex(tr_dates).notna().mean().mean() for f in pool}
                names = [f for f, c in cov.items() if c >= 0.50]; ncov.append(len(names))
                jtr, jte = assemble(y, tr_dates, names), assemble(y, te_dates, names)
                Xtr = jtr[names].fillna(0.0).to_numpy(); ytr = jtr["y"].astype(int).to_numpy()
                Xte = jte[names].fillna(0.0).to_numpy(); yte = jte["y"].astype(int).to_numpy()
                sc = StandardScaler().fit(Xtr); Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
                if mname == "linear-L2":
                    clf = LogisticRegression(C=1.0, max_iter=3000, solver="lbfgs").fit(Xtr_s, ytr)
                    ptr, pte = clf.predict_proba(Xtr_s)[:,1], clf.predict_proba(Xte_s)[:,1]
                elif mname == "xgb-reg":
                    clf = _xgb(reg=True).fit(Xtr, ytr)
                    ptr, pte = clf.predict_proba(Xtr)[:,1], clf.predict_proba(Xte)[:,1]
                elif mname == "xgb-PCA20":   # transformation: PCA on train, then regularized GBT
                    pca = PCA(n_components=20).fit(Xtr_s)
                    Ztr, Zte = pca.transform(Xtr_s), pca.transform(Xte_s)
                    clf = _xgb(reg=True).fit(Ztr, ytr)
                    ptr, pte = clf.predict_proba(Ztr)[:,1], clf.predict_proba(Zte)[:,1]
                else:                         # reduction: top-30 features by TRAIN univariate |corr|
                    corrs = np.array([abs(np.corrcoef(Xtr[:,j], ytr)[0,1]) if np.std(Xtr[:,j])>1e-9 else 0.0
                                      for j in range(Xtr.shape[1])])
                    top = np.argsort(-corrs)[:30]
                    clf = _xgb(reg=True).fit(Xtr[:,top], ytr)
                    ptr, pte = clf.predict_proba(Xtr[:,top])[:,1], clf.predict_proba(Xte[:,top])[:,1]
                ics.append(_rank_ic(pd.Series(pte, index=jte.index), jte["f"]))
                tr_ics.append(_rank_ic(pd.Series(ptr, index=jtr.index), jtr["f"]))
            print(f"{tname:14} {mname:12} | {ics[0]:>+7.3f} {ics[1]:>+7.3f} {ics[2]:>+7.3f} | "
                  f"{np.mean(ics):>+7.4f} {np.mean(tr_ics):>+8.3f} {np.mean(tr_ics)-np.mean(ics):>+6.3f}")
        print()

    print("Read: if regularized/PCA/top-K GBT still can't beat linear-L2 OOS, the signal is linear;")
    print("if triple_barrier target's OOS IC <= return_sign, the path-aware label doesn't help here.")
    print("="*92)


if __name__ == "__main__":
    main()
