"""XGBoost-as-DETECTOR: does a nonlinear model find INTERACTION signal about CT correctness that
the linear probes (univariate corr ~0, linear AUC ~0.5) structurally cannot see?

NOT a production-model proposal — the spec gates GBT behind a linear floor no book cleared. This is
a one-shot causal diagnostic: full feature set (CT own panels + cross-book/regime), fit <=2021,
read TRAIN vs OOS(2022) AUC. High train + ~0.5 OOS => trees overfit, no interaction signal (clean
kill of the nonlinear hypothesis). OOS >> 0.54 => real interaction signal worth a proper build.

No hyperparameter search (that would be the overfitting trap). Fixed, moderate-capacity config.
"""
from __future__ import annotations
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
from src.signals.books.tf import TFBook
from src.signals.books.fc import FCBook
from src.signals.ml.meta_label import triple_barrier_label_matrix
from src.signals.ml.coverage import select_covered_columns, zero_impute

SYMBOLS = ["BTC","ETH","SOL","AVAX","LINK","XRP","DOT","DOGE","LTC","ADA",
           "BCH","UNI","NEAR","RUNE","ICP","AAVE","FIL","INJ"]
H, K, EMBARGO = 7, 1.0, 14
TR_END, TE_START, TE_END = "2021-12-31", "2022-01-01", "2022-12-31"


def _to_grid(df, grid):
    out = df.copy(); out.index = pd.Index([str(d)[:10] for d in out.index], name="date")
    return out.reindex(grid)


def main():
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", TE_END)
    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index
    vol = _to_grid(fs.parkinson_vol_panel(window=21), grid)
    s_ct = _to_grid(CTBook().compute(fs), grid)
    s_tf = _to_grid(TFBook().compute(fs), grid)
    s_fc = _to_grid(FCBook().compute(fs), grid)

    end_pos = int(grid.get_indexer([TR_END])[0])
    train_dates = grid[: end_pos - H - EMBARGO + 1]
    test_dates = grid[(grid >= TE_START) & (grid <= TE_END)]
    y_tr = pd.Series(triple_barrier_label_matrix(s_ct, rets, vol, H, K, train_dates)); y_tr.index = y_tr.index.set_names(["date","asset"])
    y_te = pd.Series(triple_barrier_label_matrix(s_ct, rets, vol, H, K, test_dates));  y_te.index = y_te.index.set_names(["date","asset"])

    # FULL feature set: CT's own covered panels + cross-book/regime.
    own = {k: _to_grid(v, grid) for k, v in CTBook().compute_panels(fs).items()}
    mask = pd.Series(grid.isin(train_dates), index=grid)
    own_names = select_covered_columns(own, mask, 0.60)
    vol_z = (vol - vol.rolling(252, min_periods=63).mean()) / vol.rolling(252, min_periods=63).std()
    cross = {
        "s_tf": s_tf, "s_fc": s_fc, "abs_s_tf": s_tf.abs(),
        "tf_vs_ct_oppose": (np.sign(s_tf) * np.sign(s_ct)).clip(-1, 1) * -1,
        "fc_vs_ct_agree": (np.sign(s_fc) * np.sign(s_ct)).clip(-1, 1),
        "abs_s_ct": s_ct.abs(), "vol_z": vol_z,
    }
    panels = {**{n: own[n] for n in own_names}, **cross}
    names = list(panels)

    def stack(dates):
        X = pd.DataFrame({f: panels[f].reindex(index=dates).stack() for f in names})
        X.index = X.index.set_names(["date","asset"]); return zero_impute(X)

    jtr = stack(train_dates).join(y_tr.rename("y"), how="inner").dropna(subset=["y"])
    jte = stack(test_dates).join(y_te.rename("y"), how="inner").dropna(subset=["y"])
    Xtr, ytr = jtr[names].to_numpy(), jtr["y"].astype(int).to_numpy()
    Xte, yte = jte[names].to_numpy(), jte["y"].astype(int).to_numpy()

    print("="*74)
    print("XGBoost-as-DETECTOR: interaction signal about CT correctness?  (fit<=2021, OOS=2022)")
    print("="*74)
    print(f"train n={len(jtr)} base={ytr.mean():.3f} | test n={len(jte)} base={yte.mean():.3f} | "
          f"n_features={len(names)} ({len(own_names)} own + {len(cross)} cross)")

    # Linear baseline on the SAME full feature set (apples-to-apples)
    sc = StandardScaler().fit(Xtr)
    lin = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", solver="lbfgs").fit(sc.transform(Xtr), ytr)
    lin_tr = roc_auc_score(ytr, lin.predict_proba(sc.transform(Xtr))[:,1])
    lin_te = roc_auc_score(yte, lin.predict_proba(sc.transform(Xte))[:,1])
    print(f"\n[linear, full set]   train AUC {lin_tr:.3f}   OOS AUC {lin_te:.3f}")

    # GBT — try xgboost (user request); fall back to sklearn HistGBT if unavailable.
    backend = None
    try:
        from xgboost import XGBClassifier
        clf = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                            min_child_weight=5, eval_metric="logloss", n_jobs=4,
                            tree_method="hist")
        clf.fit(Xtr, ytr)
        imp = dict(zip(names, clf.feature_importances_))
        backend = "xgboost"
    except Exception as e:
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300,
                                             l2_regularization=1.0, min_samples_leaf=20)
        clf.fit(Xtr, ytr)
        imp = None
        backend = f"sklearn HistGBT (xgboost unavailable: {type(e).__name__})"

    gbt_tr = roc_auc_score(ytr, clf.predict_proba(Xtr)[:,1])
    gbt_te = roc_auc_score(yte, clf.predict_proba(Xte)[:,1])
    print(f"[{backend}]   train AUC {gbt_tr:.3f}   OOS AUC {gbt_te:.3f}")

    if imp:
        top = sorted(imp.items(), key=lambda t: -t[1])[:6]
        print("  top feature importances:", ", ".join(f"{k}={v:.2f}" for k, v in top))

    # OOS AUC SE on the autocorrelation-deflated effective n (h=7 overlap)
    eff_n = len(jte) / H
    se = float(np.sqrt(0.25 / (eff_n / 2)))   # ~ balanced-class AUC SE at AUC~0.5
    print(f"\n  effective OOS n ~ {int(eff_n)} (label overlap h={H}); AUC SE ~ {se:.3f}")
    z = (gbt_te - 0.5) / se
    print(f"  GBT OOS AUC is {z:+.1f} SE from 0.50")
    print("\n  VERDICT:", end=" ")
    if gbt_te > 0.5 + 2*se and gbt_te > lin_te + 0.02:
        print("INTERACTION SIGNAL — GBT OOS AUC > 2 SE above 0.5 AND beats linear. Worth a proper build.")
    elif gbt_tr - gbt_te > 0.12:
        print("OVERFIT, NO SIGNAL — GBT fits train but OOS ~ 0.5. Nonlinear ruled out; the null is structural.")
    else:
        print("NO SIGNAL — GBT OOS ~ 0.5, indistinguishable from linear and from a coin flip.")
    print("="*74)


if __name__ == "__main__":
    main()
