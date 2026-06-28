"""Pre-test for the stacked idea: do CROSS-BOOK + regime features carry information about a
book's CORRECTNESS that its OWN features cannot?

Within-book meta-labeling nulled because a book's own features already set its direction
(diag_metalabel_why.py: CT train AUC 0.559, max univariate |corr| 0.10). The other books'
directions are ORTHOGONAL to a given book's decision, so they *might* predict its correctness.

This probe predicts CT's triple-barrier correctness label from cross-book/regime features only,
and compares train/test AUC + univariate corrs against the within-book baseline. Cheap (no
pipeline runs). If cross-book AUC ~ 0.5 too, the stacked sizer is a null before we build it.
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

SYMBOLS = ["BTC","ETH","SOL","AVAX","LINK","XRP","DOT","DOGE","LTC","ADA",
           "BCH","UNI","NEAR","RUNE","ICP","AAVE","FIL","INJ"]
H, K, EMBARGO = 7, 1.0, 14
TR_END, TE_START, TE_END = "2021-12-31", "2022-01-01", "2022-12-31"
TARGET_BOOK = "ct"   # predict CT's correctness from the OTHER books + regime/vol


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

    y_tr = pd.Series(triple_barrier_label_matrix(s_ct, rets, vol, H, K, train_dates))
    y_te = pd.Series(triple_barrier_label_matrix(s_ct, rets, vol, H, K, test_dates))
    y_tr.index = y_tr.index.set_names(["date","asset"]); y_te.index = y_te.index.set_names(["date","asset"])

    # CROSS-BOOK + regime/vol feature panels (all ORTHOGONAL to CT's own decision logic).
    # Build per-(date,asset) features. Market-vol z-score as a regime proxy (causal, lagged).
    vol_z = (vol - vol.rolling(252, min_periods=63).mean()) / vol.rolling(252, min_periods=63).std()
    feat_panels = {
        "s_tf": s_tf,                                   # trend direction (aligned/opposed to CT)
        "s_fc": s_fc,                                   # funding-carry direction
        "abs_s_tf": s_tf.abs(),                         # TREND STRENGTH — fading a strong trend = CT risk
        "tf_vs_ct_oppose": (np.sign(s_tf) * np.sign(s_ct)).clip(-1, 1) * -1,  # +1 when TF opposes CT
        "fc_vs_ct_agree": (np.sign(s_fc) * np.sign(s_ct)).clip(-1, 1),        # +1 when FC agrees with CT
        "abs_s_ct": s_ct.abs(),                         # CT conviction (within-book ref)
        "vol_z": vol_z,                                 # market-vol regime proxy
    }

    def stack(panels, dates):
        X = pd.DataFrame({f: panels[f].reindex(index=dates).stack() for f in panels})
        X.index = X.index.set_names(["date","asset"])
        return X.fillna(0.0)

    names = list(feat_panels)
    Xtr = stack(feat_panels, train_dates); Xte = stack(feat_panels, test_dates)
    jtr = Xtr.join(y_tr.rename("y"), how="inner").dropna(subset=["y"])
    jte = Xte.join(y_te.rename("y"), how="inner").dropna(subset=["y"])

    print("="*72)
    print(f"CROSS-BOOK probe: predict {TARGET_BOOK.upper()} correctness from OTHER books + regime")
    print("="*72)
    print(f"train n={len(jtr)} base={jtr['y'].mean():.3f} | test n={len(jte)} base={jte['y'].mean():.3f}")

    print("\n[D'] Univariate cross-book feature -> CT-correctness (train)")
    yv = jtr["y"].astype(float).to_numpy()
    rows = []
    for f in names:
        xv = jtr[f].to_numpy()
        r = 0.0 if np.std(xv) < 1e-12 else float(np.corrcoef(xv, yv)[0, 1])
        rows.append((f, r))
    for f, r in sorted(rows, key=lambda t: -abs(t[1])):
        print(f"    {f:18s} corr = {r:+.3f}")
    print(f"    max |corr| = {max(abs(r) for _, r in rows):.3f}   (within-book baseline was 0.10)")

    sc = StandardScaler().fit(jtr[names].to_numpy())
    m = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", solver="lbfgs")
    m.fit(sc.transform(jtr[names].to_numpy()), jtr["y"].astype(int))
    auc_tr = roc_auc_score(jtr["y"], m.predict_proba(sc.transform(jtr[names].to_numpy()))[:,1])
    auc_te = roc_auc_score(jte["y"], m.predict_proba(sc.transform(jte[names].to_numpy()))[:,1])
    print(f"\n[A'] cross-book multivariate AUC: train {auc_tr:.3f}  test {auc_te:.3f}  "
          f"(within-book baseline: train 0.559 test 0.504)")
    verdict = ("SIGNAL — cross-book beats within-book; the stacked sizer is worth building properly"
               if auc_te > 0.54 else
               "NULL — cross-book ~ within-book ~ 0.5; the stacked sizer would be another null")
    print(f"\n    VERDICT: {verdict}")
    print("    (caveat: 1 book, 1 fold, in-sample-ish; a positive here only justifies a proper")
    print("     nested-WF build with out-of-fold stacking, not belief in the number itself.)")
    print("="*72)


if __name__ == "__main__":
    main()
