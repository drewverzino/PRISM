"""Scrap the books: feed ALL available features straight into a classifier predicting forward
return, linear then XGBoost. Direct test of "can ML on the full feature pool beat the hand-built
3-book architecture?"

Features = union of build_feature_library (21 Phase-2 causal pool) + TF/CT/FC compute_panels
(deduped by name) ~= 50 features. Target = CROSS-SECTIONAL demeaned forward 7d return (1 = asset
beats the cross-sectional mean) — the right target for a long-short book; removes market beta.
Causal: fit <=2021, OOS = 2022. Headline metric = cross-sectional rank-IC (comparable to PRISM's
book ICs ~0.02-0.05); AUC + train/OOS gap to expose overfit.
"""
from __future__ import annotations
import math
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
from src.signals.books.tf import TFBook
from src.signals.books.ct import CTBook
from src.signals.books.fc import FCBook
from src.signals.ml.feature_pool import build_feature_library
from src.signals.ml.coverage import select_covered_columns, zero_impute

SYMBOLS = ["BTC","ETH","SOL","AVAX","LINK","XRP","DOT","DOGE","LTC","ADA",
           "BCH","UNI","NEAR","RUNE","ICP","AAVE","FIL","INJ"]
H, EMBARGO = 7, 14
TR_END, TE_START, TE_END = "2021-12-31", "2022-01-01", "2022-12-31"


def _to_grid(df, grid):
    out = df.copy(); out.index = pd.Index([str(d)[:10] for d in out.index], name="date")
    return out.reindex(grid)


def _rank_ic(score_long: pd.Series, fwd_long: pd.Series) -> float:
    """Mean per-date cross-sectional Spearman IC (score vs forward demeaned return)."""
    df = pd.DataFrame({"s": score_long, "f": fwd_long}).dropna()
    ics = []
    for _, g in df.groupby(level="date"):
        if g["s"].nunique() > 2 and g["f"].nunique() > 2:
            ics.append(spearmanr(g["s"], g["f"]).statistic)
    return float(np.nanmean(ics)) if ics else float("nan")


FOLDS = [  # expanding-window, annual OOS — the fold DISTRIBUTION (one fold means nothing, Rule 9)
    ("2021-12-31", "2022-01-01", "2022-12-31"),
    ("2022-12-31", "2023-01-01", "2023-12-31"),
    ("2023-12-31", "2024-01-01", "2024-12-31"),
]


def _fit_eval(panels, y, fwd_dm, grid, tr_end, te_start, te_end):
    end_pos = int(grid.get_indexer([tr_end])[0])
    train_dates = grid[: end_pos - H - EMBARGO + 1]
    test_dates = grid[(grid >= te_start) & (grid <= te_end)]
    mask = pd.Series(grid.isin(train_dates), index=grid)
    names = select_covered_columns(panels, mask, 0.60)

    def build(dates):
        X = pd.DataFrame({f: panels[f].reindex(index=dates).stack() for f in names})
        X.index = X.index.set_names(["date", "asset"]); X = zero_impute(X)
        yy = y.reindex(index=dates).stack(); yy.index = yy.index.set_names(["date", "asset"])
        ff = fwd_dm.reindex(index=dates).stack(); ff.index = ff.index.set_names(["date", "asset"])
        return X.join(yy.rename("y"), how="inner").join(ff.rename("f"), how="inner").dropna(subset=["y"]), names

    jtr, feat = build(train_dates)
    jte, _ = build(test_dates)
    Xtr, ytr = jtr[feat].to_numpy(), jtr["y"].astype(int).to_numpy()
    Xte, yte = jte[feat].to_numpy(), jte["y"].astype(int).to_numpy()

    sc = StandardScaler().fit(Xtr)
    lin = LogisticRegression(C=1.0, max_iter=3000, solver="lbfgs").fit(sc.transform(Xtr), ytr)
    p_te = lin.predict_proba(sc.transform(Xte))[:, 1]
    lin_ic = _rank_ic(pd.Series(p_te, index=jte.index), jte["f"])
    lin_auc = roc_auc_score(yte, p_te)

    try:
        from xgboost import XGBClassifier
        gb = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.03, subsample=0.8,
                           colsample_bytree=0.8, reg_lambda=1.0, min_child_weight=5,
                           eval_metric="logloss", n_jobs=4, tree_method="hist").fit(Xtr, ytr)
    except Exception:
        from sklearn.ensemble import HistGradientBoostingClassifier
        gb = HistGradientBoostingClassifier(max_depth=5, learning_rate=0.03, max_iter=400,
                                            l2_regularization=1.0, min_samples_leaf=20).fit(Xtr, ytr)
    g_te = gb.predict_proba(Xte)[:, 1]
    gb_ic = _rank_ic(pd.Series(g_te, index=jte.index), jte["f"])
    gb_auc = roc_auc_score(yte, g_te)
    return dict(n_feat=len(feat), n_test=len(jte), lin_ic=lin_ic, lin_auc=lin_auc,
                gb_ic=gb_ic, gb_auc=gb_auc)


def main():
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", "2025-03-31")  # room for 2024 fwd-7d realization
    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index

    panels: dict[str, pd.DataFrame] = {}
    for src in (build_feature_library(fs), TFBook().compute_panels(fs),
                CTBook().compute_panels(fs), FCBook().compute_panels(fs)):
        for name, df in src.items():
            panels.setdefault(name, _to_grid(df, grid))

    fwd = rets.rolling(H).sum().shift(-H)
    fwd_dm = fwd.sub(fwd.mean(axis=1), axis=0)
    y = (fwd_dm > 0).astype(float).where(fwd_dm.notna())

    print("="*78)
    print("ALL-FEATURES DIRECT PREDICTION (no books) — XS target: beat the cross-sectional mean")
    print(f"unioned feature pool: {len(panels)} unique features | target = sign(fwd-{H}d demeaned)")
    print("="*78)
    print(f"{'OOS fold':10} {'nFeat':>5} {'lin_IC':>8} {'lin_AUC':>8} {'xgb_IC':>8} {'xgb_AUC':>8}")
    rows = []
    for tr_end, te_start, te_end in FOLDS:
        r = _fit_eval(panels, y, fwd_dm, grid, tr_end, te_start, te_end)
        rows.append(r)
        eff = r["n_test"] / H
        ic_se = 1.0 / math.sqrt(max(eff, 2))   # ~ Spearman IC SE on effective n
        print(f"{te_start[:4]:10} {r['n_feat']:>5} {r['lin_ic']:>8.4f} {r['lin_auc']:>8.3f} "
              f"{r['gb_ic']:>8.4f} {r['gb_auc']:>8.3f}   (IC SE~{ic_se:.3f})")
    print("-"*78)
    lin_mean = np.mean([r["lin_ic"] for r in rows]); gb_mean = np.mean([r["gb_ic"] for r in rows])
    lin_pos = sum(r["lin_ic"] > 0 for r in rows); gb_pos = sum(r["gb_ic"] > 0 for r in rows)
    print(f"{'MEAN':10} {'':>5} {lin_mean:>8.4f} {'':>8} {gb_mean:>8.4f}")
    print(f"linear  OOS IC: mean {lin_mean:+.4f}, {lin_pos}/3 folds positive")
    print(f"xgboost OOS IC: mean {gb_mean:+.4f}, {gb_pos}/3 folds positive")
    print("\n  Reference: PRISM book cross-sectional IC ~ 0.02-0.05. GROSS IC != net-of-cost edge.")
    print("  Rule 3/9: a stable mean IC across 3 regimes is real-but-marginal; a 2022-only spike is a")
    print("  bear-market artifact. Either way the gate is NET-OF-COST in the real pipeline, not IC.")
    print("="*78)


if __name__ == "__main__":
    main()
