"""Does MORE regularization make HGB beat linear? Regularization sweep on the 2 informative families.

Answers the question directly: is the HGB overfit (train IC 0.16-0.29 vs OOS 0.01-0.05) a tuning
bug we can regularize away into a WIN, or does HGB just converge to linear?

Prediction to falsify:
  vol_risk (linear gap ~= -0.014, i.e. linear already at the bias-variance optimum): as we
    regularize harder, train IC falls toward OOS and gate IC rises back toward the LINEAR value
    (0.068) but never exceeds it -> "reverts to linear, can't beat".
  microstructure (the one cell where a tree raised OOS gate IC + fixed 2024): does the gate IC
    HOLD as the gap shrinks (real nonlinear/interaction edge) or COLLAPSE toward the linear 0.024
    (it was overfit noise)?

Configs, light -> heavy, plus a monotonic-constraint variant (a PRINCIPLED regularizer: constrain
each selected feature's effect to its train-IC sign, so the tree can only learn monotone/saturating
shapes + interactions, not sign-flipping noise). Linear top-5 is the reference line.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.signals.ml.feature_pool import build_feature_library
from scripts.ensemble_families import partition_specs

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]
H, EMBARGO = 7, 14
OOS_START, OOS_END = "2022-01-01", "2026-06-30"
GATE = [2022, 2023, 2024]
ALL_Y = [2022, 2023, 2024, 2025, 2026]
COV_MIN = 0.50
K_WIDE = 15           # feature set fed to the trees (let them select within)
K_LIN = 5             # linear reference
TEST_FAMILIES = ["vol_risk", "microstructure"]

# HGB regularization grid, light -> heavy. xheavy (depth1) ~= additive stumps ~= near-linear.
HGB_GRID = [
    ("light",  dict(max_depth=4, max_leaf_nodes=31, min_samples_leaf=20,  l2_regularization=0.0,  max_iter=300, learning_rate=0.05)),
    ("mid",    dict(max_depth=3, max_leaf_nodes=8,  min_samples_leaf=60,  l2_regularization=2.0,  max_iter=150, learning_rate=0.05)),
    ("heavy",  dict(max_depth=2, max_leaf_nodes=4,  min_samples_leaf=150, l2_regularization=5.0,  max_iter=100, learning_rate=0.03)),
    ("xheavy", dict(max_depth=1, max_leaf_nodes=2,  min_samples_leaf=300, l2_regularization=10.0, max_iter=80,  learning_rate=0.03)),
]
MONO_BASE = dict(max_depth=3, max_leaf_nodes=8, min_samples_leaf=60, l2_regularization=2.0,
                 max_iter=150, learning_rate=0.05)  # "mid" capacity + monotone-sign constraints


def _to_grid(df, grid):
    out = df.copy(); out.index = pd.Index([str(d)[:10] for d in out.index], name="date"); return out.reindex(grid)


def _rank_ic(score, fwd):
    df = pd.DataFrame({"s": score, "f": fwd}).dropna()
    ics = [spearmanr(g["s"], g["f"]).statistic for _, g in df.groupby(level="date")
           if g["s"].nunique() > 2 and g["f"].nunique() > 2]
    return float(np.nanmean(ics)) if ics else float("nan")


def _rowcorr(rF, rY):
    a = rF.sub(rF.mean(axis=1), axis=0); b = rY.sub(rY.mean(axis=1), axis=0)
    num = (a * b).sum(axis=1); den = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
    return num / den.replace(0, np.nan)


def main() -> None:
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", OOS_END)
    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index; cols = list(rets.columns)
    fwd = rets.rolling(H).sum().shift(-H); fwd_dm = fwd.sub(fwd.mean(axis=1), axis=0)
    y = (fwd_dm > 0).astype(float).where(fwd_dm.notna())
    pool = {n: _to_grid(df, grid) for n, df in build_feature_library(fs).items()}
    from src.signals.ml.feature_pool.registry import REGISTRY
    families = partition_specs(REGISTRY)

    oos = grid[(grid >= OOS_START) & (grid <= OOS_END)]
    refits = [str(d)[:10] for d in pd.Series(oos).groupby(pd.to_datetime(oos).to_period("M")).min().tolist()]

    cfg_names = [f"lin_top{K_LIN}"] + [f"hgb_{n}" for n, _ in HGB_GRID] + ["hgb_mono"]
    keys = [f"{fam}__{c}" for fam in TEST_FAMILIES for c in cfg_names]
    Pc = {k: pd.DataFrame(np.nan, index=grid, columns=cols) for k in keys}
    tr_ic = {k: [] for k in keys}; nfe = {k: [] for k in keys}

    def stack(names, dates):
        X = pd.DataFrame({f: pool[f].reindex(dates).stack() for f in names})
        X.index = X.index.set_names(["date", "asset"]); return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    def record(key, clf_proba_tr, clf_proba_se, Xall_index, Xseg_index, tr, seg, nfeat):
        tr_ic[key].append(_rank_ic(pd.Series(clf_proba_tr, index=Xall_index),
                                   fwd_dm.reindex(tr).stack().reindex(Xall_index)))
        Pc[key].loc[seg] = (pd.Series(clf_proba_se, index=Xseg_index).unstack()
                            .reindex(index=seg, columns=cols).values)
        nfe[key].append(nfeat)

    for i, r in enumerate(refits):
        seg_end = refits[i + 1] if i + 1 < len(refits) else None
        tr = grid[grid <= r]; tr = tr[: len(tr) - H - EMBARGO]
        seg = grid[(grid >= r) & ((grid < seg_end) if seg_end else (grid <= OOS_END))]
        names = [f for f in pool if pool[f].reindex(tr).notna().mean().mean() >= COV_MIN]
        ytr = y.reindex(tr).stack(); ytr.index = ytr.index.set_names(["date", "asset"])
        J = stack(names, tr).join(ytr.rename("yv"), how="inner").dropna(subset=["yv"])
        yv = J["yv"].astype(int).to_numpy(); Xall = J[names]; Xseg = stack(names, seg)
        rY = fwd_dm.reindex(tr).rank(axis=1)
        ic_mean = {}
        for f in names:
            ics = _rowcorr(pool[f].reindex(tr).rank(axis=1), rY).dropna()
            ic_mean[f] = ics.mean() if len(ics) else 0.0

        for fam in TEST_FAMILIES:
            fam_names = [f for f in families[fam] if f in set(names)]
            by_ic = sorted(fam_names, key=lambda f: -abs(ic_mean[f]))
            sel_w, sel_l = by_ic[:K_WIDE], by_ic[:K_LIN]
            # linear reference (top-5, standardized)
            if sel_l:
                sc = StandardScaler().fit(Xall[sel_l].to_numpy())
                lr = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(sc.transform(Xall[sel_l].to_numpy()), yv)
                record(f"{fam}__lin_top{K_LIN}", lr.predict_proba(sc.transform(Xall[sel_l].to_numpy()))[:, 1],
                       lr.predict_proba(sc.transform(Xseg[sel_l].to_numpy()))[:, 1], Xall.index, Xseg.index, tr, seg, len(sel_l))
            if not sel_w:
                continue
            Xt, Xs = Xall[sel_w].to_numpy(), Xseg[sel_w].to_numpy()
            for n, params in HGB_GRID:
                clf = HistGradientBoostingClassifier(early_stopping=False, random_state=0, **params).fit(Xt, yv)
                record(f"{fam}__hgb_{n}", clf.predict_proba(Xt)[:, 1], clf.predict_proba(Xs)[:, 1],
                       Xall.index, Xseg.index, tr, seg, len(sel_w))
            # monotonic variant: constrain each selected feature to its train-IC sign
            mono = [int(np.sign(ic_mean[f])) for f in sel_w]
            clf = HistGradientBoostingClassifier(early_stopping=False, random_state=0,
                                                 monotonic_cst=mono, **MONO_BASE).fit(Xt, yv)
            record(f"{fam}__hgb_mono", clf.predict_proba(Xt)[:, 1], clf.predict_proba(Xs)[:, 1],
                   Xall.index, Xseg.index, tr, seg, len(sel_w))

    def ic_for(P, dates):
        s = P.reindex(dates).stack()
        if s.empty: return float("nan")
        s.index = s.index.set_names(["date", "asset"])
        return _rank_ic(s, fwd_dm.reindex(dates).stack().reindex(s.index))
    gdates = oos[pd.Series(oos).str[:4].isin([str(yy) for yy in GATE]).values]

    print("=" * 104)
    print("HGB REGULARIZATION SWEEP — does more regularization make trees beat linear?")
    print("=" * 104)
    hdr = (f"{'config':26} {'nfeat':>5} {'wholeIC':>8} {'gateIC':>7} | "
           f"{'2022':>6} {'2023':>6} {'2024':>6} {'2025':>6} {'2026':>6} | {'trainIC':>7} {'gap':>6}")
    for fam in TEST_FAMILIES:
        print(f"\n--- {fam} (linear top-5 is the reference; trees on top-15) ---")
        print(hdr)
        for c in cfg_names:
            k = f"{fam}__{c}"; P = Pc[k]
            whole = ic_for(P, oos); gate = ic_for(P, gdates)
            per = {yr: ic_for(P, grid[grid.str[:4] == str(yr)]) for yr in ALL_Y}
            tic = float(np.nanmean(tr_ic[k])); gap = tic - whole
            print(f"{c:26} {int(round(np.mean(nfe[k]))):>5} {whole:>8.4f} {gate:>7.4f} | "
                  + " ".join(f"{per[yr]:>6.3f}" for yr in ALL_Y) + f" | {tic:>7.3f} {gap:>6.3f}")
    print("\n" + "=" * 104)
    print("READ: vol_risk — does ANY HGB config's gateIC exceed linear 0.068? (prediction: no; it")
    print("rises toward linear as gap shrinks, xheavy ~= linear). microstructure — does gateIC hold")
    print("~0.05 as the gap shrinks, or collapse toward linear 0.024? Monotonic = principled reg.")
    print("=" * 104)


if __name__ == "__main__":
    main()
