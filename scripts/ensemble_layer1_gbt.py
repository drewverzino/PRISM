"""LAYER 1 (gated GBT round): per-family HistGradientBoosting vs the linear control.

The linear gate (scripts/ensemble_layer1.py) earned an attempt for the families that clear a
linear OOS floor in EVERY gate year (vol_risk, momentum, funding_carry). microstructure is
included as a *cautious* test (it fails the floor in 2024 linearly, so its only hope is that the
2024 failure is nonlinear/regime structure a tree can capture); onchain_macro is excluded — it
is structurally XS-null (mostly market_wide broadcasts), and a tree cannot manufacture
cross-sectional signal that is not there.

Why HistGradientBoosting and NOT XGBoost early stopping (deliberate):
  The target is a 7-day-OVERLAPPING sign, so adjacent rows are near-duplicates. XGBoost's main
  edge is a custom early-stopping eval_set, but an honest one needs a temporal embargoed inner
  split; HGB's only does a RANDOM split, which the overlap makes over-optimistic (stops too late
  -> overfits). So instead of leaky early stopping we FIX conservative capacity from first
  principles (shallow trees, high min_samples_leaf, L2) and let the TRAIN->OOS GAP be the overfit
  verdict. Same GBT family, cleaner discipline, no extra dependency, sklearn-native (better for
  eventual wiring into run_v4_pipeline).

Discipline (identical to the linear harness — gotcha #2: ONE selection method everywhere):
  - XS-demeaned fwd-7d-sign target; causal monthly WF; expanding train; purge H + embargo.
  - Selection = mean-per-date-IC (same as scripts/feature_selection_icir.py).
  - Control = the SAME linear L2-logistic top-5 as ensemble_layer1.py, on the SAME folds.
  - Two GBT variants per family:
      gbt_top5   : HGB on the same top-5 features  -> isolates MODEL (linear vs tree).
      gbt_top15  : HGB on within-family top-15     -> lets the tree do its own selection.
  - Verdict: OOS rank-IC (whole + per year) AND train->OOS gap. Gate = 2022/2023/2024 ONLY.
    GROSS IC != net-of-cost edge — Layer 3 (cvxpy, net-of-cost vs books) is the shippable gate.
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
K_LIN = 5            # linear control + gbt-on-same-features
K_GBT_WIDE = 15      # let the tree select within this within-family top set
# qualifiers from the linear gate (+ cautious microstructure); onchain_macro excluded (XS-null)
TEST_FAMILIES = ["vol_risk", "momentum", "funding_carry", "microstructure"]


def _hgb() -> HistGradientBoostingClassifier:
    """Fixed conservative capacity (no early stopping) — thin-signal-safe; gap is the judge."""
    return HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=150,
        min_samples_leaf=60, l2_regularization=2.0, max_leaf_nodes=8,
        early_stopping=False, random_state=0)


def _to_grid(df: pd.DataFrame, grid: pd.Index) -> pd.DataFrame:
    out = df.copy()
    out.index = pd.Index([str(d)[:10] for d in out.index], name="date")
    return out.reindex(grid)


def _rank_ic(score: pd.Series, fwd: pd.Series) -> float:
    df = pd.DataFrame({"s": score, "f": fwd}).dropna()
    ics = [spearmanr(g["s"], g["f"]).statistic for _, g in df.groupby(level="date")
           if g["s"].nunique() > 2 and g["f"].nunique() > 2]
    return float(np.nanmean(ics)) if ics else float("nan")


def _rowcorr(rF: pd.DataFrame, rY: pd.DataFrame) -> pd.Series:
    a = rF.sub(rF.mean(axis=1), axis=0)
    b = rY.sub(rY.mean(axis=1), axis=0)
    num = (a * b).sum(axis=1)
    den = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
    return num / den.replace(0, np.nan)


def main() -> None:
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", OOS_END)
    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index
    cols = list(rets.columns)

    fwd = rets.rolling(H).sum().shift(-H)
    fwd_dm = fwd.sub(fwd.mean(axis=1), axis=0)
    y = (fwd_dm > 0).astype(float).where(fwd_dm.notna())

    pool = {n: _to_grid(df, grid) for n, df in build_feature_library(fs).items()}
    from src.signals.ml.feature_pool.registry import REGISTRY
    families = partition_specs(REGISTRY)

    oos = grid[(grid >= OOS_START) & (grid <= OOS_END)]
    refits = [str(d)[:10] for d in
              pd.Series(oos).groupby(pd.to_datetime(oos).to_period("M")).min().tolist()]

    configs = []
    for fam in TEST_FAMILIES:
        configs += [f"{fam}__lin_top{K_LIN}", f"{fam}__gbt_top{K_LIN}", f"{fam}__gbt_top{K_GBT_WIDE}"]
    Pc = {c: pd.DataFrame(np.nan, index=grid, columns=cols) for c in configs}
    tr_ic = {c: [] for c in configs}
    nfe = {c: [] for c in configs}

    def stack(names: list[str], dates: pd.Index) -> pd.DataFrame:
        X = pd.DataFrame({f: pool[f].reindex(dates).stack() for f in names})
        X.index = X.index.set_names(["date", "asset"])
        return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    def fit_pred(model_kind: str, sel: list[str], Xall: pd.DataFrame, Xseg: pd.DataFrame,
                 yv: np.ndarray, tr: pd.Index, seg: pd.Index, key: str) -> None:
        if not sel:
            nfe[key].append(0); tr_ic[key].append(float("nan")); return
        Xt, Xs = Xall[sel].to_numpy(), Xseg[sel].to_numpy()
        if model_kind == "lin":
            sc = StandardScaler().fit(Xt)
            clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(sc.transform(Xt), yv)
            ptr = clf.predict_proba(sc.transform(Xt))[:, 1]
            pse = clf.predict_proba(sc.transform(Xs))[:, 1]
        else:  # gbt — trees are scale-invariant, no StandardScaler
            clf = _hgb().fit(Xt, yv)
            ptr = clf.predict_proba(Xt)[:, 1]
            pse = clf.predict_proba(Xs)[:, 1]
        tr_ic[key].append(_rank_ic(pd.Series(ptr, index=Xall.index),
                                   fwd_dm.reindex(tr).stack().reindex(Xall.index)))
        Pc[key].loc[seg] = (pd.Series(pse, index=Xseg.index).unstack()
                            .reindex(index=seg, columns=cols).values)
        nfe[key].append(len(sel))

    for i, r in enumerate(refits):
        seg_end = refits[i + 1] if i + 1 < len(refits) else None
        tr = grid[grid <= r]
        tr = tr[: len(tr) - H - EMBARGO]
        seg = grid[(grid >= r) & ((grid < seg_end) if seg_end else (grid <= OOS_END))]

        names = [f for f in pool if pool[f].reindex(tr).notna().mean().mean() >= COV_MIN]
        ytr = y.reindex(tr).stack(); ytr.index = ytr.index.set_names(["date", "asset"])
        J = stack(names, tr).join(ytr.rename("yv"), how="inner").dropna(subset=["yv"])
        yv = J["yv"].astype(int).to_numpy()
        Xall = J[names]
        Xseg = stack(names, seg)

        rY = fwd_dm.reindex(tr).rank(axis=1)
        ic_mean = {}
        for f in names:
            ics = _rowcorr(pool[f].reindex(tr).rank(axis=1), rY).dropna()
            ic_mean[f] = ics.mean() if len(ics) else 0.0

        for fam in TEST_FAMILIES:
            fam_names = [f for f in families[fam] if f in set(names)]
            by_ic = sorted(fam_names, key=lambda f: -abs(ic_mean[f]))
            sel5, sel15 = by_ic[:K_LIN], by_ic[:K_GBT_WIDE]
            fit_pred("lin", sel5, Xall, Xseg, yv, tr, seg, f"{fam}__lin_top{K_LIN}")
            fit_pred("gbt", sel5, Xall, Xseg, yv, tr, seg, f"{fam}__gbt_top{K_LIN}")
            fit_pred("gbt", sel15, Xall, Xseg, yv, tr, seg, f"{fam}__gbt_top{K_GBT_WIDE}")

    # ---- report ----
    def ic_for(P: pd.DataFrame, dates: pd.Index) -> float:
        s = P.reindex(dates).stack()
        if s.empty:
            return float("nan")
        s.index = s.index.set_names(["date", "asset"])
        return _rank_ic(s, fwd_dm.reindex(dates).stack().reindex(s.index))

    gdates = oos[pd.Series(oos).str[:4].isin([str(yy) for yy in GATE]).values]

    print("=" * 108)
    print("LAYER 1 (gated GBT round) — per-family HistGradientBoosting vs linear control")
    print(f"(XS fwd-{H}d-sign, causal monthly WF, {len(refits)} refits, purge {H}+embargo {EMBARGO}; "
          f"HGB depth3/leaf60/L2=2/iter150, no-early-stop)")
    print("=" * 108)
    hdr = (f"{'config':28} {'nfeat':>5} {'wholeIC':>8} {'gateIC':>7} | "
           f"{'2022':>6} {'2023':>6} {'2024':>6} {'2025':>6} {'2026':>6} | {'trainIC':>7} {'gap':>6}")

    def row(name: str, P: pd.DataFrame, nfeat, tic) -> None:
        whole = ic_for(P, oos); gate = ic_for(P, gdates)
        per = {yr: ic_for(P, grid[grid.str[:4] == str(yr)]) for yr in ALL_Y}
        gap = (tic - whole) if (tic == tic) else float("nan")
        print(f"{name:28} {nfeat:>5} {whole:>8.4f} {gate:>7.4f} | "
              + " ".join(f"{per[yr]:>6.3f}" for yr in ALL_Y) + f" | {tic:>7.3f} {gap:>6.3f}")

    print(hdr)
    for fam in TEST_FAMILIES:
        for kind in (f"lin_top{K_LIN}", f"gbt_top{K_LIN}", f"gbt_top{K_GBT_WIDE}"):
            c = f"{fam}__{kind}"
            row(c, Pc[c], int(round(np.mean(nfe[c]))), float(np.nanmean(tr_ic[c])))
        print()
    print("=" * 108)
    print("READ per family: does gbt_top5 beat lin_top5 on GATE IC *without* a bigger train->OOS gap?")
    print("Does gbt_top15 (tree selects) beat gbt_top5? A larger gap at equal/lower gate IC = overfit,")
    print("not edge. Prior global-XGBoost finding: nonlinear never beat linear net-of-cost. Verify here.")
    print("=" * 108)


if __name__ == "__main__":
    main()
