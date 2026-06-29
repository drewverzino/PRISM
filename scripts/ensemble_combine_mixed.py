"""Mixed per-family model combine: linear x3 + HGB(microstructure), vs the all-linear combine.

The regularization sweep showed the right MODEL CLASS differs per family:
  - linear top-5  : momentum, funding_carry, vol_risk  (trees can't beat linear there)
  - HGB monotonic : microstructure (depth-2, IC-sign-constrained — genuinely nonlinear, +0.03
                    gross gate-IC over linear, fixes 2024)
  - drop          : onchain_macro (XS-null under the cross-sectional target)

This isolates two effects on the naive equal-weight combine's gate-IC vs the all-linear 5-family
baseline (0.078): (a) dropping onchain_macro, (b) using a tree for microstructure.

Discipline: same causal monthly WF / purge+embargo / mean-per-date-IC selection. microstructure's
HGB config is the PRINCIPLED 'mono' (monotonic IC-sign prior + depth-2 + L2), NOT a gate-tuned
pick; the sweep showed the edge is robust across mid/heavy/mono. GROSS IC only — Layer 3
net-of-cost vs books is the shippable gate.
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
from scripts.ensemble_families import FAMILIES, partition_specs

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]
H, EMBARGO = 7, 14
OOS_START, OOS_END = "2022-01-01", "2026-06-30"
GATE = [2022, 2023, 2024]
ALL_Y = [2022, 2023, 2024, 2025, 2026]
COV_MIN, K_LIN, K_TREE = 0.50, 5, 15
LINEAR_FAMS = ["momentum", "funding_carry", "vol_risk"]
TREE_FAM = "microstructure"
SCRATCH = Path("/private/tmp/claude-501/-Users-amv10802-Desktop-PRISM/"
               "4b2b88eb-077c-4170-89f3-547ba42da09c/scratchpad")
POST_PARQUET = SCRATCH / "blended_posterior.parquet"
MONO_PARAMS = dict(max_depth=3, max_leaf_nodes=8, min_samples_leaf=60, l2_regularization=2.0,
                   max_iter=150, learning_rate=0.05, early_stopping=False, random_state=0)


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


def _xs_z(P):
    return P.sub(P.mean(axis=1), axis=0).div(P.std(axis=1).replace(0, np.nan) + 1e-9, axis=0)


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

    # per-family scores: linear top5 for ALL 5 (for the all-linear baselines) + HGB-mono micro
    lin = {fam: pd.DataFrame(np.nan, index=grid, columns=cols) for fam in FAMILIES}
    micro_tree = pd.DataFrame(np.nan, index=grid, columns=cols)

    def stack(names, dates):
        X = pd.DataFrame({f: pool[f].reindex(dates).stack() for f in names})
        X.index = X.index.set_names(["date", "asset"]); return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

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
            v = ics.mean() if len(ics) else 0.0
            ic_mean[f] = 0.0 if not np.isfinite(v) else v
        for fam in FAMILIES:
            fam_names = [f for f in families[fam] if f in set(names)]
            sel = sorted(fam_names, key=lambda f: -abs(ic_mean[f]))[:K_LIN]
            if sel:
                sc = StandardScaler().fit(Xall[sel].to_numpy())
                lr = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(sc.transform(Xall[sel].to_numpy()), yv)
                lin[fam].loc[seg] = (pd.Series(lr.predict_proba(sc.transform(Xseg[sel].to_numpy()))[:, 1],
                                     index=Xseg.index).unstack().reindex(index=seg, columns=cols).values)
        # microstructure tree (HGB-mono, top-15)
        mnames = [f for f in families[TREE_FAM] if f in set(names)]
        selw = sorted(mnames, key=lambda f: -abs(ic_mean[f]))[:K_TREE]
        if selw:
            mono = [int(np.sign(ic_mean[f])) for f in selw]
            clf = HistGradientBoostingClassifier(monotonic_cst=mono, **MONO_PARAMS).fit(Xall[selw].to_numpy(), yv)
            micro_tree.loc[seg] = (pd.Series(clf.predict_proba(Xseg[selw].to_numpy())[:, 1],
                                   index=Xseg.index).unstack().reindex(index=seg, columns=cols).values)

    def combine(panels):
        layers = np.stack([_xs_z(P).reindex(index=grid, columns=cols).values for P in panels])
        with np.errstate(invalid="ignore"):
            return pd.DataFrame(np.nanmean(layers, axis=0), index=grid, columns=cols)

    combos = {
        "5lin (incl onchain)": combine([lin[f] for f in FAMILIES]),
        "4lin (drop onchain)": combine([lin[f] for f in [*LINEAR_FAMS, TREE_FAM]]),
        "4mixed (micro=HGB)":  combine([lin["momentum"], lin["funding_carry"], lin["vol_risk"], micro_tree]),
    }

    def ic_for(P, dates):
        s = P.reindex(dates).stack()
        if s.empty: return float("nan")
        s.index = s.index.set_names(["date", "asset"])
        return _rank_ic(s, fwd_dm.reindex(dates).stack().reindex(s.index))
    gdates = oos[pd.Series(oos).str[:4].isin([str(yy) for yy in GATE]).values]

    print("=" * 100)
    print("MIXED PER-FAMILY COMBINE — linear x3 + HGB(microstructure), vs all-linear combine")
    print("=" * 100)
    hdr = f"{'combine':22} {'wholeIC':>8} {'gateIC':>7} | {'2022':>6} {'2023':>6} {'2024':>6} {'2025':>6} {'2026':>6}"
    print(hdr)
    for name, P in combos.items():
        per = {yr: ic_for(P, grid[grid.str[:4] == str(yr)]) for yr in ALL_Y}
        print(f"{name:22} {ic_for(P, oos):>8.4f} {ic_for(P, gdates):>7.4f} | "
              + " ".join(f"{per[yr]:>6.3f}" for yr in ALL_Y))
    print("\nreference: microstructure standalone — linear gate 0.024  vs  HGB-mono gate 0.053")
    print("=" * 100)
    print("READ: does 4mixed gate-IC clear the all-linear 5lin (0.078)? Does dropping onchain (5lin->")
    print("4lin) help on its own? Gross only — Layer 3 net-of-cost vs books is the shippable verdict.")
    print("=" * 100)


if __name__ == "__main__":
    main()
