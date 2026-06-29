"""LAYER 3 — THE NET-OF-COST GATE: the learned multi-book (4mixed) signal vs the 3 books.

Builds the 4mixed combined cross-sectional signal (linear momentum/funding_carry/vol_risk +
HGB-monotonic microstructure; onchain_macro dropped), converts it to a directional long-short
book signal in [-1,1], injects it into run_v4_pipeline as all 3 books over OOS (warm-up = real
books) — the wf_fullpool_netcost pattern — so it trades through the IDENTICAL vol-target / cost /
rebalance / regime-exposure machinery as the books. Compares NET-OF-COST Sharpe + turnover.

This is the only verdict that ships (CLAUDE.md): gross rank-IC != net-of-cost edge. The prior
full-pool ML had gross IC 0.054 yet LOST here (gate Sharpe 0.077 vs books 0.416) on regime-fragile
direction + costs. 4mixed is more regime-robust (gross gate-IC positive all 3 years) — does that
survive costs, especially microstructure's higher per-asset costs? Gate = 2022-2024.
"""
from __future__ import annotations

import math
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
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.signals.books.tf import TFBook
from src.signals.books.ct import CTBook
from src.signals.books.fc import FCBook
from src.signals.ml.feature_pool import build_feature_library
from scripts.ensemble_families import FAMILIES, partition_specs

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]
H, EMBARGO, COV_MIN, K_LIN, K_TREE = 7, 14, 0.50, 5, 15
OOS_START, OOS_END = "2022-01-01", "2026-06-30"
GATE = [2022, 2023, 2024]; ALL_Y = [2022, 2023, 2024, 2025, 2026]
LINEAR_FAMS = ["momentum", "funding_carry", "vol_risk"]
TREE_FAM = "microstructure"
_BOOKS = {"tf": TFBook, "ct": CTBook, "fc": FCBook}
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


def _xs_tanh(P):
    return np.tanh(_xs_z(P) / 2.0)


def _sharpe(d):
    w = d.resample("W-FRI").sum()
    return float(w.mean() / w.std() * math.sqrt(52)) if len(w) > 2 and w.std() else 0.0


def build_4mixed_signal(fs, grid, cols, fwd_dm, y, pool, families):
    oos = grid[(grid >= OOS_START) & (grid <= OOS_END)]
    refits = [str(d)[:10] for d in pd.Series(oos).groupby(pd.to_datetime(oos).to_period("M")).min().tolist()]
    lin = {fam: pd.DataFrame(np.nan, index=grid, columns=cols) for fam in LINEAR_FAMS}
    micro = pd.DataFrame(np.nan, index=grid, columns=cols)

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
        for fam in LINEAR_FAMS:
            sel = sorted([f for f in families[fam] if f in set(names)], key=lambda f: -abs(ic_mean[f]))[:K_LIN]
            if sel:
                sc = StandardScaler().fit(Xall[sel].to_numpy())
                lr = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(sc.transform(Xall[sel].to_numpy()), yv)
                lin[fam].loc[seg] = (pd.Series(lr.predict_proba(sc.transform(Xseg[sel].to_numpy()))[:, 1],
                                     index=Xseg.index).unstack().reindex(index=seg, columns=cols).values)
        selw = sorted([f for f in families[TREE_FAM] if f in set(names)], key=lambda f: -abs(ic_mean[f]))[:K_TREE]
        if selw:
            mono = [int(np.sign(ic_mean[f])) for f in selw]
            clf = HistGradientBoostingClassifier(monotonic_cst=mono, **MONO_PARAMS).fit(Xall[selw].to_numpy(), yv)
            micro.loc[seg] = (pd.Series(clf.predict_proba(Xseg[selw].to_numpy())[:, 1],
                              index=Xseg.index).unstack().reindex(index=seg, columns=cols).values)
    layers = np.stack([_xs_z(P).reindex(index=grid, columns=cols).values
                       for P in [lin["momentum"], lin["funding_carry"], lin["vol_risk"], micro]])
    with np.errstate(invalid="ignore"):
        return pd.DataFrame(np.nanmean(layers, axis=0), index=grid, columns=cols)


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
    raw = {b: _to_grid(_BOOKS[b]().compute(fs), grid) for b in _BOOKS}

    print("building 4mixed signal (54 refits, linear x3 + HGB-mono micro)...", flush=True)
    combined = build_4mixed_signal(fs, grid, cols, fwd_dm, y, pool, families)

    oos_dates = grid[(grid >= OOS_START) & (grid <= OOS_END)]
    ic = []
    for d in oos_dates:
        a, b = combined.loc[d], fwd_dm.loc[d]; m = a.notna() & b.notna()
        if m.sum() > 3: ic.append(spearmanr(a[m], b[m]).statistic)
    print(f"4mixed combined OOS gross rank-IC (whole): {np.nanmean(ic):+.4f}")

    ml_sig = _xs_tanh(combined)
    ml = {b: raw[b].copy() for b in _BOOKS}
    for b in _BOOKS:
        ml[b].loc[oos_dates] = ml_sig.loc[oos_dates].values

    common = dict(enable_daily_mode=True, cost_model="empirical", cost_nav=1e7, participation_cap=0.10)
    print("running pipeline x2 (books vs 4mixed)...", flush=True)
    res_books = run_v4_pipeline(fs, SYMBOLS, book_scores_override={b: raw[b] for b in _BOOKS}, **common)
    res_ml = run_v4_pipeline(fs, SYMBOLS, book_scores_override=ml, **common)

    def oos(res):
        d = res.daily_returns.copy(); d.index = pd.to_datetime(d.index)
        return d[(d.index >= pd.Timestamp(OOS_START)) & (d.index <= pd.Timestamp(OOS_END))]

    def turn(res):
        t = res.turnover_per_rebal
        if t is None or t.empty: return float("nan")
        t = t.copy(); t.index = pd.to_datetime(t.index)
        o = t[(t.index >= pd.Timestamp(OOS_START)) & (t.index <= pd.Timestamp(OOS_END))]
        return float(o.mean()) if len(o) else float("nan")

    db, dm = oos(res_books), oos(res_ml)
    g = lambda d, yrs: _sharpe(d[d.index.year.isin(yrs)])
    print("=" * 92)
    print("NET-OF-COST GATE — learned multi-book (4mixed) vs books, identical pipeline, $10MM cost")
    print("=" * 92)
    print(f"{'':14} {'gate(22-24)':>12} {'whole':>8} | " + " ".join(f"{yr:>7}" for yr in ALL_Y))
    print(f"{'BOOKS':14} {g(db,GATE):>12.3f} {_sharpe(db):>8.3f} | " + " ".join(f"{g(db,[yr]):>7.3f}" for yr in ALL_Y))
    print(f"{'4mixed ML':14} {g(dm,GATE):>12.3f} {_sharpe(dm):>8.3f} | " + " ".join(f"{g(dm,[yr]):>7.3f}" for yr in ALL_Y))
    print(f"{'Δ (ML-books)':14} {g(dm,GATE)-g(db,GATE):>12.3f} {_sharpe(dm)-_sharpe(db):>8.3f} | "
          + " ".join(f"{g(dm,[yr])-g(db,[yr]):>+7.3f}" for yr in ALL_Y))
    print(f"\nturnover/rebal:  books {turn(res_books):.4f}   4mixed {turn(res_ml):.4f}")
    print("=" * 92)
    print("4mixed beats books on the GATE net-of-cost => the learned multi-book adds real value.")
    print("4mixed ~/< books => the gross gate-IC gain does not survive costs (ship the books).")
    print("=" * 92)


if __name__ == "__main__":
    main()
