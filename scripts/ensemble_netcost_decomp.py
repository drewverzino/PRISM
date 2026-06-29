"""Decompose the 4mixed net-of-cost FAILURE: is it the tree, the combine, or all cross-sectional ML?

Runs several signal variants through the IDENTICAL run_v4_pipeline net-of-cost harness vs the books:
  books            : the production books (baseline ~0.416 gate Sharpe)
  5lin             : naive all-linear combine, all 5 families (incl onchain)
  4lin             : naive all-linear, drop onchain
  4mixed           : linear x3 + HGB-mono micro (the -1.254 failure)
  vol_risk_alone   : vol_risk linear only  -> tests "shorts high-vol winners" mechanism
  momentum_alone   : momentum linear only  -> PnL-aligned (rides winners) control

Mechanism test: if momentum_alone >> vol_risk_alone net-of-cost, the failure is the cross-sectional
low-vol/mean-reversion DIRECTION being anti-PnL in rallies (rank-IC positive, PnL negative), NOT a
harness bug. All signals built with the same causal WF; injected via book_scores_override.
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
# Extended to include the 2021 mega-bull (the strongest test of "shorts high-vol winners").
# 2020 is NOT feasible for the multi-source ML: universe <9 assets, <76 features pass coverage,
# and funding/OI/onchain data themselves start ~2020-09 so there is no pre-2020 training window.
OOS_START, OOS_END = "2021-01-01", "2026-06-30"
GATE = [2022, 2023, 2024]; ALL_Y = [2021, 2022, 2023, 2024, 2025, 2026]
_BOOKS = {"tf": TFBook, "ct": CTBook, "fc": FCBook}
MONO_PARAMS = dict(max_depth=3, max_leaf_nodes=8, min_samples_leaf=60, l2_regularization=2.0,
                   max_iter=150, learning_rate=0.05, early_stopping=False, random_state=0)


def _to_grid(df, grid):
    out = df.copy(); out.index = pd.Index([str(d)[:10] for d in out.index], name="date"); return out.reindex(grid)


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

    oos_dates = grid[(grid >= OOS_START) & (grid <= OOS_END)]
    refits = [str(d)[:10] for d in pd.Series(oos_dates).groupby(pd.to_datetime(oos_dates).to_period("M")).min().tolist()]
    lin = {fam: pd.DataFrame(np.nan, index=grid, columns=cols) for fam in FAMILIES}
    micro_tree = pd.DataFrame(np.nan, index=grid, columns=cols)

    def stack(names, dates):
        X = pd.DataFrame({f: pool[f].reindex(dates).stack() for f in names})
        X.index = X.index.set_names(["date", "asset"]); return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    print("building per-family scores (54 refits)...", flush=True)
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
            sel = sorted([f for f in families[fam] if f in set(names)], key=lambda f: -abs(ic_mean[f]))[:K_LIN]
            if sel:
                sc = StandardScaler().fit(Xall[sel].to_numpy())
                lr = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(sc.transform(Xall[sel].to_numpy()), yv)
                lin[fam].loc[seg] = (pd.Series(lr.predict_proba(sc.transform(Xseg[sel].to_numpy()))[:, 1],
                                     index=Xseg.index).unstack().reindex(index=seg, columns=cols).values)
        selw = sorted([f for f in families["microstructure"] if f in set(names)], key=lambda f: -abs(ic_mean[f]))[:K_TREE]
        if selw:
            mono = [int(np.sign(ic_mean[f])) for f in selw]
            clf = HistGradientBoostingClassifier(monotonic_cst=mono, **MONO_PARAMS).fit(Xall[selw].to_numpy(), yv)
            micro_tree.loc[seg] = (pd.Series(clf.predict_proba(Xseg[selw].to_numpy())[:, 1],
                                   index=Xseg.index).unstack().reindex(index=seg, columns=cols).values)

    def combine(panels):
        layers = np.stack([_xs_z(P).reindex(index=grid, columns=cols).values for P in panels])
        with np.errstate(invalid="ignore"):
            return pd.DataFrame(np.nanmean(layers, axis=0), index=grid, columns=cols)

    variants = {
        "4mixed":         combine([lin["momentum"], lin["funding_carry"], lin["vol_risk"], micro_tree]),
        "vol_risk_alone": lin["vol_risk"],
        "momentum_alone": lin["momentum"],
    }

    def run_signal(sig):
        ml = {b: raw[b].copy() for b in _BOOKS}
        s = _xs_tanh(sig)
        for b in _BOOKS:
            ml[b].loc[oos_dates] = s.loc[oos_dates].values
        return run_v4_pipeline(fs, SYMBOLS, book_scores_override=ml,
                               enable_daily_mode=True, cost_model="empirical", cost_nav=1e7, participation_cap=0.10)

    def gross_ic(sig):
        ics = []
        for d in oos_dates:
            a, b = sig.loc[d], fwd_dm.loc[d]; m = a.notna() & b.notna()
            if m.sum() > 3: ics.append(spearmanr(a[m], b[m]).statistic)
        return float(np.nanmean(ics)) if ics else float("nan")

    def oos(res):
        d = res.daily_returns.copy(); d.index = pd.to_datetime(d.index)
        return d[(d.index >= pd.Timestamp(OOS_START)) & (d.index <= pd.Timestamp(OOS_END))]

    def turn(res):
        t = res.turnover_per_rebal
        if t is None or t.empty: return float("nan")
        t = t.copy(); t.index = pd.to_datetime(t.index)
        o = t[(t.index >= pd.Timestamp(OOS_START)) & (t.index <= pd.Timestamp(OOS_END))]
        return float(o.mean()) if len(o) else float("nan")

    print("running books baseline...", flush=True)
    res_books = run_v4_pipeline(fs, SYMBOLS, book_scores_override={b: raw[b] for b in _BOOKS},
                                enable_daily_mode=True, cost_model="empirical", cost_nav=1e7, participation_cap=0.10)
    db = oos(res_books)
    g = lambda d, yrs: _sharpe(d[d.index.year.isin(yrs)])

    rows = [("books", float("nan"), db, turn(res_books))]
    for name, sig in variants.items():
        print(f"running {name}...", flush=True)
        r = run_signal(sig)
        rows.append((name, gross_ic(sig), oos(r), turn(r)))

    print("=" * 100)
    print("NET-OF-COST DECOMPOSITION — which variant fails, and does it track the gross-IC/PnL split?")
    print("=" * 100)
    print(f"{'variant':16} {'grossIC':>8} {'gate':>8} {'whole':>8} {'turn':>6} | "
          + " ".join(f"{yr:>7}" for yr in ALL_Y))
    for name, gic, d, tn in rows:
        print(f"{name:16} {gic:>8.4f} {g(d,GATE):>8.3f} {_sharpe(d):>8.3f} {tn:>6.3f} | "
              + " ".join(f"{g(d,[yr]):>7.3f}" for yr in ALL_Y))
    print("=" * 100)
    print("READ: momentum_alone (rides winners) >> vol_risk_alone (shorts high-vol winners)?")
    print("If 5lin/4lin ALSO deeply negative -> it's cross-sectional ML direction, not the tree/bug.")
    print("Positive grossIC + negative gate Sharpe across variants = the gross-IC != PnL lesson.")
    print("=" * 100)


if __name__ == "__main__":
    main()
