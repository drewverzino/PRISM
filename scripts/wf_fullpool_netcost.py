"""THE GATE: full-pool ML cross-sectional signal vs the 3 books, NET-OF-COST, same pipeline.

Continuous monthly walk-forward (expanding, causal): at each refit, select top-K features by train
univariate IC from build_feature_library (292), fit L2 logistic on the cross-sectional demeaned
fwd-7d-sign target, predict P for the next month. Convert P -> directional long-short book signal
(xs-z -> tanh in [-1,1]). Inject into run_v4_pipeline as all-3-books over OOS (warm-up = real books),
so the pipeline trades the ML signal through the IDENTICAL vol-target/cost/rebalance machinery as the
books run. Compare OOS net-of-cost Sharpe + turnover. Gate = 2022-2024; 2025 spent / 2026 partial.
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

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.signals.books.tf import TFBook
from src.signals.books.ct import CTBook
from src.signals.books.fc import FCBook
from src.signals.ml.feature_pool import build_feature_library

SYMBOLS = ["BTC","ETH","SOL","AVAX","LINK","XRP","DOT","DOGE","LTC","ADA",
           "BCH","UNI","NEAR","RUNE","ICP","AAVE","FIL","INJ"]
H, EMBARGO, TOPK = 7, 14, 40
OOS_START, OOS_END = "2022-01-01", "2026-06-30"
GATE_YEARS = [2022, 2023, 2024]; ALL_YEARS = [2022, 2023, 2024, 2025, 2026]
_BOOKS = {"tf": TFBook, "ct": CTBook, "fc": FCBook}


def _to_grid(df, grid):
    out = df.copy(); out.index = pd.Index([str(d)[:10] for d in out.index], name="date")
    return out.reindex(grid)


def _xs_tanh(p):  # P(beat XS mean) -> directional long-short signal in [-1,1]
    z = p.sub(p.mean(axis=1), axis=0).div(p.std(axis=1).replace(0, np.nan) + 1e-9, axis=0)
    return np.tanh(z / 2.0)


def _sharpe(d):
    w = d.resample("W-FRI").sum()
    return float(w.mean()/w.std()*math.sqrt(52)) if len(w) > 2 and w.std() else 0.0


def main():
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", OOS_END)
    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index
    pool = {n: _to_grid(df, grid) for n, df in build_feature_library(fs).items()}
    raw = {b: _to_grid(_BOOKS[b]().compute(fs), grid) for b in _BOOKS}

    fwd = rets.rolling(H).sum().shift(-H); fwd_dm = fwd.sub(fwd.mean(axis=1), axis=0)
    y = (fwd_dm > 0).astype(float).where(fwd_dm.notna())

    oos_dates = grid[(grid >= OOS_START) & (grid <= OOS_END)]
    months = pd.Series(oos_dates).groupby(pd.to_datetime(oos_dates).to_period("M")).min().tolist()
    refit_dates = [str(d)[:10] for d in months]
    print("="*80)
    print(f"FULL-POOL ML vs BOOKS — net-of-cost | {len(pool)} feats, top-{TOPK} sel, {len(refit_dates)} refits")
    print("="*80)

    def stack(names, dates):
        X = pd.DataFrame({f: pool[f].reindex(dates).stack() for f in names})
        X.index = X.index.set_names(["date","asset"]); return X.replace([np.inf,-np.inf], np.nan)

    # Continuous walk-forward ML score P over OOS
    P = pd.DataFrame(np.nan, index=grid, columns=rets.columns)
    for i, r in enumerate(refit_dates):
        seg_end = refit_dates[i+1] if i+1 < len(refit_dates) else None
        tr = grid[grid <= r]; tr = tr[: len(tr) - H - EMBARGO]
        covmask = pd.Series(grid.isin(tr), index=grid)
        names = [f for f in pool if pool[f].reindex(tr).notna().mean().mean() >= 0.50]
        ytr = y.reindex(tr).stack(); ytr.index = ytr.index.set_names(["date","asset"])
        Xtr = stack(names, tr).join(ytr.rename("y"), how="inner").dropna(subset=["y"])
        yv = Xtr["y"].astype(int).to_numpy(); Xa = Xtr[names].fillna(0.0).to_numpy()
        corr = np.array([abs(np.corrcoef(Xa[:,j], yv)[0,1]) if np.std(Xa[:,j])>1e-9 else 0 for j in range(len(names))])
        sel = [names[j] for j in np.argsort(-corr)[:TOPK]]
        sc = StandardScaler().fit(Xtr[sel].fillna(0.0).to_numpy())
        clf = LogisticRegression(C=1.0, max_iter=3000, solver="lbfgs").fit(sc.transform(Xtr[sel].fillna(0.0).to_numpy()), yv)
        seg = grid[(grid >= r) & ((grid < seg_end) if seg_end else (grid <= OOS_END))]
        Xseg = stack(sel, seg).fillna(0.0)
        p = pd.Series(clf.predict_proba(sc.transform(Xseg.to_numpy()))[:,1], index=Xseg.index)
        P.loc[seg] = p.unstack().reindex(index=seg, columns=P.columns).values

    # OOS rank-IC of the continuous ML score (sanity vs the +0.054 baseline)
    ic = []
    for d in oos_dates:
        a, b = P.loc[d], fwd_dm.loc[d]; m = a.notna() & b.notna()
        if m.sum() > 3: ic.append(spearmanr(a[m], b[m]).statistic)
    print(f"continuous WF OOS rank-IC (whole): {np.nanmean(ic):+.4f}")

    ml_sig = _xs_tanh(P)
    ml = {b: raw[b].copy() for b in _BOOKS}
    for b in _BOOKS:
        ml[b].loc[oos_dates] = ml_sig.loc[oos_dates].values   # OOS = ML signal; warm-up = real book

    common = dict(enable_daily_mode=True, cost_model="empirical", cost_nav=1e7, participation_cap=0.10)
    print("running pipeline x2 (books vs ML)...", flush=True)
    res_books = run_v4_pipeline(fs, SYMBOLS, book_scores_override={b: raw[b] for b in _BOOKS}, **common)
    res_ml = run_v4_pipeline(fs, SYMBOLS, book_scores_override=ml, **common)

    def oos(res, lo=OOS_START, hi=OOS_END):
        d = res.daily_returns.copy(); d.index = pd.to_datetime(d.index)
        return d[(d.index >= pd.Timestamp(lo)) & (d.index <= pd.Timestamp(hi))]
    def turn(res):
        t = res.turnover_per_rebal
        if t is None or t.empty: return float("nan")
        t = t.copy(); t.index = pd.to_datetime(t.index)
        o = t[(t.index >= pd.Timestamp(OOS_START)) & (t.index <= pd.Timestamp(OOS_END))]
        return float(o.mean()) if len(o) else float("nan")

    db, dm = oos(res_books), oos(res_ml)
    g = lambda d, yrs: _sharpe(d[d.index.year.isin(yrs)])
    print(f"\n{'':12} {'gate(22-24)':>12} {'whole':>8} | " + " ".join(f"{yr:>7}" for yr in ALL_YEARS))
    print(f"{'BOOKS':12} {g(db,GATE_YEARS):>12.3f} {_sharpe(db):>8.3f} | " +
          " ".join(f"{g(db,[yr]):>7.3f}" for yr in ALL_YEARS))
    print(f"{'ML full-pool':12} {g(dm,GATE_YEARS):>12.3f} {_sharpe(dm):>8.3f} | " +
          " ".join(f"{g(dm,[yr]):>7.3f}" for yr in ALL_YEARS))
    print(f"{'Δ (ML-books)':12} {g(dm,GATE_YEARS)-g(db,GATE_YEARS):>12.3f} {_sharpe(dm)-_sharpe(db):>8.3f} | " +
          " ".join(f"{g(dm,[yr])-g(db,[yr]):>+7.3f}" for yr in ALL_YEARS))
    print(f"\nturnover/rebal:  books {turn(res_books):.4f}   ML {turn(res_ml):.4f}")
    print("="*80)
    print("Gate = 2022-2024. ML beats books net-of-cost there => the full pool adds real value;")
    print("ML ~ or < books => the +0.054 gross IC does not survive costs (ship the books).")
    print("="*80)


if __name__ == "__main__":
    main()
