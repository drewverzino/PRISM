"""Net-of-cost gate with TURNOVER-CONTROLLED sizing on the full-pool ML signal.

Same continuous WF ML score as wf_fullpool_netcost.py, but the directional signal is EWM-smoothed
(two a-priori spans, no open-ended tuning) to slow churn -> lower turnover -> less cost drag. Reports,
per variant: post-smoothing gross rank-IC (smoothing lags the signal, costing some IC), OOS net-of-cost
Sharpe, and turnover. Pre-registered: goal is ML turnover ~ books; does net Sharpe then beat the books?
"""
from __future__ import annotations
import math, sys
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
GATE = [2022, 2023, 2024]; ALL_Y = [2022, 2023, 2024, 2025, 2026]
_BOOKS = {"tf": TFBook, "ct": CTBook, "fc": FCBook}
SPANS = [0, 10, 21]   # 0 = raw (no smoothing); 10/21-day EWM


def _to_grid(df, grid):
    out = df.copy(); out.index = pd.Index([str(d)[:10] for d in out.index], name="date"); return out.reindex(grid)
def _xs_tanh(p):
    z = p.sub(p.mean(axis=1), axis=0).div(p.std(axis=1).replace(0, np.nan) + 1e-9, axis=0); return np.tanh(z/2.0)
def _sharpe(d):
    w = d.resample("W-FRI").sum(); return float(w.mean()/w.std()*math.sqrt(52)) if len(w) > 2 and w.std() else 0.0


def main():
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", OOS_END)
    rets = fs.log_returns_panel(horizon=1).copy(); rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index
    pool = {n: _to_grid(df, grid) for n, df in build_feature_library(fs).items()}
    raw = {b: _to_grid(_BOOKS[b]().compute(fs), grid) for b in _BOOKS}
    fwd = rets.rolling(H).sum().shift(-H); fwd_dm = fwd.sub(fwd.mean(axis=1), axis=0)
    y = (fwd_dm > 0).astype(float).where(fwd_dm.notna())
    oos = grid[(grid >= OOS_START) & (grid <= OOS_END)]
    refits = [str(d)[:10] for d in pd.Series(oos).groupby(pd.to_datetime(oos).to_period("M")).min().tolist()]

    def stack(names, dates):
        X = pd.DataFrame({f: pool[f].reindex(dates).stack() for f in names}); X.index = X.index.set_names(["date","asset"])
        return X.replace([np.inf,-np.inf], np.nan)

    # continuous WF ML score P (computed once)
    P = pd.DataFrame(np.nan, index=grid, columns=rets.columns)
    for i, r in enumerate(refits):
        seg_end = refits[i+1] if i+1 < len(refits) else None
        tr = grid[grid <= r]; tr = tr[: len(tr) - H - EMBARGO]
        names = [f for f in pool if pool[f].reindex(tr).notna().mean().mean() >= 0.50]
        ytr = y.reindex(tr).stack(); ytr.index = ytr.index.set_names(["date","asset"])
        Xtr = stack(names, tr).join(ytr.rename("y"), how="inner").dropna(subset=["y"])
        yv = Xtr["y"].astype(int).to_numpy(); Xa = Xtr[names].fillna(0.0).to_numpy()
        corr = np.array([abs(np.corrcoef(Xa[:,j], yv)[0,1]) if np.std(Xa[:,j])>1e-9 else 0 for j in range(len(names))])
        sel = [names[j] for j in np.argsort(-corr)[:TOPK]]
        sc = StandardScaler().fit(Xtr[sel].fillna(0.0).to_numpy())
        clf = LogisticRegression(C=1.0, max_iter=3000, solver="lbfgs").fit(sc.transform(Xtr[sel].fillna(0.0).to_numpy()), yv)
        seg = grid[(grid >= r) & ((grid < seg_end) if seg_end else (grid <= OOS_END))]
        Xs = stack(sel, seg).fillna(0.0)
        p = pd.Series(clf.predict_proba(sc.transform(Xs.to_numpy()))[:,1], index=Xs.index)
        P.loc[seg] = p.unstack().reindex(index=seg, columns=P.columns).values

    base_sig = _xs_tanh(P)
    common = dict(enable_daily_mode=True, cost_model="empirical", cost_nav=1e7, participation_cap=0.10)

    def gross_ic(sig):
        ic = []
        for d in oos:
            a, b = sig.loc[d], fwd_dm.loc[d]; m = a.notna() & b.notna()
            if m.sum() > 3: ic.append(spearmanr(a[m], b[m]).statistic)
        return float(np.nanmean(ic))
    def run(sig):
        ml = {b: raw[b].copy() for b in _BOOKS}
        for b in _BOOKS: ml[b].loc[oos] = sig.loc[oos].values
        return run_v4_pipeline(fs, SYMBOLS, book_scores_override=ml, **common)
    def slc(res):
        d = res.daily_returns.copy(); d.index = pd.to_datetime(d.index)
        return d[(d.index >= pd.Timestamp(OOS_START)) & (d.index <= pd.Timestamp(OOS_END))]
    def turn(res):
        t = res.turnover_per_rebal
        if t is None or t.empty: return float("nan")
        t = t.copy(); t.index = pd.to_datetime(t.index)
        o = t[(t.index >= pd.Timestamp(OOS_START)) & (t.index <= pd.Timestamp(OOS_END))]
        return float(o.mean()) if len(o) else float("nan")

    print("running books baseline + 3 ML turnover variants...", flush=True)
    res_books = run_v4_pipeline(fs, SYMBOLS, book_scores_override={b: raw[b] for b in _BOOKS}, **common)
    db = slc(res_books); g = lambda d, yrs: _sharpe(d[d.index.year.isin(yrs)])
    print("="*80)
    print(f"{'variant':14} {'grossIC':>8} {'turnover':>9} {'gateShrp':>9} {'wholeShrp':>10} | per-year gate Sharpe")
    print(f"{'BOOKS':14} {'--':>8} {turn(res_books):>9.4f} {g(db,GATE):>9.3f} {_sharpe(db):>10.3f} | "
          + " ".join(f"{g(db,[y]):+.2f}" for y in ALL_Y))
    for span in SPANS:
        sig = base_sig if span == 0 else _xs_tanh(P).ewm(span=span, min_periods=1).mean().clip(-1,1)
        # re-smooth on the tanh signal for span>0; recompute via ewm on base_sig directly:
        if span > 0:
            sig = base_sig.ewm(span=span, min_periods=1).mean().clip(-1.0, 1.0)
        res = run(sig); dm = slc(res)
        tag = "ML-raw" if span == 0 else f"ML-ewm{span}"
        print(f"{tag:14} {gross_ic(sig):>8.4f} {turn(res):>9.4f} {g(dm,GATE):>9.3f} {_sharpe(dm):>10.3f} | "
              + " ".join(f"{g(dm,[y]):+.2f}" for y in ALL_Y))
    print("="*80)
    print("Read: if smoothing cuts turnover but gate Sharpe still < books, the signal genuinely does")
    print("not add net value (the loss is the regime-unstable DIRECTION, not just churn).")
    print("="*80)


if __name__ == "__main__":
    main()
