"""Test the user's hypothesis: is the ML's regime-fragility fixable by feeding the HMM regime in as
a DIRECT ML INPUT? Three configs in one causal walk-forward:
  base            : top-K features, no regime              -> the +0.054 baseline
  regime_additive : top-K + 3 posteriors (additive)         -> should do ~nothing (only shifts intercept)
  regime_interact : top-K + top-K x {p_trend,p_chop,p_stress} interactions -> regime-conditional slopes

Regime posteriors are the production causal blended_posterior (rolling monthly HMM refit, lookahead-free
per hmm.py). Metric: OOS cross-sectional rank-IC, whole + per gate year (esp 2024, the collapse) +
train-vs-OOS gap (overfit watch).
"""
from __future__ import annotations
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
H, EMBARGO, TOPK = 7, 14, 25
OOS_START, OOS_END = "2022-01-01", "2026-06-30"
GATE = [2022, 2023, 2024]; ALL_Y = [2022, 2023, 2024, 2025, 2026]
REG = ["p_trending", "p_choppy", "p_stress"]
_BOOKS = {"tf": TFBook, "ct": CTBook, "fc": FCBook}


def _to_grid(df, grid):
    out = df.copy(); out.index = pd.Index([str(d)[:10] for d in out.index], name="date"); return out.reindex(grid)


def _rank_ic(score, fwd):
    df = pd.DataFrame({"s": score, "f": fwd}).dropna()
    ics = [spearmanr(g["s"], g["f"]).statistic for _, g in df.groupby(level="date")
           if g["s"].nunique() > 2 and g["f"].nunique() > 2]
    return float(np.nanmean(ics)) if ics else float("nan")


def main():
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", OOS_END)
    rets = fs.log_returns_panel(horizon=1).copy(); rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index
    fwd = rets.rolling(H).sum().shift(-H); fwd_dm = fwd.sub(fwd.mean(axis=1), axis=0)
    y = (fwd_dm > 0).astype(float).where(fwd_dm.notna())
    pool = {n: _to_grid(df, grid) for n, df in build_feature_library(fs).items()}

    print("getting causal regime posteriors from pipeline...", flush=True)
    raw = {b: _to_grid(_BOOKS[b]().compute(fs), grid) for b in _BOOKS}
    res = run_v4_pipeline(fs, SYMBOLS, book_scores_override={b: raw[b] for b in _BOOKS},
                          enable_daily_mode=True, cost_model="empirical", cost_nav=1e7, participation_cap=0.10)
    post = _to_grid(res.blended_posterior[REG], grid).ffill()

    oos = grid[(grid >= OOS_START) & (grid <= OOS_END)]
    refits = [str(d)[:10] for d in pd.Series(oos).groupby(pd.to_datetime(oos).to_period("M")).min().tolist()]

    def stack(names, dates):
        X = pd.DataFrame({f: pool[f].reindex(dates).stack() for f in names}); X.index = X.index.set_names(["date","asset"])
        return X.replace([np.inf,-np.inf], np.nan).fillna(0.0)

    def with_regime(Xbase, mode):
        if mode == "base":
            return Xbase.to_numpy()
        dts = Xbase.index.get_level_values("date")
        pr = np.column_stack([dts.map(post[c]).astype(float).fillna(1/3).to_numpy() for c in REG])  # (n,3)
        if mode == "additive":
            return np.hstack([Xbase.to_numpy(), pr])
        # interactions: base + base⊙each regime posterior
        Xb = Xbase.to_numpy()
        return np.hstack([Xb] + [Xb * pr[:, k:k+1] for k in range(3)])

    # P[config] continuous OOS score
    Pc = {m: pd.DataFrame(np.nan, index=grid, columns=rets.columns) for m in ["base","additive","interact"]}
    tr_ic = {m: [] for m in Pc}
    for i, r in enumerate(refits):
        seg_end = refits[i+1] if i+1 < len(refits) else None
        tr = grid[grid <= r]; tr = tr[: len(tr) - H - EMBARGO]
        names = [f for f in pool if pool[f].reindex(tr).notna().mean().mean() >= 0.50]
        ytr = y.reindex(tr).stack(); ytr.index = ytr.index.set_names(["date","asset"])
        J = stack(names, tr).join(ytr.rename("y"), how="inner").dropna(subset=["y"])
        yv = J["y"].astype(int).to_numpy(); Xa = J[names].to_numpy()
        corr = np.array([abs(np.corrcoef(Xa[:,j], yv)[0,1]) if np.std(Xa[:,j])>1e-9 else 0 for j in range(len(names))])
        sel = [names[j] for j in np.argsort(-corr)[:TOPK]]
        seg = grid[(grid >= r) & ((grid < seg_end) if seg_end else (grid <= OOS_END))]
        Jtr = J[sel]; Jseg = stack(sel, seg)
        for m_key, mode in [("base","base"),("additive","additive"),("interact","interact")]:
            Xtr = with_regime(Jtr, mode); Xse = with_regime(Jseg, mode)
            sc = StandardScaler().fit(Xtr)
            clf = LogisticRegression(C=1.0, max_iter=3000, solver="lbfgs").fit(sc.transform(Xtr), yv)
            ptr = clf.predict_proba(sc.transform(Xtr))[:,1]
            pse = clf.predict_proba(sc.transform(Xse))[:,1]
            tr_ic[m_key].append(_rank_ic(pd.Series(ptr, index=Jtr.index), fwd_dm.reindex(tr).stack().reindex(Jtr.index)))
            Pc[m_key].loc[seg] = pd.Series(pse, index=Jseg.index).unstack().reindex(index=seg, columns=rets.columns).values

    print("="*78)
    print(f"REGIME AS DIRECT ML INPUT — does it fix the 2024 collapse? (top-{TOPK} base, L2)")
    print("="*78)
    print(f"{'config':16} {'wholeIC':>8} | {'2022':>7} {'2023':>7} {'2024':>7} {'2025':>7} {'2026':>7} | {'trainIC':>8} {'gap':>6}")
    for m_key, label in [("base","base (no regime)"),("additive","+regime additive"),("interact","+regime interact")]:
        P = Pc[m_key]
        def ic_for(dates):
            s = P.reindex(dates).stack(); s.index = s.index.set_names(["date","asset"])
            return _rank_ic(s, fwd_dm.reindex(dates).stack().reindex(s.index))
        whole = ic_for(oos)
        per = {yr: ic_for(grid[(grid.str[:4]==str(yr))]) for yr in ALL_Y}
        tic = float(np.nanmean(tr_ic[m_key]))
        print(f"{label:16} {whole:>8.4f} | " + " ".join(f"{per[yr]:>7.3f}" for yr in ALL_Y) +
              f" | {tic:>8.3f} {tic-whole:>6.3f}")
    print("="*78)
    print("Read: if +regime_interact lifts 2024 (the collapse) and whole IC, with a controlled gap,")
    print("regime-conditioning IS the missing piece. If additive≈base and interact overfits (big gap,")
    print("worse OOS), regime helps risk-sizing but not the single-model direction on this sample.")
    print("="*78)


if __name__ == "__main__":
    main()
