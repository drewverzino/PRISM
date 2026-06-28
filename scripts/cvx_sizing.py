"""Cost-aware convex sizing (cvxportfolio objective via cvxpy) vs Carver inverse-vol, on the same
alpha / covariance / cost model. Isolates the SIZING lever the diagnosis pointed at (thin signal
dies at the cost frontier). Two alphas: the real books net_forecast (regime-IC routed, from the
pipeline) and the full-pool ML WF signal. Three sizings: Carver, cvx (cost-aware, vol-constrained),
cvx+regime (regime sets the vol-target -> de-risk in unfavorable regimes).

Disciplined (no p-hackable knobs): risk is a vol-target CONSTRAINT (not a tuned gamma); cost is the
REAL per-asset DEFAULT_COST_BPS in the objective (kappa=1). Self-contained WEEKLY backtest, so
absolute Sharpe differs from the daily pipeline; the Carver-vs-cvx comparison is the result.
"""
from __future__ import annotations
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import cvxpy as cp
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.portfolio.costs import DEFAULT_COST_BPS
from src.signals.books.tf import TFBook
from src.signals.books.ct import CTBook
from src.signals.books.fc import FCBook
from src.signals.ml.feature_pool import build_feature_library

SYMBOLS = ["BTC","ETH","SOL","AVAX","LINK","XRP","DOT","DOGE","LTC","ADA",
           "BCH","UNI","NEAR","RUNE","ICP","AAVE","FIL","INJ"]
H, EMBARGO, TOPK = 7, 14, 5
OOS_START, OOS_END = "2022-01-01", "2026-06-30"
GATE = [2022, 2023, 2024]; ALL_Y = [2022, 2023, 2024, 2025, 2026]
IC_ASSUMED = 0.05
VOL_TGT_WK = 0.15 / math.sqrt(52)     # 15% annual -> weekly
_BOOKS = {"tf": TFBook, "ct": CTBook, "fc": FCBook}


def _to_grid(df, grid):
    out = df.copy(); out.index = pd.Index([str(d)[:10] for d in out.index], name="date"); return out.reindex(grid)


def ml_wf_signal(fs, grid, rets, fwd_dm, y):
    pool = {n: _to_grid(df, grid) for n, df in build_feature_library(fs).items()}
    oos = grid[(grid >= OOS_START) & (grid <= OOS_END)]
    refits = [str(d)[:10] for d in pd.Series(oos).groupby(pd.to_datetime(oos).to_period("M")).min().tolist()]
    def stack(names, dates):
        X = pd.DataFrame({f: pool[f].reindex(dates).stack() for f in names}); X.index = X.index.set_names(["date","asset"])
        return X.replace([np.inf,-np.inf], np.nan)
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
    return P - 0.5    # center: >0 = predicted outperformer


def carver_w(alpha_z, vol_wk, cost_unused):
    n = (~alpha_z.isna()).sum()
    div = math.sqrt(n / (1 + (n - 1) * 0.5)) if n > 1 else 1.0
    w = (alpha_z * VOL_TGT_WK / (vol_wk.replace(0, np.nan) * div)).fillna(0.0)
    w = w.clip(-0.30, 0.30)
    g = w.abs().sum()
    if g > 2.0: w *= 2.0 / g
    net = w.sum()
    if abs(net) > 0.20:
        side = w > 0 if net > 0 else w < 0
        tot = w[side].abs().sum()
        if tot > 1e-8: w[side] *= 1 - (abs(net) - 0.20) / tot
    return w


def cvx_w(alpha, Sigma, w_prev, cost_vec, vol_tgt):
    n = len(alpha); w = cp.Variable(n)
    obj = cp.Maximize(alpha @ w - cost_vec @ cp.abs(w - w_prev))
    cons = [cp.quad_form(w, cp.psd_wrap(Sigma)) <= vol_tgt**2,
            cp.norm1(w) <= 2.0, cp.abs(w) <= 0.30, cp.sum(w) <= 0.20, cp.sum(w) >= -0.20]
    try:
        cp.Problem(obj, cons).solve(solver=cp.CLARABEL)
        return np.nan_to_num(w.value) if w.value is not None else w_prev
    except Exception:
        return w_prev


def backtest(alpha_wk, wk_rets, wk_vol, lw_cov, regime_exp, cost_map, sizing):
    cols = list(wk_rets.columns); cvec = np.array([cost_map.get(a, 0.005) for a in cols])
    dates = alpha_wk.index
    w_prev = pd.Series(0.0, index=cols); pnl, turn = [], []
    for t in range(len(dates) - 1):
        d, dn = dates[t], dates[t + 1]
        a = alpha_wk.loc[d].reindex(cols)
        az = (a - a.mean()) / (a.std() + 1e-9)               # cross-sectional z
        vol = wk_vol.loc[d].reindex(cols).fillna(wk_vol.loc[d].median())
        if sizing == "carver":
            w = carver_w(az, vol, cvec) * regime_exp.get(d, 1.0)
        else:
            alpha_ret = (IC_ASSUMED * vol * az).fillna(0.0).to_numpy()   # IC*sigma*z -> expected wk return
            Sig = lw_cov.get(d)
            if Sig is None: w = w_prev.copy()
            else:
                vt = VOL_TGT_WK * (regime_exp.get(d, 1.0) if sizing == "cvx_regime" else 1.0)
                w = pd.Series(cvx_w(alpha_ret, Sig, w_prev.to_numpy(), cvec, vt), index=cols)
        r = wk_rets.loc[dn].reindex(cols).fillna(0.0)
        c = float((cvec * (w - w_prev).abs()).sum())
        pnl.append(float((w * r).sum()) - c); turn.append(float((w - w_prev).abs().sum()))
        w_prev = w
    s = pd.Series(pnl, index=dates[1:len(pnl)+1]); s.index = pd.to_datetime(s.index)
    return s, float(np.mean(turn))


def _sharpe(s):
    return float(s.mean() / s.std() * math.sqrt(52)) if len(s) > 2 and s.std() else 0.0


def main():
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", OOS_END)
    rets = fs.log_returns_panel(horizon=1).copy(); rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index
    fwd = rets.rolling(H).sum().shift(-H); fwd_dm = fwd.sub(fwd.mean(axis=1), axis=0)
    y = (fwd_dm > 0).astype(float).where(fwd_dm.notna())

    # Books net_forecast (real regime-IC routed) from the pipeline
    raw = {b: _to_grid(_BOOKS[b]().compute(fs), grid) for b in _BOOKS}
    res = run_v4_pipeline(fs, SYMBOLS, book_scores_override={b: raw[b] for b in _BOOKS},
                          enable_daily_mode=True, cost_model="empirical", cost_nav=1e7, participation_cap=0.10)
    books_alpha = _to_grid(res.net_forecast, grid)
    print("computing ML WF signal (54 refits)...", flush=True)
    ml_alpha = ml_wf_signal(fs, grid, rets, fwd_dm, y)

    # Weekly panels
    daily_simple = np.expm1(rets)
    ds_dt = daily_simple.copy(); ds_dt.index = pd.to_datetime(ds_dt.index)
    wk_rets = (1 + ds_dt).resample("W-FRI").prod() - 1; wk_rets.index = wk_rets.index.strftime("%Y-%m-%d")
    fri = list(wk_rets.index)
    wk_vol = (daily_simple.rolling(28).std() * math.sqrt(7)).reindex(fri).ffill()   # index = grid strings
    def wk_sample(p): return _to_grid(p, grid).reindex(fri).ffill()
    ba_wk, ma_wk = wk_sample(books_alpha), wk_sample(ml_alpha)
    oos_fri = [d for d in fri if OOS_START <= d <= OOS_END]

    # Rolling LW covariance on trailing 52 weekly returns (per Friday)
    lw = {}
    wr = wk_rets.fillna(0.0)
    for i, d in enumerate(fri):
        if d < OOS_START or i < 52: continue
        window = wr.iloc[i-52:i]
        try: lw[d] = LedoitWolf().fit(window.to_numpy()).covariance_
        except Exception: pass

    # Regime exposure proxy: BTC trailing-4wk vol percentile -> de-risk when high (transparent, labeled)
    btc_vol = wk_rets["BTC"].rolling(4).std()
    pct = btc_vol.rank(pct=True)
    regime_exp = {d: float(np.clip(1.2 - 0.9 * pct.get(d, 0.5), 0.4, 1.0)) for d in fri}

    cost_map = DEFAULT_COST_BPS
    print("="*82)
    print(f"COST-AWARE CONVEX SIZING vs CARVER — weekly backtest, real per-asset costs, IC={IC_ASSUMED}")
    print(f"(standalone weekly bt; Carver-vs-cvx on identical alpha/cov/cost is the result)")
    print("="*82)
    print(f"{'alpha':7} {'sizing':12} {'netSharpe':>10} {'turnover':>9} | per-year gate")
    for an, aw in [("books", ba_wk), ("ML", ma_wk)]:
        aw_oos = aw.reindex(oos_fri)
        for sizing in ["carver", "cvx", "cvx_regime"]:
            s, tn = backtest(aw_oos, wk_rets.reindex(oos_fri), wk_vol.reindex(oos_fri), lw, regime_exp, cost_map, sizing)
            gate = _sharpe(s[s.index.year.isin(GATE)])
            py = " ".join(f"{_sharpe(s[s.index.year==yr]):+.2f}" for yr in ALL_Y)
            print(f"{an:7} {sizing:12} {gate:>10.3f} {tn:>9.4f} | {py}")
        print()
    print("="*82)
    print("Read: cvx/cvx_regime gate Sharpe > carver on the SAME alpha => cost-aware sizing monetizes")
    print("the thin signal better. If ~equal/worse, sizing is not the binding constraint either.")
    print("="*82)


if __name__ == "__main__":
    main()
