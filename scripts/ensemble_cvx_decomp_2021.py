"""COST-AWARE cvxpy decomposition over 2021-present (incl. the 2021 mega-bull).

Combines the two corrections requested:
  (1) period extended to 2021-01-01 (adds the 2021 bull — worst case for a short-the-winners signal);
  (2) sizing is the COST-AWARE cvx / cvx_regime optimizer (turnover penalized IN the objective),
      not the cost-naive Carver, for EVERY alpha.

Alphas: books (pipeline net_forecast), 4mixed (linear mom/fund/vol + HGB-mono micro), vol_risk_alone,
momentum_alone. Each run through carver (cost-naive ref), cvx, cvx_regime. Real per-asset
DEFAULT_COST_BPS in the objective; vol-target CONSTRAINT; Ledoit-Wolf rolling cov. Standalone weekly
bt — absolute Sharpe != daily pipeline; compare alphas WITHIN a sizing column (gotcha #1). 2020 is
NOT testable for the multi-source ML (universe <9, features <76, no pre-2020 funding/onchain training).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import cvxpy as cp
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import HistGradientBoostingClassifier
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
from scripts.ensemble_families import FAMILIES, partition_specs

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]
H, EMBARGO, COV_MIN, K_LIN, K_TREE = 7, 14, 0.50, 5, 15
OOS_START, OOS_END = "2021-01-01", "2026-06-30"
GATE = [2022, 2023, 2024]; ALL_Y = [2021, 2022, 2023, 2024, 2025, 2026]
IC_ASSUMED = 0.05
VOL_TGT_WK = 0.15 / math.sqrt(52)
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


def carver_w(alpha_z, vol_wk):
    n = (~alpha_z.isna()).sum()
    div = math.sqrt(n / (1 + (n - 1) * 0.5)) if n > 1 else 1.0
    w = (alpha_z * VOL_TGT_WK / (vol_wk.replace(0, np.nan) * div)).fillna(0.0).clip(-0.30, 0.30)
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
    cons = [cp.quad_form(w, cp.psd_wrap(Sigma)) <= vol_tgt ** 2,
            cp.norm1(w) <= 2.0, cp.abs(w) <= 0.30, cp.sum(w) <= 0.20, cp.sum(w) >= -0.20]
    try:
        cp.Problem(obj, cons).solve(solver=cp.CLARABEL)
        return np.nan_to_num(w.value) if w.value is not None else w_prev
    except Exception:
        return w_prev


def backtest(alpha_wk, wk_rets, wk_vol, lw_cov, regime_exp, cost_map, sizing):
    cols = list(wk_rets.columns); cvec = np.array([cost_map.get(a, 0.005) for a in cols])
    dates = alpha_wk.index; w_prev = pd.Series(0.0, index=cols); pnl, turn = [], []
    for t in range(len(dates) - 1):
        d, dn = dates[t], dates[t + 1]
        a = alpha_wk.loc[d].reindex(cols); az = (a - a.mean()) / (a.std() + 1e-9)
        vol = wk_vol.loc[d].reindex(cols).fillna(wk_vol.loc[d].median())
        if sizing == "carver":
            w = carver_w(az, vol) * regime_exp.get(d, 1.0)
        else:
            alpha_ret = (IC_ASSUMED * vol * az).fillna(0.0).to_numpy()
            Sig = lw_cov.get(d)
            if Sig is None: w = w_prev.copy()
            else:
                vt = VOL_TGT_WK * (regime_exp.get(d, 1.0) if sizing == "cvx_regime" else 1.0)
                w = pd.Series(cvx_w(alpha_ret, Sig, w_prev.to_numpy(), cvec, vt), index=cols)
        r = wk_rets.loc[dn].reindex(cols).fillna(0.0)
        c = float((cvec * (w - w_prev).abs()).sum())
        pnl.append(float((w * r).sum()) - c); turn.append(float((w - w_prev).abs().sum())); w_prev = w
    s = pd.Series(pnl, index=dates[1:len(pnl) + 1]); s.index = pd.to_datetime(s.index)
    return s, float(np.mean(turn))


def _sharpe(s):
    return float(s.mean() / s.std() * math.sqrt(52)) if len(s) > 2 and s.std() else 0.0


def build_components(fs, grid, cols, fwd_dm, y, pool, families):
    """Per-family linear scores (all 5) + HGB-mono micro, causal WF from OOS_START."""
    oos = grid[(grid >= OOS_START) & (grid <= OOS_END)]
    refits = [str(d)[:10] for d in pd.Series(oos).groupby(pd.to_datetime(oos).to_period("M")).min().tolist()]
    lin = {fam: pd.DataFrame(np.nan, index=grid, columns=cols) for fam in FAMILIES}
    micro = pd.DataFrame(np.nan, index=grid, columns=cols)

    def stack(names, dates):
        X = pd.DataFrame({f: pool[f].reindex(dates).stack() for f in names})
        X.index = X.index.set_names(["date", "asset"]); return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    for i, r in enumerate(refits):
        seg_end = refits[i + 1] if i + 1 < len(refits) else None
        tr = grid[grid <= r]; tr = tr[: len(tr) - H - EMBARGO]
        seg = grid[(grid >= r) & ((grid < seg_end) if seg_end else (grid <= OOS_END))]
        names = [f for f in pool if pool[f].reindex(tr).notna().mean().mean() >= COV_MIN]
        if not names:
            continue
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
            micro.loc[seg] = (pd.Series(clf.predict_proba(Xseg[selw].to_numpy())[:, 1],
                              index=Xseg.index).unstack().reindex(index=seg, columns=cols).values)
    return lin, micro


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

    print("books net_forecast via pipeline...", flush=True)
    res = run_v4_pipeline(fs, SYMBOLS, book_scores_override={b: raw[b] for b in _BOOKS},
                          enable_daily_mode=True, cost_model="empirical", cost_nav=1e7, participation_cap=0.10)
    books_alpha = _to_grid(res.net_forecast, grid)
    print("building per-family components (2021-present WF)...", flush=True)
    lin, micro = build_components(fs, grid, cols, fwd_dm, y, pool, families)

    def combine(panels):
        layers = np.stack([_xs_z(P).reindex(index=grid, columns=cols).values for P in panels])
        with np.errstate(invalid="ignore"):
            return pd.DataFrame(np.nanmean(layers, axis=0), index=grid, columns=cols)

    alphas = {
        "books":          books_alpha,
        "4mixed":         combine([lin["momentum"], lin["funding_carry"], lin["vol_risk"], micro]),
        "vol_risk_alone": lin["vol_risk"],
        "momentum_alone": lin["momentum"],
    }

    daily_simple = np.expm1(rets); ds = daily_simple.copy(); ds.index = pd.to_datetime(ds.index)
    wk_rets = (1 + ds).resample("W-FRI").prod() - 1; wk_rets.index = wk_rets.index.strftime("%Y-%m-%d")
    fri = list(wk_rets.index)
    wk_vol = (daily_simple.rolling(28).std() * math.sqrt(7)).reindex(fri).ffill()
    oos_fri = [d for d in fri if OOS_START <= d <= OOS_END]

    lw = {}; wr = wk_rets.fillna(0.0)
    for i, d in enumerate(fri):
        if d < OOS_START or i < 52: continue
        try: lw[d] = LedoitWolf().fit(wr.iloc[i - 52:i].to_numpy()).covariance_
        except Exception: pass
    btc_vol = wk_rets["BTC"].rolling(4).std(); pct = btc_vol.rank(pct=True)
    regime_exp = {d: float(np.clip(1.2 - 0.9 * pct.get(d, 0.5), 0.4, 1.0)) for d in fri}
    cost_map = DEFAULT_COST_BPS

    def wk_sample(p): return _to_grid(p, grid).reindex(fri).ffill().reindex(oos_fri)

    print("=" * 100)
    print("COST-AWARE cvxpy DECOMPOSITION 2021-present — turnover penalized in objective")
    print("=" * 100)
    print(f"{'alpha':16} {'sizing':12} {'gate(22-24)':>11} {'whole':>7} {'turn':>6} | " + " ".join(f"{yr:>6}" for yr in ALL_Y))
    g = lambda s, yrs: _sharpe(s[s.index.year.isin(yrs)])
    for an, ap in alphas.items():
        aw = wk_sample(ap)
        for sizing in ["carver", "cvx", "cvx_regime"]:
            s, tn = backtest(aw, wk_rets.reindex(oos_fri), wk_vol.reindex(oos_fri), lw, regime_exp, cost_map, sizing)
            print(f"{an:16} {sizing:12} {g(s,GATE):>11.3f} {_sharpe(s):>7.3f} {tn:>6.3f} | "
                  + " ".join(f"{g(s,[yr]):>6.2f}" for yr in ALL_Y))
        print()
    print("=" * 100)
    print("READ: under COST-AWARE cvx_regime over 2021-present, does 4mixed beat books? (compare within")
    print("the cvx_regime column.) 2021 = the bull-run stress test for the short-the-winners mechanism.")
    print("=" * 100)


if __name__ == "__main__":
    main()
