"""OPTION A net-of-cost gate: do PnL-aligned-target combines monetize (vs books), cost-aware, 2021-present?

The vol-tilt diagnostic showed weighted_sign cuts the low-vol tilt ~25% (gate -0.57 -> -0.43) but
does NOT eliminate it (vol_risk family selects vol features). Two levers tested here together through
the cost-aware cvx_regime optimizer over 2021-present, vs the books benchmark:
  books            : pipeline net_forecast (benchmark)
  sign_4           : sign-target 4-family combine (the prior -0.49 baseline)
  ws_4             : weighted_sign (|ret|-weighted) 4-family combine        [lever 1: PnL target]
  ws_3_noVol       : weighted_sign, DROP vol_risk (mom+fund+micro)          [lever 2: drop tilt-driver]
  ridge_4          : ridge-on-winsorized-return 4-family combine
  ws_momentum      : weighted_sign momentum-family ALONE (closest to ride-the-winners)

Same causal WF / families / top-K-by-mean-per-date-IC; standalone weekly cvx bt (gotcha #1: compare
WITHIN the cvx_regime column; absolute Sharpe != daily pipeline). Verdict = does ANY Option-A variant
beat books-cvx_regime net-of-cost? If not, target tweaks don't monetize the IC -> ship the books.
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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.portfolio.costs import DEFAULT_COST_BPS
from src.signals.books.tf import TFBook
from src.signals.books.ct import CTBook
from src.signals.books.fc import FCBook
from src.signals.ml.feature_pool import build_feature_library
from scripts.ensemble_families import partition_specs

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]
H, EMBARGO, COV_MIN, K_LIN = 7, 14, 0.50, 5
OOS_START, OOS_END = "2021-01-01", "2026-06-30"
GATE = [2022, 2023, 2024]; ALL_Y = [2021, 2022, 2023, 2024, 2025, 2026]
FAMS = ["momentum", "funding_carry", "vol_risk", "microstructure"]
IC_ASSUMED = 0.05
VOL_TGT_WK = 0.15 / math.sqrt(52)
_BOOKS = {"tf": TFBook, "ct": CTBook, "fc": FCBook}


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
            alpha_ret = (IC_ASSUMED * vol * az).fillna(0.0).to_numpy(); Sig = lw_cov.get(d)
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


def main() -> None:
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", OOS_END)
    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index; cols = list(rets.columns)
    fwd = rets.rolling(H).sum().shift(-H); fwd_dm = fwd.sub(fwd.mean(axis=1), axis=0)
    y_sign = (fwd_dm > 0).astype(float).where(fwd_dm.notna())
    lo = fwd_dm.quantile(0.05, axis=1); hi = fwd_dm.quantile(0.95, axis=1)
    fwd_w = fwd_dm.clip(lower=lo, upper=hi, axis=0)
    pool = {n: _to_grid(df, grid) for n, df in build_feature_library(fs).items()}
    from src.signals.ml.feature_pool.registry import REGISTRY
    families = partition_specs(REGISTRY)
    raw = {b: _to_grid(_BOOKS[b]().compute(fs), grid) for b in _BOOKS}

    print("books net_forecast via pipeline...", flush=True)
    res = run_v4_pipeline(fs, SYMBOLS, book_scores_override={b: raw[b] for b in _BOOKS},
                          enable_daily_mode=True, cost_model="empirical", cost_nav=1e7, participation_cap=0.10)
    books_alpha = _to_grid(res.net_forecast, grid)

    oos = grid[(grid >= OOS_START) & (grid <= OOS_END)]
    refits = [str(d)[:10] for d in pd.Series(oos).groupby(pd.to_datetime(oos).to_period("M")).min().tolist()]
    sig_kinds = ["sign", "ridge", "ws"]
    P = {k: {fam: pd.DataFrame(np.nan, index=grid, columns=cols) for fam in FAMS} for k in sig_kinds}

    def stack(names, dates):
        X = pd.DataFrame({f: pool[f].reindex(dates).stack() for f in names})
        X.index = X.index.set_names(["date", "asset"]); return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    print("building per-family signals (sign/ridge/ws, 2021-present WF)...", flush=True)
    for i, r in enumerate(refits):
        seg_end = refits[i + 1] if i + 1 < len(refits) else None
        tr = grid[grid <= r]; tr = tr[: len(tr) - H - EMBARGO]
        seg = grid[(grid >= r) & ((grid < seg_end) if seg_end else (grid <= OOS_END))]
        names = [f for f in pool if pool[f].reindex(tr).notna().mean().mean() >= COV_MIN]
        if not names: continue
        ys = y_sign.reindex(tr).stack(); ys.index = ys.index.set_names(["date", "asset"])
        yw = fwd_w.reindex(tr).stack(); yw.index = yw.index.set_names(["date", "asset"])
        J = stack(names, tr).join(ys.rename("ysign"), how="inner").join(yw.rename("yret")).dropna(subset=["ysign", "yret"])
        Xall = J[names]; Xseg = stack(names, seg)
        yv_sign = J["ysign"].astype(int).to_numpy(); yv_ret = J["yret"].to_numpy()
        wt = np.abs(yv_ret); wt = wt / (wt.mean() + 1e-12)
        rY = fwd_dm.reindex(tr).rank(axis=1)
        ic_mean = {}
        for f in names:
            ics = _rowcorr(pool[f].reindex(tr).rank(axis=1), rY).dropna()
            v = ics.mean() if len(ics) else 0.0
            ic_mean[f] = 0.0 if not np.isfinite(v) else v
        for fam in FAMS:
            sel = sorted([f for f in families[fam] if f in set(names)], key=lambda f: -abs(ic_mean[f]))[:K_LIN]
            if not sel: continue
            sc = StandardScaler().fit(Xall[sel].to_numpy())
            Xt = sc.transform(Xall[sel].to_numpy()); Xs = sc.transform(Xseg[sel].to_numpy())
            def put(kind, vals):
                P[kind][fam].loc[seg] = pd.Series(vals, index=Xseg.index).unstack().reindex(index=seg, columns=cols).values
            put("sign", LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(Xt, yv_sign).predict_proba(Xs)[:, 1])
            put("ridge", Ridge(alpha=1.0).fit(Xt, yv_ret).predict(Xs))
            put("ws", LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(Xt, yv_sign, sample_weight=wt).predict_proba(Xs)[:, 1])

    def combine(panels):
        layers = np.stack([_xs_z(p).reindex(index=grid, columns=cols).values for p in panels])
        with np.errstate(invalid="ignore"):
            return pd.DataFrame(np.nanmean(layers, axis=0), index=grid, columns=cols)

    alphas = {
        "books":       books_alpha,
        "sign_4":      combine([P["sign"][f] for f in FAMS]),
        "ws_4":        combine([P["ws"][f] for f in FAMS]),
        "ws_3_noVol":  combine([P["ws"][f] for f in ["momentum", "funding_carry", "microstructure"]]),
        "ridge_4":     combine([P["ridge"][f] for f in FAMS]),
        "ws_momentum": P["ws"]["momentum"],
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

    print("=" * 104)
    print("OPTION A NET-OF-COST (cost-aware cvx_regime, 2021-present) — do PnL-aligned combines beat books?")
    print("=" * 104)
    print(f"{'alpha':14} {'sizing':11} {'gate':>7} {'whole':>7} {'turn':>6} | " + " ".join(f"{yr:>6}" for yr in ALL_Y))
    g = lambda s, yrs: _sharpe(s[s.index.year.isin(yrs)])
    for an, ap in alphas.items():
        aw = wk_sample(ap)
        for sizing in ["cvx_regime"]:
            s, tn = backtest(aw, wk_rets.reindex(oos_fri), wk_vol.reindex(oos_fri), lw, regime_exp, cost_map, sizing)
            print(f"{an:14} {sizing:11} {g(s,GATE):>7.3f} {_sharpe(s):>7.3f} {tn:>6.3f} | "
                  + " ".join(f"{g(s,[yr]):>6.2f}" for yr in ALL_Y))
    print("=" * 104)
    print("READ: any Option-A variant (ws_4 / ws_3_noVol / ridge_4 / ws_momentum) beat books on gate &")
    print("whole? ws_3_noVol tests dropping the tilt-driver. If none beat books -> target is not enough.")
    print("=" * 104)


if __name__ == "__main__":
    main()
