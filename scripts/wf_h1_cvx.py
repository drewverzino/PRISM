"""EXPERIMENT B (2026-06-28): TRAIN h=1, TRADE h=1 (daily rebalance), net-of-cost at $1M.

The user's original instinct, tested honestly. Daily prediction has low gross IC (next-day return
is mostly noise) and daily rebalancing multiplies turnover, so the cost-aware MVO turnover penalty
is the ONLY thing that gives it a chance — it refuses to trade when expected alpha < per-trade cost.
Three sizers on the same daily alpha: Carver inverse-vol, cvx (cost-aware MVO, vol-constrained),
cvx+regime. Targets: demeaned and factor-neutral fwd-1d. Reference: the h=7 signal traded daily
(isolates "is it the h=1 HORIZON or the DAILY TRADING that kills it"). Real per-asset DEFAULT_COST_BPS.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np
import pandas as pd
import cvxpy as cp
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.data.lake.transaction_cost import EmpiricalCostModel
from src.signals.ml.feature_pool import build_feature_library
from src.signals.ml.neutralize import (
    cross_sectional_residualize,
    factor_neutral_forward_return,
    rolling_beta_panel,
)

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]
EMBARGO = 2
TOPK = 40
OOS_START, OOS_END = "2022-01-01", "2026-06-30"
GATE = [2022, 2023, 2024]
ALL_Y = [2022, 2023, 2024, 2025, 2026]
IC_ASSUMED = 0.03            # daily alpha is thin; sets alpha-vs-cost aggressiveness (not p-hacked)
VOL_TGT_D = 0.15 / math.sqrt(365)
COV_REFIT, COV_WIN = 5, 120  # refit LW cov every 5 trading days on trailing 120 daily returns


def _to_grid(df, grid):
    out = df.copy()
    out.index = pd.Index([str(d)[:10] for d in out.index], name="date")
    return out.reindex(grid)


def carver_w(az, vol_d):
    n = (~az.isna()).sum()
    div = math.sqrt(n / (1 + (n - 1) * 0.5)) if n > 1 else 1.0
    w = (az * VOL_TGT_D / (vol_d.replace(0, np.nan) * div)).fillna(0.0).clip(-0.30, 0.30)
    g = w.abs().sum()
    if g > 2.0:
        w *= 2.0 / g
    net = w.sum()
    if abs(net) > 0.20:
        side = w > 0 if net > 0 else w < 0
        tot = w[side].abs().sum()
        if tot > 1e-8:
            w[side] *= 1 - (abs(net) - 0.20) / tot
    return w


def cvx_w(alpha, Sigma, w_prev, cvec, vol_tgt):
    n = len(alpha)
    w = cp.Variable(n)
    obj = cp.Maximize(alpha @ w - cvec @ cp.abs(w - w_prev))
    cons = [cp.quad_form(w, cp.psd_wrap(Sigma)) <= vol_tgt ** 2,
            cp.norm1(w) <= 2.0, cp.abs(w) <= 0.30, cp.sum(w) <= 0.20, cp.sum(w) >= -0.20]
    try:
        cp.Problem(obj, cons).solve(solver=cp.CLARABEL)
        return np.nan_to_num(w.value) if w.value is not None else w_prev
    except Exception:
        return w_prev


def _emp_linear_cvec(emp, ts, cols):
    """Per-asset size-INDEPENDENT one-way cost rate (fee + half-spread), as a fraction of
    notional, from the empirical model — used in the MVO objective (the nonlinear √-impact
    term is small at $1M and is charged in full in the realized PnL via turnover_cost)."""
    hs = emp._half_spread.reindex([ts], method="ffill").iloc[0].reindex(cols).fillna(0.0)
    fee = emp._fee.reindex(cols).fillna(0.0)
    return ((fee + hs) / 1e4).to_numpy()


def backtest_daily(alpha, dates, d_rets, d_vol, lw_cov, regime_exp, emp, sizing):
    cols = list(d_rets.columns)
    w_prev = pd.Series(0.0, index=cols)
    pnl, turn = [], []
    cov_dates = sorted(lw_cov)
    for t in range(len(dates) - 1):
        d, dn = dates[t], dates[t + 1]
        ts = pd.Timestamp(d)
        a = alpha.loc[d].reindex(cols)
        az = (a - a.mean()) / (a.std() + 1e-9)
        vol = d_vol.loc[d].reindex(cols).fillna(d_vol.loc[d].median())
        if sizing == "carver":
            w = carver_w(az, vol) * regime_exp.get(d, 1.0)
        else:
            prior = [cd for cd in cov_dates if cd <= d]
            Sig = lw_cov[prior[-1]] if prior else None
            if Sig is None:
                w = w_prev.copy()
            else:
                vt = VOL_TGT_D * (regime_exp.get(d, 1.0) if sizing == "cvx_regime" else 1.0)
                alpha_ret = (IC_ASSUMED * vol * az).fillna(0.0).to_numpy()
                cvec_obj = _emp_linear_cvec(emp, ts, cols)
                w = pd.Series(cvx_w(alpha_ret, Sig, w_prev.to_numpy(), cvec_obj, vt), index=cols)
        r = d_rets.loc[dn].reindex(cols).fillna(0.0)
        c = emp.turnover_cost(ts, (w - w_prev).abs())  # full size-aware empirical charge
        pnl.append(float((w * r).sum()) - c)
        turn.append(float((w - w_prev).abs().sum()))
        w_prev = w
    s = pd.Series(pnl, index=pd.to_datetime(dates[1:len(pnl) + 1]))
    return s, float(np.mean(turn))


def _sharpe_d(s):
    return float(s.mean() / s.std() * math.sqrt(365)) if len(s) > 5 and s.std() else 0.0


def wf_signal(pool, grid, rets, y, refits, h, neutralize=None):
    def stack(names, dates):
        X = pd.DataFrame({f: pool[f].reindex(dates).stack() for f in names})
        X.index = X.index.set_names(["date", "asset"])
        return X.replace([np.inf, -np.inf], np.nan)

    P = pd.DataFrame(np.nan, index=grid, columns=rets.columns)
    for i, r in enumerate(refits):
        seg_end = refits[i + 1] if i + 1 < len(refits) else None
        tr = grid[grid <= r]
        tr = tr[: len(tr) - h - EMBARGO]
        if len(tr) < 250:
            continue
        names = [f for f in pool if pool[f].reindex(tr).notna().mean().mean() >= 0.50]
        ytr = y.reindex(tr).stack()
        ytr.index = ytr.index.set_names(["date", "asset"])
        Xtr = stack(names, tr).join(ytr.rename("y"), how="inner").dropna(subset=["y"])
        yv = Xtr["y"].astype(int).to_numpy()
        if len(np.unique(yv)) < 2:
            continue
        Xa = Xtr[names].fillna(0.0).to_numpy()
        corr = np.array([abs(np.corrcoef(Xa[:, j], yv)[0, 1]) if np.std(Xa[:, j]) > 1e-9 else 0.0
                         for j in range(len(names))])
        sel = [names[j] for j in np.argsort(-corr)[:TOPK]]
        sc = StandardScaler().fit(Xtr[sel].fillna(0.0).to_numpy())
        clf = LogisticRegression(C=1.0, max_iter=3000, solver="lbfgs").fit(
            sc.transform(Xtr[sel].fillna(0.0).to_numpy()), yv)
        seg = grid[(grid >= r) & ((grid < seg_end) if seg_end else (grid <= OOS_END))]
        Xs = stack(sel, seg).fillna(0.0)
        p = pd.Series(clf.predict_proba(sc.transform(Xs.to_numpy()))[:, 1], index=Xs.index)
        P.loc[seg] = p.unstack().reindex(index=seg, columns=P.columns).values
    P = P - 0.5
    if neutralize:
        P = cross_sectional_residualize(P, neutralize)
    return P


def _gross_ic(P, fwd_dm, oos_dates):
    ics = []
    for d in oos_dates:
        a, b = P.loc[d], fwd_dm.loc[d]
        m = a.notna() & b.notna()
        if m.sum() > 3:
            ics.append(spearmanr(a[m], b[m]).statistic)
    return float(np.nanmean(ics))


def main():
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", OOS_END)
    rets = fs.log_returns_panel(horizon=1).copy()
    rets.index = pd.Index([str(d)[:10] for d in rets.index], name="date")
    grid = rets.index

    print("building pool + factor panels ...", flush=True)
    pool = {n: _to_grid(df, grid) for n, df in build_feature_library(fs).items()}
    beta = _to_grid(rolling_beta_panel(rets, market="BTC", window=90, min_obs=60), grid)
    logvol = np.log(_to_grid(fs.parkinson_vol_panel(window=21), grid).clip(lower=1e-6))
    factors = {"beta": beta, "logvol": logvol}

    oos = grid[(grid >= OOS_START) & (grid <= OOS_END)]
    refits = [str(d)[:10] for d in pd.Series(oos).groupby(pd.to_datetime(oos).to_period("M")).min().tolist()]

    # h=1 targets
    fwd1 = rets.shift(-1)
    fwd1_dm = fwd1.sub(fwd1.mean(axis=1), axis=0)
    y1_dem = (fwd1_dm > 0).astype(float).where(fwd1_dm.notna())
    tgt1_neu = factor_neutral_forward_return(rets, factors, 1)
    y1_neu = (tgt1_neu > 0).astype(float).where(tgt1_neu.notna())
    # h=7 reference target (demeaned)
    fwd7 = rets.rolling(7).sum().shift(-7)
    fwd7_dm = fwd7.sub(fwd7.mean(axis=1), axis=0)
    y7_dem = (fwd7_dm > 0).astype(float).where(fwd7_dm.notna())

    print("WF signals: h1_dem, h1_neu, h7_dem ...", flush=True)
    sig = {
        "h1_demeaned": wf_signal(pool, grid, rets, y1_dem, refits, 1),
        "h1_neutral": wf_signal(pool, grid, rets, y1_neu, refits, 1, neutralize=factors),
        "h7_demeaned(daily-trade)": wf_signal(pool, grid, rets, y7_dem, refits, 7),
    }

    # Daily backtest panels
    d_rets = np.expm1(rets)
    d_vol = d_rets.rolling(28).std()
    oos_dates = list(oos)
    emp = EmpiricalCostModel(store, SYMBOLS, "2020-01-01", OOS_END, cost_nav=1_000_000.0)

    # rolling LW cov refit every COV_REFIT days on trailing COV_WIN daily simple returns
    lw = {}
    dr = d_rets.fillna(0.0)
    pos = {d: i for i, d in enumerate(grid)}
    for k, d in enumerate(oos_dates):
        if k % COV_REFIT:
            continue
        i = pos[d]
        if i < COV_WIN:
            continue
        try:
            lw[d] = LedoitWolf().fit(dr.iloc[i - COV_WIN:i].to_numpy()).covariance_
        except Exception:
            pass
    btc_vol = d_rets["BTC"].rolling(20).std()
    pct = btc_vol.rank(pct=True)
    regime_exp = {d: float(np.clip(1.2 - 0.9 * pct.get(d, 0.5), 0.4, 1.0)) for d in grid}

    print("=" * 96)
    print(f"EXPERIMENT B — TRAIN h=1 / TRADE h=1 (daily), net-of-cost, EMPIRICAL cost model ($1M, eta=0.543)")
    print(f"  daily rebalance; cvx turnover-penalty is the only thing that can survive daily costs")
    print("=" * 96)
    print(f"{'signal':26} {'grossIC':>7} {'sizing':11} {'gate(22-24)':>12} {'turn':>7} | " +
          " ".join(f"{y:>6}" for y in ALL_Y))
    for name, P in sig.items():
        gic = _gross_ic(P, fwd1_dm, oos_dates)
        for sizing in ["carver", "cvx", "cvx_regime"]:
            s, tn = backtest_daily(P, oos_dates, d_rets, d_vol, lw, regime_exp, emp, sizing)
            gate = _sharpe_d(s[s.index.year.isin(GATE)])
            py = " ".join(f"{_sharpe_d(s[s.index.year == yr]):>+6.2f}" for yr in ALL_Y)
            print(f"{name:26} {gic:>+7.3f} {sizing:11} {gate:>12.3f} {tn:>7.3f} | {py}", flush=True)
        print()
    print("=" * 96)
    print("READ: daily turnover x ~365 rebals; if even cvx (which trades only when alpha>cost) is <=0 net,")
    print("      daily trading does not clear the cost wall. h7-traded-daily isolates horizon vs cadence.")
    print("=" * 96)


if __name__ == "__main__":
    main()
