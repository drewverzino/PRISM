"""EXPERIMENT A (2026-06-28): cost-aware cvx MVO vs Carver inverse-vol sizing on the CURRENT
signals — books net_forecast, demeaned-ML (h=7), and factor-neutral-ML (h=7) — weekly, net-of-cost.

Answers two things: (1) is the unexplained factor-neutral 0.881 a Carver inverse-vol artifact that
DISAPPEARS under MVO sizing? (2) does cost-aware sizing (turnover-penalized MVO, vol-constrained)
monetize any of these alphas better than inverse-vol? Reuses the sizers/backtest from cvx_sizing.py
(carver_w, cvx_w, backtest). Standalone WEEKLY backtest with real per-asset DEFAULT_COST_BPS — the
Carver-vs-cvx delta on IDENTICAL alpha is the result; absolute levels differ from the daily pipeline.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.signals.books.tf import TFBook
from src.signals.books.ct import CTBook
from src.signals.books.fc import FCBook
from src.signals.ml.feature_pool import build_feature_library
from src.signals.ml.neutralize import (
    cross_sectional_residualize,
    factor_neutral_forward_return,
    rolling_beta_panel,
)
from cvx_sizing import _sharpe, _to_grid, carver_w, cvx_w  # reuse the two sizers only
from src.data.lake.transaction_cost import EmpiricalCostModel

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]
H, EMBARGO, TOPK = 7, 14, 40
OOS_START, OOS_END = "2022-01-01", "2026-06-30"
GATE = [2022, 2023, 2024]
ALL_Y = [2022, 2023, 2024, 2025, 2026]
_BOOKS = {"tf": TFBook, "ct": CTBook, "fc": FCBook}


from cvx_sizing import IC_ASSUMED, VOL_TGT_WK  # noqa: E402


def _emp_linear_cvec(emp, ts, cols):
    """Per-asset size-independent one-way rate (fee + half-spread) as a fraction, for the MVO
    objective. The nonlinear √-impact term (small at $1M) is charged in full in the realized PnL."""
    hs = emp._half_spread.reindex([ts], method="ffill").iloc[0].reindex(cols).fillna(0.0)
    fee = emp._fee.reindex(cols).fillna(0.0)
    return ((fee + hs) / 1e4).to_numpy()


def backtest_emp(alpha_wk, wk_rets, wk_vol, lw_cov, regime_exp, emp, sizing):
    """Weekly backtest with the EMPIRICAL (size-aware, time-varying) cost charged in PnL and its
    per-asset linear rate fed to the cvx objective. Same sizers as cvx_sizing (carver_w/cvx_w)."""
    cols = list(wk_rets.columns)
    dates = alpha_wk.index
    w_prev = pd.Series(0.0, index=cols)
    pnl, turn = [], []
    for t in range(len(dates) - 1):
        d, dn = dates[t], dates[t + 1]
        ts = pd.Timestamp(d)
        a = alpha_wk.loc[d].reindex(cols)
        az = (a - a.mean()) / (a.std() + 1e-9)
        vol = wk_vol.loc[d].reindex(cols).fillna(wk_vol.loc[d].median())
        if sizing == "carver":
            w = carver_w(az, vol, None) * regime_exp.get(d, 1.0)
        else:
            alpha_ret = (IC_ASSUMED * vol * az).fillna(0.0).to_numpy()
            Sig = lw_cov.get(d)
            if Sig is None:
                w = w_prev.copy()
            else:
                vt = VOL_TGT_WK * (regime_exp.get(d, 1.0) if sizing == "cvx_regime" else 1.0)
                w = pd.Series(cvx_w(alpha_ret, Sig, w_prev.to_numpy(),
                                    _emp_linear_cvec(emp, ts, cols), vt), index=cols)
        r = wk_rets.loc[dn].reindex(cols).fillna(0.0)
        c = emp.turnover_cost(ts, (w - w_prev).abs())
        pnl.append(float((w * r).sum()) - c)
        turn.append(float((w - w_prev).abs().sum()))
        w_prev = w
    s = pd.Series(pnl, index=dates[1:len(pnl) + 1])
    s.index = pd.to_datetime(s.index)
    return s, float(np.mean(turn))


def wf_signal(pool, grid, rets, y, refits, neutralize=None):
    """Monthly-refit walk-forward pooled-ML score (top-TOPK by train |corr|, L2 logistic).
    Returns a (dates x assets) alpha panel centered at 0; if *neutralize* (dict of factor
    panels) is given, the score is cross-sectionally residualized against those factors."""
    def stack(names, dates):
        X = pd.DataFrame({f: pool[f].reindex(dates).stack() for f in names})
        X.index = X.index.set_names(["date", "asset"])
        return X.replace([np.inf, -np.inf], np.nan)

    P = pd.DataFrame(np.nan, index=grid, columns=rets.columns)
    for i, r in enumerate(refits):
        seg_end = refits[i + 1] if i + 1 < len(refits) else None
        tr = grid[grid <= r]
        tr = tr[: len(tr) - H - EMBARGO]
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

    fwd = rets.rolling(H).sum().shift(-H)
    fwd_dm = fwd.sub(fwd.mean(axis=1), axis=0)
    y_dem = (fwd_dm > 0).astype(float).where(fwd_dm.notna())
    tgt_neu = factor_neutral_forward_return(rets, factors, H)
    y_neu = (tgt_neu > 0).astype(float).where(tgt_neu.notna())

    oos = grid[(grid >= OOS_START) & (grid <= OOS_END)]
    refits = [str(d)[:10] for d in pd.Series(oos).groupby(pd.to_datetime(oos).to_period("M")).min().tolist()]

    print("ML demeaned signal ...", flush=True)
    ml_dem = wf_signal(pool, grid, rets, y_dem, refits)
    print("ML factor-neutral signal ...", flush=True)
    ml_neu = wf_signal(pool, grid, rets, y_neu, refits, neutralize=factors)

    raw = {b: _to_grid(_BOOKS[b]().compute(fs), grid) for b in _BOOKS}
    print("books net_forecast (pipeline) ...", flush=True)
    res = run_v4_pipeline(fs, SYMBOLS, book_scores_override={b: raw[b] for b in _BOOKS},
                          enable_daily_mode=True, cost_model="empirical", cost_nav=1e6, participation_cap=0.10)
    books_alpha = _to_grid(res.net_forecast, grid)

    # Weekly panels (mirror cvx_sizing.main)
    daily_simple = np.expm1(rets)
    ds_dt = daily_simple.copy()
    ds_dt.index = pd.to_datetime(ds_dt.index)
    wk_rets = (1 + ds_dt).resample("W-FRI").prod() - 1
    wk_rets.index = wk_rets.index.strftime("%Y-%m-%d")
    fri = list(wk_rets.index)
    wk_vol = (daily_simple.rolling(28).std() * math.sqrt(7)).reindex(fri).ffill()
    oos_fri = [d for d in fri if OOS_START <= d <= OOS_END]

    lw = {}
    wr = wk_rets.fillna(0.0)
    for i, d in enumerate(fri):
        if d < OOS_START or i < 52:
            continue
        try:
            lw[d] = LedoitWolf().fit(wr.iloc[i - 52:i].to_numpy()).covariance_
        except Exception:
            pass
    btc_vol = wk_rets["BTC"].rolling(4).std()
    pct = btc_vol.rank(pct=True)
    regime_exp = {d: float(np.clip(1.2 - 0.9 * pct.get(d, 0.5), 0.4, 1.0)) for d in fri}

    def wk_sample(p):
        return _to_grid(p, grid).reindex(fri).ffill()

    emp = EmpiricalCostModel(fs.store, SYMBOLS, "2020-01-01", OOS_END, cost_nav=1_000_000.0)
    print("=" * 92)
    print(f"EXPERIMENT A — cvx MVO vs Carver on CURRENT signals (h=7, weekly), EMPIRICAL cost ($1M, eta=0.543)")
    print(f"  isolates the SIZER on identical alpha; absolute levels differ from the daily pipeline")
    print("=" * 92)
    print(f"{'alpha':16} {'sizing':12} {'gate(22-24)':>12} {'turn':>7} | " + " ".join(f"{y:>6}" for y in ALL_Y))
    for an, ap in [("books", books_alpha), ("ML_demeaned", ml_dem), ("ML_factor_neutral", ml_neu)]:
        aw = wk_sample(ap).reindex(oos_fri)
        for sizing in ["carver", "cvx", "cvx_regime"]:
            s, tn = backtest_emp(aw, wk_rets.reindex(oos_fri), wk_vol.reindex(oos_fri), lw, regime_exp, emp, sizing)
            gate = _sharpe(s[s.index.year.isin(GATE)])
            py = " ".join(f"{_sharpe(s[s.index.year == yr]):>+6.2f}" for yr in ALL_Y)
            print(f"{an:16} {sizing:12} {gate:>12.3f} {tn:>7.3f} | {py}", flush=True)
        print()
    print("=" * 92)
    print("READ: if ML_factor_neutral gate collapses under cvx (vs its Carver value) => the 0.881 was an")
    print("      inverse-vol sizing artifact. If cvx >> carver on the same alpha => sizing was binding.")
    print("=" * 92)


if __name__ == "__main__":
    main()
