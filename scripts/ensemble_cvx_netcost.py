"""LAYER 3 (proper) — cost-AWARE cvxpy sizing: 4mixed vs books, turnover penalized IN the objective.

The pipeline injection gate sized cost-NAIVELY (Carver inverse-vol) and only CHARGED costs after.
The agreed Layer 3 optimizer penalizes turnover*cost INSIDE the objective:
    max  alpha'w - sum_i cost_bps_i * |w_i - w_prev_i|
    s.t. w'Sigma w <= vol_target^2,  ||w||_1 <= 2,  |w_i| <= 0.3,  -0.2 <= sum w <= 0.2
Real per-asset DEFAULT_COST_BPS in the objective (kappa=1); vol-target is a CONSTRAINT (not a tuned
gamma); Ledoit-Wolf rolling covariance. FAIR comparison (gotcha #1): 4mixed-cvx vs books-cvx WITHIN
the same standalone weekly backtest (both cost-aware sized) — the standalone absolute Sharpe is NOT
comparable to the daily production pipeline's +0.416; the books-vs-4mixed comparison within this
backtest is the result. Also shows carver (cost-naive) in the same bt so cvx's incremental effect is
visible on each alpha.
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

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.portfolio.costs import DEFAULT_COST_BPS
from src.signals.books.tf import TFBook
from src.signals.books.ct import CTBook
from src.signals.books.fc import FCBook
from src.signals.ml.feature_pool import build_feature_library
from scripts.ensemble_families import partition_specs
from scripts.ensemble_netcost_gate import build_4mixed_signal

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]
H, EMBARGO = 7, 14
OOS_START, OOS_END = "2022-01-01", "2026-06-30"
GATE = [2022, 2023, 2024]; ALL_Y = [2022, 2023, 2024, 2025, 2026]
IC_ASSUMED = 0.05
VOL_TGT_WK = 0.15 / math.sqrt(52)
_BOOKS = {"tf": TFBook, "ct": CTBook, "fc": FCBook}


def _to_grid(df, grid):
    out = df.copy(); out.index = pd.Index([str(d)[:10] for d in out.index], name="date"); return out.reindex(grid)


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
    print("building 4mixed signal...", flush=True)
    mixed_alpha = build_4mixed_signal(fs, grid, cols, fwd_dm, y, pool, families)

    daily_simple = np.expm1(rets); ds = daily_simple.copy(); ds.index = pd.to_datetime(ds.index)
    wk_rets = (1 + ds).resample("W-FRI").prod() - 1; wk_rets.index = wk_rets.index.strftime("%Y-%m-%d")
    fri = list(wk_rets.index)
    wk_vol = (daily_simple.rolling(28).std() * math.sqrt(7)).reindex(fri).ffill()

    def wk_sample(p): return _to_grid(p, grid).reindex(fri).ffill()
    oos_fri = [d for d in fri if OOS_START <= d <= OOS_END]
    ba, ma = wk_sample(books_alpha).reindex(oos_fri), wk_sample(mixed_alpha).reindex(oos_fri)

    lw = {}; wr = wk_rets.fillna(0.0)
    for i, d in enumerate(fri):
        if d < OOS_START or i < 52: continue
        try: lw[d] = LedoitWolf().fit(wr.iloc[i - 52:i].to_numpy()).covariance_
        except Exception: pass
    btc_vol = wk_rets["BTC"].rolling(4).std(); pct = btc_vol.rank(pct=True)
    regime_exp = {d: float(np.clip(1.2 - 0.9 * pct.get(d, 0.5), 0.4, 1.0)) for d in fri}
    cost_map = DEFAULT_COST_BPS

    print("=" * 96)
    print("COST-AWARE cvxpy SIZING — 4mixed vs books (turnover penalized in objective), standalone wk bt")
    print("=" * 96)
    print(f"{'alpha':8} {'sizing':12} {'gate':>8} {'whole':>8} {'turn':>7} | " + " ".join(f"{yr:>7}" for yr in ALL_Y))
    g = lambda s, yrs: _sharpe(s[s.index.year.isin(yrs)])
    for an, aw in [("books", ba), ("4mixed", ma)]:
        for sizing in ["carver", "cvx", "cvx_regime"]:
            s, tn = backtest(aw, wk_rets.reindex(oos_fri), wk_vol.reindex(oos_fri), lw, regime_exp, cost_map, sizing)
            print(f"{an:8} {sizing:12} {g(s,GATE):>8.3f} {_sharpe(s):>8.3f} {tn:>7.3f} | "
                  + " ".join(f"{g(s,[yr]):>7.3f}" for yr in ALL_Y))
        print()
    print("=" * 96)
    print("READ: 4mixed-cvx vs books-cvx on GATE (both cost-aware sized) is the verdict. Does the")
    print("turnover-penalizing optimizer rescue 4mixed (vs its carver Sharpe) AND beat books-cvx?")
    print("If 4mixed-cvx still << books-cvx -> the failure is DIRECTION, not sizing (cost-aware can't")
    print("fix shorting the winners). Standalone abs Sharpe != daily pipeline; compare within this bt.")
    print("=" * 96)


if __name__ == "__main__":
    main()
