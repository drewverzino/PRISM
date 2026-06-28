"""Cost-aware MVO with double shrinkage — the "input direction+size into the optimizer" layer.

Takes a (date x asset) signal s_i in [-1,1] (e.g. the pooled triple-barrier ML's P_long - P_short,
or any directional signal) and sizes it with a transaction-cost-aware mean-variance optimizer:

    maximize_w   mu~ . w  -  gamma * sum_i c_i |w_i - w_prev_i|        (turnover cost in the objective)
    s.t.         w' Sigma_LW w <= vol_target^2                        (Ledoit-Wolf covariance shrinkage)
                 ||w||_1 <= GROSS, |w_i| <= POS, |sum w| <= NET

where the alpha is the BARRIER-IMPLIED, vol-scaled expected return (keeps the ML's cardinal conviction
instead of cross-sectionally restandardizing it away):

    mu_i = sigma_i^week * s_i
    mu~_i = mbar + (1 - lam) * (mu_i - mbar)          (cross-sectional James-Stein shrink toward mean)

Two shrinkages, as requested: Ledoit-Wolf on the covariance, James-Stein on the alpha. lam in [0,1]
(0 = raw ML bets; 1 = collapse to the min-variance/market tilt). gamma scales cost-aversion.

Reuses scripts/auto/eval.Harness for ALL data (weekly returns, LW cov per Friday, tiered costs, regime
exposure, daily MTM) so this is scored in the SAME within-harness basis as the books (gotcha #1). The
honest expectation on a ~0.017-IC signal: shrinkage cuts turnover and pushes the gate toward 0 (cleaner
loss), it does NOT manufacture a positive edge.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import cvxpy as cp

from scripts.auto.eval import (
    Harness, SCRATCH, GATE, OOS_START, OOS_END,
    GROSS_CAP, POS_CAP, LIQ_FLOOR, VOL_TGT_WK, _sharpe, _cagr, _maxdd,
)

NET_CAP = 0.20
ALL_Y = [2020, 2021, 2022, 2023, 2024, 2025, 2026]


def mvo_weights(mu: np.ndarray, Sigma: np.ndarray, w_prev: np.ndarray,
                vt: float, cvec: np.ndarray, gamma: float) -> np.ndarray:
    """Single-period cost-aware MVO solve. Returns w_prev on failure (no spurious trade)."""
    n = len(mu)
    w = cp.Variable(n)
    obj = cp.Maximize(mu @ w - gamma * (cvec @ cp.abs(w - w_prev)))
    cons = [cp.quad_form(w, cp.psd_wrap(Sigma)) <= vt ** 2,
            cp.norm1(w) <= GROSS_CAP, cp.abs(w) <= POS_CAP,
            cp.sum(w) <= NET_CAP, cp.sum(w) >= -NET_CAP]
    try:
        cp.Problem(obj, cons).solve(solver=cp.CLARABEL)
        return np.nan_to_num(w.value) if w.value is not None else w_prev
    except Exception:
        return w_prev


def backtest_mvo(H: Harness, sig: pd.DataFrame, lam: float, gamma: float) -> tuple[pd.Series, float]:
    """Weekly rebalance + daily mark-to-market (liquidation floor), cost-aware MVO sizing with
    James-Stein alpha shrinkage. Mirrors Harness.backtest accounting exactly; only sizing differs."""
    cols = H.cols
    grid = H.grid
    sig = sig.reindex(index=grid, columns=cols)
    aw = sig.reindex(H.fri).ffill().reindex(H.oos_fri)
    wk_vol = H.wk_vol.reindex(H.oos_fri)
    w_prev = pd.Series(0.0, index=cols)
    pnl, turn, idx = [], [], []
    dates = list(aw.index)
    for t in range(len(dates) - 1):
        d, dn = dates[t], dates[t + 1]
        s_d = aw.loc[d].reindex(cols)
        vol_d = wk_vol.loc[d].reindex(cols)
        vol_d = vol_d.fillna(vol_d.median())
        # barrier-implied, vol-scaled alpha (NOT cross-sectionally restandardized)
        mu_raw = (vol_d * s_d).fillna(0.0)
        mbar = float(mu_raw.mean())
        mu = mbar + (1.0 - lam) * (mu_raw - mbar)              # James-Stein shrink toward XS mean
        Sig = H.lw.get(d)
        if Sig is None:
            w = w_prev.copy()
        else:
            vt = VOL_TGT_WK * H.exposure.get(d, 1.0)            # regime-scaled risk budget
            w = pd.Series(mvo_weights(mu.to_numpy(), Sig, w_prev.to_numpy(), vt, H.cvec, gamma),
                          index=cols)
        # daily MTM over (d, dn], fixed weights, liquidation floor (identical to Harness.backtest)
        days = grid[(grid > d) & (grid <= dn)]
        navmult = 1.0
        wv = w.reindex(cols).fillna(0.0).to_numpy()
        for day in days:
            if day not in H.daily_simple.index:
                continue
            rday = H.daily_simple.loc[day].reindex(cols).fillna(0.0).to_numpy()
            navmult *= (1.0 + float((wv * rday).sum()))
            if navmult <= LIQ_FLOOR:
                navmult = LIQ_FLOOR
                break
        c = float((H.cvec * (w - w_prev).abs()).sum())
        pnl.append(navmult - 1.0 - c)
        turn.append(float((w - w_prev).abs().sum()))
        idx.append(dn)
        w_prev = w
    return pd.Series(pnl, index=pd.to_datetime(idx)), float(np.mean(turn))


def score(H: Harness, sig: pd.DataFrame, lam: float, gamma: float) -> dict:
    from src.validation.bootstrap_ci import sharpe_bootstrap_ci
    s, tn = backtest_mvo(H, sig, lam, gamma)
    g = lambda yrs: _sharpe(s[s.index.year.isin(yrs)])
    ci = sharpe_bootstrap_ci(s.dropna(), n_reps=5000, block_length=6, seed=42)
    return dict(gate=round(g(GATE), 3), whole21=round(_sharpe(s[s.index.year >= 2021]), 3),
                whole20=round(_sharpe(s), 3), cagr=round(_cagr(s), 3), maxdd=round(_maxdd(s), 3),
                turn=round(tn, 3), ci_lo=round(ci["ci_lower"], 3), ci_hi=round(ci["ci_upper"], 3),
                per_year={str(y): round(g([y]), 2) for y in ALL_Y})


def _load(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.exists() else None


def main() -> None:
    H = Harness()
    ml = _load(SCRATCH / "tbm_direct_sig.parquet")
    xsmom = _load(SCRATCH / "tbm_xsmom_sig.parquet")
    rng = np.random.default_rng(0)
    bk = H.books.reindex(index=H.grid, columns=H.cols)
    noise = pd.DataFrame(rng.standard_normal((len(H.grid), len(H.cols))),
                         index=H.grid, columns=H.cols).where(bk.notna())

    print("=" * 100)
    print("COST-AWARE MVO + DOUBLE SHRINKAGE (Ledoit-Wolf cov + James-Stein alpha)")
    print("books reference (cvx_regime, within-harness): gate +0.46 / whole20 +0.48 / turn 0.26")
    print("=" * 100)
    print(f"{'signal x (lam,gamma)':34} {'gate':>6} {'whole21':>7} {'whole20':>7} {'cagr':>6} "
          f"{'maxdd':>6} {'turn':>6} {'boot95 CI':>16}")

    jobs = []
    if ml is not None:
        for lam in (0.0, 0.3, 0.6, 0.9):
            jobs.append((f"ML-direct  lam={lam} g=1.0", ml, lam, 1.0))
        jobs.append(("ML-direct  lam=0.6 g=2.0", ml, 0.6, 2.0))
    if xsmom is not None:
        jobs.append(("XS-mom     lam=0.0 g=1.0", xsmom, 0.0, 1.0))
        jobs.append(("XS-mom     lam=0.6 g=1.0", xsmom, 0.6, 1.0))
    jobs.append(("NOISE      lam=0.0 g=1.0", noise, 0.0, 1.0))
    jobs.append(("NOISE      lam=0.6 g=1.0", noise, 0.6, 1.0))

    for name, sig, lam, gamma in jobs:
        m = score(H, sig, lam, gamma)
        print(f"{name:34} {m['gate']:>6} {m['whole21']:>7} {m['whole20']:>7} {m['cagr']:>6} "
              f"{m['maxdd']:>6} {m['turn']:>6} [{m['ci_lo']:>6},{m['ci_hi']:>6}]")
    print("=" * 100)
    print("READ: watch turn DROP and gate move toward 0 as lam rises (shrinkage cuts cost bleed).")
    print("If even lam-tuned ML-direct gate stays << books +0.46 and ~= NOISE -> efficient extraction")
    print("of a null signal: cleaner loss, not a win. Net-of-cost is the verdict.")
    print("=" * 100)


if __name__ == "__main__":
    main()
