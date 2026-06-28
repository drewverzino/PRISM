"""Daily-rebalance test of the h=1 pooled triple-barrier ML signal.

The honest test of "does predicting/trading DAILY beat weekly net-of-cost?" Daily gives ~7x more
independent obs (attacks the sample-size floor) and can capture fast microstructure that the 7-day
horizon washes out -- but it pays ~5-7x the turnover cost. So the throttle matters: a NO-TRADE BAND
(hold unless the target moved by > band gross) + James-Stein alpha shrinkage keep turnover survivable.

  alpha:    mu_i = sigma_i^daily * s_i  (h=1 signal), JS-shrunk toward XS mean (lam)
  sizing:   cost-aware cvxpy MVO, DAILY Ledoit-Wolf cov (trailing 120d, refit weekly), daily vol target
  trade:    no-trade band -> only rebalance when |w_target - w_prev|_1 > band (cuts daily cost bleed)
  verdict:  net-of-cost Sharpe (annualized sqrt(365)), gate 2022-24, vs the WEEKLY books (+0.46) + noise

Causal: features shift(1); h=1 labels realized at t+1 (purge); daily cov uses only trailing returns.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from scripts.auto.eval import Harness, SCRATCH, GATE, OOS_START, OOS_END, _sharpe as _wk_sharpe
from scripts.auto.mvo_sizer import mvo_weights

VOL_TGT_DAILY = 0.15 / math.sqrt(365.0)
COV_WIN = 120          # trailing days for the daily Ledoit-Wolf covariance
COV_REFIT = 5          # refit cov weekly (every 5 trading days), carry forward between
ALL_Y = [2020, 2021, 2022, 2023, 2024, 2025, 2026]


def daily_sharpe(s: pd.Series) -> float:
    return float(s.mean() / s.std() * math.sqrt(365.0)) if len(s) > 2 and s.std() else 0.0


def build_daily_cov(H: Harness) -> dict:
    ds = H.daily_simple.reindex(columns=H.cols).fillna(0.0)
    days = list(ds.index)
    cov, cur = {}, None
    for i, d in enumerate(days):
        if i < COV_WIN:
            continue
        if cur is None or i % COV_REFIT == 0:
            try:
                cur = LedoitWolf().fit(ds.iloc[i - COV_WIN:i].to_numpy()).covariance_  # trailing, causal
            except Exception:
                pass
        if OOS_START <= d <= OOS_END and cur is not None:
            cov[d] = cur
    return cov


def backtest_daily(H: Harness, cov: dict, sig: pd.DataFrame, lam: float, band: float,
                   gamma: float = 1.0, cost_on: bool = True) -> tuple[pd.Series, float]:
    cols = H.cols
    grid = H.grid
    sig = sig.reindex(index=grid, columns=cols)
    dvol = H.vol.reindex(index=grid, columns=cols)
    exposure = H.post["exposure_scalar"].reindex(grid).ffill().fillna(0.7)
    days = [d for d in grid if OOS_START <= d <= OOS_END]
    w_prev = pd.Series(0.0, index=cols)
    pnl, turn, idx = [], [], []
    for t in range(len(days) - 1):
        d, dn = days[t], days[t + 1]
        Sig = cov.get(d)
        if Sig is None:
            w = w_prev.copy()
        else:
            s_d = sig.loc[d].reindex(cols)
            vol_d = dvol.loc[d].reindex(cols)
            vol_d = vol_d.fillna(vol_d.median())
            mu_raw = (vol_d * s_d).fillna(0.0)
            mbar = float(mu_raw.mean())
            mu = mbar + (1.0 - lam) * (mu_raw - mbar)
            vt = VOL_TGT_DAILY * float(exposure.get(d, 0.7))
            w_t = pd.Series(mvo_weights(mu.to_numpy(), Sig, w_prev.to_numpy(), vt, H.cvec, gamma),
                            index=cols)
            w = w_prev if float((w_t - w_prev).abs().sum()) < band else w_t   # no-trade band
        if dn in H.daily_simple.index:
            r_next = H.daily_simple.loc[dn].reindex(cols).fillna(0.0)
        else:
            r_next = pd.Series(0.0, index=cols)
        c = float((H.cvec * (w - w_prev).abs()).sum())
        pnl.append(float((w * r_next).sum()) - (c if cost_on else 0.0))
        turn.append(float((w - w_prev).abs().sum()))
        idx.append(dn)
        w_prev = w
    return pd.Series(pnl, index=pd.to_datetime(idx)), float(np.mean(turn))


def score(H, cov, sig, lam, band, gamma=1.0, cost_on=True) -> dict:
    from src.validation.bootstrap_ci import sharpe_bootstrap_ci
    s, tn = backtest_daily(H, cov, sig, lam, band, gamma, cost_on)
    g = lambda yrs: daily_sharpe(s[s.index.year.isin(yrs)])
    ci = sharpe_bootstrap_ci(s.dropna(), n_reps=3000, block_length=10, seed=42, periods_per_year=365.0)
    return dict(gate=round(g(GATE), 3), whole21=round(daily_sharpe(s[s.index.year >= 2021]), 3),
                whole20=round(daily_sharpe(s), 3), turn_per_day=round(tn, 4),
                turn_ann=round(tn * 252, 1), ci=f"[{ci['ci_lower']:>6.2f},{ci['ci_upper']:>5.2f}]")


def main() -> None:
    H = Harness()
    sig_path = SCRATCH / "tbm_h1_sig.parquet"
    if not sig_path.exists():
        print(f"MISSING {sig_path} — train h=1 first (TBM_HORIZON=1 triple_barrier_meta.py)")
        return
    ml = pd.read_parquet(sig_path)
    print("building daily Ledoit-Wolf covariances ...", flush=True)
    cov = build_daily_cov(H)
    rng = np.random.default_rng(0)
    bk = H.books.reindex(index=H.grid, columns=H.cols)
    noise = pd.DataFrame(rng.standard_normal((len(H.grid), len(H.cols))),
                         index=H.grid, columns=H.cols).where(bk.notna())

    print("=" * 110)
    print("DAILY-REBALANCE h=1 ML  (weekly books bar: gate +0.46 / whole20 +0.48 / turn_ann ~13)")
    print("turn_ann = annualized one-way turnover (sum|dw| * 252); daily cost is charged every rebalance")
    print("=" * 110)
    print(f"{'variant (lam, band)':38} {'gate':>6} {'whole21':>7} {'whole20':>7} "
          f"{'turn/day':>8} {'turn_ann':>8} {'boot95 CI':>15}")
    jobs = [
        ("ML GROSS lam.6 band.00 (no cost)", ml, 0.6, 0.00, 1.0, False),
        ("ML net   lam.6 band.00",           ml, 0.6, 0.00, 1.0, True),
        ("ML net   lam.6 band.10",           ml, 0.6, 0.10, 1.0, True),
        ("ML net   lam.6 band.20",           ml, 0.6, 0.20, 1.0, True),
        ("ML net   lam.9 band.20",           ml, 0.9, 0.20, 1.0, True),
        ("ML net   lam.9 band.30 g2",        ml, 0.9, 0.30, 2.0, True),
        ("NOISE    lam.6 band.10",           noise, 0.6, 0.10, 1.0, True),
    ]
    for name, sig, lam, band, gamma, con in jobs:
        m = score(H, cov, sig, lam, band, gamma, con)
        print(f"{name:38} {m['gate']:>6} {m['whole21']:>7} {m['whole20']:>7} "
              f"{m['turn_per_day']:>8} {m['turn_ann']:>8} {m['ci']:>15}")
    print("=" * 110)
    print("READ: gate vs books +0.46 is the verdict. If daily GROSS clears weekly but net is killed by")
    print("turn_ann, it's a cost/execution problem (fast edge, real, but uncapturable at retail cost).")
    print("If daily GROSS is also weak, h=1 has no more edge than h=7 — sample size wasn't the blocker.")
    print("=" * 110)


if __name__ == "__main__":
    main()
