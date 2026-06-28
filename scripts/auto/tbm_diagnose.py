"""Is the ML edge ABSENT or just COST-KILLED / regime-fragile? — decompose, don't assume.

Runs the cached pooled triple-barrier ML signal through the cost-aware MVO under variants that each
isolate one bottleneck, so we can SEE which it is rather than asserting "no signal":

  gross vs net   cost on/off in the PnL                -> is the edge cost-killed or genuinely absent?
  rebal_every    hold the position N weeks             -> amortize fixed cost over the same signal
  regime gate    flat when trailing signal-IC < 0      -> sit out the regimes where it's wrong (causal)
  kitchen sink   low-freq + gated + heavy shrink       -> the signal's BEST-CASE net-of-cost gate

All within the same harness basis as the books (gate +0.46 / whole20 +0.48 / turn 0.26). Regime-IC
gate is causal: trailing 63d mean of the signal's own per-date rank-IC, LAGGED by H+EMBARGO=21 (the
forward label needs t+7 to be realized), so no lookahead.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd

from scripts.auto.eval import Harness, SCRATCH, GATE, VOL_TGT_WK, LIQ_FLOOR, _sharpe, _cagr, _maxdd
from scripts.auto.mvo_sizer import mvo_weights

H_LAG = 7 + 14  # forward label horizon + embargo: trailing IC at date d uses only returns <= d
ALL_Y = [2020, 2021, 2022, 2023, 2024, 2025, 2026]


def backtest(H: Harness, sig: pd.DataFrame, lam: float, gamma: float,
             cost_on: bool = True, rebal_every: int = 1) -> tuple[pd.Series, float]:
    """Cost-aware MVO backtest. rebal_every>1 holds the prior target (0 turnover) between rebalances
    to amortize fixed cost; cost_on=False reports the GROSS PnL (no cost subtracted)."""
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
        if t % rebal_every != 0:
            w = w_prev.copy()                         # hold — no new trade this week (no cost)
        else:
            s_d = aw.loc[d].reindex(cols)
            vol_d = wk_vol.loc[d].reindex(cols)
            vol_d = vol_d.fillna(vol_d.median())
            mu_raw = (vol_d * s_d).fillna(0.0)
            mbar = float(mu_raw.mean())
            mu = mbar + (1.0 - lam) * (mu_raw - mbar)
            Sig = H.lw.get(d)
            if Sig is None:
                w = w_prev.copy()
            else:
                vt = VOL_TGT_WK * H.exposure.get(d, 1.0)
                w = pd.Series(mvo_weights(mu.to_numpy(), Sig, w_prev.to_numpy(), vt, H.cvec, gamma),
                              index=cols)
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
        pnl.append(navmult - 1.0 - (c if cost_on else 0.0))
        turn.append(float((w - w_prev).abs().sum()))
        idx.append(dn)
        w_prev = w
    return pd.Series(pnl, index=pd.to_datetime(idx)), float(np.mean(turn))


def regime_ic_gate(H: Harness, sig: pd.DataFrame) -> pd.DataFrame:
    """Zero the signal (go flat) on dates where its own CAUSAL trailing rank-IC is <= 0."""
    ic = H._daily_ic(sig.reindex(index=H.grid, columns=H.cols))[0]
    trail = ic.rolling(63, min_periods=20).mean().shift(H_LAG)     # lag so no forward returns leak
    g = (trail > 0).astype(float).reindex(H.grid).ffill().fillna(0.0)
    return sig.reindex(index=H.grid, columns=H.cols).mul(g, axis=0)


def score(H, sig, lam, gamma, cost_on=True, rebal_every=1) -> dict:
    from src.validation.bootstrap_ci import sharpe_bootstrap_ci
    s, tn = backtest(H, sig, lam, gamma, cost_on, rebal_every)
    g = lambda yrs: _sharpe(s[s.index.year.isin(yrs)])
    ci = sharpe_bootstrap_ci(s.dropna(), n_reps=4000, block_length=6, seed=42)
    return dict(gate=round(g(GATE), 3), whole21=round(_sharpe(s[s.index.year >= 2021]), 3),
                whole20=round(_sharpe(s), 3), turn=round(tn, 3),
                ci=f"[{ci['ci_lower']:>6.2f},{ci['ci_upper']:>5.2f}]")


def main() -> None:
    H = Harness()
    ml = pd.read_parquet(SCRATCH / "tbm_direct_sig.parquet")
    ml_gated = regime_ic_gate(H, ml)

    print("=" * 104)
    print("IS THE ML EDGE ABSENT OR COST-KILLED / REGIME-FRAGILE?  (books bar: gate +0.46 / whole20 +0.48)")
    print("=" * 104)
    print(f"{'variant':46} {'gate':>6} {'whole21':>7} {'whole20':>7} {'turn':>6} {'boot95 CI':>15}")
    variants = [
        ("ML GROSS (no cost, weekly, lam.6)",        ml,       0.6, 1.0, False, 1),
        ("ML net   (weekly, lam.6)",                 ml,       0.6, 1.0, True,  1),
        ("ML net   (rebal 2wk, lam.6)",              ml,       0.6, 1.0, True,  2),
        ("ML net   (rebal 4wk, lam.6)",              ml,       0.6, 1.0, True,  4),
        ("ML net   (regime-IC gated, weekly, lam.6)", ml_gated, 0.6, 1.0, True,  1),
        ("ML net   (gated + rebal 4wk + lam.9)",      ml_gated, 0.9, 1.0, True,  4),
        ("ML GROSS (gated + rebal 4wk + lam.9)",      ml_gated, 0.9, 1.0, False, 4),
    ]
    for name, sig, lam, gamma, cost_on, rev in variants:
        m = score(H, sig, lam, gamma, cost_on, rev)
        print(f"{name:46} {m['gate']:>6} {m['whole21']:>7} {m['whole20']:>7} {m['turn']:>6} {m['ci']:>15}")
    print("=" * 104)
    print("READ: if ML GROSS >> ML net, the edge is COST-KILLED (real but sub-cost). If the best net")
    print("variant still has gate << +0.46, no framing of this signal beats the books net-of-cost.")
    print("=" * 104)


if __name__ == "__main__":
    main()
