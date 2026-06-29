"""Statistical gate for the SIZING finding: bootstrap CI + per-year of cvx_regime vs carver on the
books signal (direction-preserving, same daily-marked harness). The audit's trust anchor — gate on a
fold/bootstrap distribution, not point Sharpes.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import math
import numpy as np
import pandas as pd

from scripts.auto.eval import Harness, _sharpe, GATE

N_BOOT = 3000


def boot_ci(x, fn, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x); m = len(x)
    stats = [fn(x[rng.integers(0, m, m)]) for _ in range(n)]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def main() -> None:
    H = Harness()
    books = H.books
    s_cvxr, _ = H.backtest(books, "cvx_regime", neutralize=False)
    s_cvx, _ = H.backtest(books, "cvx", neutralize=False)
    s_carv, _ = H.backtest(books, "carver", neutralize=False)
    s_rsz, _ = H.backtest(books, "regime_sizer", neutralize=False)
    # align on common weekly index
    idx = s_cvxr.index.intersection(s_carv.index).intersection(s_cvx.index).intersection(s_rsz.index)
    s_cvxr, s_cvx, s_carv, s_rsz = s_cvxr.reindex(idx), s_cvx.reindex(idx), s_carv.reindex(idx), s_rsz.reindex(idx)
    gate = idx[idx.year.isin(GATE)]

    def shr(a): return _sharpe(pd.Series(a)) if len(a) > 2 else float("nan")

    print("=" * 92)
    print("SIZING FINDING — bootstrap CI (books signal, direction-preserving, same harness)")
    print("=" * 92)
    for name, s in [("cvx_regime", s_cvxr), ("cvx", s_cvx), ("carver", s_carv)]:
        g = s.reindex(gate).dropna().values
        w = s.dropna().values
        lo_g, hi_g = boot_ci(g, shr)
        lo_w, hi_w = boot_ci(w, shr)
        print(f"{name:11} gate Sharpe {shr(g):>6.3f} [95% {lo_g:>6.3f}, {hi_g:>6.3f}]   "
              f"whole Sharpe {shr(w):>6.3f} [{lo_w:>6.3f}, {hi_w:>6.3f}]")

    print("\n-- (cvx_regime - carver) PnL difference, books signal --")
    for scope, dd in [("gate(22-24)", gate), ("whole(20-26)", idx)]:
        d = (s_cvxr - s_carv).reindex(dd).dropna().values
        lo, hi = boot_ci(d, lambda a: float(np.mean(a)) * 52)  # annualized mean weekly diff
        ann = float(np.mean(d)) * 52
        # fraction of bootstrap samples where cvx_regime Sharpe > carver Sharpe
        rng = np.random.default_rng(1)
        sc = s_cvxr.reindex(dd).dropna().values; cr = s_carv.reindex(dd).dropna().values
        m = min(len(sc), len(cr)); sc, cr = sc[:m], cr[:m]
        wins = np.mean([shr(sc[ix := rng.integers(0, m, m)]) > shr(cr[ix]) for _ in range(2000)])
        print(f"{scope:13} ann mean diff {ann:>7.3f} [95% {lo:>7.3f}, {hi:>7.3f}]   "
              f"P(cvx_regime Sharpe>carver) = {wins:.3f}")

    print("\n-- per-year Sharpe --")
    yrs = sorted(set(idx.year))
    print(f"{'sizer':11} " + " ".join(f"{y:>6}" for y in yrs))
    for name, s in [("cvx_regime", s_cvxr), ("cvx", s_cvx), ("carver", s_carv)]:
        print(f"{name:11} " + " ".join(f"{_sharpe(s[s.index.year==y]):>6.2f}" for y in yrs))
    print("=" * 92)
    print("READ: is cvx_regime gate-Sharpe CI lower bound > 0 AND > carver? Is the diff CI lower > 0?")
    print("If yes -> cost-aware sizing is a statistically robust improvement (still: confirm vs PRODUCTION")
    print("carver in run_v4_pipeline before deploy — standalone magnitude may differ).")
    print("=" * 92)


if __name__ == "__main__":
    main()
