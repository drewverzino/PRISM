"""F10 — Bootstrap distribution of the IS Sharpe with 95% CI band.

Reads: is_backtest.json (weekly returns), validation_gates.json (CI cross-check).
Recomputes the block bootstrap locally (seeded) to obtain the full histogram;
the CI endpoints are cross-checked against the dump's sharpe_bootstrap_ci output.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

import dataload
import style

N_REPS = 10_000
BLOCK = 6
SEED = 42


def block_bootstrap_sharpes(weekly: np.ndarray, n_reps: int, block: int,
                            seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(weekly)
    n_blocks = int(np.ceil(n / block))
    out = np.empty(n_reps)
    for i in range(n_reps):
        starts = rng.integers(0, n - block, size=n_blocks)
        sample = np.concatenate([weekly[s:s + block] for s in starts])[:n]
        sd = sample.std(ddof=1)
        out[i] = (sample.mean() / sd) * np.sqrt(52) if sd > 0 else 0.0
    return out


def main() -> None:
    style.apply_style()
    isb = dataload.load("is_backtest")
    gates = dataload.load("validation_gates")

    # arithmetic (simple) weekly returns (rf = 0 convention)
    weekly_simple = np.expm1(dataload.to_series(isb["weekly_returns"]))
    weekly = weekly_simple.dropna().values
    sharpes = block_bootstrap_sharpes(weekly, N_REPS, BLOCK, SEED)
    lo, hi = np.percentile(sharpes, [2.5, 97.5])
    point = float(weekly.mean() / weekly.std(ddof=1) * np.sqrt(52))

    ref = gates["bootstrap"]
    print(f"local CI [{lo:.3f}, {hi:.3f}]  vs  dump CI "
          f"[{ref['ci_lower']:.3f}, {ref['ci_upper']:.3f}] (stationary bootstrap)")

    fig, ax = plt.subplots(figsize=(8.6, 6.6))   # taller aspect to fill the macro-regimes slide half-column
    ax.hist(sharpes, bins=80, color=style.ACCENT_LIGHT, edgecolor=style.PAPER, lw=0.3)
    ax.axvspan(lo, hi, color=style.ACCENT, alpha=0.10)
    ax.axvline(lo, color=style.ACCENT, lw=1.6, ls="--")
    ax.axvline(hi, color=style.ACCENT, lw=1.6, ls="--")
    ax.axvline(point, color=style.INK, lw=2.2)
    ax.axvline(0, color=style.NEG, lw=1.6)
    ymax = ax.get_ylim()[1]
    ax.text(point, ymax * 0.97, f"  Point estimate {point:.2f}", fontsize=12,
            fontweight="bold", color=style.INK, va="top")
    ax.text(lo, ymax * 0.84, f"2.5% = {lo:.2f}  ", fontsize=11.5,
            color=style.ACCENT, ha="right",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.text(hi, ymax * 0.84, f"  97.5% = {hi:.2f}", fontsize=11.5, color=style.ACCENT)
    ax.text(0, ymax * 0.70, " Zero", fontsize=11, color=style.NEG,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    ax.set_xlabel("Annualized Sharpe (weekly returns, block bootstrap)")
    ax.set_ylabel("Bootstrap frequency")

    below_zero = float((sharpes <= 0).mean())
    style.assertion_title(
        fig,
        ("The lower bound of the confidence interval is what we trade on, "
         "not the point estimate"),
        f"{N_REPS:,} block-bootstrap replications (block = {BLOCK} weeks, seeded) · "
        f"P(Sharpe <= 0) = {below_zero:.1%} · "
        "a point Sharpe without an interval is marketing, not measurement",
    )
    fig.subplots_adjust(top=0.96, bottom=0.12, left=0.07, right=0.96)
    path = style.save(fig, "f10_bootstrap")
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
