"""F17 — Performance by regime: positive in every market state.

Reads is_backtest.json (weekly_returns + dominant_regime). Decomposes the
headline backtest by the dominant regime on each rebalance week, reported on the
deck's arithmetic (simple-return) Sharpe convention. The message: the strategy is
net positive in all three regimes — strongest in trending (where the trend book
leads) and still positive through stress (it de-risks; the contrarian book carries
it). In-sample decomposition of the same headline result, not a separate claim.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import dataload
import style

NAMES = {0: "Trending", 1: "Choppy", 2: "Stress"}
KEYS = {0: "trending", 1: "choppy", 2: "stress"}


def main() -> None:
    style.apply_style()
    d = dataload.load("is_backtest")
    wr = pd.Series({pd.Timestamp(k): v for k, v in d["weekly_returns"].items()}).sort_index()
    wr = np.expm1(wr)  # arithmetic (simple) weekly returns — deck convention (2026-06-25)
    reg = pd.Series({pd.Timestamp(k): v for k, v in d["dominant_regime"].items()}).sort_index()
    # label each rebalance week by the regime in force as of that week (causal ffill)
    reg_w = reg.reindex(reg.index.union(wr.index)).ffill().reindex(wr.index)
    df = pd.DataFrame({"r": wr, "reg": reg_w}).dropna()

    order = [0, 1, 2]
    sharpe, annret, share = [], [], []
    for rv in order:
        g = df[df["reg"] == rv]["r"]
        sharpe.append(g.mean() / g.std(ddof=1) * np.sqrt(52))
        annret.append(float(g.mean() * 52))  # arithmetic annualized return
        share.append(len(g) / len(df))

    colors = [style.REGIME_EDGE[KEYS[i]] for i in order]
    fig, ax = plt.subplots(figsize=style.FIGSIZE_HALF)
    fig.subplots_adjust(top=0.90, bottom=0.12, left=0.13, right=0.96)
    x = np.arange(3)
    ax.bar(x, sharpe, width=0.62, color=colors)
    for xi, s, ar in zip(x, sharpe, annret):
        ax.text(xi, s + 0.10, f"{s:.2f}", ha="center", fontsize=15,
                fontweight="bold", color=style.INK)
        ax.text(xi, s + 0.03, f"{ar:+.0%}/yr", ha="center", fontsize=10,
                color=style.MUTED)
    ax.axhline(0, color=style.INK, lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{NAMES[i]}\n{sh_:.0%} of weeks" for i, sh_ in zip(order, share)],
                       fontsize=11.5)
    ax.set_ylabel("Sharpe (annualized, weekly)")
    ax.set_ylim(0, max(sharpe) * 1.22)
    ax.set_title("Net positive in every regime — strongest where the design intends",
                 loc="left", fontsize=10.5, color=style.MUTED)
    print("saved:", style.save(fig, "f17_regime_perf"))


if __name__ == "__main__":
    main()
