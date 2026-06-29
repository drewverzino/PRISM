"""F8 — Cost vs CAPACITY: net Sharpe as a function of AUM.

The empirical size-aware cost model charges market impact ~ sqrt(cost_nav*|Δw|/ADV),
so net performance DECREASES with AUM. This plots the capacity curve: a frictionless
(gross) reference, then net Sharpe at $100K / $1MM / $10MM. The $1MM cell is the deck
headline; the BTC buy-and-hold Sharpe is drawn as the bar to clear.

Reads: cost_sensitivity.json (x_axis='aum_cost_nav' schema), benchmarks.json.
"""

from __future__ import annotations

import matplotlib.pyplot as plt

import dataload
import style


def main() -> None:
    style.apply_style()
    cs = dataload.load("cost_sensitivity")
    sweep = cs["sweep"]

    # frictionless reference + three AUM scales (categorical x so 'gross' sits cleanly left)
    keys = ["gross", "100000", "1000000", "10000000"]
    labels = ["Gross\n(frictionless)", "$100K", "$1MM\n(headline)", "$10MM"]
    xs = list(range(len(keys)))
    sharpes = [sweep[k]["sharpe_weekly_ann"] for k in keys]
    cagrs = [sweep[k]["cagr"] for k in keys]
    headline_i = keys.index("1000000")

    # BTC buy-and-hold benchmark (the bar to clear), with a safe fallback
    try:
        btc = dataload.load("benchmarks")["btc_metrics_aligned"]["sharpe_weekly_ann"]
    except Exception:  # noqa: BLE001
        btc = 0.768

    fig, ax = plt.subplots(figsize=style.FIGSIZE_HALF)
    ax.plot(xs, sharpes, "-o", color=style.ACCENT, lw=2.4, markersize=9, zorder=3)
    # highlight the headline ($1MM) point
    ax.plot([headline_i], [sharpes[headline_i]], "o", color=style.ACCENT,
            markersize=16, markerfacecolor="white", markeredgewidth=2.6,
            markeredgecolor=style.ACCENT, zorder=4)

    for x, s, c in zip(xs, sharpes, cagrs):
        ax.annotate(f"{s:.2f}\n({c:+.0%} CAGR)", (x, s), textcoords="offset points",
                    xytext=(0, 16), ha="center", fontsize=11.5, color=style.INK,
                    fontweight="bold")

    # BTC buy-and-hold reference line
    ax.axhline(btc, color=style.BTC if hasattr(style, "BTC") else "#F7931A",
               lw=1.6, ls="--", zorder=2)
    ax.annotate(f"BTC buy-and-hold  {btc:.2f}", (len(keys) - 1, btc),
                textcoords="offset points", xytext=(0, -16), ha="right",
                fontsize=10.5, color=(style.BTC if hasattr(style, "BTC") else "#F7931A"),
                fontweight="bold")
    ax.axhline(0, color=style.INK, lw=0.8)

    ax.set_ylim(min(0, min(sharpes)) - 0.08, max(max(sharpes), btc) * 1.18)
    ax.set_xlim(-0.4, len(keys) - 0.6)
    ax.set_xlabel("Account size (AUM) — empirical size-aware cost")
    ax.set_ylabel("Net IS Sharpe (annualized, weekly)")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)

    style.save(fig, "f08_cost_sensitivity")
    print("saved f08_cost_sensitivity:", {k: round(s, 3) for k, s in zip(keys, sharpes)})


if __name__ == "__main__":
    main()
