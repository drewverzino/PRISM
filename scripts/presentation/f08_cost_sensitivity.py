"""F8 — Cost realism: Sharpe under transaction-cost multipliers.

Reads: cost_sensitivity.json, is_backtest.json.
"""

from __future__ import annotations

import matplotlib.pyplot as plt

import dataload
import style


def main() -> None:
    style.apply_style()
    cs = dataload.load("cost_sensitivity")
    isb = dataload.load("is_backtest")

    order = ["0.0x", "1.0x", "2.0x", "3.0x"]
    mults = [0.0, 1.0, 2.0, 3.0]
    sharpes = [cs["sweep"][k]["sharpe_weekly_ann"] for k in order]
    cagrs = [cs["sweep"][k]["cagr"] for k in order]

    fig, ax = plt.subplots(figsize=style.FIGSIZE_HALF)
    ax.plot(mults, sharpes, "-o", color=style.ACCENT, lw=2.4, markersize=9,
            label="IS Sharpe")
    for x, s, c in zip(mults, sharpes, cagrs):
        # nudge the 1.0x label left so the dashed marker line doesn't bisect it
        dx, halign = ((-10, "right") if x == 1.0 else (12, "left") if x == 0.0 else (0, "center"))
        ax.annotate(f"{s:.2f}\n({c:.0%} CAGR)", (x, s), textcoords="offset points",
                    xytext=(dx, 14), ha=halign, fontsize=11.5, color=style.INK,
                    fontweight="bold")
    ax.axvline(1.0, color=style.MUTED, lw=1.2, ls="--")
    ax.annotate("Modeled costs\n(10–40bps round-trip per asset\n+ short-leg funding carry)",
                (1.0, min(sharpes)), textcoords="offset points", xytext=(10, 8),
                fontsize=10.5, color=style.MUTED)
    ax.axhline(0, color=style.INK, lw=0.8)
    ax.set_ylim(-0.06, max(sharpes) * 1.17)  # headroom so the 0x label clears the top edge
    ax.set_xlabel("Multiplier on per-asset round-trip transaction cost")
    ax.set_ylabel("IS Sharpe (annualized, weekly)")
    ax.set_xticks(mults)
    ax.set_xticklabels(["0× (frictionless)", "1× (modeled)", "2×", "3×"])

    sub = "every headline number in this deck is net of 1× costs"

    # assertion must follow the data, not precede it
    if sharpes[-1] > 0.5:
        takeaway = "The edge survives a tripling of transaction costs"
    elif sharpes[-1] > 0:
        takeaway = "Still positive at 3× modeled costs — but the margin thins"
    else:
        takeaway = "Cost sensitivity is real: the edge does not survive extreme cost stress"

    style.assertion_title(
        fig,
        takeaway,
        sub + " · cost sweep run 2026-06 on re-collected data (structure, not canonical levels)",
    )
    fig.subplots_adjust(top=0.95, bottom=0.12, left=0.12, right=0.96)
    path = style.save(fig, "f08_cost_sensitivity")
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
