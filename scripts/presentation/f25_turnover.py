"""F25 — turnover profile (clean + insightful).

Left: rolling 1-year one-way turnover over time, with the mean (~15×/yr) and the implied
~24-day hold. Right: per-rebalance turnover by regime — the insight is that the book trades
materially LESS in stress, i.e. it holds through turbulence rather than churning into it.
Reads turnover.json (combined_e2_bv26, $1MM).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import dataload
import style


def main() -> None:
    style.apply_style()
    d = dataload.load("turnover")
    roll2 = pd.Series(d["rolling_annual_two_way"]); roll2.index = pd.to_datetime(roll2.index)
    roll1 = (roll2 / 2.0).sort_index()                       # one-way annualised
    mean1 = float(d["annual_one_way"])
    hold = float(d["implied_hold_days_one_way"])
    reg = d["by_regime"]
    order = ["trending", "choppy", "stress"]
    reg_pct = [reg[r]["mean_two_way_per_rebal"] * 100 for r in order]   # % of book / rebalance
    reg_col = [style.ACCENT, style.AMBER, style.NEG]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=style.FIGSIZE_FULL,
                                   gridspec_kw={"width_ratios": [2.4, 1.0]})

    # LEFT — rolling one-way turnover over time
    axL.fill_between(roll1.index, roll1.values, color=style.ACCENT, alpha=0.16, zorder=2)
    axL.plot(roll1.index, roll1.values, color=style.ACCENT, lw=2.0, zorder=3)
    axL.axhline(mean1, color=style.INK, lw=1.1, ls="--", zorder=4)
    axL.annotate(f"mean ≈ {mean1:.0f}× / yr   ·   ~{hold:.0f}-day average hold",
                 (roll1.index[len(roll1) // 2], mean1), ha="center", va="bottom",
                 fontsize=9.5, color=style.INK, xytext=(0, 5), textcoords="offset points")
    axL.set_ylabel("One-way turnover (× per year)")
    axL.set_ylim(0, max(roll1.max() * 1.12, mean1 * 1.4))
    axL.set_title("Rolling 1-year turnover", fontsize=10.5, color=style.MUTED, loc="left", pad=8)
    axL.grid(axis="y", color=style.GRID, lw=0.6, zorder=0)
    for sp in ("top", "right"):
        axL.spines[sp].set_visible(False)

    # RIGHT — per-rebalance turnover by regime (the insight)
    y = np.arange(len(order))
    axR.barh(y, reg_pct, color=reg_col, height=0.62, zorder=3)
    axR.set_yticks(y); axR.set_yticklabels([r.capitalize() for r in order])
    axR.invert_yaxis()
    axR.set_xlabel("% of book traded / rebalance")
    axR.set_xlim(0, max(reg_pct) * 1.25)
    axR.set_title("Share of book traded per rebalance, by regime", fontsize=10.5, color=style.MUTED, loc="left", pad=8)
    for i, v in enumerate(reg_pct):
        axR.annotate(f"{v:.0f}%", (v, i), ha="left", va="center", fontsize=10,
                     color=style.INK, xytext=(4, 0), textcoords="offset points")
    axR.grid(axis="x", color=style.GRID, lw=0.6, zorder=0)
    for sp in ("top", "right"):
        axR.spines[sp].set_visible(False)

    fig.tight_layout(w_pad=3.0)
    style.save(fig, "f25_turnover")
    print(f"turnover: mean one-way {mean1:.1f}x/yr, hold {hold:.0f}d; by-regime two-way% {dict(zip(order, [round(v) for v in reg_pct]))}")


if __name__ == "__main__":
    main()
