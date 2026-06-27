"""F25 — Turnover: the book trades hard, and that is disclosed, not hidden.

Reads: turnover.json (written by gen_turnover.py). Two panels — trailing-1y
annualized turnover against the desk "high turnover" red-flag line, and the
per-rebalance traded fraction underneath. The honest story this chart tells: the
edge is real but the book churns, so it is cost-sensitive (see f08_cost_sensitivity).
"""

from __future__ import annotations

import matplotlib.pyplot as plt

import dataload
import style


def main() -> None:
    style.apply_style()
    d = dataload.load("turnover")

    traded = dataload.to_series(d["traded_two_way"])
    roll = dataload.to_series(d["rolling_annual_two_way"])
    two_way = d["annual_two_way"]
    one_way = d["annual_one_way"]
    hold = d["implied_hold_days_one_way"]
    redflag = d["redflag_two_way"]

    fig = plt.figure(figsize=style.FIGSIZE_FULL)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.5, 1.0],
                          top=0.95, bottom=0.10, left=0.07, right=0.83, hspace=0.28)

    # --- panel 1: trailing-1y annualized two-way turnover -------------------
    ax = fig.add_subplot(gs[0])
    ax.plot(roll.index, roll.values, color=style.ACCENT, lw=2.0,
            label="Trailing-1y annualized turnover (two-way)")
    ax.axhline(two_way, color=style.MUTED, lw=1.0, ls=":",
               label=f"Full-sample mean {two_way:.0f}×")
    ax.axhline(redflag, color=style.NEG, lw=1.3, ls="--")
    ax.text(roll.index[len(roll) // 30], redflag + 0.8,
            style.m("500%/yr — desk \"high turnover\" red flag"),
            color=style.NEG, fontsize=9.5, va="bottom")
    ax.set_ylabel(style.m("Turnover (×/yr)"))
    ax.set_ylim(0, max(roll.max() * 1.10, two_way * 1.15))
    ax.legend(loc="upper right", fontsize=9.5)
    ax.tick_params(labelbottom=False)

    # --- panel 2: per-rebalance traded fraction ----------------------------
    ax2 = fig.add_subplot(gs[1], sharex=ax)
    ax2.bar(traded.index, traded.values * 100.0, width=4.5,
            color=style.ACCENT_LIGHT, edgecolor="none")
    ax2.set_ylabel(style.m("Per-rebalance\nΣ|Δw| (% of gross)"))

    # --- metrics box (right margin) ----------------------------------------
    per_rebal_pct = two_way / (d["n_rebalances"] / 6.31) * 100.0  # mean % NAV traded/rebal
    box = style.m("\n".join([
        "TURNOVER",
        "",
        f"Hold ≈ {hold:.0f} days",
        "(avg position life)",
        "",
        f"One-way   {one_way:.0f}×/yr",
        f"Two-way   {two_way:.0f}×/yr",
        f"{d['n_rebalances']} rebalances",
        "",
        f"≈{per_rebal_pct:.0f}% of NAV",
        "traded each rebalance",
    ]))
    fig.text(0.845, 0.94, box, ha="left", va="top", fontsize=10.5, color=style.INK,
             bbox=dict(boxstyle="round,pad=0.5", facecolor=style.PANEL,
                       edgecolor=style.GRID))

    path = style.save(fig, "f25_turnover")
    print("saved:", path)


if __name__ == "__main__":
    main()
