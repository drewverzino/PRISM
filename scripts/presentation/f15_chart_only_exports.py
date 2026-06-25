"""Chart-only exports for the HTML/PDF deck.

The PDF deck renders tables natively in HTML; these strip the table halves
out of F4 and F14, leaving pure charts:
  f04_bars.png       — leak before/after Sharpe bars
  f14_quintiles.png  — net-forecast quintile monotonicity bars
"""

from __future__ import annotations

import matplotlib.pyplot as plt

import dataload
import style


def leak_bars() -> None:
    abl = dataload.load("leak_ablation")
    s_leaked = abl["leaked"]["sharpe_weekly_ann"]
    s_causal = abl["causal"]["sharpe_weekly_ann"]
    haircut = s_causal / s_leaked - 1.0

    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    bars = ax.bar(["With leak\n(static full-period IC)", "Causal\n(expanding-window IC)"],
                  [s_leaked, s_causal], color=[style.NEG, style.ACCENT], width=0.55)
    for b, v in zip(bars, [s_leaked, s_causal]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}",
                ha="center", fontsize=17, fontweight="bold", color=style.INK)
    ax.annotate(style.m(f"{haircut:.0%} haircut"),
                xy=(0.5, (s_leaked + s_causal) / 2),
                xytext=(0.5, s_leaked * 0.93),
                ha="center", fontsize=14, fontweight="bold", color=style.NEG)
    ax.set_ylabel("IS Sharpe (annualized, weekly)")
    ax.set_ylim(0, s_leaked * 1.16)
    fig.subplots_adjust(top=0.97, bottom=0.13, left=0.14, right=0.96)
    print("saved:", style.save(fig, "f04_bars"))


def quintile_bars() -> None:
    mono = dataload.load("stats_suite")["monotonicity"]
    qs = ["Q1", "Q2", "Q3", "Q4", "Q5"]
    # median (robust to crypto's fat right tail) — the arithmetic per-quintile MEAN is
    # outlier-distorted; the median is the honest "typical forward return by forecast rank"
    vals = [mono["median_fwd7_by_quintile"][q] * 100 for q in qs]
    colors = [style.ACCENT_LIGHT] * 5
    # red only when the short-leg bucket is actually negative; gray otherwise
    colors[0] = style.NEG if vals[0] < 0 else style.SPY
    colors[-1] = style.POS

    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    bars = ax.bar(qs, vals, color=colors, width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:+.2f}%",
                ha="center", fontsize=12.5, fontweight="bold", color=style.INK)
    ax.axhline(0, color=style.INK, lw=0.8)
    ax.set_xlabel("Net-forecast quintile (per-date, 18 assets)")
    ax.set_ylabel("Median forward 7d return (%)")
    ax.set_ylim(0, max(vals) * 1.14)
    fig.subplots_adjust(top=0.97, bottom=0.13, left=0.13, right=0.96)
    print("saved:", style.save(fig, "f14_quintiles"))


if __name__ == "__main__":
    style.apply_style()
    leak_bars()
    style.apply_style()
    quintile_bars()
