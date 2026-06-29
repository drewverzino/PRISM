"""ML coda figure (2-panel) — risk-matched blend wealth curve + net OOS Sharpe by regime.

LEFT: growth of $1 (log) for the regime-routed blend vs the books-only strategy, with
both return streams scaled to a common 15% annualized volatility (the strategy's vol
target). This is the honest equal-risk comparison: the blend's edge is LOWER volatility
(diversification, rho=0.02), so on raw NAV it ends slightly below the books; at matched
risk its higher Sharpe compounds ahead. Single OOS path.
RIGHT: the by-regime Sharpe bars (books all-weather, sleeve fair-weather, blend fixes
the bear drag).

Source of truth = ml_blend_wealth.json (raw daily NAV, reproduces E11). The risk-matching
transform is applied here and documented; bars read ml_regime_blend.json.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import dataload
import style

ANN = np.sqrt(252)      # annualization for realized daily vol
TARGET_VOL = 0.15       # strategy vol target


def risk_matched(nav_list: list[float]) -> tuple[np.ndarray, float, float]:
    """Scale a NAV's daily net returns to TARGET_VOL annualized, recompound.

    Returns (risk-matched NAV aligned to the original length, scale factor, realized
    annualized vol of the raw series). Illustrative: net returns are leverage-scaled by
    a constant; cost is not re-accounted at the new leverage.
    """
    nav = np.asarray(nav_list, dtype=float)
    r = nav[1:] / nav[:-1] - 1.0
    real_vol = r.std() * ANN
    scale = TARGET_VOL / real_vol
    rm = np.concatenate([[1.0], np.cumprod(1.0 + r * scale)])
    return rm, scale, real_vol


def main() -> None:
    style.apply_style()
    w = dataload.load("ml_blend_wealth")
    d = dataload.load("ml_regime_blend")
    s = d["series"]

    dates = pd.to_datetime(w["dates"])
    blend_rm, sb, vb = risk_matched(w["nav"]["blend"])
    books_rm, sk, vk = risk_matched(w["nav"]["books"])

    fig = plt.figure(figsize=(14.0, 3.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.2,
                          left=0.06, right=0.985, top=0.9, bottom=0.13)

    # --- LEFT: risk-matched wealth curve -----------------------------------
    axw = fig.add_subplot(gs[0])
    axw.plot(dates, books_rm, color=style.MUTED, lw=1.8, label="Books only", zorder=3)
    axw.plot(dates, blend_rm, color=style.ACCENT, lw=2.4, label="Regime-routed blend", zorder=4)
    axw.set_yscale("log")
    axw.set_ylabel("Growth of $1 (log)")
    axw.set_title("Both scaled to 15% annualized volatility (equal risk)",
                  fontsize=10, color=style.MUTED, loc="left", pad=6)
    axw.legend(loc="upper left", frameon=False, fontsize=10)
    axw.grid(True, which="major", color=style.GRID, lw=0.6, zorder=0)
    for sp in ("top", "right"):
        axw.spines[sp].set_visible(False)
    for nav, col in ((blend_rm, style.ACCENT), (books_rm, style.MUTED)):
        axw.annotate(f"{nav[-1]:.2f}×", (dates[-1], nav[-1]), color=col, fontsize=10,
                     fontweight="bold", ha="left", va="center", xytext=(4, 0),
                     textcoords="offset points", annotation_clip=False)

    # --- RIGHT: by-regime Sharpe bars --------------------------------------
    axb = fig.add_subplot(gs[1])
    groups = ["Overall", "BTC\nup-trend", "BTC\ndown-trend"]
    keys = ["overall", "btc_up", "btc_down"]
    bars = [("Books", s["books"], style.MUTED),
            ("ML sleeve", s["ml_sleeve"], style.BTC),
            ("Regime blend", s["regime_blend"], style.ACCENT)]
    x = np.arange(len(groups)); bw = 0.26
    for i, (label, series, color) in enumerate(bars):
        axb.bar(x + (i - 1) * bw, [series[k] for k in keys], bw, label=label, color=color, zorder=3)
    axb.axhline(0.0, color=style.MUTED, lw=1.0, zorder=2)
    axb.set_xticks(x); axb.set_xticklabels(groups, fontsize=9)
    axb.set_ylabel("Net OOS Sharpe (ann.)")
    axb.set_title("Risk-adjusted: Sharpe by BTC regime", fontsize=10, color=style.MUTED, loc="left", pad=6)
    axb.legend(loc="upper right", frameon=False, fontsize=8.5)
    axb.grid(axis="y", color=style.GRID, lw=0.6, zorder=0)
    for sp in ("top", "right"):
        axb.spines[sp].set_visible(False)
    for i, (_, series, _) in enumerate(bars):
        for j, k in enumerate(keys):
            v = series[k]
            axb.annotate(f"{v:.2f}", (x[j] + (i - 1) * bw, v), ha="center",
                         va="bottom" if v >= 0 else "top", fontsize=7,
                         color=style.INK, xytext=(0, 2 if v >= 0 else -2), textcoords="offset points")

    style.save(fig, "f_ml_blend_wealth")
    print(f"books realvol {vk*100:.1f}% (scale {sk:.2f}x) -> {books_rm[-1]:.2f}x; "
          f"blend realvol {vb*100:.1f}% (scale {sb:.2f}x) -> {blend_rm[-1]:.2f}x")


if __name__ == "__main__":
    main()
