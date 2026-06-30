"""ML coda figure (2-panel) — blend wealth curve (vs BTC, SPY) + net OOS Sharpe by regime.

LEFT: growth of $1 (log) for the regime-routed PRISM blend (net of cost, idle-cash yield
included) vs BTC and SPY buy-and-hold, all normalized at the OOS start — the slide-9
equity-curve style. Single OOS path.
RIGHT: the by-regime Sharpe bars (books all-weather, sleeve fair-weather, blend fixes the
bear drag) — where the ML lifts the books' risk-adjusted return.

Sources: ml_blend_wealth.json (blend NAV w/ idle cash, reproduces E11; BTC aligned to the
same dates) + benchmarks.json (spy_nav) + ml_regime_blend.json (bars).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import dataload
import style


def main() -> None:
    style.apply_style()
    w = dataload.load("ml_blend_wealth")
    bench = dataload.load("benchmarks")
    isb = dataload.load("is_backtest")
    d = dataload.load("ml_regime_blend")
    s = d["series"]

    dates = pd.to_datetime(w["dates"])
    blend = np.asarray(w["nav"]["blend"], dtype=float)   # net of cost + idle cash; starts at 1.0
    books = np.asarray(w["nav"]["books"], dtype=float)    # books only, net + idle cash; starts at 1.0
    btc = np.asarray(w["nav"]["btc"], dtype=float)        # BTC buy & hold; starts at 1.0
    # SPY: business-day series -> reindex to the blend's daily grid, ffill, renormalize to 1.0
    spy = dataload.to_series(bench["spy_nav"]); spy.index = pd.to_datetime(spy.index)
    spy = spy.reindex(dates, method="ffill")
    spy = (spy / spy.dropna().iloc[0]).to_numpy()
    # dominant-regime ribbon (same source as slide 9) sliced to the blend window
    regime = dataload.to_series(isb["dominant_regime"]); regime.index = pd.to_datetime(regime.index)
    regime = regime.reindex(dates).ffill()

    fig = plt.figure(figsize=(14.0, 3.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.2,
                          left=0.06, right=0.985, top=0.9, bottom=0.13)

    # --- LEFT: wealth curve (PRISM blend & books vs BTC vs SPY) -----------
    axw = fig.add_subplot(gs[0])
    for start, end, name in dataload.regime_spans(regime):
        axw.axvspan(start, end, color=style.REGIME_COLORS[name], alpha=0.55, lw=0, zorder=0)
    axw.plot(dates, btc, color=style.BTC, lw=1.3, alpha=0.85, label="BTC buy & hold", zorder=2)
    axw.plot(dates, spy, color=style.SPY, lw=1.3, alpha=0.9, label="SPY buy & hold", zorder=3)
    axw.plot(dates, books, color=style.ACCENT_LIGHT, lw=1.8, label="PRISM books (net + idle cash)", zorder=4)
    axw.plot(dates, blend, color=style.ACCENT, lw=2.4, label="PRISM blend (net + idle cash)", zorder=5)
    axw.set_yscale("log")
    axw.set_ylabel("Growth of $1 (log)")
    axw.legend(loc="upper left", frameon=False, fontsize=8.8)
    axw.grid(True, which="major", color=style.GRID, lw=0.6, zorder=1)
    for sp in ("top", "right"):
        axw.spines[sp].set_visible(False)
    for nav, col in ((blend, style.ACCENT), (books, style.ACCENT_LIGHT), (spy, style.SPY), (btc, style.BTC)):
        axw.annotate(f"{nav[-1]:.2f}×", (dates[-1], nav[-1]), color=col, fontsize=9,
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
    axb.set_title("Risk-adjusted: excess Sharpe by regime", fontsize=10, color=style.MUTED, loc="left", pad=6)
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
    print(f"final growth of $1: blend {blend[-1]:.2f}x, books {books[-1]:.2f}x, "
          f"BTC {btc[-1]:.2f}x, SPY {spy[-1]:.2f}x")


if __name__ == "__main__":
    main()
