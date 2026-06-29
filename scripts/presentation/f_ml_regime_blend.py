"""ML coda figure — net OOS Sharpe by BTC regime: books vs ML sleeve vs regime-routed blend.

Shows the books are all-weather (positive in both BTC-up and BTC-down), the ML sleeve is
fair-weather (negative in BTC-down), and a regime-routed books+ML blend is positive in both.
Reads ml_regime_blend.json (committed E2/E11 numbers). Formal, no zingers.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

import dataload
import style


def main() -> None:
    style.apply_style()
    d = dataload.load("ml_regime_blend")
    s = d["series"]

    groups = ["Overall", "BTC up-trend", "BTC down-trend"]
    keys = ["overall", "btc_up", "btc_down"]
    bars = [
        ("Books", s["books"], style.MUTED),
        ("ML sleeve", s["ml_sleeve"], style.BTC),
        ("Regime-routed blend", s["regime_blend"], style.ACCENT),
    ]
    x = np.arange(len(groups))
    w = 0.26

    fig, ax = plt.subplots(figsize=style.FIGSIZE_FULL)
    for i, (label, series, color) in enumerate(bars):
        vals = [series[k] for k in keys]
        ax.bar(x + (i - 1) * w, vals, w, label=label, color=color, zorder=3)
    ax.axhline(0.0, color=style.MUTED, lw=1.0, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("Net OOS Sharpe (annualised)")
    ax.legend(loc="upper right", frameon=False)
    ax.grid(axis="y", color=style.GRID, lw=0.6, zorder=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    # value labels (rounded — avoid float artifacts)
    for i, (_, series, _) in enumerate(bars):
        for j, k in enumerate(keys):
            v = series[k]
            ax.annotate(f"{v:.2f}", (x[j] + (i - 1) * w, v),
                        ha="center", va="bottom" if v >= 0 else "top",
                        fontsize=8, color=style.INK,
                        xytext=(0, 2 if v >= 0 else -2), textcoords="offset points")
    fig.tight_layout()
    style.save(fig, "f_ml_regime_blend")


if __name__ == "__main__":
    main()
