"""F2 — PRISM v4 architecture flow diagram.

Layout: Data layer -> 3 signal books -> causal IC routing + regime-conditional
combiner -> vol-targeted constructor -> risk overlays -> weekly target weights.
Regime layer feeds the combiner from below. Drawn with matplotlib patches.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

import style

W, H = 100.0, 56.0


def box(ax, x, y, w, h, title, lines, face="white", edge=style.ACCENT,
        title_color=None, title_size=11.5, line_size=8.8):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
        facecolor=face, edgecolor=edge, linewidth=1.6))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="center",
            fontsize=title_size, fontweight="bold",
            color=title_color or style.INK)
    for i, ln in enumerate(lines):
        ax.text(x + 1.6, y + h - 5.6 - i * 2.55, ln, ha="left", va="center",
                fontsize=line_size, color=style.INK)


def arrow(ax, x1, y1, x2, y2, color=style.MUTED, lw=1.8, rad=0.0):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16,
        color=color, linewidth=lw, connectionstyle=f"arc3,rad={rad}"))


def main() -> None:
    style.apply_style()
    fig, ax = plt.subplots(figsize=style.FIGSIZE_FULL)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # --- Data layer -------------------------------------------------------
    box(ax, 1.5, 16, 16, 26, "DATA LAYER", [
        "11 sources, 1 SQLite store",
        "spot OHLCV · funding · OI",
        "liquidations · MVRV · DVOL",
        "Fear&Greed · CME basis",
        "VIX · DXY · FRED macro",
        "point-in-time universe",
        "(quarterly snapshots)",
        "lazy FeatureStore",
    ], edge=style.MUTED)

    # --- Books --------------------------------------------------------------
    book_specs = [
        ("TF — Trend Following", "9 features · IC horizon 5d", 36.5),
        ("CT — Contrarian", "10 features · IC horizon 21d", 27.0),
        ("FC — Funding Carry", "9 features · IC horizon 7d", 17.5),
    ]
    for title, sub, y in book_specs:
        box(ax, 22.5, y, 19, 7.5, title, [sub], edge=style.ACCENT)
    ax.text(32, 46, "signals normalize to [-1, +1]\nz-score -> tanh(z/2)  ·  orthogonality gate |rho| < 0.70",
            ha="center", fontsize=8.5, color=style.MUTED)

    # --- Combiner --------------------------------------------------------
    box(ax, 47, 17.5, 20, 26.5, "FORECAST COMBINATION", [
        "causal IC routing:",
        "expanding-window book IC,",
        "monthly refit — no lookahead",
        "",
        "regime-conditional weights",
        "(fixed templates, never fit)",
        "",
        "conviction scaling",
        "|forecast|^0.5 × vol-stability",
    ])

    # --- Regime layer (feeds combiner from below) -------------------------
    box(ax, 40, 1.5, 27, 11.5, "REGIME LAYER", [
        "rule gate (ADX + vol ratio + breadth)",
        "+ 3-state HMM posterior (rolling refit)",
        "+ BOCPD changepoint alarm",
    ], edge=style.REGIME_EDGE["choppy"])

    # --- Constructor -------------------------------------------------------
    box(ax, 72.5, 17.5, 19, 26.5, "PORTFOLIO\nCONSTRUCTION", [
        "",
        "vol targeting (Parkinson",
        "OHLC vol, 21d)",
        "Ledoit–Wolf correlation",
        "Kelly-tempered sizing",
        "caps: 30%/asset, 2× gross",
        "$50 granularity floor",
    ])

    # --- Risk overlays ------------------------------------------------------
    box(ax, 72.5, 2, 19, 10.5, "RISK OVERLAYS", [
        "CUSUM rebalance gating",
        "drawdown scaling · kill switches",
    ], edge=style.NEG)

    # --- Output -------------------------------------------------------------
    box(ax, 94, 24, 5.2, 13, "", [], edge=style.POS, face="#ECFDF5")
    ax.text(96.6, 30.5, "weekly\ntarget\nweights", ha="center", va="center",
            fontsize=9, fontweight="bold", color=style.POS)

    # --- Arrows ---------------------------------------------------------------
    for y in (40.2, 30.7, 21.2):
        arrow(ax, 17.8, 29 if False else y, 22.2, y)  # data -> each book
    for y in (40.2, 30.7, 21.2):
        arrow(ax, 41.8, y, 46.7, y)                   # books -> combiner
    arrow(ax, 53.5, 12.8, 55.5, 17.1)                 # regime -> combiner
    arrow(ax, 9.5, 15.3, 39.7, 6.5, rad=-0.25)          # data -> regime
    arrow(ax, 67.3, 30.7, 72.1, 30.7)                 # combiner -> constructor
    arrow(ax, 82, 12.8, 82, 17.1)                     # risk -> constructor
    arrow(ax, 91.8, 30.7, 93.7, 30.7)                 # constructor -> output

    style.assertion_title(
        fig,
        "Three books, one capital pool — authority routed by regime and realized IC",
        "All components causal at every time t · weekly rebalance on a daily clock · "
        "18-asset universe (per-asset IC screened)",
    )
    fig.subplots_adjust(top=0.995, bottom=0.005, left=0.0, right=1.0)
    path = style.save(fig, "f02_architecture")
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
