#!/usr/bin/env python
"""Generate the deck focal figure for the crypto PCA factor decomposition (Pass 2).

Two panels: (A) variance explained by each PC (PC1 = the crypto market dominates);
(B) the market factor's share of variance — ~66% of the crypto panel vs ~0.3% of PRISM.
Title-less, deck palette, exact canvas (the slide header supplies the title).
Reads analysis/ic_dispersion/factor_stats.json. Saves docs/presentation/figures/f22_crypto_factor.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STATS = ROOT / "analysis" / "ic_dispersion" / "factor_stats.json"
OUT = ROOT / "docs" / "presentation" / "figures" / "f22_crypto_factor.png"

INK, ACCENT, MUTED, POS, GRID = "#EAEEF4", "#5B9DF0", "#8B94A2", "#46B98A", "#2E343E"
ACCENT_LIGHT, BTC = "#9BC2F7", "#E0A84A"
PAPER = "#121519"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "figure.facecolor": PAPER, "axes.facecolor": PAPER,
                     "xtick.color": INK, "ytick.color": INK})


def main() -> None:
    s = json.loads(STATS.read_text())
    evr = s["pca"]["explained_variance_ratio"]          # [PC1, PC2, PC3]
    pc1 = evr[0] * 100.0
    other = (1.0 - sum(evr)) * 100.0
    mkt_r2 = s["overall_attribution"]["factor_r2"] * 100.0   # PRISM variance from the market factor
    beta = s["overall_attribution"]["betas"]["MKT"]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(12.4, 4.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # ---- Panel A: variance explained by each principal component ----
    labels = ["PC1\n(market)", "PC2", "PC3", "PC4–18\n(other)"]
    vals = [pc1, evr[1] * 100.0, evr[2] * 100.0, other]
    colors = [ACCENT, GRID, GRID, GRID]
    bars = axA.bar(labels, vals, color=colors, edgecolor=PAPER, width=0.7)
    for b, v in zip(bars, vals):
        axA.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center",
                 va="bottom", fontsize=13, fontweight="bold",
                 color=ACCENT if v == pc1 else MUTED)
    axA.set_ylim(0, 78)
    axA.set_ylabel("share of total crypto-panel variance", fontsize=11, color=MUTED)
    axA.set_title("One factor drives crypto", fontsize=14, fontweight="bold", color=INK, pad=10)
    axA.text(0.5, -0.20, "PC1 ≈ the crypto market — all 18 asset loadings positive & near-equal",
             transform=axA.transAxes, ha="center", fontsize=10.5, color=MUTED)
    for sp in ("top", "right"):
        axA.spines[sp].set_visible(False)
    axA.tick_params(length=0)

    # ---- Panel B: market factor's share of variance — crypto vs PRISM ----
    b2 = axB.bar(["crypto\npanel", "PRISM"], [pc1, mkt_r2],
                 color=[BTC, POS], edgecolor=PAPER, width=0.62)
    axB.text(0, pc1 + 1.2, f"{pc1:.0f}%", ha="center", va="bottom", fontsize=14,
             fontweight="bold", color=BTC)
    axB.text(1, mkt_r2 + 1.2, f"{mkt_r2:.1f}%", ha="center", va="bottom", fontsize=14,
             fontweight="bold", color=POS)
    axB.set_ylim(0, 78)
    axB.set_title("…but PRISM stands outside it", fontsize=14, fontweight="bold", color=INK, pad=10)
    axB.set_ylabel("variance explained by the market factor", fontsize=11, color=MUTED)
    axB.text(0.5, -0.20, f"PRISM market β ≈ {beta:+.3f} (n.s.) — 99.7% idiosyncratic",
             transform=axB.transAxes, ha="center", fontsize=10.5, color=MUTED)
    for sp in ("top", "right"):
        axB.spines[sp].set_visible(False)
    axB.tick_params(length=0)

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, bbox_inches="tight", facecolor=PAPER)
    print("written:", OUT)


if __name__ == "__main__":
    main()
