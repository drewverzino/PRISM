"""F9 — Strategy character: Jensen alpha, beta, capture per walk-forward fold.

Reads: wfcv_18asset.json — the 18-asset reconstruction walk-forward, 5 folds
(2022, 2023, 2024, 2025, 2026 YTD). Per-fold CAPM active metrics come from
`btc_active_metrics` / `spy_active_metrics` (the pipeline's WFCV output).

This is the RECONSTRUCTION basis (re-collected public data through 2026-05-31),
matching slides 13-strip / 15 / 16. The 2026 fold is a PARTIAL year (24 weekly
obs); its beta estimates are short-sample and flagged on the slide.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

import dataload
import style


def main() -> None:
    style.apply_style()
    wf = dataload.load("wfcv_18asset")
    folds = wf["folds"]
    years = [f["test"][0][:4] for f in folds]
    # mark the partial year
    xlabels = [y if y != "2026" else "2026*" for y in years]

    bm = [f["btc_active_metrics"] for f in folds]
    sm = [f["spy_active_metrics"] for f in folds]

    fig = plt.figure(figsize=style.FIGSIZE_WIDE)
    gs = fig.add_gridspec(1, 3, top=0.86, bottom=0.15, left=0.06, right=0.97,
                          wspace=0.35)
    x = np.arange(len(folds))
    w = 0.36

    # --- Jensen alpha (% annualized) --------------------------------------
    # Strategy's own alpha: blue vs BTC, gray vs SPY. BTC orange stays reserved
    # for BTC-the-series elsewhere — same orange here would flip its meaning.
    ax = fig.add_subplot(gs[0])
    a_btc = [m["Jensen Alpha vs BTC (ann)"] * 100 for m in bm]
    a_spy = [m["Jensen Alpha vs SPY (ann)"] * 100 for m in sm]
    ax.bar(x - w / 2, a_btc, w, color=style.ACCENT, label="Vs BTC")
    ax.bar(x + w / 2, a_spy, w, color=style.SPY, label="Vs SPY")
    for xi, v in zip(x - w / 2, a_btc):
        ax.text(xi, v + (1.2 if v >= 0 else -2.8), f"{v:+.0f}%", ha="center",
                fontsize=10, fontweight="bold", color=style.INK)
    ax.axhline(0, color=style.INK, lw=0.8)
    allv = a_btc + a_spy
    ax.set_ylim(min(0, min(allv)) * 1.28, max(allv) * 1.18)
    ax.set_xticks(x); ax.set_xticklabels(xlabels)
    ax.set_ylabel("Jensen alpha (% ann.)")
    ax.set_title("Positive alpha in the full-year folds;\ntrails in the 2025 bull",
                 loc="left", fontsize=11.5, color=style.MUTED)
    ax.legend(fontsize=10)

    # --- beta -------------------------------------------------------------
    ax2 = fig.add_subplot(gs[1])
    b_btc = [m["Beta to BTC"] for m in bm]
    b_spy = [m["Beta to SPY"] for m in sm]
    ax2.bar(x - w / 2, b_btc, w, color=style.ACCENT, label="Vs BTC")
    ax2.bar(x + w / 2, b_spy, w, color=style.SPY, label="Vs SPY")
    ax2.axhline(0, color=style.INK, lw=0.8)
    ax2.set_ylim(-0.6, 0.7)
    ax2.axhspan(-0.2, 0.2, color=style.POS, alpha=0.10)
    ax2.text(0.0, 0.24, "±0.2 band", fontsize=9, color=style.POS, ha="center")
    # flag the one bar outside the band — the 24-week 2026 partial vs SPY
    i26 = years.index("2026")
    ax2.annotate("24-wk\npartial", xy=(i26 + w / 2, b_spy[i26]),
                 xytext=(i26 + w / 2, b_spy[i26] + 0.14), ha="center",
                 fontsize=8.5, color=style.MUTED,
                 arrowprops=dict(arrowstyle="-", color=style.MUTED, lw=0.8))
    ax2.set_xticks(x); ax2.set_xticklabels(xlabels)
    ax2.set_ylabel("Beta")
    ax2.set_title("BTC beta near-zero every fold;\nSPY tight but for the 2026 partial",
                  loc="left", fontsize=11.5, color=style.MUTED)
    ax2.legend(fontsize=10, loc="lower left")

    # --- capture ratios vs BTC --------------------------------------------
    ax3 = fig.add_subplot(gs[2])
    up = [m["Up Capture vs BTC"] * 100 for m in bm]
    down = [m["Down Capture vs BTC"] * 100 for m in bm]
    ax3.bar(x - w / 2, up, w, color=style.POS, label="Up capture")
    ax3.bar(x + w / 2, down, w, color=style.NEG, label="Down capture")
    ax3.axhline(0, color=style.INK, lw=0.8)
    ax3.set_ylim(-40, 22)
    ax3.set_xticks(x); ax3.set_xticklabels(xlabels)
    ax3.set_ylabel("Capture vs BTC (%)  [BTC = 100]")
    ax3.set_title("Up-capture small (≤ 11%),\ndown-capture negative every fold",
                  loc="left", fontsize=11.5, color=style.MUTED)
    ax3.legend(fontsize=10, loc="lower left")

    style.assertion_title(
        fig,
        "A diversifier, not a beta ride — alpha with near-zero crypto beta",
        "Walk-forward OOS folds, 18-asset reconstruction (re-collected data "
        "through 2026-05-31) · CAPM regression on weekly returns · *2026 is a "
        "partial year (24 weekly obs); short-sample betas are noisy",
    )
    path = style.save(fig, "f09_alpha_character")
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
