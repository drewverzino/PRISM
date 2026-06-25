"""F3 — Signal construction: the three books and their features.

Source: wiki/architecture/signal_books.md (v4 architecture, Session 14+).
Three columns (TF / CT / FC), features listed with asset scope, headers with
IC horizon + estimation window + activation rules. Footer carries the
normalization pipeline and orthogonality gate.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import style

BOOKS = [
    {
        "name": "TF — Trend Following",
        "meta": "IC horizon 5d · window 63d · long-side 2× prior",
        "features": [
            ("tsmom 7d / 21d / 63d", "all"),
            ("OI momentum (14d)", "all"),
            ("XSMOM 21d (cross-sect.)", "all"),
            ("BTC lead-lag", "alts"),
            ("breadth × trend sign", "all"),
            ("vol dispersion × trend", "all"),
            ("GEX (options dealers)", "BTC/ETH"),
            ("call/put volume ratio", "BTC/ETH"),
        ],
        "note": "10 designed, 1 removed by\northogonality gate",
    },
    {
        "name": "CT — Contrarian",
        "meta": "IC horizon 21d · window 84d · fires only at ≥2/10 active",
        "features": [
            ("MVRV z (frac-diff 504d)", "BTC/ETH"),
            ("extreme funding (14d)", "all"),
            ("DVOL fear (high IV)", "BTC/ETH"),
            ("liquidation cascade (7d)", "all"),
            ("OI percentile (90d)", "all"),
            ("Fear & Greed extreme", "all"),
            ("recession prob momentum", "all"),
            ("long/short ratio extreme", "all"),
            ("25d IV skew · P/C OI", "BTC/ETH"),
        ],
        "note": "multi-confirmation rule:\nno single-signal trades",
    },
    {
        "name": "FC — Funding Carry",
        "meta": "IC horizon 7d · window 70d · symmetric priors",
        "features": [
            ("funding carry (14d avg)", "all"),
            ("funding persistence", "all"),
            ("OI-carry pressure", "all"),
            ("relative funding (xs)", "all"),
            ("funding momentum (4wk)", "all"),
            ("CME basis", "BTC"),
            ("funding stability", "all"),
            ("variance risk premium", "BTC/ETH"),
            ("IV term structure", "BTC/ETH"),
        ],
        "note": "new in v4 — no v3 predecessor;\n1 removed (r = -0.95 w/ carry)",
    },
]


def main() -> None:
    style.apply_style()
    fig, ax = plt.subplots(figsize=style.FIGSIZE_FULL)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")

    col_w, gap, x0 = 30.0, 2.6, 1.6
    top, box_h = 51.0, 44.0

    for i, b in enumerate(BOOKS):
        x = x0 + i * (col_w + gap)
        ax.add_patch(FancyBboxPatch(
            (x, top - box_h), col_w, box_h,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor="white", edgecolor=style.ACCENT, linewidth=1.6))
        # header band
        ax.add_patch(FancyBboxPatch(
            (x, top - 6.4), col_w, 6.4,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=style.ACCENT, edgecolor=style.ACCENT, linewidth=1.6))
        ax.text(x + col_w / 2, top - 2.4, b["name"], ha="center", va="center",
                fontsize=12.5, fontweight="bold", color="white")
        ax.text(x + col_w / 2, top - 5.1, b["meta"], ha="center", va="center",
                fontsize=8.2, color="white")
        # features
        y = top - 9.4
        for feat, scope in b["features"]:
            ax.text(x + 1.4, y, feat, ha="left", va="center",
                    fontsize=9.6, color=style.INK)
            ax.text(x + col_w - 1.4, y, scope, ha="right", va="center",
                    fontsize=8.4, color=style.MUTED, style="italic")
            y -= 2.9
        # note
        ax.text(x + col_w / 2, top - box_h + 3.4, b["note"], ha="center",
                va="center", fontsize=8.6, color=style.ACCENT, style="italic")

    # footer: shared construction rules
    footer = ("every feature:  z-score over rolling window  ->  tanh(z/2)  ->  [-1, +1]      |      "
              "orthogonality gate: reject if |rolling 63d IC corr| > 0.70 with any existing feature      |      "
              "validity: NaN rate < 50%, non-constant")
    ax.text(50, 2.6, footer, ha="center", va="center", fontsize=9.4,
            color=style.MUTED,
            bbox=dict(boxstyle="round,pad=0.55", facecolor=style.PANEL,
                      edgecolor=style.GRID))

    style.assertion_title(
        fig,
        "28 features across three books — every one normalized, gated, and scoped",
        "Feature set per wiki/architecture/signal_books.md (S14+ v4 architecture) · "
        "asset scope respects data quality (options/on-chain features BTC/ETH only)",
    )
    fig.subplots_adjust(top=0.995, bottom=0.005, left=0.0, right=1.0)
    path = style.save(fig, "f03_book_tables")
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
