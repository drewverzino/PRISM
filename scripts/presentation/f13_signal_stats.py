"""F13 — Signal quality statistics: Tier-1 IC vs documented, IC decay, rolling IC.

Reads: stats_suite.json (RE-RUN 2026-06) + documented Tier-1 values embedded there.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

import dataload
import style

BOOK_COLORS = {"tf": style.ACCENT, "ct": style.AMBER, "fc": style.POS}
BOOK_LABEL = {"tf": "TF (14d)", "ct": "CT (21d)", "fc": "FC (7d)"}


def main() -> None:
    style.apply_style()
    suite = dataload.load("stats_suite")
    tier1 = suite["tier1_ts_ic"]
    xs = suite["cross_sectional_ic"]
    roll = suite["rolling_ic_63d"]

    fig = plt.figure(figsize=style.FIGSIZE_FULL)
    gs = fig.add_gridspec(1, 3, top=0.88, bottom=0.14, left=0.06, right=0.97,
                          wspace=0.32)

    # --- (a) Tier-1 TS IC: reconstruction vs documented ----------------------
    ax = fig.add_subplot(gs[0])
    books = ["tf", "ct", "fc"]
    x = np.arange(3)
    recon = [tier1[b]["mean_ts_ic"] for b in books]
    ax.bar(x, recon, 0.55, color=[BOOK_COLORS[b] for b in books])
    for xi, v, b in zip(x, recon, books):
        ax.text(xi, v + 0.002, f"{v:+.3f}\nt = {tier1[b]['t_stat_cross_asset']:.1f}",
                ha="center", fontsize=11, fontweight="bold", color=style.INK)
    ax.set_xticks(x)
    ax.set_xticklabels([BOOK_LABEL[b] for b in books])
    ax.axhline(0, color=style.INK, lw=0.8)
    ax.set_ylabel("Time-series Spearman IC (per-asset avg, n=18)")
    ax.set_ylim(0, max(recon) * 1.32)
    ax.set_title("Each book predicts its own horizon", loc="left",
                 fontsize=11.5, color=style.MUTED)

    # --- (b) cross-sectional IC decay ----------------------------------------
    ax2 = fig.add_subplot(gs[1])
    horizons = [1, 5, 7, 14, 21, 28]
    for b in books:
        ys = [xs[b].get(f"h{h}", {}).get("mean_ic", np.nan) for h in horizons]
        ax2.plot(horizons, ys, "-o", color=BOOK_COLORS[b], lw=1.8, markersize=6,
                 label=BOOK_LABEL[b])
    ax2.axhline(0, color=style.INK, lw=0.8)
    ax2.set_xlabel("Forward-return horizon (days)")
    ax2.set_ylabel("Cross-sectional IC (daily mean)")
    ax2.set_xticks(horizons)
    ax2.legend(fontsize=9)
    ax2.set_title("XS IC decay: CT/FC rank assets;\nTF is a time-series engine",
                  loc="left", fontsize=11.5, color=style.MUTED)

    # --- (c) rolling 63d IC ----------------------------------------------------
    ax3 = fig.add_subplot(gs[2])
    for b in books:
        s = dataload.to_series(roll[b])
        ax3.plot(s.index, s.values, color=BOOK_COLORS[b], lw=1.3, label=BOOK_LABEL[b])
    ax3.axhline(0, color=style.INK, lw=0.8)
    ax3.set_ylabel("63d rolling XS IC")
    ax3.legend(fontsize=9, loc="lower left", frameon=True, framealpha=0.6,
                edgecolor=style.GRID, fancybox=False)
    for label in ax3.get_xticklabels():
        label.set_rotation(20)
    ax3.set_title("IC is unstable — which is why\nrouting must be causal",
                  loc="left", fontsize=11.5, color=style.MUTED)

    ct7 = xs["ct"].get("h21", {})
    fc7 = xs["fc"].get("h7", {})
    style.assertion_title(
        fig,
        "The signal is real, small, and honestly measured — IC ≈ 0.02–0.08 with t-stats to match",
        "Re-collected data 2026-06, 18 assets, ~2,100 daily obs · Newey-West t-stats "
        f"(XS, primary horizons): CT {ct7.get('t_stat_nw', float('nan')):+.1f}, FC {fc7.get('t_stat_nw', float('nan')):+.1f} · "
        "documented Tier-1 values from autoresearch/v5_baselines.md · alpha at this IC "
        "comes from breadth and routing, not from any single oracle signal",
    )
    path = style.save(fig, "f13_signal_stats")
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
