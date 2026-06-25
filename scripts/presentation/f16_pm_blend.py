"""F16 — PM allocation view: sleeve blends + tail behavior.

Reads: pm_analysis.json. Three panels:
  (a) blend Sharpe vs PRISM sleeve weight, for a 60/40 book and a BTC book
  (b) blend max drawdown vs sleeve weight
  (c) PRISM in BTC's six worst weeks (grouped bars)
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

import dataload
import style


def main() -> None:
    style.apply_style()
    pm = dataload.load("pm_analysis")
    ws = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    keys = [f"{w:.2f}" for w in ws]
    b64 = pm["blends"]["sixty_forty"]
    bbt = pm["blends"]["btc"]

    fig = plt.figure(figsize=style.FIGSIZE_WIDE)
    gs = fig.add_gridspec(1, 3, top=0.86, bottom=0.16, left=0.06, right=0.98,
                          wspace=0.33)

    # --- (a) Sharpe lift ---------------------------------------------------
    ax = fig.add_subplot(gs[0])
    s64 = [b64[k]["sharpe"] for k in keys]
    sbt = [bbt[k]["sharpe"] for k in keys]
    pct = [w * 100 for w in ws]
    ax.plot(pct, s64, "-o", color=style.ACCENT, lw=2.2, markersize=6,
            label="Into a 60/40 book")
    ax.plot(pct, sbt, "-o", color=style.BTC, lw=2.2, markersize=6,
            label="Into a 100% BTC book")
    for x, y, dx, dy in [(0, s64[0], 4, -16), (10, s64[2], -18, 8), (20, s64[4], -8, 12),
                         (30, s64[6], -4, 10)]:
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(dx, dy),
                    ha="center", fontsize=10.5, fontweight="bold", color=style.ACCENT)
    for x, y, dx, dy in [(0, sbt[0], -2, 10), (20, sbt[4], 10, -18), (30, sbt[6], -4, 10)]:
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(dx, dy),
                    ha="center", fontsize=10.5, fontweight="bold", color=style.BTC)
    ax.set_xlim(-2.5, 32)
    ax.set_xlabel("PRISM sleeve (% of book, weekly rebalanced)")
    ax.set_ylabel("Blend Sharpe (ann.)")
    ax.legend(fontsize=9.5, loc="upper left")
    ax.set_title("Sharpe rises monotonically", loc="left", fontsize=11.5,
                 color=style.MUTED)

    # --- (b) drawdown ----------------------------------------------------------
    ax2 = fig.add_subplot(gs[1])
    d64 = [b64[k]["max_dd"] * 100 for k in keys]
    dbt = [bbt[k]["max_dd"] * 100 for k in keys]
    ax2.plot(pct, d64, "-o", color=style.ACCENT, lw=2.2, markersize=6)
    ax2.plot(pct, dbt, "-o", color=style.BTC, lw=2.2, markersize=6)
    ax2.annotate(style.m(f"{d64[0]:.0f}%"), (0, d64[0]), textcoords="offset points",
                 xytext=(8, -12), fontsize=10.5, fontweight="bold", color=style.ACCENT)
    ax2.annotate(style.m(f"{d64[4]:.0f}%"), (20, d64[4]), textcoords="offset points",
                 xytext=(0, 10), ha="center", fontsize=10.5, fontweight="bold", color=style.ACCENT)
    ax2.annotate(style.m(f"{d64[6]:.0f}%"), (30, d64[6]), textcoords="offset points",
                 xytext=(-4, 10), ha="center", fontsize=10.5, fontweight="bold", color=style.ACCENT)
    ax2.annotate(style.m(f"{dbt[0]:.0f}%"), (0, dbt[0]), textcoords="offset points",
                 xytext=(16, 10), fontsize=10.5, fontweight="bold", color=style.BTC)
    ax2.annotate(style.m(f"{dbt[4]:.0f}%"), (20, dbt[4]), textcoords="offset points",
                 xytext=(0, 10), ha="center", fontsize=10.5, fontweight="bold", color=style.BTC)
    ax2.annotate(style.m(f"{dbt[6]:.0f}%"), (30, dbt[6]), textcoords="offset points",
                 xytext=(-4, 10), ha="center", fontsize=10.5, fontweight="bold", color=style.BTC)
    ax2.set_xlabel("PRISM sleeve (% of book)")
    ax2.set_ylabel("Blend max drawdown (%)")
    ax2.set_title("Drawdown shrinks at the same time", loc="left", fontsize=11.5,
                  color=style.MUTED)

    # --- (c) tail behavior -------------------------------------------------------
    ax3 = fig.add_subplot(gs[2])
    tail = pm["tail"]["btc_worst6"]
    x = np.arange(len(tail))
    wbar = 0.38
    ax3.bar(x - wbar / 2, [r["btc"] * 100 for r in tail], wbar, color=style.BTC,
            label="BTC")
    ax3.bar(x + wbar / 2, [r["prism"] * 100 for r in tail], wbar, color=style.ACCENT,
            label="PRISM")
    ax3.axhline(0, color=style.INK, lw=0.8)
    ax3.set_xticks(x)
    from datetime import date
    ax3.set_xticklabels([date.fromisoformat(r["week"]).strftime("%b %d\n'%y") for r in tail],
                        fontsize=9)
    ax3.set_ylabel("Weekly return (%)")
    pvals = [r["prism"] * 100 for r in tail]
    med_p = float(np.median(pvals))
    worst_p = float(min(pvals))
    ax3.set_title(style.m(f"PRISM in BTC's worst weeks:\nmedian {med_p:+.1f}%, worst {worst_p:+.1f}%"),
                  loc="left", fontsize=10.5, color=style.MUTED)
    ax3.legend(fontsize=9.5, loc="lower right")

    path = style.save(fig, "f16_pm_blend")
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
