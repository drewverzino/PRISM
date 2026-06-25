"""F12 — Universe expansion: selective IC screening beats blanket expansion.

Reads: documented_s32.json (progressive expansion sweep from S32 wiki page).
"""

from __future__ import annotations

import matplotlib.pyplot as plt

import dataload
import style


def main() -> None:
    style.apply_style()
    doc = dataload.load("documented_s32")
    sweep = doc["universe_expansion"]["sweep"]
    n = [s["n_assets"] for s in sweep]
    sharpe = [s["is_sharpe"] for s in sweep]

    fig, ax = plt.subplots(figsize=style.FIGSIZE_FULL)
    ax.plot(n, sharpe, "-o", color=style.ACCENT, lw=2.2, markersize=10)
    for xi, yi in zip(n, sharpe):
        weight = "bold" if xi == 18 else "normal"
        col = style.POS if xi == 18 else style.INK
        ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points",
                    xytext=(0, 13), ha="center", fontsize=12.5,
                    fontweight=weight, color=col)

    ax.scatter([18], [max(sharpe)], s=380, facecolor="none",
               edgecolor=style.POS, lw=2.5, zorder=5)
    ax.annotate("selected: 18 assets\n(top-8 of 15 Phase-2 candidates\nby per-asset IC screen)",
                (18, max(sharpe)), textcoords="offset points", xytext=(30, -75),
                fontsize=11, color=style.POS, fontweight="bold")
    ax.annotate("blanket expansion\ndilutes IC",
                (25, sharpe[-1]), textcoords="offset points", xytext=(-30, 40),
                fontsize=11, color=style.NEG, ha="center")

    ax.set_xlabel("universe size (assets)")
    ax.set_ylabel("IS Sharpe (causal IC, costs included)")
    ax.set_xticks(n)

    style.assertion_title(
        fig,
        "Breadth helps only if the signal survives it — we screened, not sprayed",
        "Fundamental Law says more assets raise the Sharpe ceiling (IC ~0.065 -> ceiling ~1.5), "
        "but realized IC per asset is not uniform · blanket 25-asset expansion halves the Sharpe · "
        "source: wiki session_32 progressive expansion",
    )
    fig.subplots_adjust(top=0.95, bottom=0.12, left=0.07, right=0.96)
    path = style.save(fig, "f12_universe_expansion")
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
