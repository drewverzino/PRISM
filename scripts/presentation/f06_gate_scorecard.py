"""F6 — Validation scorecard, honestly reported ($1MM realistic spec).

Reads: validation_gates.json (CPCV, bootstrap on the causal weekly returns),
wfcv_18asset.json (the walk-forward trust anchor). DSR/PBO are RETIRED (not gates).
Regime-stability (2/4) is carried from the cost-revalidation battery.
"""

from __future__ import annotations

import matplotlib.pyplot as plt

import dataload
import style


def main() -> None:
    style.apply_style()
    g = dataload.load("validation_gates")
    wf = dataload.load("wfcv_18asset")

    cpcv = g["cpcv"]
    ci = (g["bootstrap"]["ci_lower"], g["bootstrap"]["ci_upper"])
    folds = wf["folds"]
    n_pos = sum(1 for f in folds if f["oos_sharpe"] > 0)
    mean_fold = wf["aggregate"]["mean_fold_sharpe"]

    # (gate, what, result, chip) — chip in {PASS, FAIL, MARGINAL, DESCRIPTOR, SEALED}
    rows = [
        ("Walk-forward CV  (trust anchor)", "does it generalize out-of-sample, retrained per fold?",
         f"{n_pos}/{len(folds)} folds positive · mean {mean_fold:.2f} · +0.85 in the 2022 bear (BTC −1.25)",
         "PASS"),
        ("Bootstrap 95% CI", "is the in-sample Sharpe distinguishable from zero?",
         f"[{ci[0]:.2f}, {ci[1]:.2f}] — excludes 0, but below the 0.4 planning floor",
         "MARGINAL"),
        ("CPCV (purged, embargoed)", "does the edge survive subsample resampling? (descriptor, not a gate)",
         f"{int(cpcv['positive_paths'])}/{int(cpcv['total_paths'])} paths positive · mean {cpcv['mean_sharpe']:.2f}",
         "DESCRIPTOR"),
        ("Regime stability  (2×2 vol × trend)", "does it depend on one market state?",
         "2 of 4 cells positive — concentrated in trending / low-vol",
         "FAIL"),
        ("DSR · PBO", "deflated-Sharpe / overfit probability",
         "RETIRED — DSR mis-specified, PBO sat at a structural floor (see validation policy)",
         "DESCRIPTOR"),
        ("Final holdout (last 20%)", "the one number read exactly once",
         "UNTOUCHED — sealed until the paper-trading gate clears",
         "SEALED"),
    ]

    chip_col = {"PASS": style.POS, "FAIL": style.NEG,
                "MARGINAL": getattr(style, "AMBER", "#D97706"),
                "DESCRIPTOR": style.MUTED, "SEALED": style.MUTED}

    fig, ax = plt.subplots(figsize=style.FIGSIZE_FULL)
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, len(rows) * 10 + 9)

    hdr_y = len(rows) * 10 + 6
    ax.text(2.0, hdr_y, "GATE", fontsize=10.5, fontweight="bold", color=style.MUTED)
    ax.text(40, hdr_y, "RESULT — net of empirical cost @ $1MM, n=332 weekly",
            fontsize=10.5, fontweight="bold", color=style.MUTED)

    for i, (gate, what, result, chip) in enumerate(rows):
        y = (len(rows) - i) * 10 - 2
        ax.add_patch(plt.Rectangle((0.5, y - 3.6), 99, 8.2, facecolor=style.PANEL
                     if i % 2 == 0 else "white", edgecolor=style.GRID, lw=0.8))
        ax.text(2.0, y + 1.4, gate, fontsize=12.0, fontweight="bold", color=style.INK)
        ax.text(2.0, y - 1.9, what, fontsize=9.6, color=style.MUTED, style="italic")
        ax.text(40, y, result, fontsize=10.6, color=style.INK, va="center")
        ax.text(95.5, y, chip, fontsize=10.5, fontweight="bold", ha="center",
                va="center", color="white",
                bbox=dict(boxstyle="round,pad=0.42", facecolor=chip_col[chip],
                          edgecolor="none"))

    style.save(fig, "f06_gate_scorecard")
    print("saved f06_gate_scorecard")


if __name__ == "__main__":
    main()
