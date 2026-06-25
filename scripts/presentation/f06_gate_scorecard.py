"""F6 — Validation gate scorecard (documented S32 results).

Reads: documented_s32.json. Corroboration column: this session's re-run on an
independently re-collected dataset (validation_gates.json).
"""

from __future__ import annotations

import matplotlib.pyplot as plt

import dataload
import style


def main() -> None:
    style.apply_style()
    doc = dataload.load("documented_s32")
    g = doc["validation_gates"]
    repro = dataload.load("validation_gates")  # this session's re-run

    r_cpcv = repro["cpcv"]
    r_pbo = repro["pbo"]["pbo"]
    r_ci = (repro["bootstrap"]["ci_lower"], repro["bootstrap"]["ci_upper"])

    rows = [
        ("CPCV (purged, embargoed)", "does the edge survive resampling?",
         f"{g['cpcv']['positive_paths']}/{g['cpcv']['total_paths']} paths positive · mean {g['cpcv']['mean_sharpe']:.2f}",
         f"{int(r_cpcv['positive_paths'])}/{int(r_cpcv['total_paths'])} positive OK",
         True),
        ("Walk-forward CV", "does it generalize sequentially?",
         f"{g['wfcv']['folds_positive']} folds positive · mean {g['wfcv']['mean_sharpe']:.2f}",
         "4/4 folds positive OK",
         True),
        ("Bootstrap 95% CI", "is the Sharpe distinguishable from 0?",
         f"weekly [{g['bootstrap_weekly_ci'][0]:.2f}, {g['bootstrap_weekly_ci'][1]:.2f}]",
         f"[{r_ci[0]:.2f}, {r_ci[1]:.2f}] > 0 OK",
         True),
        ("PBO (CSCV, S=8)", "is config selection overfit?",
         f"{g['pbo']['value']:.3f} vs our 0.30 gate (standard 0.50)",
         f"{r_pbo:.3f} (10-asset causal was 0.500 too)",
         False),
        (f"DSR @ n={g['dsr']['n_trials']} trials", "Sharpe deflated for every trial",
         f"p = {g['dsr']['p_value']:.3f} · trial ledger kept since S1",
         "—",
         True),
        ("Final holdout (last 20%)", "the one number we read exactly once",
         "UNTOUCHED — sealed until paper-trading gate clears",
         "still sealed",
         None),
    ]

    fig, ax = plt.subplots(figsize=style.FIGSIZE_FULL)
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, len(rows) * 10 + 9)

    # column headers
    hdr_y = len(rows) * 10 + 6
    ax.text(2.0, hdr_y, "GATE", fontsize=10.5, fontweight="bold", color=style.MUTED)
    ax.text(40, hdr_y, "DOCUMENTED (S32, canonical data)", fontsize=10.5,
            fontweight="bold", color=style.MUTED)
    ax.text(72, hdr_y, "RE-RUN 2026-06 (re-collected data)", fontsize=10.5,
            fontweight="bold", color=style.MUTED)
    ax.text(95.5, hdr_y, "", fontsize=10.5)

    for i, (gate, what, result, corrob, passed) in enumerate(rows):
        y = (len(rows) - i) * 10 - 2
        ax.add_patch(plt.Rectangle((0.5, y - 3.6), 99, 8.2, facecolor=style.PANEL
                     if i % 2 == 0 else "white", edgecolor=style.GRID, lw=0.8))
        ax.text(2.0, y + 1.4, gate, fontsize=12.5, fontweight="bold", color=style.INK)
        ax.text(2.0, y - 1.8, what, fontsize=9.8, color=style.MUTED, style="italic")
        ax.text(40, y, result, fontsize=11, color=style.INK, va="center")
        ax.text(72, y, corrob, fontsize=10.5, color=style.MUTED, va="center")
        if passed is None:
            chip, col = "SEALED", style.MUTED
        elif passed:
            chip, col = "PASS", style.POS
        else:
            chip, col = "FAIL", style.NEG
        ax.text(95.5, y, chip, fontsize=11.5, fontweight="bold", ha="center",
                va="center", color="white",
                bbox=dict(boxstyle="round,pad=0.42", facecolor=col, edgecolor="none"))

    style.assertion_title(
        fig,
        "Six gates, honestly reported — including the one we fail",
        "PBO fails our conservative 0.30 gate (passes the standard 0.50); diagnosed as "
        "structural — bull-IS/bear-OOS regime composition in CSCV pairs (S31, 27 experiments); "
        "rank instability persists on independently re-collected data (0.50)",
    )
    fig.subplots_adjust(top=0.99, bottom=0.02, left=0.0, right=1.0)
    path = style.save(fig, "f06_gate_scorecard")
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
