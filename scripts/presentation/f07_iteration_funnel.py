"""F7 — Research iteration funnel.

Sources:
  - autoresearch/results.tsv (central experiment registry: status keep/discard)
  - wiki/experiments/sessions/ (32 session files; era boundaries from wiki index)

The funnel message: high experiment volume, low keep rate, one surviving config —
negative results are logged, not hidden.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt

import style

ROOT = Path(__file__).resolve().parents[2]

# Session eras, from wiki/index.md session summaries.
ERAS = [
    ("S1–S7",   "4-book v3 era\nsignal expansion", 7),
    ("S8–S14",  "v4 migration\n3 books (TF/CT/FC)", 7),
    ("S15–S27", "v4 signal research\nIC repair, saturation", 13),
    ("S28",     "v5 pipeline\nunification", 1),
    ("S29–S31", "daily mode, structure,\nPBO investigation", 3),
    ("S32",     "causal IC fix\n+ walk-forward CV", 1),
]


def load_registry() -> tuple[int, int, int]:
    rows = list(csv.DictReader(open(ROOT / "autoresearch" / "results.tsv"), delimiter="\t"))
    keeps = sum(1 for r in rows if r["status"] == "keep")
    discards = sum(1 for r in rows if r["status"] == "discard")
    # rows with malformed status (free-text spillover) are counted as logged only
    return len(rows), keeps, discards


def main() -> None:
    style.apply_style()
    total, keeps, discards = load_registry()

    fig = plt.figure(figsize=style.FIGSIZE_WIDE)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.9, 1.0],
                          top=0.96, bottom=0.06, left=0.05, right=0.97, hspace=0.40)

    # --- Funnel panel ---------------------------------------------------
    ax = fig.add_subplot(gs[0])
    stages = [
        (f"{total} experiments logged", total, style.ACCENT_LIGHT),
        (f"{keeps} kept ({keeps / total:.0%})", keeps, style.ACCENT),
        ("1 final configuration", 4, style.POS),  # width floor for visibility
    ]
    y_positions = [2, 1, 0]
    for (label, width, color), y in zip(stages, y_positions):
        ax.barh(y, width, height=0.62, color=color, edgecolor="none")
        ax.text(width + 3, y, label, va="center", fontsize=14,
                fontweight="bold", color=style.INK)
    ax.annotate(
        f"{discards} discarded — negative results logged in the registry, not hidden",
        xy=(keeps + 3, 1.52), fontsize=11.5, color=style.MUTED, style="italic")
    ax.set_xlim(0, total * 1.36)
    ax.set_ylim(-0.55, 2.6)
    ax.axis("off")

    # --- Session timeline panel ------------------------------------------
    ax2 = fig.add_subplot(gs[1])
    x = 0.0
    # widths: proportional to session count, floored so narrow eras stay legible
    widths = [max(n, 3.6) for _, _, n in ERAS]
    for i, ((name, desc, _n), w) in enumerate(zip(ERAS, widths)):
        is_final = name == "S32"
        face = style.ACCENT if is_final else style.PANEL
        ax2.barh(0.55, w - 0.25, left=x, height=0.7, color=face,
                 edgecolor=style.GRID, linewidth=1.0)
        ax2.text(x + (w - 0.25) / 2, 0.55, name, ha="center", va="center",
                 fontsize=11, fontweight="bold",
                 color="white" if is_final else style.INK)
        # description below, alternating two levels to avoid collisions
        y_desc = -0.42 if i % 2 == 0 else -1.05
        ax2.plot([x + (w - 0.25) / 2] * 2, [0.18, y_desc + 0.28],
                 color=style.GRID, linewidth=0.8)
        ax2.text(x + (w - 0.25) / 2, y_desc, desc, ha="center", va="top",
                 fontsize=10.5, color=style.MUTED)
        x += w
    ax2.set_xlim(-0.2, x)
    ax2.set_ylim(-1.8, 1.3)
    ax2.axis("off")
    ax2.set_title("32 documented research sessions", loc="left",
                  fontsize=12, color=style.MUTED, pad=2)

    style.assertion_title(
        fig,
        "Most of what we tried did not survive — and that is the point",
        "Central experiment registry (autoresearch/results.tsv) + 32 session reports; "
        "every discard has a logged rationale; DSR trial count tracked throughout (~147 at S31)",
    )
    path = style.save(fig, "f07_iteration_funnel")
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
