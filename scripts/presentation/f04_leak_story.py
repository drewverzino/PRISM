"""F4 — The IC lookahead leak: before/after + causality audit.

Reads: leak_ablation.json. Audit table content from morning_report_s32.md
(verified against src/portfolio/pipeline_v4.py in-session).
"""

from __future__ import annotations

import matplotlib.pyplot as plt

import dataload
import style

AUDIT = [
    ("FeatureStore (z-scores, vol)", True),
    ("Book signals (TF / CT / FC)", True),
    ("HMM regime classifier", True),
    ("BOCPD changepoint detector", True),
    ("CUSUM event filter", True),
    ("Ledoit-Wolf correlation", True),
    ("IC book weights (static, full-period)", False),
]


def main() -> None:
    style.apply_style()
    doc = dataload.load("documented_s32")["leak"]
    s_causal = doc["is_sharpe_causal"]
    s_leaked = doc["is_sharpe_leaked"]
    haircut = (s_causal / s_leaked - 1.0) if s_leaked else float("nan")
    corr = doc["corroboration_mac_2026_06"]
    corr_haircut = corr["causal"] / corr["leaked"] - 1.0

    fig = plt.figure(figsize=style.FIGSIZE_FULL)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25],
                          top=0.95, bottom=0.17, left=0.07, right=0.97,
                          wspace=0.35)

    # --- before/after bars --------------------------------------------------
    ax = fig.add_subplot(gs[0])
    ax.set_axisbelow(True)  # gridlines behind the bars, not striped across them
    bars = ax.bar(["with leak\n(static full-period IC)", "causal\n(expanding-window IC)"],
                  [s_leaked, s_causal],
                  color=[style.NEG, style.ACCENT], width=0.55)
    for b, v in zip(bars, [s_leaked, s_causal]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}",
                ha="center", fontsize=15, fontweight="bold", color=style.INK)
    ax.annotate(f"{haircut:.0%} haircut",
                xy=(0.5, (s_leaked + s_causal) / 2),
                xytext=(0.5, max(s_leaked, s_causal) * 0.92),
                ha="center", fontsize=13, fontweight="bold", color=style.NEG)
    ax.set_ylabel("IS Sharpe (annualized, weekly)")
    ax.set_ylim(0, max(s_leaked, s_causal) * 1.18)

    # --- causality audit table ----------------------------------------------
    ax2 = fig.add_subplot(gs[1])
    ax2.axis("off")
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, len(AUDIT) + 2.2)
    ax2.text(0.2, len(AUDIT) + 1.45, "Pipeline causality audit (S32)",
             fontsize=13.5, fontweight="bold", color=style.INK)
    for i, (component, causal) in enumerate(AUDIT):
        y = len(AUDIT) - i
        ax2.text(0.2, y, component, fontsize=11.5, va="center", color=style.INK)
        chip = "CAUSAL" if causal else "LEAKS"
        col = style.POS if causal else style.NEG
        ax2.text(8.2, y, chip, fontsize=10.5, va="center", ha="center",
                 fontweight="bold", color="white",
                 bbox=dict(boxstyle="round,pad=0.32", facecolor=col, edgecolor="none"))
    ax2.text(0.2, -0.12,
             "fix: expanding-window IC, monthly refit — never sees the future.\n"
             "956 unit tests stayed green; only walk-forward exposed it.\n"
             f"corroborated 2026-06 on re-collected data: "
             f"{corr['leaked']:.2f} vs {corr['causal']:.2f} ({corr_haircut:.0%}).",
             fontsize=10, color=style.MUTED, va="top")

    style.assertion_title(
        fig,
        "We found our own lookahead bias — and took the haircut",
        "S32 (documented): static full-period IC weights were an oracle — they told the "
        "pipeline at t=0 which books would work · runs identical except IC weighting · "
        "source: autoresearch/notes/morning_report_s32.md",
    )
    path = style.save(fig, "f04_leak_story")
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
