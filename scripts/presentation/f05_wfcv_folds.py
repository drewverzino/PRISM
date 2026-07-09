"""F5 — Walk-forward CV (18-asset reconstruction): per-fold OOS Sharpe vs benchmarks.

Reads: wfcv_18asset.json (data through Jul 2026, fold refresh 2026-07-09). Five sequential
expanding-window OOS folds, 2022→2026 — 2026 is a 28-week partial year (YTD).

This is the RECONSTRUCTION basis. The documented 10-asset record (frozen,
2022–2024) lives in a native HTML table on the same slide. The two are
intentionally distinct: the documented record ends at 2024; 2025/2026 exist
ONLY in the reconstruction, so the bars that extend past 2024 are reconstruction
numbers and the chart/title say so explicitly (no documented/reconstruction mix).
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

import dataload
import style


# 2022–2024 carry the documented regime descriptors (matching the slide headline:
# bear / recovery / bull). The two reconstruction-only folds are labelled by
# completeness instead — 2026 is a 28-week partial year and is NEVER "cleaned up".
FOLD_LABELS = {
    "2022": "bear",
    "2023": "recovery",
    "2024": "bull",
    "2025": "full year",
    "2026": "YTD · 28 wk",
}


def main() -> None:
    style.apply_style()
    wf = dataload.load("wfcv_18asset")
    folds = wf["folds"]
    agg = wf["aggregate"]

    # Strategy Sharpe recomputed from each fold's oos_weekly_returns (matches the
    # dump's oos_sharpe). Benchmark Sharpes are taken DIRECTLY from the dump's
    # btc_bh_sharpe / spy_bh_sharpe so the chart and the slide's native HTML table
    # share one source — a local W-SUN recompute previously diverged from the
    # table by up to 0.18 (and flipped the 2025 BTC sign).
    def _ann_sharpe(wk) -> float:
        wk = wk.dropna()
        return float(wk.mean() / wk.std(ddof=1) * np.sqrt(52)) if len(wk) > 1 and wk.std() > 0 else float("nan")

    years = [f["test"][0][:4] for f in folds]
    strat = [_ann_sharpe(np.expm1(dataload.to_series(f["oos_weekly_returns"]))) for f in folds]
    btc = [float(f["btc_bh_sharpe"]) for f in folds]
    spy = [float(f["spy_bh_sharpe"]) for f in folds]
    is_partial = [f["n_weekly_obs"] < 40 for f in folds]  # 2026 YTD only

    # chart-only: the fold-metrics tables are native HTML tables on the slide
    fig, ax = plt.subplots(figsize=style.FIGSIZE_HALF)
    fig.subplots_adjust(top=0.90, bottom=0.16, left=0.12, right=0.96)
    x = np.arange(len(folds))
    w = 0.26
    bars_strat = ax.bar(x - w, strat, w, color=style.ACCENT, label="PRISM OOS")
    bars_btc = ax.bar(x, btc, w, color=style.BTC, alpha=0.9, label="BTC B&H")
    bars_spy = ax.bar(x + w, spy, w, color=style.SPY, alpha=0.9, label="SPY B&H")

    # hatch the partial-year fold (2026 YTD) across all three series so a partial-year
    # bar is never read as a full year
    for i, partial in enumerate(is_partial):
        if partial:
            for container in (bars_strat, bars_btc, bars_spy):
                container[i].set_hatch("///")
                container[i].set_edgecolor("white")

    for xi, v in zip(x - w, strat):
        ax.text(xi, v + 0.07, f"{v:.2f}", ha="center",
                fontsize=11.5, fontweight="bold", color=style.ACCENT)
    for xi, v in zip(x, btc):
        ax.text(xi, v + 0.07 if v >= 0 else v - 0.18, style.m(f"{v:.2f}"),
                ha="center", fontsize=9.5, color=style.BTC)

    ax.axhline(0, color=style.INK, lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Test {y}\n({FOLD_LABELS[y]})" for y in years],
                       fontsize=9.5)
    ax.set_ylabel("OOS Sharpe (annualized, weekly)")
    ax.legend(loc="upper left", fontsize=10)
    n_oos = sum(f["n_weekly_obs"] for f in folds)
    n_pos = sum(1 for s in strat if s > 0)
    ax.set_title(
        f"{n_pos} of {len(strat)} folds positive · mean {np.mean(strat):.2f} · "
        f"{n_oos} OOS weeks",
        loc="left", fontsize=10, color=style.MUTED)

    # callout: the 2022 story (reconstruction basis — +32% OOS, not the
    # documented record's +19%; the chart is reconstruction throughout)
    ax.annotate(
        style.m(f"BTC {folds[0]['btc_bh_cagr']:.0%} in 2022 —\n"
                f"PRISM +{folds[0]['oos_cagr']:.0%} OOS"),
        xy=(0, btc[0] / 2), xytext=(0.45, -0.85),
        fontsize=10.5, color=style.INK, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=style.MUTED, lw=1.2))

    path = style.save(fig, "f05_wfcv_folds")
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
