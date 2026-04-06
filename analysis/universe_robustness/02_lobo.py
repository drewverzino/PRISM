"""Leave-One-Book-Out (LOBO) robustness test.

For each of the 4 books (TFL, TFS, CTL, CTS), disables it and re-runs the
full pipeline on the remaining 3 books.  The disabled book's regime weight
is zeroed and proportionally redistributed to the remaining books (Option A).

This tests whether any single book is load-bearing — i.e., removing it
destroys the strategy — vs. a well-diversified 4-book architecture where
each book contributes marginally.

Outputs
-------
analysis/universe_robustness/lobo_metrics.csv
analysis/universe_robustness/lobo_metrics.png
analysis/universe_robustness/lobo_equity.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.universe_robustness.pipeline import run_backtest

OUT_DIR = Path(__file__).resolve().parent
ALL_SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
BOOKS = ["tfl", "tfs", "ctl", "cts"]
NAV = 20_000
START = "2022-01-01"

COLORS = {
    "ALL": "#2196F3",
    "no_tfl": "#F44336",
    "no_tfs": "#FF9800",
    "no_ctl": "#9C27B0",
    "no_cts": "#009688",
}

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})

BOOK_DESCRIPTIONS = {
    "tfl": "TFL (Trend-Follow Long)",
    "tfs": "TFS (Trend-Follow Short)",
    "ctl": "CTL (Contrarian Long)",
    "cts": "CTS (Contrarian Short)",
}


def run_lobo() -> tuple[pd.DataFrame, dict]:
    runs: dict[str, dict] = {}

    print("Running baseline (ALL 4 books) …")
    runs["ALL"] = run_backtest(ALL_SYMBOLS, disabled_books=[], nav=NAV, start=START, verbose=True)

    for book in BOOKS:
        label = f"no_{book}"
        print(f"Running LOBO: disable {BOOK_DESCRIPTIONS[book]} …")
        runs[label] = run_backtest(ALL_SYMBOLS, disabled_books=[book], nav=NAV, start=START, verbose=True)

    rows = []
    for label, result in runs.items():
        rows.append({
            "configuration": label,
            "sharpe": result["sharpe"],
            "cagr_pct": result["cagr"] * 100,
            "maxdd_pct": result["maxdd"] * 100,
            "calmar": result["calmar"],
            "n_periods": result["n_periods"],
        })
    df = pd.DataFrame(rows).set_index("configuration")
    return df, runs


def plot_metrics(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "Leave-One-Book-Out (LOBO) — Full Pipeline Metrics\n"
        "(Disabled book's weight redistributed proportionally to remaining books)",
        fontsize=13, fontweight="bold", y=1.02,
    )

    metrics = [
        ("sharpe",   "Annualized Sharpe"),
        ("cagr_pct", "CAGR (%)"),
        ("maxdd_pct","Max Drawdown (%)"),
        ("calmar",   "Calmar Ratio"),
    ]

    labels = df.index.tolist()
    x = np.arange(len(labels))
    bar_colors = [COLORS.get(lbl, "#607D8B") for lbl in labels]

    for ax, (col, title) in zip(axes.flat, metrics):
        vals = df[col].values
        bars = ax.bar(x, vals, color=bar_colors, edgecolor="white", linewidth=0.8, alpha=0.9)
        bars[0].set_edgecolor("black")
        bars[0].set_linewidth(1.8)

        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [lbl.replace("no_", "–") for lbl in labels],
            rotation=20, ha="right", fontsize=10,
        )
        for bar, val in zip(bars, vals):
            y_off = max(abs(vals)) * 0.03
            y_pos = bar.get_height() + y_off if val >= 0 else bar.get_height() - y_off * 3
            ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=9)
        ax.axhline(vals[0], color="#2196F3", linestyle="--", linewidth=1.2, alpha=0.7)

    plt.tight_layout()
    out = OUT_DIR / "lobo_metrics.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def plot_equity(runs: dict) -> None:
    fig, ax = plt.subplots(figsize=(14, 7))
    fig.suptitle("Leave-One-Book-Out — Equity Curves", fontsize=14, fontweight="bold")

    for label, result in runs.items():
        eq = result["equity"]
        lw = 2.5 if label == "ALL" else 1.4
        ls = "-" if label == "ALL" else "--"
        display = "ALL books" if label == "ALL" else f"–{label.replace('no_', '').upper()}"
        ax.plot(eq.index, eq / eq.iloc[0], label=display,
                color=COLORS.get(label, "#607D8B"), linewidth=lw, linestyle=ls)

    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio Value (normalized to 1.0)")
    ax.legend(loc="upper left", fontsize=10, framealpha=0.8)
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=0.8)
    plt.tight_layout()
    out = OUT_DIR / "lobo_equity.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    df, runs = run_lobo()

    print("\n" + "=" * 60)
    print("LOBO RESULTS")
    print("=" * 60)
    print(df.to_string(float_format=lambda x: f"{x:+.3f}"))

    # Delta vs baseline
    baseline = df.loc["ALL"]
    print("\nDelta vs ALL (how much each book contributes):")
    for label in df.index[1:]:
        delta_sharpe = df.loc[label, "sharpe"] - baseline["sharpe"]
        delta_cagr = df.loc[label, "cagr_pct"] - baseline["cagr_pct"]
        print(f"  {label:8s}  Δsharpe={delta_sharpe:+.3f}  Δcagr={delta_cagr:+.2f}%")

    csv_path = OUT_DIR / "lobo_metrics.csv"
    df.to_csv(csv_path)
    print(f"\nSaved CSV: {csv_path}")

    plot_metrics(df)
    plot_equity(runs)
    print("\nLOBO complete.")
