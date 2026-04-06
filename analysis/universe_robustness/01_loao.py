"""Leave-One-Asset-Out (LOAO) robustness test.

For each of the 5 assets (BTC, ETH, SOL, AVAX, LINK), removes it from the
universe and re-runs the full pipeline on the remaining 4 assets.

Outputs
-------
analysis/universe_robustness/loao_metrics.csv
analysis/universe_robustness/loao_metrics.png   (bar chart: 4 metrics × 6 universes)
analysis/universe_robustness/loao_equity.png    (equity curves overlay)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.universe_robustness.pipeline import run_backtest

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
OUT_DIR = Path(__file__).resolve().parent
ALL_SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
NAV = 20_000
START = "2022-01-01"

COLORS = {
    "ALL": "#2196F3",
    "no_BTC": "#F44336",
    "no_ETH": "#FF9800",
    "no_SOL": "#9C27B0",
    "no_AVAX": "#009688",
    "no_LINK": "#795548",
}

# ---------------------------------------------------------------------------
# Chart style
# ---------------------------------------------------------------------------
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


def run_loao() -> pd.DataFrame:
    runs: dict[str, dict] = {}

    # Baseline: all 5 assets
    print("Running baseline (ALL 5 assets) …")
    runs["ALL"] = run_backtest(ALL_SYMBOLS, nav=NAV, start=START, verbose=True)

    # LOAO: remove one at a time
    for asset in ALL_SYMBOLS:
        subset = [s for s in ALL_SYMBOLS if s != asset]
        label = f"no_{asset}"
        print(f"Running LOAO: remove {asset} -> {subset} ...")
        runs[label] = run_backtest(subset, nav=NAV, start=START, verbose=True)

    # Build summary DataFrame
    rows = []
    for label, result in runs.items():
        rows.append({
            "universe": label,
            "sharpe": result["sharpe"],
            "cagr_pct": result["cagr"] * 100,
            "maxdd_pct": result["maxdd"] * 100,
            "calmar": result["calmar"],
            "n_periods": result["n_periods"],
        })
    df = pd.DataFrame(rows).set_index("universe")
    return df, runs


def plot_metrics(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Leave-One-Asset-Out (LOAO) — Full Pipeline Metrics", fontsize=15, fontweight="bold", y=1.01)

    metrics = [
        ("sharpe",   "Annualized Sharpe",   "Sharpe"),
        ("cagr_pct", "CAGR (%)",            "CAGR (%)"),
        ("maxdd_pct","Max Drawdown (%)",     "Max DD (%)"),
        ("calmar",   "Calmar Ratio",         "Calmar"),
    ]

    labels = df.index.tolist()
    x = np.arange(len(labels))
    bar_colors = [COLORS.get(lbl, "#607D8B") for lbl in labels]

    for ax, (col, title, ylabel) in zip(axes.flat, metrics):
        vals = df[col].values
        bars = ax.bar(x, vals, color=bar_colors, edgecolor="white", linewidth=0.8, alpha=0.9)
        # Highlight baseline
        bars[0].set_edgecolor("black")
        bars[0].set_linewidth(1.8)

        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=10)
        # Value labels on bars
        for bar, val in zip(bars, vals):
            y_pos = bar.get_height() + (0.02 if val >= 0 else -0.05)
            ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=9)
        # Reference line at baseline
        ax.axhline(vals[0], color="#2196F3", linestyle="--", linewidth=1.2, alpha=0.7, label="Baseline")

    plt.tight_layout()
    out = OUT_DIR / "loao_metrics.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def plot_equity(runs: dict) -> None:
    fig, ax = plt.subplots(figsize=(14, 7))
    fig.suptitle("Leave-One-Asset-Out — Equity Curves", fontsize=14, fontweight="bold")

    for label, result in runs.items():
        eq = result["equity"]
        lw = 2.5 if label == "ALL" else 1.4
        ls = "-" if label == "ALL" else "--"
        ax.plot(eq.index, eq / eq.iloc[0], label=label,
                color=COLORS.get(label, "#607D8B"), linewidth=lw, linestyle=ls)

    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio Value (normalized to 1.0)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.1f}x"))
    ax.legend(loc="upper left", fontsize=10, framealpha=0.8)
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=0.8)
    plt.tight_layout()
    out = OUT_DIR / "loao_equity.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    df, runs = run_loao()

    print("\n" + "=" * 60)
    print("LOAO RESULTS")
    print("=" * 60)
    print(df.to_string(float_format=lambda x: f"{x:+.3f}"))

    csv_path = OUT_DIR / "loao_metrics.csv"
    df.to_csv(csv_path)
    print(f"\nSaved CSV: {csv_path}")

    plot_metrics(df)
    plot_equity(runs)
    print("\nLOAO complete.")
