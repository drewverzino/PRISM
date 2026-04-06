"""Rebalance Frequency Sensitivity.

Tests the strategy at 4 rebalance cadences:
  daily    (step=1,  ~365 periods/year)
  weekly   (step=7,  ~52  periods/year)  ← baseline
  biweekly (step=14, ~26  periods/year)
  monthly  (step=30, ~12  periods/year)

Higher frequency = more transaction cost drag but more responsive signals.
Lower frequency = less cost but stale positions.

This tests whether the weekly cadence is optimal or arbitrary.

Outputs
-------
analysis/universe_robustness/rebal_freq_metrics.csv
analysis/universe_robustness/rebal_freq_metrics.png
analysis/universe_robustness/rebal_freq_equity.png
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

OUT_DIR = Path(__file__).resolve().parent
ALL_SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
NAV = 20_000
START = "2022-01-01"

FREQUENCIES = [
    (1,  "Daily",    "#F44336"),
    (7,  "Weekly",   "#2196F3"),   # baseline
    (14, "Biweekly", "#9C27B0"),
    (30, "Monthly",  "#FF9800"),
]

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 11,
    "axes.titlesize": 13,
})


def run_frequency_sensitivity() -> tuple[pd.DataFrame, dict]:
    runs: dict[str, dict] = {}
    for step, label, _ in FREQUENCIES:
        print(f"Running {label} rebalancing (step={step}d) …")
        runs[label] = run_backtest(
            ALL_SYMBOLS, rebal_step=step, nav=NAV, start=START, verbose=True,
        )

    rows = []
    for (step, label, _), result in zip(FREQUENCIES, runs.values()):
        rows.append({
            "frequency": label,
            "rebal_step_days": step,
            "sharpe": result["sharpe"],
            "cagr_pct": result["cagr"] * 100,
            "maxdd_pct": result["maxdd"] * 100,
            "calmar": result["calmar"],
            "n_periods": result["n_periods"],
        })
    df = pd.DataFrame(rows).set_index("frequency")
    return df, runs


def plot_metrics(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        "Rebalance Frequency Sensitivity — Full Pipeline Metrics",
        fontsize=14, fontweight="bold", y=1.01,
    )

    metrics = [
        ("sharpe",   "Annualized Sharpe"),
        ("cagr_pct", "CAGR (%)"),
        ("maxdd_pct","Max Drawdown (%)"),
        ("calmar",   "Calmar Ratio"),
    ]
    labels = df.index.tolist()
    x = np.arange(len(labels))
    bar_colors = [c for _, _, c in FREQUENCIES]

    for ax, (col, title) in zip(axes.flat, metrics):
        vals = df[col].values
        bars = ax.bar(x, vals, color=bar_colors, edgecolor="white", linewidth=0.8, alpha=0.9)
        # Highlight baseline (Weekly)
        bars[1].set_edgecolor("black")
        bars[1].set_linewidth(2.0)

        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=11)
        for bar, val in zip(bars, vals):
            y_off = max(abs(vals)) * 0.03
            y_pos = bar.get_height() + y_off
            ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=9.5)

    plt.tight_layout()
    out = OUT_DIR / "rebal_freq_metrics.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def plot_equity(runs: dict) -> None:
    fig, (ax_main, ax_dd) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle("Rebalance Frequency — Equity Curves", fontsize=14, fontweight="bold")

    color_map = {label: color for _, label, color in FREQUENCIES}
    lw_map = {"Daily": 1.2, "Weekly": 2.5, "Biweekly": 1.4, "Monthly": 1.4}

    for label, result in runs.items():
        eq = result["equity"]
        norm_eq = eq / eq.iloc[0]
        color = color_map[label]
        lw = lw_map.get(label, 1.4)
        ax_main.plot(eq.index, norm_eq, label=label, color=color, linewidth=lw)
        # Drawdown
        dd = (eq / eq.cummax() - 1) * 100
        ax_dd.fill_between(eq.index, dd, 0, color=color, alpha=0.3, label=label)
        ax_dd.plot(eq.index, dd, color=color, linewidth=0.8)

    ax_main.set_ylabel("Portfolio Value (normalized to 1.0)")
    ax_main.legend(loc="upper left", fontsize=11)
    ax_main.axhline(1.0, color="gray", linestyle=":", linewidth=0.8)
    ax_main.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.1f}x"))

    ax_dd.set_ylabel("Drawdown (%)")
    ax_dd.set_xlabel("Date")
    ax_dd.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))

    plt.tight_layout()
    out = OUT_DIR / "rebal_freq_equity.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    df, runs = run_frequency_sensitivity()

    print("\n" + "=" * 60)
    print("REBALANCE FREQUENCY RESULTS")
    print("=" * 60)
    print(df.to_string(float_format=lambda x: f"{x:+.3f}"))

    weekly_sharpe = df.loc["Weekly", "sharpe"]
    print("\nSharpe vs. Weekly baseline:")
    for label in df.index:
        delta = df.loc[label, "sharpe"] - weekly_sharpe
        print(f"  {label:10s}  Sharpe={df.loc[label, 'sharpe']:+.3f}  Δ={delta:+.3f}")

    csv_path = OUT_DIR / "rebal_freq_metrics.csv"
    df.to_csv(csv_path)
    print(f"\nSaved CSV: {csv_path}")

    plot_metrics(df)
    plot_equity(runs)
    print("\nRebalance frequency analysis complete.")
