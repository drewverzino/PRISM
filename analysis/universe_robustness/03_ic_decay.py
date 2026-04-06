"""Signal IC Decay Analysis.

For each of the 4 books (TFL, TFS, CTL, CTS), computes the mean Spearman
rank IC vs. forward returns at horizons [1, 3, 5, 7, 14, 21, 28] days.
Both per-asset and cross-asset-mean ICs are reported.

At what horizon does each signal lose predictive power?

Outputs
-------
analysis/universe_robustness/ic_decay_data.csv
analysis/universe_robustness/ic_decay_curves.png   (4-panel decay curves)
analysis/universe_robustness/ic_decay_heatmap.png  (horizon × book heatmap)
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.universe_robustness.pipeline import WORKTREE_ROOT, DB_PATH

from src.data.store import DataStore
from src.data.features import FeatureStore
from src.signals.books.tfl import TFLBook
from src.signals.books.tfs import TFSBook
from src.signals.books.ctl import CTLBook
from src.signals.books.cts import CTSBook

OUT_DIR = Path(__file__).resolve().parent
ALL_SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
HORIZONS = [1, 3, 5, 7, 14, 21, 28]
START = "2022-01-01"
IS_CUTOFF = 0.80  # use first 80% of data (in-sample)

BOOK_COLORS = {
    "tfl": "#2196F3",
    "tfs": "#F44336",
    "ctl": "#4CAF50",
    "cts": "#FF9800",
}
BOOK_LABELS = {
    "tfl": "TFL (Trend-Follow Long)",
    "tfs": "TFS (Trend-Follow Short)",
    "ctl": "CTL (Contrarian Long)",
    "cts": "CTS (Contrarian Short)",
}
BOOK_NATURAL_HORIZON = {"tfl": 7, "tfs": 3, "ctl": 7, "cts": 28}

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 11,
    "axes.titlesize": 13,
})


def compute_book_ic_decay(
    book_scores: pd.DataFrame,
    close_panel: pd.DataFrame,
    horizons: list[int],
    is_cutoff: float = 0.80,
) -> pd.DataFrame:
    """Compute mean Spearman IC vs. forward returns at each horizon.

    Parameters
    ----------
    book_scores:
        DataFrame (dates × symbols) of book signal values in [-1, +1].
    close_panel:
        DataFrame (dates × symbols) of close prices.
    horizons:
        List of forward horizons in days.
    is_cutoff:
        Use only the first is_cutoff fraction of data (in-sample pool).

    Returns
    -------
    pd.DataFrame  index=horizon, columns=[sym1, sym2, …, mean]
    """
    # Restrict to in-sample period
    n = len(book_scores)
    is_end = int(n * is_cutoff)
    scores_is = book_scores.iloc[:is_end]
    close_is = close_panel.reindex(scores_is.index)

    rows = {}
    for h in horizons:
        fwd_ret = close_is.pct_change(h).shift(-h)
        per_sym: dict[str, float] = {}
        for sym in book_scores.columns:
            if sym not in fwd_ret.columns:
                continue
            sig = scores_is[sym].dropna()
            fwd = fwd_ret[sym].reindex(sig.index).dropna()
            common = sig.index.intersection(fwd.index)
            if len(common) < 30:
                per_sym[sym] = np.nan
                continue
            rho, _ = spearmanr(sig.loc[common], fwd.loc[common])
            per_sym[sym] = float(rho) if not np.isnan(rho) else np.nan
        valid_ics = [v for v in per_sym.values() if not np.isnan(v)]
        per_sym["mean"] = float(np.mean(valid_ics)) if valid_ics else np.nan
        rows[h] = per_sym

    return pd.DataFrame(rows).T


def run_ic_decay() -> dict[str, pd.DataFrame]:
    store = DataStore(DB_PATH)
    try:
        end = pd.Timestamp.now().date().isoformat()
        fs = FeatureStore(store, ALL_SYMBOLS, START, end)

        print("Computing book signals …")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            book_scores = {
                "tfl": TFLBook().compute(fs),
                "tfs": TFSBook().compute(fs),
                "ctl": CTLBook().compute(fs),
                "cts": CTSBook().compute(fs),
            }

        close_panel = fs.price_panel()
        results: dict[str, pd.DataFrame] = {}

        for book_name, scores in book_scores.items():
            print(f"  IC decay for {BOOK_LABELS[book_name]} …")
            # Drop all-NaN columns (e.g. AVAX in TFS/CTS)
            valid_cols = [c for c in scores.columns if not scores[c].isna().all()]
            ic_df = compute_book_ic_decay(
                scores[valid_cols], close_panel[valid_cols], HORIZONS,
            )
            results[book_name] = ic_df

        return results
    finally:
        store.close()


def plot_ic_curves(results: dict[str, pd.DataFrame]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
    fig.suptitle(
        "Signal IC Decay by Book (Spearman rank IC vs. forward returns)\n"
        "In-sample period only (first 80% of data)",
        fontsize=13, fontweight="bold", y=1.01,
    )

    for ax, (book, ic_df) in zip(axes.flat, results.items()):
        color = BOOK_COLORS[book]
        nat_h = BOOK_NATURAL_HORIZON[book]

        # Per-asset lines (thin, muted)
        sym_cols = [c for c in ic_df.columns if c != "mean"]
        for sym in sym_cols:
            if ic_df[sym].notna().any():
                ax.plot(ic_df.index, ic_df[sym], color=color, alpha=0.25,
                        linewidth=1.0, linestyle="--")

        # Mean IC line (thick)
        ax.plot(ic_df.index, ic_df["mean"], color=color, linewidth=2.5,
                marker="o", markersize=5, label="Cross-asset mean")

        # Natural horizon marker
        ax.axvline(nat_h, color="gray", linestyle=":", linewidth=1.2, alpha=0.8)
        ax.text(nat_h + 0.3, ax.get_ylim()[1] * 0.9 if ax.get_ylim()[1] > 0 else 0.01,
                f"Natural\nhorizon={nat_h}d", fontsize=8, color="gray")

        ax.axhline(0, color="black", linewidth=0.8, linestyle="-")
        ax.set_title(BOOK_LABELS[book], fontweight="bold")
        ax.set_xlabel("Forward Horizon (days)")
        ax.set_ylabel("Spearman IC")
        ax.set_xticks(HORIZONS)
        ax.legend(fontsize=9)

    plt.tight_layout()
    out = OUT_DIR / "ic_decay_curves.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def plot_ic_heatmap(results: dict[str, pd.DataFrame]) -> None:
    """Heatmap: rows = books, columns = horizons, cells = mean IC."""
    mean_ic = pd.DataFrame({
        book: ic_df["mean"] for book, ic_df in results.items()
    }).T
    mean_ic.columns = [f"{h}d" for h in mean_ic.columns]

    fig, ax = plt.subplots(figsize=(12, 4))
    fig.suptitle(
        "IC Decay Heatmap — Cross-Asset Mean Spearman IC",
        fontsize=13, fontweight="bold",
    )

    vmax = max(abs(mean_ic.values[~np.isnan(mean_ic.values)]))
    im = ax.imshow(mean_ic.values, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(mean_ic.columns)))
    ax.set_xticklabels(mean_ic.columns, fontsize=11)
    ax.set_yticks(range(len(mean_ic.index)))
    ax.set_yticklabels([BOOK_LABELS[b] for b in mean_ic.index], fontsize=11)
    ax.set_xlabel("Forward Horizon")

    # Cell labels
    for i in range(mean_ic.shape[0]):
        for j in range(mean_ic.shape[1]):
            val = mean_ic.iloc[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                        fontsize=9.5, color="black" if abs(val) < vmax * 0.6 else "white")

    plt.colorbar(im, ax=ax, shrink=0.8, label="Spearman IC")
    plt.tight_layout()
    out = OUT_DIR / "ic_decay_heatmap.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    results = run_ic_decay()

    # Flat CSV: book × horizon × symbol × IC
    all_rows = []
    for book, ic_df in results.items():
        for h in ic_df.index:
            for sym in ic_df.columns:
                all_rows.append({
                    "book": book,
                    "horizon": h,
                    "symbol": sym,
                    "ic": ic_df.loc[h, sym],
                })
    flat_df = pd.DataFrame(all_rows)
    csv_path = OUT_DIR / "ic_decay_data.csv"
    flat_df.to_csv(csv_path, index=False)
    print(f"\nSaved CSV: {csv_path}")

    print("\nMean IC by book and horizon:")
    summary = pd.DataFrame({book: ic_df["mean"] for book, ic_df in results.items()}).T
    summary.columns = [f"{h}d" for h in HORIZONS]
    print(summary.to_string(float_format=lambda x: f"{x:+.4f}"))

    plot_ic_curves(results)
    plot_ic_heatmap(results)
    print("\nIC decay analysis complete.")
