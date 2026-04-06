"""PRISM Autoresearch — Immutable Evaluation Harness.

This file is OFF-LIMITS to the autoresearch agent.  It defines the single
source of truth for experiment scoring.  If the agent modifies this file,
the experiment log is contaminated and all results become untrustworthy.

Evaluation protocol
-------------------
1. Load FeatureStore for the full in-sample period (first 80% of data).
2. Run all four signal books (TFL, TFS, CTL, CTS).
3. Compute 7-day forward Spearman rank IC per (book, symbol) pair.
4. Compute pairwise book-level signal correlation (diversity penalty).
5. Run pytest as a pass/fail gate.
6. Check overfitting flags.
7. Emit a machine-parseable result block to stdout.

The keep/discard metric
-----------------------
composite = mean_ic - 0.3 * avg_pairwise_corr

Per-book IC horizons (from Tier 2 IC decay curves):
  TFL: 7d, TFS: 3d, CTL: 7d, CTS: 28d

Higher is better.  This jointly rewards signal quality and diversity.
An experiment that boosts IC by adding a redundant (correlated) signal
gets penalized — preventing the classic "add many weak correlated signals"
overfitting pathway.
"""

from __future__ import annotations

import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# ---------------------------------------------------------------------------
# Project imports (PRISM src must be on sys.path)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.signals.base import validate_forecast  # noqa: E402
from src.signals.books.ctl import CTLBook  # noqa: E402
from src.signals.books.cts import CTSBook  # noqa: E402
from src.signals.books.tfl import TFLBook  # noqa: E402
from src.signals.books.tfs import TFSBook  # noqa: E402

# ---------------------------------------------------------------------------
# Constants — DO NOT MODIFY
# ---------------------------------------------------------------------------
IC_HORIZON = 7  # days — matches weekly rebalance cadence (default / fallback)
BOOK_IC_HORIZONS = {"tfl": 7, "tfs": 3, "ctl": 7, "cts": 28}  # per-book horizons from IC decay curves
CORR_PENALTY = 0.3  # diversity penalty weight (reduced from 0.5; avg_corr now ~0.082)
IS_FRACTION = 0.80  # first 80% of data is in-sample
PARAM_BUDGET = 15  # maximum free parameters (spec Table 11.4)

# Current parameter registry.  Each entry = one free parameter.
# Agent must update this when adding/removing parameters.
PARAM_REGISTRY: dict[str, str] = {
    "tsmom_7d_weight": "TFL TSMOM 7d blend weight (0.25)",
    "tsmom_14d_weight": "TFL TSMOM 14d blend weight (0.35)",
    "tsmom_28d_weight": "TFL TSMOM 28d blend weight (0.40)",
    "xsmom_lookback": "TFL XSMOM 21d lookback",
    "oi_confirm_window": "TFL OI delta 7d window",
    "breadth_ma_window": "TFL breadth 50d MA window",
    "tfs_funding_window": "TFS funding rate 14d window",
    "ctl_mvrv_frac_d": "CTL fractional diff d=0.4",
    "ctl_funding_threshold": "CTL extreme funding -40% APR",
    "cts_funding_window": "CTS sustained funding 21d window",
    "cts_google_trend_pctchg": "CTS Google Trends 4-week pct_change",
    "zscore_window_63d": "Global z-score normalization window 63d",
    "activation_threshold": "CTL/CTS activation threshold 0.462",
}

# Overfitting thresholds
MAX_PLAUSIBLE_BOOK_IC = 0.10  # single-book IC above this is suspicious
MAX_IC_JUMP_RATIO = 2.0  # mean IC doubling in one step = red flag
MAX_AVG_CORR = 0.50  # average pairwise |corr| above this = over-concentrated


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _compute_book_ic(
    book_scores: pd.DataFrame,
    close_panel: pd.DataFrame,
    horizon: int = IC_HORIZON,
) -> float:
    """Mean Spearman rank IC of book scores vs forward returns.

    Uses the supplied horizon (default: IC_HORIZON).  Computed per-symbol,
    then averaged.  NaN symbols are excluded.
    """
    fwd_ret = close_panel.pct_change(horizon).shift(-horizon)
    ics: list[float] = []

    for sym in book_scores.columns:
        if sym not in fwd_ret.columns:
            continue
        sig = book_scores[sym].dropna()
        fwd = fwd_ret[sym].reindex(sig.index).dropna()
        common = sig.index.intersection(fwd.index)
        if len(common) < 30:
            continue
        rho, _ = spearmanr(sig.loc[common], fwd.loc[common])
        if not np.isnan(rho):
            ics.append(rho)

    return float(np.mean(ics)) if ics else 0.0


def _pairwise_book_correlation(
    book_outputs: dict[str, pd.DataFrame],
) -> float:
    """Average absolute pairwise correlation between book-level signals.

    For each pair of books, compute the mean cross-asset correlation of their
    daily scores, then average all pairs.  Lower = more diverse.
    """
    names = list(book_outputs.keys())
    if len(names) < 2:
        return 0.0

    pair_corrs: list[float] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            df_a = book_outputs[names[i]]
            df_b = book_outputs[names[j]]
            common_cols = df_a.columns.intersection(df_b.columns)
            common_idx = df_a.index.intersection(df_b.index)
            if len(common_idx) < 30 or len(common_cols) == 0:
                continue
            for sym in common_cols:
                a = df_a.loc[common_idx, sym].dropna()
                b = df_b.loc[common_idx, sym].reindex(a.index).dropna()
                overlap = a.index.intersection(b.index)
                if len(overlap) < 30:
                    continue
                r, _ = spearmanr(a.loc[overlap], b.loc[overlap])
                if not np.isnan(r):
                    pair_corrs.append(abs(r))

    return float(np.mean(pair_corrs)) if pair_corrs else 0.0


def _count_signals(book_outputs: dict[str, pd.DataFrame]) -> int:
    """Count total unique signal-columns across all books."""
    all_cols: set[str] = set()
    for df in book_outputs.values():
        all_cols.update(c for c in df.columns if df[c].notna().any())
    return len(all_cols)


def _run_tests() -> tuple[str, str]:
    """Run pytest and return (status_string, detail).

    Returns ('PASS (N/N)', '') or ('FAIL', stderr_snippet).
    """
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-x", "-q", "--tb=line"],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
        timeout=300,
    )
    if result.returncode == 0:
        # Parse "N passed" from pytest output
        for line in result.stdout.splitlines():
            if "passed" in line:
                return f"PASS ({line.strip()})", ""
        return "PASS", ""
    else:
        snippet = result.stdout[-200:] if result.stdout else result.stderr[-200:]
        return "FAIL", snippet.strip()


def _read_previous_baseline() -> float | None:
    """Read the most recent composite score from results.tsv, if it exists."""
    results_path = Path(__file__).parent / "results.tsv"
    if not results_path.exists():
        return None
    try:
        df = pd.read_csv(results_path, sep="\t")
        if df.empty or "composite" not in df.columns:
            return None
        kept = df[df["status"] == "keep"]
        if kept.empty:
            return None
        return float(kept.iloc[-1]["composite"])
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate() -> None:
    """Run the full evaluation pipeline and print results."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")

    # --- 1. Run tests first (fast fail) ---
    test_status, test_detail = _run_tests()

    # --- 2. Load data ---
    store = DataStore(DB_PATH)
    try:
        # Determine IS date range (first 80%)
        ohlcv = store.query("ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01")
        if ohlcv.empty:
            print("--- AUTORESEARCH EVAL ---")
            print(f"timestamp: {timestamp}")
            print(f"test_status: {test_status}")
            print("ERROR: No OHLCV data found in database. Run data backfill first.")
            print("--- END EVAL ---")
            return

        all_dates = sorted(ohlcv.index.unique())
        is_cutoff_idx = int(len(all_dates) * IS_FRACTION)
        is_start = str(all_dates[0].date()) if hasattr(all_dates[0], "date") else str(all_dates[0])
        is_end = str(all_dates[is_cutoff_idx].date()) if hasattr(all_dates[is_cutoff_idx], "date") else str(all_dates[is_cutoff_idx])

        fs = FeatureStore(store, DEFAULT_SYMBOLS, is_start, is_end)

        # --- 3. Run all four books ---
        books = {
            "tfl": TFLBook(),
            "tfs": TFSBook(),
            "ctl": CTLBook(),
            "cts": CTSBook(),
        }

        book_outputs: dict[str, pd.DataFrame] = {}
        book_errors: dict[str, str] = {}

        # Books that are structurally limited to BTC/ETH (short-side venue
        # constraint) will have >50% NaN across the full 5-asset universe.
        # Validate only the applicable columns for these books.
        SHORT_ONLY_BOOKS = {"tfs", "cts"}

        for name, book in books.items():
            try:
                scores = book.compute(fs)
                if name in SHORT_ONLY_BOOKS:
                    # Validate only BTC/ETH columns (short-side constraint)
                    applicable = [c for c in ["BTC", "ETH"] if c in scores.columns]
                    if applicable:
                        validate_forecast(scores[applicable], name)
                else:
                    validate_forecast(scores, name)
                book_outputs[name] = scores
            except Exception as e:
                book_errors[name] = str(e)
                book_outputs[name] = pd.DataFrame()

        # --- 4. Compute close panel for IC ---
        close_panel = fs.price_panel()

        # --- 5. Compute ICs ---
        book_ics: dict[str, float] = {}
        for name, scores in book_outputs.items():
            if scores.empty:
                book_ics[name] = 0.0
            else:
                h = BOOK_IC_HORIZONS.get(name, IC_HORIZON)
                book_ics[name] = _compute_book_ic(scores, close_panel, horizon=h)

        mean_ic = float(np.mean(list(book_ics.values())))

        # --- 6. Compute diversity ---
        avg_corr = _pairwise_book_correlation(book_outputs)

        # --- 7. Composite score ---
        composite = mean_ic - CORR_PENALTY * avg_corr

        # --- 8. Parameter count ---
        param_count = len(PARAM_REGISTRY)

        # --- 9. Signal count ---
        signal_count = _count_signals(book_outputs)

        # --- 10. Overfitting flags ---
        flags: list[str] = []
        for name, ic in book_ics.items():
            if abs(ic) > MAX_PLAUSIBLE_BOOK_IC:
                flags.append(f"SUSPICIOUS_IC:{name}={ic:.4f}")

        if avg_corr > MAX_AVG_CORR:
            flags.append(f"HIGH_CORRELATION:{avg_corr:.4f}")

        if param_count > PARAM_BUDGET:
            flags.append(f"PARAM_BUDGET_EXCEEDED:{param_count}/{PARAM_BUDGET}")

        prev_baseline = _read_previous_baseline()
        if prev_baseline is not None:
            delta = composite - prev_baseline
            # Flag if improvement is suspiciously large (>50% of |previous|)
            if abs(prev_baseline) > 1e-6 and delta > 0:
                jump_ratio = delta / abs(prev_baseline)
                if jump_ratio > 0.50:
                    flags.append(f"LARGE_IMPROVEMENT:{jump_ratio:.0%}_vs_prev")

        for name, err in book_errors.items():
            flags.append(f"BOOK_ERROR:{name}={err[:80]}")

        flag_str = "; ".join(flags) if flags else "NONE"

    finally:
        store.close()

    # --- Output ---
    print("--- AUTORESEARCH EVAL ---")
    print(f"timestamp: {timestamp}")
    print(f"test_status: {test_status}")
    if test_detail:
        print(f"test_detail: {test_detail[:200]}")
    for name in ["tfl", "tfs", "ctl", "cts"]:
        h = BOOK_IC_HORIZONS[name]
        print(f"{name}_ic ({h}d): {book_ics.get(name, 0.0):.6f}")
    print(f"mean_ic: {mean_ic:.6f}")
    print(f"avg_pairwise_corr: {avg_corr:.6f}")
    print(f"composite: {composite:.6f}")
    print(f"signal_count: {signal_count}")
    print(f"param_count: {param_count}")
    print(f"previous_best: {prev_baseline:.6f}" if prev_baseline is not None else "previous_best: NONE")
    print(f"is_period: {is_start} to {is_end}")
    print(f"flags: {flag_str}")
    print("--- END EVAL ---")


if __name__ == "__main__":
    evaluate()
