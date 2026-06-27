"""PRISM Autoresearch — Tier 2 Robustness Evaluation Harness.

Computes IC decay curves, rolling IC stability, and signal churn for all
four signal books.  Intended to be run after any experiment marked 'keep' by
the Tier 1 evaluate.py harness.

Metrics
-------
1. IC Decay Curve  — Spearman rank IC at horizons [1d, 3d, 7d, 14d, 28d].
2. Rolling IC Stability — 63-day rolling IC: mean, std, % of windows positive.
3. Signal Churn — Average absolute week-to-week change in raw signal SCORES
   (NOT traded portfolio turnover), annualized (×52). A signal-stability screen.

Flag thresholds
---------------
IC_HORIZON_CONCENTRATED : 7d IC > 3× average of other horizons
IC_UNSTABLE             : rolling IC std > 2× |mean IC|
IC_RARELY_POSITIVE      : < 40% of rolling windows have IC > 0
HIGH_SIGNAL_CHURN       : annualized signal-score churn > 500%

Output
------
Machine-parseable block between --- AUTORESEARCH TIER2 --- / --- END TIER2 ---
delimiters, matching the stdout convention from evaluate.py.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from autoresearch.evaluate import BOOK_IC_HORIZONS  # noqa: E402 — book-specific IC horizons
from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.signals.books.ct import CTBook  # noqa: E402
from src.signals.books.fc import FCBook  # noqa: E402
from src.signals.books.tf import TFBook  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
IS_FRACTION = 0.80  # first 80% of data is in-sample (mirrors evaluate.py)

IC_HORIZONS = [1, 3, 7, 14, 28]  # days
ROLLING_IC_WINDOW = 63  # days

# Weekly rebalance: signal changes measured week-to-week (5 trading days)
SIGNAL_CHURN_STEP = 5  # days between rebalance observations
TRADING_WEEKS_PER_YEAR = 52

# Flag thresholds
HORIZON_CONCENTRATION_RATIO = 3.0   # 7d IC > 3× mean of other horizons
IC_UNSTABLE_RATIO = 2.0             # rolling std > 2× |mean IC|
IC_RARELY_POSITIVE_THRESHOLD = 0.40  # < 40% windows positive
HIGH_SIGNAL_CHURN_THRESHOLD = 5.0       # annualized > 500% (expressed as decimal)

# All v4 books apply to all assets; BTC/ETH-only features return NaN for alts
# and are handled by IC weighting renormalization. No SHORT_ONLY_BOOKS in v4.


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

class ICDecay(NamedTuple):
    h1: float
    h3: float
    h7: float
    h14: float
    h28: float


class RollingICStats(NamedTuple):
    mean: float
    std: float
    pct_positive: float


class BookRobustnessResult(NamedTuple):
    ic_decay: ICDecay
    rolling_ic: RollingICStats
    signal_churn: float  # annualized signal-score churn (decimal; 1.0 = 100%/yr)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _compute_ic_at_horizon(
    book_scores: pd.DataFrame,
    close_panel: pd.DataFrame,
    horizon: int,
) -> float:
    """Mean cross-symbol Spearman rank IC at a given forward-return horizon.

    Mirrors the pattern in evaluate.py's _compute_book_ic but parameterised
    by horizon.

    Parameters
    ----------
    book_scores:
        DataFrame of shape (dates × symbols) with signal values in [-1, +1].
    close_panel:
        Daily close price panel, same date index as book_scores.
    horizon:
        Forward-return horizon in days.

    Returns
    -------
    float
        Mean IC across symbols; 0.0 if fewer than 2 symbols have ≥30 obs.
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


def _compute_rolling_ic_stats(
    book_scores: pd.DataFrame,
    close_panel: pd.DataFrame,
    window: int = ROLLING_IC_WINDOW,
    horizon: int = 7,
) -> RollingICStats:
    """Compute rolling IC statistics using a fixed-width window.

    For each rolling window of `window` days, compute the cross-symbol mean
    Spearman IC.  Returns mean, std, and fraction of windows with IC > 0.

    Strategy: compute a single cross-symbol IC series over time by taking the
    cross-sectional Spearman rank correlation between the signal vector
    (one value per symbol) and the forward-return vector at each date.  Then
    smooth this IC series with a `window`-day rolling mean.

    Parameters
    ----------
    book_scores:
        DataFrame of shape (dates × symbols).
    close_panel:
        Daily close price panel.
    window:
        Rolling window in days.
    horizon:
        Forward-return horizon in days.

    Returns
    -------
    RollingICStats
        mean, std, pct_positive of the rolling IC series.
    """
    fwd_ret = close_panel.pct_change(horizon).shift(-horizon)

    # Align to symbols that appear in both panels
    common_syms = [s for s in book_scores.columns if s in fwd_ret.columns]
    if len(common_syms) < 2:
        return RollingICStats(mean=0.0, std=0.0, pct_positive=0.0)

    sig_panel = book_scores[common_syms]
    fwd_panel = fwd_ret[common_syms]

    # Common date index (after forward shift, last `horizon` rows of fwd are NaN)
    common_dates = sig_panel.index.intersection(fwd_panel.index)
    sig_panel = sig_panel.loc[common_dates]
    fwd_panel = fwd_panel.loc[common_dates]

    # Cross-sectional IC per date: Spearman corr across symbols
    daily_ic: list[float] = []
    daily_index: list = []

    for date in common_dates:
        s_row = sig_panel.loc[date].dropna()
        f_row = fwd_panel.loc[date].reindex(s_row.index).dropna()
        overlap_syms = s_row.index.intersection(f_row.index)
        if len(overlap_syms) < 2:
            continue
        rho, _ = spearmanr(s_row.loc[overlap_syms], f_row.loc[overlap_syms])
        if not np.isnan(rho):
            daily_ic.append(rho)
            daily_index.append(date)

    if len(daily_ic) < window:
        # Not enough observations for a rolling window; fall back to full-series stats
        ic_arr = np.array(daily_ic)
        if len(ic_arr) == 0:
            return RollingICStats(mean=0.0, std=0.0, pct_positive=0.0)
        return RollingICStats(
            mean=float(np.mean(ic_arr)),
            std=float(np.std(ic_arr, ddof=1)) if len(ic_arr) > 1 else 0.0,
            pct_positive=float(np.mean(ic_arr > 0)),
        )

    ic_series = pd.Series(daily_ic, index=daily_index)
    rolling = ic_series.rolling(window, min_periods=max(1, window // 2))
    rolling_mean = rolling.mean().dropna()

    if rolling_mean.empty:
        return RollingICStats(mean=0.0, std=0.0, pct_positive=0.0)

    vals = rolling_mean.values
    return RollingICStats(
        mean=float(np.mean(vals)),
        std=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        pct_positive=float(np.mean(vals > 0)),
    )


def _compute_signal_churn(
    book_scores: pd.DataFrame,
    step: int = SIGNAL_CHURN_STEP,
) -> float:
    """Annualized average absolute week-to-week change in raw signal SCORES.

    This is signal churn (a signal-stability diagnostic), NOT traded portfolio
    turnover — it diffs book scores in [-1,+1], never executed weights, and is
    not on the transaction-cost Δw basis. Samples the signal panel at every
    `step`-day interval (mimicking weekly rebalances) and computes the mean
    absolute change per step.  Multiplies by TRADING_WEEKS_PER_YEAR to annualize.

    Parameters
    ----------
    book_scores:
        DataFrame of shape (dates × symbols).
    step:
        Number of days between rebalance observations.

    Returns
    -------
    float
        Annualized mean absolute change in signal (decimal; 1.0 = 100%).
        Returns 0.0 if insufficient data.
    """
    if book_scores.empty or len(book_scores) < step + 1:
        return 0.0

    # Sample at rebalance frequency
    sampled = book_scores.iloc[::step]
    if len(sampled) < 2:
        return 0.0

    abs_changes = sampled.diff().abs()

    # Mean across all (date, symbol) cells, ignoring NaN
    mean_abs_change = float(abs_changes.stack().mean())
    if np.isnan(mean_abs_change):
        return 0.0

    return mean_abs_change * TRADING_WEEKS_PER_YEAR


def _compute_book_robustness(
    book_scores: pd.DataFrame,
    close_panel: pd.DataFrame,
    rolling_horizon: int = 7,
) -> BookRobustnessResult:
    """Compute all three robustness metrics for a single book.

    rolling_horizon: the IC horizon at which rolling IC stability is measured.
    Should match the book's evaluation horizon from BOOK_IC_HORIZONS so that
    Tier 2 rolling IC is consistent with Tier 1 point IC measurement.
    """
    ic_decay = ICDecay(
        h1=_compute_ic_at_horizon(book_scores, close_panel, 1),
        h3=_compute_ic_at_horizon(book_scores, close_panel, 3),
        h7=_compute_ic_at_horizon(book_scores, close_panel, 7),
        h14=_compute_ic_at_horizon(book_scores, close_panel, 14),
        h28=_compute_ic_at_horizon(book_scores, close_panel, 28),
    )
    rolling_ic = _compute_rolling_ic_stats(book_scores, close_panel, horizon=rolling_horizon)
    signal_churn = _compute_signal_churn(book_scores)

    return BookRobustnessResult(
        ic_decay=ic_decay,
        rolling_ic=rolling_ic,
        signal_churn=signal_churn,
    )


def _detect_flags(
    book_name: str,
    result: BookRobustnessResult,
) -> list[str]:
    """Detect robustness flags for a single book result."""
    flags: list[str] = []
    ic = result.ic_decay
    rolling = result.rolling_ic

    # IC_HORIZON_CONCENTRATED: 7d IC > 3x average of other horizons
    other_horizons = [ic.h1, ic.h3, ic.h14, ic.h28]
    other_nonzero = [abs(h) for h in other_horizons if abs(h) > 1e-9]
    if other_nonzero and abs(ic.h7) > HORIZON_CONCENTRATION_RATIO * np.mean(other_nonzero):
        flags.append(
            f"IC_HORIZON_CONCENTRATED:{book_name} "
            f"7d={ic.h7:.4f} vs others_mean={np.mean(other_nonzero):.4f}"
        )

    # IC_UNSTABLE: rolling std > 2× |mean IC|
    if abs(rolling.mean) > 1e-9 and rolling.std > IC_UNSTABLE_RATIO * abs(rolling.mean):
        flags.append(
            f"IC_UNSTABLE:{book_name} "
            f"std={rolling.std:.4f} mean={rolling.mean:.4f}"
        )

    # IC_RARELY_POSITIVE: < 40% of rolling windows positive
    if rolling.pct_positive < IC_RARELY_POSITIVE_THRESHOLD:
        flags.append(
            f"IC_RARELY_POSITIVE:{book_name} "
            f"pct_pos={rolling.pct_positive:.3f}"
        )

    # HIGH_SIGNAL_CHURN: annualized signal-score churn > 500%
    if result.signal_churn > HIGH_SIGNAL_CHURN_THRESHOLD:
        flags.append(
            f"HIGH_SIGNAL_CHURN:{book_name} "
            f"ann={result.signal_churn:.2f} (>{HIGH_SIGNAL_CHURN_THRESHOLD:.0f}x)"
        )

    return flags


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate_robustness() -> None:
    """Run the Tier 2 robustness evaluation and print results to stdout."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")

    store = DataStore(DB_PATH)
    try:
        # --- Determine IS date range (mirrors evaluate.py exactly) ---
        ohlcv = store.query("ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01")
        if ohlcv.empty:
            print("--- AUTORESEARCH TIER2 ---")
            print(f"timestamp: {timestamp}")
            print("ERROR: No OHLCV data found in database. Run data backfill first.")
            print("--- END TIER2 ---")
            return

        all_dates = sorted(ohlcv.index.unique())
        is_cutoff_idx = int(len(all_dates) * IS_FRACTION)
        is_start = (
            str(all_dates[0].date())
            if hasattr(all_dates[0], "date")
            else str(all_dates[0])
        )
        is_end = (
            str(all_dates[is_cutoff_idx].date())
            if hasattr(all_dates[is_cutoff_idx], "date")
            else str(all_dates[is_cutoff_idx])
        )

        fs = FeatureStore(store, DEFAULT_SYMBOLS, is_start, is_end)

        # --- Run all three v4 books (try cache from Tier 1 first) ---
        book_outputs: dict[str, pd.DataFrame] = {}
        book_errors: dict[str, str] = {}

        try:
            from autoresearch._book_cache import load_book_scores
            cached = load_book_scores(DEFAULT_SYMBOLS, is_start, is_end)
        except Exception:
            cached = None

        if cached is not None and all(k in cached for k in ("tf", "ct", "fc")):
            book_outputs = cached
        else:
            books = {
                "tf": TFBook(),
                "ct": CTBook(),
                "fc": FCBook(),
            }
            for name, book in books.items():
                try:
                    scores = book.compute(fs)
                    book_outputs[name] = scores
                except Exception as exc:
                    book_errors[name] = str(exc)
                    book_outputs[name] = pd.DataFrame()

        # --- Close price panel for IC computation ---
        close_panel = fs.price_panel()

        # --- Compute robustness metrics per book ---
        results: dict[str, BookRobustnessResult] = {}
        for name, scores in book_outputs.items():
            if scores.empty:
                # Use zero-filled placeholder so output block is always complete
                results[name] = BookRobustnessResult(
                    ic_decay=ICDecay(0.0, 0.0, 0.0, 0.0, 0.0),
                    rolling_ic=RollingICStats(0.0, 0.0, 0.0),
                    signal_churn=0.0,
                )
            else:
                # Use book-specific IC horizon for rolling IC — mirrors Tier 1 evaluation.
                rolling_h = BOOK_IC_HORIZONS.get(name, 7)
                results[name] = _compute_book_robustness(scores, close_panel, rolling_horizon=rolling_h)

        # --- Detect flags ---
        all_flags: list[str] = []
        for name, result in results.items():
            all_flags.extend(_detect_flags(name, result))
        for name, err in book_errors.items():
            all_flags.append(f"BOOK_ERROR:{name}={err[:80]}")

        flag_str = "; ".join(all_flags) if all_flags else "NONE"

    finally:
        store.close()

    # --- Emit machine-parseable output block ---
    print("--- AUTORESEARCH TIER2 ---")
    print(f"timestamp: {timestamp}")
    print(f"is_period: {is_start} to {is_end}")

    for name in ("tf", "ct", "fc"):
        r = results[name]
        ic = r.ic_decay
        ri = r.rolling_ic
        print(
            f"{name}_ic_decay: "
            f"1d={ic.h1:.6f} "
            f"3d={ic.h3:.6f} "
            f"7d={ic.h7:.6f} "
            f"14d={ic.h14:.6f} "
            f"28d={ic.h28:.6f}"
        )
        print(
            f"{name}_rolling_ic: "
            f"mean={ri.mean:.6f} "
            f"std={ri.std:.6f} "
            f"pct_pos={ri.pct_positive:.3f}"
        )
        print(f"{name}_signal_churn: {r.signal_churn:.4f}")

    print(f"flags: {flag_str}")
    print("--- END TIER2 ---")


if __name__ == "__main__":
    evaluate_robustness()
