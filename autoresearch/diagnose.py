"""PRISM Autoresearch — Diagnostic Toolkit.

Runs 7 portfolio and signal analyses to orient the autoresearch agent at the
start of Phase 0 (Orient) before any experiments are proposed. Outputs a
structured markdown report and JSON summary to autoresearch/notes/.

Analyses
--------
1. Vol utilization — how much of the 15% target vol is actually used, and why
2. Drawdown attribution — which drawdowns occurred and in which regimes
3. Regime PnL decomposition — per-regime Sharpe, CAGR, time share
4. Signal contribution per book — marginal Sharpe from leave-one-out ablation
5. IC natural horizons — per-book Spearman IC at [1,3,7,14,28] days
6. Dead weight detection — signals with negative marginal Sharpe AND low IC
7. Cross-book correlation — full-sample and regime-conditional |Spearman| corr

Usage
-----
    uv run python autoresearch/diagnose.py

This module is read-only: it never modifies signal code, weights, or parameters.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# ---------------------------------------------------------------------------
# Project root on path
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
REGIME_NAMES: dict[int, str] = {0: "trending", 1: "choppy", 2: "stress"}
VOL_TARGET: float = 0.15
PERIODS_PER_YEAR: float = 52.0
DD_THRESHOLD: float = 0.05
BOOK_IC_HORIZONS: dict[str, int] = {"tfl": 7, "tfs": 3, "ctl": 7, "cts": 28}
IC_HORIZONS: list[int] = [1, 3, 7, 14, 28]
NOTES_DIR: Path = Path(__file__).resolve().parent / "notes"

# Correlation flag threshold (per book pair, per regime)
CROSS_BOOK_CORR_FLAG: float = 0.15


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _annualized_sharpe(returns: np.ndarray) -> float:
    if len(returns) < 2 or np.std(returns) < 1e-10:
        return 0.0
    return float(np.mean(returns) / np.std(returns) * np.sqrt(PERIODS_PER_YEAR))


def _cagr(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return 0.0
    n_years = len(returns) / PERIODS_PER_YEAR
    cum = float(np.exp(np.sum(returns)))
    if cum <= 0 or n_years <= 0:
        return 0.0
    return float(cum ** (1.0 / n_years) - 1.0)


def _max_drawdown(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return 0.0
    cum = np.exp(np.cumsum(returns))
    running_max = np.maximum.accumulate(cum)
    dd = cum / running_max - 1.0
    return float(np.min(dd))


def _realized_vol(returns: np.ndarray) -> float:
    if len(returns) < 2:
        return 0.0
    return float(np.std(returns) * np.sqrt(PERIODS_PER_YEAR))


# ---------------------------------------------------------------------------
# Analysis 1: Vol utilization
# ---------------------------------------------------------------------------

def vol_utilization_analysis(
    realized_vol: float,
    target_vol: float,
    regime_labels: pd.Series,
    weekly_returns: pd.Series,
    mean_abs_forecast: float,
    mean_conviction: float,
    mean_exposure_scalar: float,
    mean_abs_weight: float,
    pct_granularity_killed: float,
    pct_cusum_zeroed: float,
) -> dict:
    """Analyse how much of the vol target is consumed and where vol is lost.

    Parameters
    ----------
    realized_vol:
        Annualized realized vol of the weekly_returns series.
    target_vol:
        Portfolio vol target (0.15).
    regime_labels:
        Daily dominant-book regime label (pd.Series indexed by date).
    weekly_returns:
        Net-of-cost weekly log-returns (pd.Series indexed by rebalance dates).
    mean_abs_forecast:
        Mean |net_forecast| across all dates and symbols.
    mean_conviction:
        Mean conviction value.
    mean_exposure_scalar:
        Mean exposure scalar at rebalance dates.
    mean_abs_weight:
        Mean |target weight| per rebalance period (summed across assets).
    pct_granularity_killed:
        Fraction of position slots zeroed by granularity filter.
    pct_cusum_zeroed:
        Fraction of daily dates where CTL/CTS weight is zeroed by CUSUM.

    Returns
    -------
    dict with keys: target_vol, realized_vol, utilization, by_regime,
                    sizing_chain
    """
    utilization = realized_vol / target_vol if target_vol > 1e-9 else 0.0

    # Per-regime realized vol
    by_regime: dict[str, float] = {}
    for regime_int, regime_name in REGIME_NAMES.items():
        # Map regime labels to dates: regime_labels is daily, weekly_returns is weekly
        # Align: for each weekly return date find the dominant regime up to that date
        if weekly_returns.empty or regime_labels.empty:
            by_regime[regime_name] = 0.0
            continue

        # For each rebalance date, look up regime label (forward-fill from daily)
        weekly_regime = regime_labels.reindex(weekly_returns.index, method="ffill")
        # Map dominant book to regime
        # regime_labels contains book names like "tfl", "ctl" not ints
        # Determine regime from book name
        book_to_regime = {
            "tfl": "trending",
            "tfs": "trending",
            "ctl": "choppy",
            "cts": "choppy",
        }
        # More precise: use regime_weights_df regime states — here approximate
        # by checking which book dominates (tfl dominant → trending/stress)
        # We'll use a simple heuristic: label by which group the dominant book falls in
        regime_mask = weekly_regime.map(book_to_regime) == regime_name
        subset = weekly_returns.loc[regime_mask.reindex(weekly_returns.index, fill_value=False)]
        if len(subset) >= 2:
            by_regime[regime_name] = _realized_vol(subset.values)
        else:
            by_regime[regime_name] = 0.0

    sizing_chain = {
        "mean_abs_forecast": mean_abs_forecast,
        "mean_conviction": mean_conviction,
        "mean_exposure_scalar": mean_exposure_scalar,
        "mean_abs_weight": mean_abs_weight,
        "pct_granularity_killed": pct_granularity_killed,
        "pct_cusum_zeroed": pct_cusum_zeroed,
    }

    return {
        "target_vol": target_vol,
        "realized_vol": realized_vol,
        "utilization": utilization,
        "by_regime": by_regime,
        "sizing_chain": sizing_chain,
    }


# ---------------------------------------------------------------------------
# Analysis 2: Drawdown attribution
# ---------------------------------------------------------------------------

def drawdown_attribution(
    weekly_returns: pd.Series,
    regime_labels: pd.Series,
    threshold: float = DD_THRESHOLD,
) -> list[dict]:
    """Find drawdown episodes and attribute each to its dominant regime.

    Parameters
    ----------
    weekly_returns:
        Net-of-cost weekly log-returns indexed by rebalance dates.
    regime_labels:
        Daily dominant-book regime label (pd.Series, daily frequency).
    threshold:
        Minimum drawdown depth to include (fraction, e.g. 0.05 = 5%).

    Returns
    -------
    list of dicts: each has start, end, depth, duration_weeks,
                   primary_regime, total_return
    """
    if weekly_returns.empty:
        return []

    rets = weekly_returns.values.astype(float)
    cum = np.exp(np.cumsum(rets))
    running_max = np.maximum.accumulate(cum)
    dd_series = cum / running_max - 1.0

    dates = weekly_returns.index

    # Align regime_labels to weekly dates
    weekly_regime = regime_labels.reindex(dates, method="ffill").fillna("unknown")

    results = []
    in_dd = False
    dd_start_idx = 0

    for i, dd in enumerate(dd_series):
        if not in_dd and dd < -threshold:
            in_dd = True
            dd_start_idx = i
        elif in_dd and dd >= -1e-4:
            # Drawdown ended
            episode_rets = rets[dd_start_idx:i]
            episode_regimes = weekly_regime.iloc[dd_start_idx:i]
            if len(episode_regimes) > 0:
                primary_regime = episode_regimes.mode().iloc[0]
            else:
                primary_regime = "unknown"
            depth = float(np.min(dd_series[dd_start_idx:i]))
            total_return = float(np.exp(np.sum(episode_rets)) - 1.0)

            results.append({
                "start": str(dates[dd_start_idx].date()) if hasattr(dates[dd_start_idx], "date") else str(dates[dd_start_idx]),
                "end": str(dates[i - 1].date()) if hasattr(dates[i - 1], "date") else str(dates[i - 1]),
                "depth": depth,
                "duration_weeks": i - dd_start_idx,
                "primary_regime": str(primary_regime),
                "total_return": total_return,
            })
            in_dd = False

    # Handle open drawdown at end of series
    if in_dd:
        episode_rets = rets[dd_start_idx:]
        episode_regimes = weekly_regime.iloc[dd_start_idx:]
        if len(episode_regimes) > 0:
            primary_regime = episode_regimes.mode().iloc[0]
        else:
            primary_regime = "unknown"
        depth = float(np.min(dd_series[dd_start_idx:]))
        total_return = float(np.exp(np.sum(episode_rets)) - 1.0)
        results.append({
            "start": str(dates[dd_start_idx].date()) if hasattr(dates[dd_start_idx], "date") else str(dates[dd_start_idx]),
            "end": str(dates[-1].date()) if hasattr(dates[-1], "date") else str(dates[-1]),
            "depth": depth,
            "duration_weeks": len(rets) - dd_start_idx,
            "primary_regime": str(primary_regime),
            "total_return": total_return,
        })

    return results


# ---------------------------------------------------------------------------
# Analysis 3: Regime PnL decomposition
# ---------------------------------------------------------------------------

def regime_pnl_decomposition(
    weekly_returns: pd.Series,
    regime_labels: pd.Series,
) -> dict[str, dict]:
    """Decompose PnL by regime state.

    Parameters
    ----------
    weekly_returns:
        Net-of-cost weekly log-returns indexed by rebalance dates.
    regime_labels:
        Daily dominant-book regime label (pd.Series, daily frequency).

    Returns
    -------
    dict mapping regime name -> {sharpe, cagr, max_dd, pct_time, pct_pnl}
    """
    if weekly_returns.empty:
        return {name: {"sharpe": 0.0, "cagr": 0.0, "max_dd": 0.0, "pct_time": 0.0, "pct_pnl": 0.0}
                for name in REGIME_NAMES.values()}

    # Map book names to regime names for the dominant-book approach
    book_to_regime = {
        "tfl": "trending",
        "tfs": "trending",
        "ctl": "choppy",
        "cts": "choppy",
    }

    weekly_regime = regime_labels.reindex(weekly_returns.index, method="ffill").fillna("unknown")
    weekly_regime_name = weekly_regime.map(book_to_regime).fillna("unknown")

    total_pnl = float(np.sum(weekly_returns.values))

    results: dict[str, dict] = {}
    for regime_name in REGIME_NAMES.values():
        mask = weekly_regime_name == regime_name
        subset = weekly_returns.loc[mask]
        n = int(mask.sum())
        pct_time = n / len(weekly_returns) if len(weekly_returns) > 0 else 0.0
        arr = subset.values.astype(float)
        regime_pnl = float(np.sum(arr)) if n > 0 else 0.0
        pct_pnl = regime_pnl / total_pnl if abs(total_pnl) > 1e-9 else 0.0

        results[regime_name] = {
            "sharpe": _annualized_sharpe(arr) if n >= 2 else 0.0,
            "cagr": _cagr(arr) if n >= 2 else 0.0,
            "max_dd": _max_drawdown(arr) if n >= 2 else 0.0,
            "pct_time": pct_time,
            "pct_pnl": pct_pnl,
        }

    return results


# ---------------------------------------------------------------------------
# Analysis 4: Signal contribution per book (leave-one-out)
# ---------------------------------------------------------------------------

def signal_contribution_per_book(
    baseline_sharpe: float,
    ablated_sharpes: dict[str, float],
) -> dict[str, dict]:
    """Compute marginal contribution of each book to the portfolio Sharpe.

    Parameters
    ----------
    baseline_sharpe:
        Full-pipeline Sharpe (all 4 books active).
    ablated_sharpes:
        Mapping book_name -> Sharpe when that book is zeroed out.

    Returns
    -------
    dict mapping book_name -> {marginal_sharpe, ablated_sharpe, rank}
    Where rank 1 = highest contributor.
    """
    results: dict[str, dict] = {}
    for book, ablated in ablated_sharpes.items():
        marginal = baseline_sharpe - ablated
        results[book] = {
            "marginal_sharpe": marginal,
            "ablated_sharpe": ablated,
        }

    # Rank by marginal_sharpe descending (rank 1 = best contributor)
    sorted_books = sorted(results.keys(), key=lambda b: results[b]["marginal_sharpe"], reverse=True)
    for rank, book in enumerate(sorted_books, start=1):
        results[book]["rank"] = rank

    return results


# ---------------------------------------------------------------------------
# Analysis 5: IC natural horizons
# ---------------------------------------------------------------------------

def ic_natural_horizons(
    book_scores: dict[str, pd.DataFrame],
    close_panel: pd.DataFrame,
) -> dict[str, dict]:
    """Compute Spearman IC at multiple horizons to find each book's natural decay.

    Parameters
    ----------
    book_scores:
        Mapping book_name -> DataFrame (dates x symbols), values in [-1, +1].
    close_panel:
        Close price panel (dates x symbols).

    Returns
    -------
    dict mapping book_name -> {
        ic_by_horizon: {h -> mean IC},
        peak_horizon: int,
        peak_ic: float,
        natural_horizon_ic: float  (IC at book's designated horizon from BOOK_IC_HORIZONS)
    }
    """
    results: dict[str, dict] = {}

    for book_name, scores in book_scores.items():
        if scores.empty:
            results[book_name] = {
                "ic_by_horizon": {h: 0.0 for h in IC_HORIZONS},
                "peak_horizon": IC_HORIZONS[0],
                "peak_ic": 0.0,
                "natural_horizon_ic": 0.0,
            }
            continue

        ic_by_horizon: dict[int, float] = {}
        for h in IC_HORIZONS:
            fwd_ret = close_panel.pct_change(h).shift(-h)
            ics: list[float] = []
            for sym in scores.columns:
                if sym not in fwd_ret.columns:
                    continue
                sig = scores[sym].dropna()
                fwd = fwd_ret[sym].reindex(sig.index).dropna()
                common = sig.index.intersection(fwd.index)
                if len(common) < 30:
                    continue
                rho, _ = spearmanr(sig.loc[common], fwd.loc[common])
                if not np.isnan(rho):
                    ics.append(rho)
            ic_by_horizon[h] = float(np.mean(ics)) if ics else 0.0

        # Peak horizon: horizon with highest absolute IC
        peak_h = max(ic_by_horizon, key=lambda h: abs(ic_by_horizon[h]))
        peak_ic = ic_by_horizon[peak_h]
        natural_h = BOOK_IC_HORIZONS.get(book_name, 7)
        natural_ic = ic_by_horizon.get(natural_h, 0.0)

        results[book_name] = {
            "ic_by_horizon": ic_by_horizon,
            "peak_horizon": peak_h,
            "peak_ic": peak_ic,
            "natural_horizon_ic": natural_ic,
        }

    return results


# ---------------------------------------------------------------------------
# Analysis 6: Dead weight detection
# ---------------------------------------------------------------------------

def dead_weight_detection(
    contributions: dict[str, dict],
    ic_data: dict[str, dict],
    marginal_threshold: float = 0.0,
    ic_threshold: float = 0.01,
) -> list[dict]:
    """Identify books with low marginal contribution AND low IC.

    Parameters
    ----------
    contributions:
        Output of signal_contribution_per_book.
    ic_data:
        Output of ic_natural_horizons (natural_horizon_ic used).
    marginal_threshold:
        Marginal Sharpe at or below this value is considered non-contributory.
        Default 0.0.
    ic_threshold:
        Natural-horizon IC below this value is considered noise-level.
        Default 0.01.

    Returns
    -------
    list of dicts: each has book, marginal_sharpe, natural_horizon_ic,
                   recommendation (REMOVE_CANDIDATE or INVESTIGATE)
    """
    flagged = []
    for book, contrib in contributions.items():
        marginal = contrib.get("marginal_sharpe", 0.0)
        natural_ic = ic_data.get(book, {}).get("natural_horizon_ic", 0.0)

        if marginal <= marginal_threshold and natural_ic < ic_threshold:
            recommendation = "REMOVE_CANDIDATE"
        elif marginal <= marginal_threshold:
            recommendation = "INVESTIGATE"
        else:
            continue

        flagged.append({
            "book": book,
            "marginal_sharpe": marginal,
            "natural_horizon_ic": natural_ic,
            "recommendation": recommendation,
        })

    return flagged


# ---------------------------------------------------------------------------
# Analysis 7: Cross-book correlation
# ---------------------------------------------------------------------------

def cross_book_correlation(
    book_scores: dict[str, pd.DataFrame],
    regime_labels: pd.Series,
) -> dict:
    """Compute pairwise |Spearman| correlations between book score series.

    Parameters
    ----------
    book_scores:
        Mapping book_name -> DataFrame (dates x symbols), values in [-1, +1].
    regime_labels:
        Daily dominant-book regime label.

    Returns
    -------
    dict with keys:
      full_sample: {(book_a, book_b): mean |corr|}
      by_regime: {regime_name: {(book_a, book_b): mean |corr|}}
      flags: list of str for any pair exceeding CROSS_BOOK_CORR_FLAG
    """
    books = list(book_scores.keys())
    pairs = [(books[i], books[j]) for i in range(len(books)) for j in range(i + 1, len(books))]

    def _pair_corr(df_a: pd.DataFrame, df_b: pd.DataFrame) -> float:
        common_cols = df_a.columns.intersection(df_b.columns)
        common_idx = df_a.index.intersection(df_b.index)
        if len(common_idx) < 30 or len(common_cols) == 0:
            return 0.0
        corrs = []
        for sym in common_cols:
            a = df_a.loc[common_idx, sym].dropna()
            b = df_b.loc[common_idx, sym].reindex(a.index).dropna()
            overlap = a.index.intersection(b.index)
            if len(overlap) < 30:
                continue
            rho, _ = spearmanr(a.loc[overlap], b.loc[overlap])
            if not np.isnan(rho):
                corrs.append(abs(rho))
        return float(np.mean(corrs)) if corrs else 0.0

    # Full-sample correlations
    full_sample: dict[str, float] = {}
    for a, b in pairs:
        if book_scores[a].empty or book_scores[b].empty:
            full_sample[f"{a}|{b}"] = 0.0
        else:
            full_sample[f"{a}|{b}"] = _pair_corr(book_scores[a], book_scores[b])

    # Regime-conditional correlations
    # Map book dominance labels to regime names
    book_to_regime = {
        "tfl": "trending",
        "tfs": "trending",
        "ctl": "choppy",
        "cts": "choppy",
    }

    by_regime: dict[str, dict[str, float]] = {}
    for regime_name in REGIME_NAMES.values():
        regime_mask = regime_labels.map(book_to_regime) == regime_name
        regime_dates = regime_labels.index[regime_mask]
        by_regime[regime_name] = {}
        for a, b in pairs:
            if book_scores[a].empty or book_scores[b].empty:
                by_regime[regime_name][f"{a}|{b}"] = 0.0
                continue
            df_a = book_scores[a].reindex(regime_dates).dropna(how="all")
            df_b = book_scores[b].reindex(regime_dates).dropna(how="all")
            by_regime[regime_name][f"{a}|{b}"] = _pair_corr(df_a, df_b)

    # Flag pairs exceeding threshold in any regime
    flags: list[str] = []
    for key, val in full_sample.items():
        if val > CROSS_BOOK_CORR_FLAG:
            flags.append(f"FULL_SAMPLE: {key} = {val:.3f} > {CROSS_BOOK_CORR_FLAG}")
    for regime_name, pairs_dict in by_regime.items():
        for key, val in pairs_dict.items():
            if val > CROSS_BOOK_CORR_FLAG:
                flags.append(f"{regime_name.upper()}: {key} = {val:.3f} > {CROSS_BOOK_CORR_FLAG}")

    return {
        "full_sample": full_sample,
        "by_regime": by_regime,
        "flags": flags,
    }


# ---------------------------------------------------------------------------
# Markdown formatting
# ---------------------------------------------------------------------------

def _format_diagnostic_md(results: dict) -> str:
    """Format all 7 diagnostic analyses into a markdown report."""
    lines = ["# PRISM Diagnostic Report", ""]
    lines.append(f"Generated: {results.get('timestamp', 'unknown')}")
    lines.append(f"IS period: {results.get('is_period', 'unknown')}")
    lines.append(f"Baseline Sharpe: {results.get('baseline_sharpe', 0.0):.4f}")
    lines.append(f"N weeks: {results.get('n_weeks', 0)}")
    lines.append("")

    # --- 1. Vol utilization ---
    lines.append("## 1. Vol Utilization")
    lines.append("")
    vu = results.get("vol_utilization", {})
    lines.append(f"| Metric | Value |")
    lines.append(f"|--------|-------|")
    lines.append(f"| Target vol | {vu.get('target_vol', 0.0):.1%} |")
    lines.append(f"| Realized vol | {vu.get('realized_vol', 0.0):.1%} |")
    lines.append(f"| Utilization | {vu.get('utilization', 0.0):.1%} |")
    lines.append("")
    lines.append("**By regime:**")
    by_regime = vu.get("by_regime", {})
    lines.append("| Regime | Realized Vol |")
    lines.append("|--------|-------------|")
    for rname, rvol in by_regime.items():
        lines.append(f"| {rname} | {rvol:.1%} |")
    lines.append("")
    lines.append("**Sizing chain:**")
    sc = vu.get("sizing_chain", {})
    lines.append("| Stage | Value |")
    lines.append("|-------|-------|")
    lines.append(f"| Mean |net forecast| | {sc.get('mean_abs_forecast', 0.0):.4f} |")
    lines.append(f"| Mean conviction | {sc.get('mean_conviction', 0.0):.4f} |")
    lines.append(f"| Mean exposure scalar | {sc.get('mean_exposure_scalar', 0.0):.4f} |")
    lines.append(f"| Mean |weight| per rebal | {sc.get('mean_abs_weight', 0.0):.4f} |")
    lines.append(f"| Granularity killed | {sc.get('pct_granularity_killed', 0.0):.1%} |")
    lines.append(f"| CUSUM zeroed | {sc.get('pct_cusum_zeroed', 0.0):.1%} |")
    lines.append("")

    # --- 2. Drawdown attribution ---
    lines.append("## 2. Drawdown Attribution")
    lines.append("")
    dds = results.get("drawdown_attribution", [])
    if dds:
        lines.append(f"| Start | End | Depth | Weeks | Primary Regime | Total Return |")
        lines.append(f"|-------|-----|-------|-------|----------------|-------------|")
        for dd in dds:
            lines.append(
                f"| {dd['start']} | {dd['end']} | {dd['depth']:.1%} | "
                f"{dd['duration_weeks']} | {dd['primary_regime']} | {dd['total_return']:.1%} |"
            )
    else:
        lines.append(f"_No drawdowns exceeded {DD_THRESHOLD:.0%} threshold._")
    lines.append("")

    # --- 3. Regime PnL decomposition ---
    lines.append("## 3. Regime PnL Decomposition")
    lines.append("")
    rdc = results.get("regime_pnl_decomposition", {})
    lines.append("| Regime | Sharpe | CAGR | Max DD | % Time | % PnL |")
    lines.append("|--------|--------|------|--------|--------|-------|")
    for rname, metrics in rdc.items():
        lines.append(
            f"| {rname} | {metrics.get('sharpe', 0.0):.2f} | "
            f"{metrics.get('cagr', 0.0):.1%} | {metrics.get('max_dd', 0.0):.1%} | "
            f"{metrics.get('pct_time', 0.0):.1%} | {metrics.get('pct_pnl', 0.0):.1%} |"
        )
    lines.append("")

    # --- 4. Signal contribution per book ---
    lines.append("## 4. Signal Contribution Per Book (Leave-One-Out)")
    lines.append("")
    contrib = results.get("signal_contribution", {})
    if contrib:
        baseline = results.get("baseline_sharpe", 0.0)
        lines.append(f"Baseline Sharpe: {baseline:.4f}")
        lines.append("")
        lines.append("| Book | Ablated Sharpe | Marginal Sharpe | Rank |")
        lines.append("|------|----------------|-----------------|------|")
        for book in ["tfl", "tfs", "ctl", "cts"]:
            if book in contrib:
                c = contrib[book]
                lines.append(
                    f"| {book.upper()} | {c.get('ablated_sharpe', 0.0):.4f} | "
                    f"{c.get('marginal_sharpe', 0.0):+.4f} | {c.get('rank', '-')} |"
                )
    lines.append("")

    # --- 5. IC natural horizons ---
    lines.append("## 5. IC Natural Horizons")
    lines.append("")
    ic_data = results.get("ic_natural_horizons", {})
    # Header with all horizons
    header = "| Book | " + " | ".join(f"{h}d IC" for h in IC_HORIZONS) + " | Peak H | Natural H IC |"
    sep = "|------|" + "--------|" * len(IC_HORIZONS) + "--------|-------------|"
    lines.append(header)
    lines.append(sep)
    for book in ["tfl", "tfs", "ctl", "cts"]:
        if book in ic_data:
            d = ic_data[book]
            ics = d.get("ic_by_horizon", {})
            ic_vals = " | ".join(f"{ics.get(h, 0.0):.4f}" for h in IC_HORIZONS)
            natural_h = BOOK_IC_HORIZONS.get(book, 7)
            lines.append(
                f"| {book.upper()} | {ic_vals} | {d.get('peak_horizon', '-')}d | "
                f"{d.get('natural_horizon_ic', 0.0):.4f} |"
            )
    lines.append("")

    # --- 6. Dead weight detection ---
    lines.append("## 6. Dead Weight Detection")
    lines.append("")
    dw = results.get("dead_weight", [])
    if dw:
        lines.append("| Book | Marginal Sharpe | Natural H IC | Recommendation |")
        lines.append("|------|-----------------|--------------|----------------|")
        for item in dw:
            lines.append(
                f"| {item['book'].upper()} | {item['marginal_sharpe']:+.4f} | "
                f"{item['natural_horizon_ic']:.4f} | **{item['recommendation']}** |"
            )
    else:
        lines.append("_No dead weight detected — all books contribute positively._")
    lines.append("")

    # --- 7. Cross-book correlation ---
    lines.append("## 7. Cross-Book Correlation")
    lines.append("")
    xbc = results.get("cross_book_correlation", {})
    full_sample = xbc.get("full_sample", {})
    by_regime = xbc.get("by_regime", {})
    flags = xbc.get("flags", [])

    lines.append("**Full-sample mean |Spearman| correlation:**")
    lines.append("")
    if full_sample:
        lines.append("| Pair | |Corr| |")
        lines.append("|------|--------|")
        for pair_key, val in full_sample.items():
            flag = " ⚠" if val > CROSS_BOOK_CORR_FLAG else ""
            lines.append(f"| {pair_key.upper()} | {val:.3f}{flag} |")
    lines.append("")

    lines.append("**Regime-conditional |Spearman| correlation:**")
    lines.append("")
    for regime_name, pairs_dict in by_regime.items():
        lines.append(f"_{regime_name}:_")
        if pairs_dict:
            lines.append("| Pair | |Corr| |")
            lines.append("|------|--------|")
            for pair_key, val in pairs_dict.items():
                flag = " ⚠" if val > CROSS_BOOK_CORR_FLAG else ""
                lines.append(f"| {pair_key.upper()} | {val:.3f}{flag} |")
        lines.append("")

    if flags:
        lines.append("**Flags (pairs exceeding 0.15 threshold):**")
        for f in flags:
            lines.append(f"- {f}")
    else:
        lines.append("_No correlation flags — all pairs below 0.15 threshold._")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main diagnostic runner
# ---------------------------------------------------------------------------

def run_diagnostics() -> dict:
    """Load data, run the pipeline, execute all 7 analyses, and write outputs.

    Writes:
      - autoresearch/notes/diagnostic.md
      - autoresearch/notes/diagnostic.json

    Returns
    -------
    dict
        Full results dict (same content as written to JSON).
    """
    from datetime import datetime, timezone

    # Deferred imports to avoid circular deps
    from src.config import DB_PATH, DEFAULT_SYMBOLS
    from src.data.features import FeatureStore
    from src.data.store import DataStore
    from src.portfolio.cusum import gate_ctlcts_on_cusum
    from autoresearch._pipeline import run_backtest_pipeline

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    print(f"PRISM Diagnostic Toolkit — {timestamp}")
    print("=" * 60)

    # --- Load data ---
    store = DataStore(DB_PATH)
    try:
        ohlcv = store.query("ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01")
        if ohlcv.empty:
            raise RuntimeError("No OHLCV data found. Run: uv run python -m src data backfill")

        all_dates = sorted(ohlcv.index.unique())
        is_cutoff_idx = int(len(all_dates) * 0.80)
        is_start = str(all_dates[0].date()) if hasattr(all_dates[0], "date") else str(all_dates[0])
        is_end = str(all_dates[is_cutoff_idx].date()) if hasattr(all_dates[is_cutoff_idx], "date") else str(all_dates[is_cutoff_idx])

        fs = FeatureStore(store, DEFAULT_SYMBOLS, is_start, is_end)
        symbols = list(DEFAULT_SYMBOLS)

        # --- Baseline pipeline ---
        print("\nRunning baseline pipeline...")
        result = run_backtest_pipeline(fs, symbols)

        weekly_returns = result.weekly_returns
        regime_labels = result.regime_labels
        book_scores = result.book_scores

        rets_arr = weekly_returns.values.astype(float)
        baseline_sharpe = float(
            np.mean(rets_arr) / np.std(rets_arr) * np.sqrt(PERIODS_PER_YEAR)
        ) if len(rets_arr) >= 2 and np.std(rets_arr) > 1e-10 else 0.0

        realized_vol = _realized_vol(rets_arr)

        # CUSUM zeroed fraction
        print("Computing CUSUM zeroed fraction...")
        ctl_scores = book_scores.get("ctl", pd.DataFrame())
        cts_scores = book_scores.get("cts", pd.DataFrame())
        if not ctl_scores.empty and not cts_scores.empty:
            ctl_gated, _ = gate_ctlcts_on_cusum(ctl_scores, cts_scores, result.cusum_events)
            n_total = ctl_gated.size
            n_zeroed = int((ctl_gated.abs() < 1e-9).values.sum())
            pct_cusum_zeroed = n_zeroed / n_total if n_total > 0 else 0.0
        else:
            pct_cusum_zeroed = 0.0

        close_panel = fs.price_panel()

        # --- Analysis 1: Vol utilization ---
        print("\nAnalysis 1/7: Vol utilization...")
        vol_util = vol_utilization_analysis(
            realized_vol=realized_vol,
            target_vol=VOL_TARGET,
            regime_labels=regime_labels,
            weekly_returns=weekly_returns,
            mean_abs_forecast=result.mean_abs_forecast,
            mean_conviction=result.mean_conviction,
            mean_exposure_scalar=result.mean_exposure_scalar,
            mean_abs_weight=result.mean_abs_weight,
            pct_granularity_killed=result.pct_granularity_killed,
            pct_cusum_zeroed=pct_cusum_zeroed,
        )

        # --- Analysis 2: Drawdown attribution ---
        print("Analysis 2/7: Drawdown attribution...")
        dd_attr = drawdown_attribution(weekly_returns, regime_labels)

        # --- Analysis 3: Regime PnL decomposition ---
        print("Analysis 3/7: Regime PnL decomposition...")
        regime_pnl = regime_pnl_decomposition(weekly_returns, regime_labels)

        # --- Analysis 4: Signal contribution (leave-one-out ablations) ---
        print("Analysis 4/7: Signal contribution (leave-one-out ablations)...")
        ablated_sharpes: dict[str, float] = {}
        for book_to_zero in ["tfl", "tfs", "ctl", "cts"]:
            print(f"  Ablating {book_to_zero}...")
            zeroed_scores = {
                name: (pd.DataFrame(0.0, index=df.index, columns=df.columns) if name == book_to_zero else df)
                for name, df in book_scores.items()
            }
            ablated_result = run_backtest_pipeline(fs, symbols, book_scores=zeroed_scores)
            ablated_arr = ablated_result.weekly_returns.values.astype(float)
            if len(ablated_arr) >= 2 and np.std(ablated_arr) > 1e-10:
                ablated_sharpe = float(
                    np.mean(ablated_arr) / np.std(ablated_arr) * np.sqrt(PERIODS_PER_YEAR)
                )
            else:
                ablated_sharpe = 0.0
            ablated_sharpes[book_to_zero] = ablated_sharpe

        contrib = signal_contribution_per_book(baseline_sharpe, ablated_sharpes)

        # --- Analysis 5: IC natural horizons ---
        print("Analysis 5/7: IC natural horizons...")
        ic_nat = ic_natural_horizons(book_scores, close_panel)

        # --- Analysis 6: Dead weight detection ---
        print("Analysis 6/7: Dead weight detection...")
        dead_weight = dead_weight_detection(contrib, ic_nat)

        # --- Analysis 7: Cross-book correlation ---
        print("Analysis 7/7: Cross-book correlation...")
        xbc = cross_book_correlation(book_scores, regime_labels)

    finally:
        store.close()

    # --- Assemble results ---
    results = {
        "timestamp": timestamp,
        "is_period": f"{is_start} to {is_end}",
        "baseline_sharpe": baseline_sharpe,
        "n_weeks": result.n_weeks,
        "vol_utilization": vol_util,
        "drawdown_attribution": dd_attr,
        "regime_pnl_decomposition": regime_pnl,
        "signal_contribution": contrib,
        "ic_natural_horizons": ic_nat,
        "dead_weight": dead_weight,
        "cross_book_correlation": xbc,
    }

    # --- Write outputs ---
    NOTES_DIR.mkdir(parents=True, exist_ok=True)

    md_path = NOTES_DIR / "diagnostic.md"
    json_path = NOTES_DIR / "diagnostic.json"

    md_content = _format_diagnostic_md(results)
    md_path.write_text(md_content, encoding="utf-8")
    print(f"\nMarkdown report written: {md_path}")

    # JSON: convert ic_by_horizon keys to strings for JSON serialization
    def _serialize(obj):
        if isinstance(obj, dict):
            return {str(k): _serialize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_serialize(i) for i in obj]
        if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            return None
        return obj

    json_path.write_text(json.dumps(_serialize(results), indent=2), encoding="utf-8")
    print(f"JSON summary written:    {json_path}")

    # --- Print summary ---
    print("\n" + "=" * 60)
    print("DIAGNOSTIC SUMMARY")
    print("=" * 60)
    print(f"Baseline Sharpe:      {baseline_sharpe:.4f}")
    print(f"Vol utilization:      {vol_util['utilization']:.1%}  "
          f"({realized_vol:.1%} realized / {VOL_TARGET:.1%} target)")
    print(f"Drawdowns > {DD_THRESHOLD:.0%}:   {len(dd_attr)} episodes")
    print(f"Dead weight books:    {len(dead_weight)}")
    if dead_weight:
        for item in dead_weight:
            print(f"  - {item['book'].upper()}: {item['recommendation']}")
    if xbc["flags"]:
        print(f"Correlation flags:    {len(xbc['flags'])}")
        for flag in xbc["flags"]:
            print(f"  - {flag}")
    else:
        print("Correlation flags:    None")

    return results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_diagnostics()
