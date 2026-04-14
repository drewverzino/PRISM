"""Per-book signal diagnostics: IC asset coverage and P&L concentration.

Both checks are hard validation gates that run before the combined-strategy
CPCV/PBO/DSR sequence.  A failure in either blocks the full validation.

IC asset coverage gate
----------------------
For each book, computes the full-window Spearman IC between the book's
signal and the ic_horizon-day forward return for every asset in the
universe.  Passes if IC > 0 for at least ``coverage_threshold`` (default
60%) of assets with sufficient observations.

Rationale: a book that passes CPCV in aggregate may be driven entirely
by BTC and ETH while the strategy actively harms the other assets.  The
coverage check is orthogonal to CPCV — it surfaces asset-level breakdown
that portfolio-level gates miss entirely.

P&L concentration gate — two checks
-------------------------------------
Individual check: no single asset may account for more than
``individual_threshold`` (default 50%) of gross cumulative P&L.
Group check: the top ``n_top`` (default 3) assets together may not account
for more than ``group_threshold`` (default 70%) of gross cumulative P&L.

Why 50 / 70%?  At N=5 assets with equal P&L the split would be 20% / 60%.
The thresholds are 2.5× and 1.17× the equal-weight baselines respectively —
generous enough to tolerate natural variation in alpha distribution but
strict enough to catch the case where the strategy is effectively a
single-asset or twin-asset bet dressed up as a diversified portfolio.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


# ---------------------------------------------------------------------------
# IC asset coverage
# ---------------------------------------------------------------------------

def per_book_ic_coverage(
    book_signals: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    ic_horizon: int = 7,
    min_obs: int = 30,
    coverage_threshold: float = 0.60,
    fwd_returns: pd.DataFrame | None = None,
) -> dict:
    """Check that each book has positive IC for ≥coverage_threshold of assets.

    For each book × asset pair, computes the Spearman IC between the signal
    and the ic_horizon-day forward cumulative log return over the full
    available window. Passes if IC > 0 for at least coverage_threshold
    fraction of assets that have enough observations.

    This is a full-IS diagnostic — not a rolling IC used for position sizing.
    Lookahead in the forward return is intentional and expected here: we are
    evaluating historical predictive power, not generating a live signal.

    Parameters
    ----------
    book_signals:
        Dict of book_name → signal panel (dates × assets).
        Values should be in [-1, +1].
    returns_panel:
        Daily log return panel (dates × assets).
        Forward returns are derived from this.
    ic_horizon:
        Forward return horizon in days. Default 7 (weekly rebalance cadence).
    min_obs:
        Minimum valid (signal, return) pairs per asset for IC to count.
        Assets with fewer observations are excluded from the coverage ratio.
    coverage_threshold:
        Minimum fraction of assets with IC > 0. Default 0.60.

    Returns
    -------
    dict
        "passed": bool — True if ALL books pass the coverage threshold.
        "coverage_threshold": float.
        "book_results": dict[book_name, dict]:
            "coverage": float — fraction of assets with IC > 0.
            "n_valid_assets": int — assets with ≥ min_obs observations.
            "per_asset_ic": dict[asset, float | None].
            "passed": bool.
    """
    # h-day cumulative forward log return at time t:
    # rolling(h).sum() at t+h gives sum of daily returns from t+1 to t+h.
    # shift(-h) brings that value back to position t.
    if fwd_returns is None:
        fwd_returns = returns_panel.rolling(ic_horizon).sum().shift(-ic_horizon)

    book_results: dict[str, dict] = {}
    all_passed = True

    for book_name, signals in book_signals.items():
        # Only consider assets present in both the book panel and returns panel
        assets = [col for col in signals.columns if col in returns_panel.columns]
        per_asset_ic: dict[str, float | None] = {}

        # Align signals and fwd_returns to common index once, then use
        # numpy arrays for fast per-asset Spearman (avoids repeated
        # pandas dropna/intersection/loc overhead).
        _aligned_sig = signals[assets].reindex(fwd_returns.index)
        _aligned_fwd = fwd_returns[assets]
        for asset in assets:
            s_arr = _aligned_sig[asset].values
            f_arr = _aligned_fwd[asset].values
            mask = np.isfinite(s_arr) & np.isfinite(f_arr)
            n_valid_obs = int(mask.sum())
            if n_valid_obs < min_obs:
                per_asset_ic[asset] = None
                continue
            rho, _ = spearmanr(s_arr[mask], f_arr[mask])
            per_asset_ic[asset] = float(rho) if not np.isnan(rho) else None

        valid_ics = [v for v in per_asset_ic.values() if v is not None]
        n_valid = len(valid_ics)
        if n_valid == 0:
            coverage = 0.0
        else:
            n_positive = sum(1 for v in valid_ics if v > 0)
            coverage = n_positive / n_valid

        book_pass = coverage >= coverage_threshold
        if not book_pass:
            all_passed = False

        book_results[book_name] = {
            "coverage": coverage,
            "n_valid_assets": n_valid,
            "per_asset_ic": per_asset_ic,
            "passed": book_pass,
        }

    return {
        "passed": all_passed,
        "coverage_threshold": coverage_threshold,
        "book_results": book_results,
    }


# ---------------------------------------------------------------------------
# P&L concentration
# ---------------------------------------------------------------------------

def pnl_concentration(
    asset_pnl: pd.DataFrame,
    n_top: int = 3,
    group_threshold: float = 0.70,
    individual_threshold: float = 0.50,
) -> dict:
    """Hard gate: check individual and group P&L concentration.

    Two sub-checks, both must pass:

    Individual: the single largest |cumulative P&L| asset must not exceed
    ``individual_threshold`` of total gross P&L.  Catches a rogue asset
    that single-handedly drives the backtest.

    Group: the top ``n_top`` assets together must not exceed
    ``group_threshold`` of total gross P&L.  Catches a cluster of highly
    correlated bets presented as diversification.

    Parameters
    ----------
    asset_pnl:
        Per-asset signed P&L, shape (rebalance dates × assets).
    n_top:
        Number of assets in the group check. Default 3.
    group_threshold:
        Max allowed share for top-n assets combined. Default 0.70.
    individual_threshold:
        Max allowed share for the single top asset. Default 0.50.

    Returns
    -------
    dict
        "passed": bool — False if either sub-check fails.
        "group_concentrated": bool.
        "individual_concentrated": bool.
        "concentration_ratio": float — top-n share of gross P&L.
        "individual_ratio": float — top-1 share of gross P&L.
        "group_threshold": float.
        "individual_threshold": float.
        "top_assets": list[(asset, cumulative_pnl)] sorted by |pnl| desc.
        "individual_top_asset": (asset, cumulative_pnl) or None.
        "cumulative_pnl_per_asset": dict[asset, float].
    """
    cum_pnl = asset_pnl.sum(axis=0)
    gross_per_asset = cum_pnl.abs()
    total_gross = gross_per_asset.sum()

    if total_gross < 1e-10:
        return {
            "passed": True,
            "group_concentrated": False,
            "individual_concentrated": False,
            "concentration_ratio": 0.0,
            "individual_ratio": 0.0,
            "group_threshold": group_threshold,
            "individual_threshold": individual_threshold,
            "top_assets": [],
            "individual_top_asset": None,
            "cumulative_pnl_per_asset": cum_pnl.to_dict(),
        }

    sorted_assets = gross_per_asset.sort_values(ascending=False)

    # Individual check
    top1_asset = sorted_assets.index[0]
    individual_ratio = float(sorted_assets.iloc[0] / total_gross)
    individual_concentrated = individual_ratio > individual_threshold

    # Group check
    top_n = sorted_assets.iloc[:n_top]
    concentration_ratio = float(top_n.sum() / total_gross)
    group_concentrated = concentration_ratio > group_threshold

    return {
        "passed": not (group_concentrated or individual_concentrated),
        "group_concentrated": group_concentrated,
        "individual_concentrated": individual_concentrated,
        "concentration_ratio": concentration_ratio,
        "individual_ratio": individual_ratio,
        "group_threshold": group_threshold,
        "individual_threshold": individual_threshold,
        "top_assets": [(asset, float(cum_pnl[asset])) for asset in top_n.index],
        "individual_top_asset": (top1_asset, float(cum_pnl[top1_asset])),
        "cumulative_pnl_per_asset": cum_pnl.to_dict(),
    }


# ---------------------------------------------------------------------------
# Universe IC coverage gate (v4 per-asset routing aware)
# ---------------------------------------------------------------------------

def universe_ic_coverage(
    book_ic_results: dict,
    min_books_with_positive_ic: int = 1,
) -> dict:
    """Check that every asset has at least one book with positive IC.

    With per-asset IC routing, the relevant question is not whether a single
    book has edge across the whole universe, but whether every asset in the
    universe has at least one book it can be routed through.  An asset where
    ALL books have negative or missing IC will receive positions driven purely
    by noise — that is the failure mode this gate blocks.

    Parameters
    ----------
    book_ic_results : dict
        ``"book_results"`` sub-dict from :func:`per_book_ic_coverage`.
        Keys: book names. Values: dicts with ``"per_asset_ic"`` key.
    min_books_with_positive_ic : int
        Minimum number of books with IC > 0 for an asset to pass.
        Default 1 (at least one book has edge for this asset).

    Returns
    -------
    dict
        ``"passed"``: bool — True if ALL assets meet the minimum.
        ``"min_books_required"``: int.
        ``"per_asset"``: dict[asset, dict]:
            ``"n_positive_books"``: int.
            ``"positive_books"``: list[str].
            ``"passed"``: bool.
        ``"failed_assets"``: list[str].
    """
    # Collect all assets across all books
    all_assets: set[str] = set()
    for bres in book_ic_results.values():
        all_assets.update(bres["per_asset_ic"].keys())

    per_asset: dict[str, dict] = {}
    for asset in sorted(all_assets):
        positive_books = []
        for book_name, bres in book_ic_results.items():
            ic = bres["per_asset_ic"].get(asset)
            if ic is not None and ic > 0:
                positive_books.append(book_name)
        n_pos = len(positive_books)
        per_asset[asset] = {
            "n_positive_books": n_pos,
            "positive_books": positive_books,
            "passed": n_pos >= min_books_with_positive_ic,
        }

    failed = [a for a, r in per_asset.items() if not r["passed"]]
    return {
        "passed": len(failed) == 0,
        "min_books_required": min_books_with_positive_ic,
        "per_asset": per_asset,
        "failed_assets": failed,
    }


# ---------------------------------------------------------------------------
# Signal-weighted P&L attribution helper
# ---------------------------------------------------------------------------

def compute_signal_pnl_attribution(
    net_forecast: pd.DataFrame,
    returns_panel: pd.DataFrame,
    rebal_freq: int = 7,
) -> pd.DataFrame:
    """Simplified per-asset P&L attribution for concentration analysis.

    Uses unit-scaled (unweighted) signals rather than full vol-targeted
    positions. Ignores conviction, vol targeting, transaction costs.
    Sufficient for identifying which assets dominate P&L attribution.

    Parameters
    ----------
    net_forecast:
        Net signed forecast panel (dates × assets), values in [-1, +1].
        Typically the equal-weight average of all book signals.
    returns_panel:
        Daily log return panel (dates × assets).
    rebal_freq:
        Rebalance frequency in rows of net_forecast.index. Default 7.

    Returns
    -------
    pd.DataFrame
        Per-asset P&L, shape (n_rebalance_periods × assets).
        Index: rebalance dates. Columns: asset names.
    """
    all_dates = net_forecast.index
    rebal_dates = all_dates[::rebal_freq]

    rows = []
    for i, dt in enumerate(rebal_dates[:-1]):
        next_dt = rebal_dates[i + 1]
        weights = net_forecast.loc[dt]

        # Cumulative returns from this rebalance date to the next (exclusive of dt)
        mask = (returns_panel.index > dt) & (returns_panel.index <= next_dt)
        period_ret = returns_panel.loc[mask].sum()

        common = weights.index.intersection(period_ret.index)
        pnl_row = {
            asset: float(weights[asset]) * float(period_ret.get(asset, 0.0))
            for asset in common
        }
        rows.append(pnl_row)

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows, index=rebal_dates[: len(rows)])
