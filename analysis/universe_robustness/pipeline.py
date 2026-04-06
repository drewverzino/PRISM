"""Shared backtest helper for universe robustness validation scripts.

Extracts the full PRISM pipeline into a callable function so that LOAO, LOBO,
and frequency-sensitivity tests can all use the same logic without subprocess
overhead.

DB path:  resolves to <PRISM_MAIN>/data/prism.db  (main repo, not worktree)
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path setup — find the main PRISM repo (3 levels up from analysis/universe_robustness/)
# ---------------------------------------------------------------------------
_THIS = Path(__file__).resolve()
WORKTREE_ROOT = _THIS.parents[2]   # peaceful-black/
PRISM_MAIN    = _THIS.parents[5]   # Desktop/PRISM/

DB_PATH = PRISM_MAIN / "data" / "prism.db"
sys.path.insert(0, str(WORKTREE_ROOT))


# ---------------------------------------------------------------------------
# Imports from PRISM src
# ---------------------------------------------------------------------------
from src.data.store import DataStore
from src.data.features import FeatureStore
from src.signals.books.tfl import TFLBook
from src.signals.books.tfs import TFSBook
from src.signals.books.ctl import CTLBook
from src.signals.books.cts import CTSBook
from src.regime.rule_based import RuleBasedClassifier
from src.regime.hmm import RegimeHMM, build_hmm_features
from src.regime.blender import RegimeBlender
from src.portfolio.combiner import compute_net_forecast
from src.portfolio.conviction import compute_conviction
from src.portfolio.constructor import compute_target_weights, apply_granularity_filter
from src.portfolio.costs import DEFAULT_COST_BPS, compute_tiered_cost, compute_funding_carry
from src.portfolio.cusum import symmetric_cusum_filter


BOOKS = ["tfl", "tfs", "ctl", "cts"]


def _lobo_redistribution(regime_weights: pd.DataFrame, disabled: list[str]) -> pd.DataFrame:
    """Zero disabled books and proportionally renormalize remaining books.

    This tests 'if this book had never existed' (Option A, proportional
    redistribution) rather than just removing weight (which would under-
    allocate the total).

    The exposure_scalar column is NOT modified — it belongs to the regime
    meta-state, not the book allocation.
    """
    rw = regime_weights.copy()
    for book in disabled:
        if book in rw.columns:
            rw[book] = 0.0
    active = [b for b in BOOKS if b not in disabled]
    total = rw[active].sum(axis=1).clip(lower=1e-9)
    for col in active:
        rw[col] = rw[col] / total
    return rw


def _metrics(equity: list[float], rebal_step: int) -> dict[str, float]:
    """Annualised performance metrics from a NAV equity curve."""
    eq = pd.Series(equity, dtype=float)
    periods_per_year = 365.0 / rebal_step
    n_periods = len(eq) - 1
    years = n_periods / periods_per_year

    total_ret = eq.iloc[-1] / eq.iloc[0] - 1
    cagr = (1 + total_ret) ** (1 / max(years, 0.01)) - 1
    dd = (eq / eq.cummax() - 1).min()
    rets = eq.pct_change().dropna()
    sharpe = rets.mean() / (rets.std() + 1e-10) * np.sqrt(periods_per_year)
    calmar = cagr / abs(dd + 1e-10) if dd < 0 else 0.0

    return {
        "sharpe": round(float(sharpe), 4),
        "cagr": round(float(cagr), 4),
        "maxdd": round(float(dd), 4),
        "calmar": round(float(calmar), 4),
        "n_periods": int(n_periods),
        "years": round(float(years), 2),
    }


def run_backtest(
    symbols: list[str],
    disabled_books: list[str] | None = None,
    rebal_step: int = 7,
    nav: float = 20_000.0,
    start: str = "2022-01-01",
    db_path: Path | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Run the full PRISM pipeline for a given universe and book set.

    Parameters
    ----------
    symbols:
        Asset universe for this run (e.g. ``["BTC", "ETH", "SOL", "AVAX"]``).
    disabled_books:
        Books to remove.  Their regime weights are set to zero and
        redistributed proportionally to remaining books.
    rebal_step:
        Calendar days between rebalances.  7 = weekly (baseline).
        1 = daily, 14 = biweekly, 30 = monthly.
    nav:
        Starting portfolio value in USD.
    start:
        ISO-8601 start date.
    db_path:
        Override the default DB path (useful for testing).
    verbose:
        Print progress messages.

    Returns
    -------
    dict with keys: sharpe, cagr, maxdd, calmar, n_periods, years,
                    equity (pd.Series), weekly_returns (pd.Series).
    """
    if disabled_books is None:
        disabled_books = []
    if db_path is None:
        db_path = DB_PATH

    store = DataStore(db_path)
    try:
        end = pd.Timestamp.now().date().isoformat()
        fs = FeatureStore(store, symbols, start, end)

        if verbose:
            print(f"  Computing book signals for {symbols} …")

        book_classes = {"tfl": TFLBook, "tfs": TFSBook, "ctl": CTLBook, "cts": CTSBook}
        book_scores: dict[str, pd.DataFrame] = {}
        for name, cls in book_classes.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                book_scores[name] = cls().compute(fs)

        # CUSUM events (always from BTC returns, regardless of universe)
        btc_rets = fs.log_returns("BTC", horizon=1).dropna()
        cusum_events = symmetric_cusum_filter(btc_rets, threshold=0.05)

        if verbose:
            print("  Computing regime …")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rule_states = RuleBasedClassifier().compute(fs)
            features_hmm = build_hmm_features(fs)
            _, hmm_post = RegimeHMM(n_restarts=5).fit_predict(features_hmm)
        regime_weights = RegimeBlender().blend(rule_states, hmm_post.reindex(rule_states.index))

        # LOBO: zero disabled books, renorm remaining
        if disabled_books:
            regime_weights = _lobo_redistribution(regime_weights, disabled_books)
            # Also zero the disabled books' scores so signal-agreement modulation is correct
            for book in disabled_books:
                if book in book_scores:
                    book_scores[book] = book_scores[book].fillna(0) * 0.0

        net_forecast = compute_net_forecast(book_scores, regime_weights, cusum_events=cusum_events)
        conviction = compute_conviction(net_forecast, regime_weights, fs)

        # Rebalance dates
        dates = net_forecast.index[100:]
        rebal_dates = dates[::rebal_step]

        returns_panel = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
        funding_panel = pd.DataFrame({
            sym: fs.funding_rate(sym) * 3 * 365 for sym in symbols
        })

        periods_per_year = 365.0 / rebal_step
        current_nav = nav
        hwm = nav
        equity = [nav]
        prev_weights: pd.Series | None = None
        period_returns: list[float] = []

        if verbose:
            print(f"  Running {len(rebal_dates)} rebalances (step={rebal_step}d) …")

        for i, dt in enumerate(rebal_dates[:-1]):
            next_dt = rebal_dates[i + 1]

            forecasts_t = net_forecast.loc[dt]
            conviction_t = conviction.loc[dt]
            vol_t = pd.Series({
                sym: fs.parkinson_vol(sym, 21).reindex([dt]).iloc[0]
                if dt in fs.parkinson_vol(sym, 21).index else 0.5
                for sym in symbols
            })
            exposure = regime_weights.loc[dt, "exposure_scalar"] if dt in regime_weights.index else 0.7

            # Rolling avg pairwise correlation for diversification adjustment
            dt_idx = returns_panel.index.searchsorted(dt)
            if dt_idx >= 30:
                tail = returns_panel.iloc[dt_idx - 30:dt_idx].dropna(axis=1, how="all").dropna()
                if tail.shape[1] >= 2:
                    c = tail.corr().values.copy()
                    np.fill_diagonal(c, 0)
                    nn = c.shape[0]
                    avg_corr = c.sum() / (nn * (nn - 1)) if nn > 1 else 0.5
                else:
                    avg_corr = 0.5
            else:
                avg_corr = 0.5

            weights = compute_target_weights(
                forecasts_t, conviction_t, vol_t, nav=current_nav,
                exposure_scalar=exposure, avg_correlation=avg_corr,
            )
            weights = apply_granularity_filter(weights, current_nav)

            # Drawdown scaling (convex: max(0.10, (1 - DD/0.35)^1.5))
            if hwm > 0:
                dd_now = (current_nav / hwm) - 1
                if dd_now < 0:
                    ratio = dd_now / -0.35
                    if ratio >= 1.0:
                        dd_scale = 0.10
                    else:
                        dd_scale = float(np.clip(1.0 - ratio ** 1.5, 0.10, 1.0))
                    weights = weights * dd_scale

            # Period returns
            period_mask = (returns_panel.index > dt) & (returns_panel.index <= next_dt)
            period_rets = returns_panel.loc[period_mask]
            if period_rets.empty:
                equity.append(current_nav)
                period_returns.append(0.0)
                continue

            period_total = period_rets.sum()
            port_ret = sum(weights.get(sym, 0) * period_total.get(sym, 0) for sym in symbols)

            txn_cost = compute_tiered_cost(weights, prev_weights, DEFAULT_COST_BPS)

            fund_idx = funding_panel.index.searchsorted(dt, side="right") - 1
            fund_rates = (
                funding_panel.iloc[fund_idx]
                if fund_idx >= 0
                else pd.Series(0.0, index=symbols)
            )
            funding_pnl = compute_funding_carry(weights, fund_rates, periods_per_year=periods_per_year)

            net_ret = port_ret - txn_cost + funding_pnl
            current_nav = current_nav * (1 + net_ret)
            hwm = max(hwm, current_nav)
            equity.append(current_nav)
            period_returns.append(net_ret)
            prev_weights = weights.copy()

        result = _metrics(equity, rebal_step)
        result["equity"] = pd.Series(equity, index=rebal_dates[:len(equity)])
        result["period_returns"] = pd.Series(period_returns, index=rebal_dates[:len(period_returns)])
        return result

    finally:
        store.close()
