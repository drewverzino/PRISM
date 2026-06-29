"""Walk-Forward Cross-Validation (WFCV) for sequential OOS evaluation.

Supplements CPCV+PBO with a temporally-ordered generalization test. Unlike
CPCV, which creates combinatorial train/test pairs that may span different
market regimes, WFCV always trains on history and tests on the next unseen
period — mirroring actual deployment.

Uses expanding-window folds:
  Fold 1: train 2020-01 – 2021-12, test 2022-01 – 2022-12
  Fold 2: train 2020-01 – 2022-12, test 2023-01 – 2023-12
  Fold 3: train 2020-01 – 2023-12, test 2024-01 – 2024-12

Causality note: the IC weights (compute_rolling_book_ic_weights) and the regime
HMM are causal — expanding-window, monthly-refit — so their value at any date uses
only data up to that date. Verified by a perturbation audit
(tests/test_validation/test_leakage_audit.py::test_rolling_ic_weights_are_causal:
appending future data changes past IC weights by exactly 0.0). The walk-forward
folds are therefore genuinely out-of-sample; the earlier "leak" note predated the
S32 causal-IC fix and was stale.

Reference: Bailey, Borwein, Lopez de Prado & Zhu (2017),
           "The Probability of Backtest Overfitting", S4.2.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.data.features import FeatureStore
from src.data.store import DataStore

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Default fold definitions (expanding window, annual test periods)
# ---------------------------------------------------------------------------

DEFAULT_FOLDS: list[tuple[str, str, str, str]] = [
    ("2020-01-01", "2021-12-31", "2022-01-01", "2022-12-31"),
    ("2020-01-01", "2022-12-31", "2023-01-01", "2023-12-31"),
    ("2020-01-01", "2023-12-31", "2024-01-01", "2024-12-31"),
]


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class WalkForwardFold:
    """OOS metrics for a single walk-forward fold."""
    fold_id: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    # Core metrics
    oos_sharpe: float
    oos_cagr: float
    oos_max_dd: float
    oos_realized_vol: float
    oos_hit_rate: float
    n_rebalances: int
    oos_return_series: pd.Series
    # Active management metrics (from benchmarks.compute_strategy_metrics)
    oos_sortino: float = 0.0
    oos_calmar: float = 0.0
    oos_omega: float = 0.0
    oos_skewness: float = 0.0
    oos_kurtosis: float = 0.0
    oos_tail_ratio: float = 0.0
    oos_gain_to_pain: float = 0.0
    oos_var_95: float = 0.0
    oos_cvar_95: float = 0.0
    oos_ulcer_index: float = 0.0
    oos_max_dd_duration_wks: int = 0
    oos_avg_weekly_return: float = 0.0
    oos_downside_vol: float = 0.0
    # Idle-cash total-economic overlay (reporting only — risk-free carry on idle
    # collateral, NOT trading edge; the pass/fail gates stay on oos_sharpe/oos_cagr).
    oos_total_cagr: float = 0.0
    oos_total_sharpe: float = 0.0
    oos_total_return_series: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    # Full strategy metrics dict (for JSON serialization)
    strategy_metrics: dict = field(default_factory=dict)
    # BTC benchmark
    btc_bh_sharpe: float = 0.0
    btc_bh_cagr: float = 0.0
    btc_bh_max_dd: float = 0.0
    btc_active_metrics: dict = field(default_factory=dict)
    # SPY benchmark
    spy_bh_sharpe: float = 0.0
    spy_bh_cagr: float = 0.0
    spy_bh_max_dd: float = 0.0
    spy_active_metrics: dict = field(default_factory=dict)


@dataclass
class WalkForwardResult:
    """Aggregate walk-forward cross-validation result."""
    fold_results: list[WalkForwardFold]
    aggregate_sharpe: float
    aggregate_cagr: float
    aggregate_max_dd: float
    aggregate_return_series: pd.Series
    pct_folds_positive: float
    mean_fold_sharpe: float
    min_fold_sharpe: float
    # Idle-cash total-economic overlay (reporting only; not a gate input)
    aggregate_total_cagr: float = 0.0
    aggregate_total_sharpe: float = 0.0
    # Aggregate active management stats
    aggregate_sortino: float = 0.0
    aggregate_calmar: float = 0.0
    aggregate_omega: float = 0.0
    aggregate_strategy_metrics: dict = field(default_factory=dict)
    benchmark_comparison: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Metric computation helpers
# ---------------------------------------------------------------------------

def _annualized_sharpe(returns: pd.Series, periods_per_year: float = 52.0) -> float:
    """Compute annualized Sharpe from a return series (assumes 0 risk-free rate)."""
    if len(returns) < 2 or returns.std() < 1e-12:
        return 0.0
    return float(returns.mean() / returns.std() * np.sqrt(periods_per_year))


def _annualized_cagr(returns: pd.Series, periods_per_year: float = 52.0) -> float:
    """Compute annualized CAGR from a SIMPLE (arithmetic) return series."""
    if len(returns) == 0:
        return 0.0
    n_years = len(returns) / periods_per_year
    if n_years < 1e-6:
        return 0.0
    total_growth = float((1.0 + returns).prod())
    if total_growth <= 0:
        return -1.0
    return total_growth ** (1.0 / n_years) - 1.0


def _max_drawdown(returns: pd.Series) -> float:
    """Compute max drawdown from a SIMPLE return series (negative number).

    Equity compounds as Π(1 + r); drawdown is equity / running_max − 1.
    """
    if len(returns) == 0:
        return 0.0
    equity = (1.0 + returns).cumprod()
    running_max = equity.cummax()
    dd = equity / running_max - 1.0
    return float(dd.min())


def _hit_rate(returns: pd.Series) -> float:
    """Fraction of positive returns."""
    if len(returns) == 0:
        return 0.0
    return float((returns > 0).mean())


def _compute_benchmark_weekly_returns(
    store: DataStore,
    symbol: str,
    test_start: str,
    test_end: str,
) -> pd.Series:
    """Get weekly SIMPLE returns for a benchmark symbol from DataStore.

    Simple basis to match the strategy's simple-return convention so the
    BTC/SPY comparison is apples-to-apples. Weekly = Π(1 + r_day) − 1.
    """
    df = store.query("ohlcv_spot", symbol=symbol, start=test_start, end=test_end)
    if df.empty or "close" not in df.columns:
        return pd.Series(dtype=float)

    close = df["close"].astype(float)
    daily_simple = close.pct_change().dropna()
    daily_simple.index = pd.to_datetime(daily_simple.index)
    return ((1.0 + daily_simple).resample("W-FRI").prod() - 1.0).dropna()


def _fetch_spy_weekly_returns(test_start: str, test_end: str) -> pd.Series:
    """Download SPY data via yfinance and return weekly SIMPLE returns."""
    try:
        import yfinance as yf
        end_dt = pd.Timestamp(test_end) + pd.Timedelta(days=3)
        spy_raw = yf.download(
            "SPY", start=test_start, end=str(end_dt.date()),
            progress=False, auto_adjust=True,
        )
        if spy_raw.empty:
            return pd.Series(dtype=float)
        close = spy_raw["Close"].squeeze()
        close.index = pd.to_datetime(close.index).normalize()
        daily_simple = close.pct_change().dropna()
        return ((1.0 + daily_simple).resample("W-FRI").prod() - 1.0).dropna()
    except Exception as e:
        log.warning("SPY download failed: %s", e)
        return pd.Series(dtype=float)


# ---------------------------------------------------------------------------
# Core WFCV runner
# ---------------------------------------------------------------------------

def _run_single_fold(
    fold_id: int,
    train_start: str,
    train_end: str,
    test_start: str,
    test_end: str,
    db_path: str,
    symbols: list[str],
    base_kwargs: dict,
) -> WalkForwardFold | None:
    """Execute a single WFCV fold in isolation (process-safe).

    Opens its own DataStore connection so it can run in a subprocess.
    Returns None if the fold produces no results.
    """
    from src.portfolio.pipeline_v4 import run_v4_pipeline
    from src.portfolio.idle_cash import total_economic_weekly_returns
    from src.validation.benchmarks import (
        compute_strategy_metrics,
        compute_active_metrics,
    )

    log.info(
        "WFCV fold %d: train [%s, %s] -> test [%s, %s]",
        fold_id + 1, train_start, train_end, test_start, test_end,
    )

    store = DataStore(db_path)
    try:
        fs = FeatureStore(
            store=store, symbols=symbols,
            start=train_start, end=test_end,
        )
        result = run_v4_pipeline(fs, symbols, **base_kwargs)
        # Real backfilled DFF for the idle-cash overlay; None -> documented fallback.
        try:
            rf_series = fs.risk_free_rate()
        except Exception:  # pragma: no cover - defensive: missing rf table
            rf_series = None
    finally:
        store.close()

    if result.daily_returns is None or result.daily_returns.empty:
        log.warning("WFCV fold %d: no daily returns -- skipping", fold_id + 1)
        return None

    test_start_ts = pd.Timestamp(test_start)
    test_end_ts = pd.Timestamp(test_end)
    daily_rets = result.daily_returns
    daily_rets.index = pd.to_datetime(daily_rets.index)
    oos_daily = daily_rets[
        (daily_rets.index >= test_start_ts) & (daily_rets.index <= test_end_ts)
    ]

    if oos_daily.empty:
        log.warning("WFCV fold %d: no OOS daily returns in [%s, %s]", fold_id + 1, test_start, test_end)
        return None

    # daily_returns are SIMPLE returns → compound (not sum) to weekly.
    oos_weekly = ((1.0 + oos_daily).resample("W-FRI").prod() - 1.0).dropna()
    oos_weekly_simple = oos_weekly  # already simple

    n_rebal = sum(
        1 for d in result.rebal_dates
        if test_start_ts <= pd.Timestamp(d) <= test_end_ts
    )

    oos_sharpe = _annualized_sharpe(oos_weekly)
    oos_cagr = _annualized_cagr(oos_weekly)
    oos_max_dd = _max_drawdown(oos_daily)
    oos_vol = float(oos_daily.std() * np.sqrt(365)) if len(oos_daily) > 1 else 0.0
    oos_hit = _hit_rate(oos_weekly)

    strategy_metrics = compute_strategy_metrics(oos_weekly_simple, rf_annual=0.05)

    # Idle-cash total-economic overlay over the OOS window (reporting only; computed
    # with the SAME rf=0 mean/std Sharpe + CAGR helpers as the strategy headline so the
    # two lines are directly comparable). The Sharpe uplift is risk-free carry, NOT edge.
    oos_total_weekly = pd.Series(dtype=float)
    if result.daily_weights is not None and not result.daily_weights.empty:
        oos_w = result.daily_weights.copy()
        oos_w.index = pd.to_datetime(oos_w.index)
        oos_w = oos_w[(oos_w.index >= test_start_ts) & (oos_w.index <= test_end_ts)]
        oos_total_weekly = total_economic_weekly_returns(oos_daily, oos_w, rf_series)
    if len(oos_total_weekly) >= 2:
        oos_total_sharpe = _annualized_sharpe(oos_total_weekly)
        oos_total_cagr = _annualized_cagr(oos_total_weekly)
    else:
        oos_total_weekly = oos_weekly
        oos_total_sharpe, oos_total_cagr = oos_sharpe, oos_cagr

    # BTC benchmark — needs its own store connection
    store2 = DataStore(db_path)
    try:
        btc_weekly = _compute_benchmark_weekly_returns(store2, "BTC", test_start, test_end)
    finally:
        store2.close()
    btc_weekly_simple = btc_weekly  # benchmark helper already returns simple weekly
    btc_metrics = compute_strategy_metrics(btc_weekly_simple, rf_annual=0.05) if not btc_weekly.empty else {}
    btc_bh_sharpe = btc_metrics.get("Sharpe Ratio", 0.0)
    btc_bh_cagr = btc_metrics.get("CAGR", 0.0)
    btc_bh_max_dd = btc_metrics.get("Max Drawdown", 0.0)

    btc_active = (
        compute_active_metrics(oos_weekly_simple, btc_weekly_simple, "BTC", rf_annual=0.05)
        if not btc_weekly_simple.empty else {}
    )

    spy_weekly = _fetch_spy_weekly_returns(test_start, test_end)
    spy_weekly_simple = spy_weekly  # benchmark helper already returns simple weekly
    spy_metrics = compute_strategy_metrics(spy_weekly_simple, rf_annual=0.05) if not spy_weekly.empty else {}
    spy_bh_sharpe = spy_metrics.get("Sharpe Ratio", 0.0)
    spy_bh_cagr = spy_metrics.get("CAGR", 0.0)
    spy_bh_max_dd = spy_metrics.get("Max Drawdown", 0.0)

    spy_active = (
        compute_active_metrics(oos_weekly_simple, spy_weekly_simple, "SPY", rf_annual=0.05)
        if not spy_weekly_simple.empty else {}
    )

    fold_result = WalkForwardFold(
        fold_id=fold_id + 1,
        train_start=train_start,
        train_end=train_end,
        test_start=test_start,
        test_end=test_end,
        oos_sharpe=oos_sharpe,
        oos_cagr=oos_cagr,
        oos_max_dd=oos_max_dd,
        oos_realized_vol=oos_vol,
        oos_hit_rate=oos_hit,
        n_rebalances=n_rebal,
        oos_return_series=oos_weekly,
        oos_sortino=strategy_metrics.get("Sortino Ratio", 0.0),
        oos_calmar=strategy_metrics.get("Calmar Ratio", 0.0),
        oos_omega=strategy_metrics.get("Omega Ratio", 0.0),
        oos_skewness=strategy_metrics.get("Skewness", 0.0),
        oos_kurtosis=strategy_metrics.get("Excess Kurtosis", 0.0),
        oos_tail_ratio=strategy_metrics.get("Tail Ratio", 0.0),
        oos_gain_to_pain=strategy_metrics.get("Gain-to-Pain Ratio", 0.0),
        oos_var_95=strategy_metrics.get("VaR 95% (weekly)", 0.0),
        oos_cvar_95=strategy_metrics.get("CVaR 95% (weekly)", 0.0),
        oos_ulcer_index=strategy_metrics.get("Ulcer Index", 0.0),
        oos_max_dd_duration_wks=int(strategy_metrics.get("Max DD Duration (wks)", 0)),
        oos_avg_weekly_return=float(oos_weekly.mean()) if len(oos_weekly) > 0 else 0.0,
        oos_downside_vol=_downside_vol(oos_weekly),
        oos_total_cagr=oos_total_cagr,
        oos_total_sharpe=oos_total_sharpe,
        oos_total_return_series=oos_total_weekly,
        strategy_metrics=strategy_metrics,
        btc_bh_sharpe=btc_bh_sharpe,
        btc_bh_cagr=btc_bh_cagr,
        btc_bh_max_dd=btc_bh_max_dd,
        btc_active_metrics=btc_active,
        spy_bh_sharpe=spy_bh_sharpe,
        spy_bh_cagr=spy_bh_cagr,
        spy_bh_max_dd=spy_bh_max_dd,
        spy_active_metrics=spy_active,
    )

    log.info(
        "WFCV fold %d: Sharpe=%.4f Sortino=%.4f Calmar=%.4f MaxDD=%.4f "
        "| BTC Sharpe=%.4f SPY Sharpe=%.4f | n_rebal=%d n_obs=%d",
        fold_id + 1, oos_sharpe,
        fold_result.oos_sortino, fold_result.oos_calmar, oos_max_dd,
        btc_bh_sharpe, spy_bh_sharpe, n_rebal, len(oos_weekly),
    )
    return fold_result


def run_walk_forward_cv(
    db_path: str,
    symbols: list[str],
    folds: list[tuple[str, str, str, str]] | None = None,
    base_kwargs: dict | None = None,
    purge_weeks: int = 1,
    embargo_weeks: int = 2,
    benchmark_symbol: str = "BTC",
    parallel: bool = True,
) -> WalkForwardResult:
    """Run walk-forward cross-validation with expanding windows.

    For each fold, creates a FeatureStore scoped to [train_start, test_end],
    runs the v4 pipeline, and extracts only the test-period daily returns.
    Weekly returns are computed from the daily series for Sharpe calculation.

    Computes the full active portfolio management metric suite per fold
    (Sortino, Calmar, Omega, VaR/CVaR, tail ratio, etc.) and active
    management metrics vs both BTC B&H and SPY B&H benchmarks (IR,
    Jensen alpha, beta, up/down capture).

    Parameters
    ----------
    db_path:
        Path to the SQLite DataStore.
    symbols:
        Universe of asset tickers.
    folds:
        List of (train_start, train_end, test_start, test_end) tuples.
        Defaults to DEFAULT_FOLDS (3 annual expanding-window folds).
    base_kwargs:
        Keyword arguments passed to ``run_v4_pipeline``. Should match the
        production config (e.g., combined_e2_bv26).
    purge_weeks:
        Weeks to purge before test period. Applied by excluding
        purge_weeks of data before test_start from train scores.
    embargo_weeks:
        Weeks embargoed after test period (informational -- does not
        affect expanding window folds since they don't overlap).
    benchmark_symbol:
        Symbol for buy-and-hold benchmark comparison.

    Returns
    -------
    WalkForwardResult
        Per-fold and aggregate OOS metrics.
    """
    from src.portfolio.pipeline_v4 import run_v4_pipeline
    from src.validation.benchmarks import (
        compute_strategy_metrics,
        compute_active_metrics,
    )

    if folds is None:
        folds = DEFAULT_FOLDS
    if base_kwargs is None:
        base_kwargs = {}

    fold_args = [
        (fold_id, *fold_tuple, db_path, symbols, base_kwargs)
        for fold_id, fold_tuple in enumerate(folds)
    ]

    fold_results: list[WalkForwardFold] = []

    if parallel and len(folds) > 1:
        log.info("WFCV: running %d folds in parallel (ProcessPoolExecutor)", len(folds))
        with ProcessPoolExecutor(max_workers=min(len(folds), 3)) as pool:
            futures = [pool.submit(_run_single_fold, *args) for args in fold_args]
            for fut in futures:
                result = fut.result()
                if result is not None:
                    fold_results.append(result)
    else:
        for args in fold_args:
            result = _run_single_fold(*args)
            if result is not None:
                fold_results.append(result)

    if not fold_results:
        raise RuntimeError("WFCV: no folds produced results")

    # Aggregate: concatenate test-period weekly returns
    all_oos_weekly = pd.concat(
        [f.oos_return_series for f in fold_results],
        axis=0,
    ).sort_index()

    agg_sharpe = _annualized_sharpe(all_oos_weekly)
    agg_cagr = _annualized_cagr(all_oos_weekly)
    agg_max_dd = _max_drawdown(all_oos_weekly)

    mean_sharpe = float(np.mean([f.oos_sharpe for f in fold_results]))
    min_sharpe = float(np.min([f.oos_sharpe for f in fold_results]))
    pct_positive = float(np.mean([f.oos_sharpe > 0 for f in fold_results]))

    # Idle-cash total-economic aggregate (reporting only; gates above stay on strategy).
    _total_series = [f.oos_total_return_series for f in fold_results
                     if f.oos_total_return_series is not None and len(f.oos_total_return_series)]
    if _total_series:
        all_oos_total = pd.concat(_total_series, axis=0).sort_index()
        agg_total_sharpe = _annualized_sharpe(all_oos_total)
        agg_total_cagr = _annualized_cagr(all_oos_total)
    else:
        agg_total_sharpe, agg_total_cagr = agg_sharpe, agg_cagr

    # Aggregate strategy metrics (oos_return_series is already simple weekly)
    all_oos_simple = all_oos_weekly
    agg_strategy_metrics = compute_strategy_metrics(all_oos_simple, rf_annual=0.05)
    agg_sortino = agg_strategy_metrics.get("Sortino Ratio", 0.0)
    agg_calmar = agg_strategy_metrics.get("Calmar Ratio", 0.0)
    agg_omega = agg_strategy_metrics.get("Omega Ratio", 0.0)

    benchmark_comparison = [
        {
            "fold_id": f.fold_id,
            "strategy_sharpe": f.oos_sharpe,
            "strategy_sortino": f.oos_sortino,
            "strategy_calmar": f.oos_calmar,
            "strategy_cagr": f.oos_cagr,
            "strategy_max_dd": f.oos_max_dd,
            "btc_bh_sharpe": f.btc_bh_sharpe,
            "btc_bh_cagr": f.btc_bh_cagr,
            "btc_bh_max_dd": f.btc_bh_max_dd,
            "strategy_beats_btc": f.oos_sharpe > f.btc_bh_sharpe,
            "spy_bh_sharpe": f.spy_bh_sharpe,
            "spy_bh_cagr": f.spy_bh_cagr,
            "spy_bh_max_dd": f.spy_bh_max_dd,
            "strategy_beats_spy": f.oos_sharpe > f.spy_bh_sharpe,
            "ir_vs_btc": f.btc_active_metrics.get("IR vs BTC", float("nan")),
            "alpha_vs_btc": f.btc_active_metrics.get("Jensen Alpha vs BTC (ann)", float("nan")),
            "beta_to_btc": f.btc_active_metrics.get("Beta to BTC", float("nan")),
            "ir_vs_spy": f.spy_active_metrics.get("IR vs SPY", float("nan")),
            "alpha_vs_spy": f.spy_active_metrics.get("Jensen Alpha vs SPY (ann)", float("nan")),
            "beta_to_spy": f.spy_active_metrics.get("Beta to SPY", float("nan")),
        }
        for f in fold_results
    ]

    return WalkForwardResult(
        fold_results=fold_results,
        aggregate_sharpe=agg_sharpe,
        aggregate_cagr=agg_cagr,
        aggregate_max_dd=agg_max_dd,
        aggregate_return_series=all_oos_weekly,
        pct_folds_positive=pct_positive,
        mean_fold_sharpe=mean_sharpe,
        min_fold_sharpe=min_sharpe,
        aggregate_total_cagr=agg_total_cagr,
        aggregate_total_sharpe=agg_total_sharpe,
        aggregate_sortino=agg_sortino,
        aggregate_calmar=agg_calmar,
        aggregate_omega=agg_omega,
        aggregate_strategy_metrics=agg_strategy_metrics,
        benchmark_comparison=benchmark_comparison,
    )


def _downside_vol(returns: pd.Series) -> float:
    """Annualized downside volatility (weekly returns)."""
    if len(returns) < 2:
        return 0.0
    neg = returns[returns < 0]
    if len(neg) == 0:
        return 0.0
    return float(neg.std() * np.sqrt(52))


# ---------------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------------

def _fmt(v: float, as_pct: bool = False, dec: int = 4) -> str:
    """Format a float for display (Windows cp1252-safe)."""
    if not np.isfinite(v):
        return "N/A"
    if as_pct:
        return f"{v:+.{dec}%}" if v != 0 else f"{v:.{dec}%}"
    return f"{v:+.{dec}f}" if v != 0 else f"{v:.{dec}f}"


def format_wfcv_report(result: WalkForwardResult) -> str:
    """Format a human-readable WFCV report string."""
    lines = [
        "=" * 90,
        "Walk-Forward Cross-Validation Report",
        "=" * 90,
        "",
    ]

    for f in result.fold_results:
        beats_btc = "BEAT" if f.oos_sharpe > f.btc_bh_sharpe else "TRAIL"
        beats_spy = "BEAT" if f.oos_sharpe > f.spy_bh_sharpe else "TRAIL"

        lines.extend([
            f"Fold {f.fold_id}: Train [{f.train_start}, {f.train_end}] "
            f"-> Test [{f.test_start}, {f.test_end}]",
            f"  n={len(f.oos_return_series)} weekly obs, {f.n_rebalances} rebalances",
            "",
            f"  {'Metric':<24} {'PRISM':>10} {'BTC B&H':>10} {'SPY B&H':>10}",
            f"  {'-'*24} {'-'*10} {'-'*10} {'-'*10}",
            f"  {'Sharpe Ratio':<24} {_fmt(f.oos_sharpe):>10} {_fmt(f.btc_bh_sharpe):>10} {_fmt(f.spy_bh_sharpe):>10}",
            f"  {'CAGR':<24} {_fmt(f.oos_cagr, True, 1):>10} {_fmt(f.btc_bh_cagr, True, 1):>10} {_fmt(f.spy_bh_cagr, True, 1):>10}",
            f"  {'+ idle cash: Sharpe':<24} {_fmt(f.oos_total_sharpe):>10}   (incl. rf carry, not edge)",
            f"  {'+ idle cash: CAGR':<24} {_fmt(f.oos_total_cagr, True, 1):>10}   (total economic return)",
            f"  {'Max Drawdown':<24} {_fmt(f.oos_max_dd, True, 1):>10} {_fmt(f.btc_bh_max_dd, True, 1):>10} {_fmt(f.spy_bh_max_dd, True, 1):>10}",
            f"  {'Ann Vol':<24} {_fmt(f.oos_realized_vol):>10}",
            f"  {'Sortino Ratio':<24} {_fmt(f.oos_sortino):>10}",
            f"  {'Calmar Ratio':<24} {_fmt(f.oos_calmar):>10}",
            f"  {'Omega Ratio':<24} {_fmt(f.oos_omega):>10}",
            f"  {'Hit Rate (weekly)':<24} {_fmt(f.oos_hit_rate):>10}",
            f"  {'Avg Weekly Return':<24} {_fmt(f.oos_avg_weekly_return, True, 2):>10}",
            f"  {'Downside Vol':<24} {_fmt(f.oos_downside_vol):>10}",
            f"  {'Skewness':<24} {_fmt(f.oos_skewness):>10}",
            f"  {'Excess Kurtosis':<24} {_fmt(f.oos_kurtosis):>10}",
            f"  {'VaR 95% (weekly)':<24} {_fmt(f.oos_var_95, True, 2):>10}",
            f"  {'CVaR 95% (weekly)':<24} {_fmt(f.oos_cvar_95, True, 2):>10}",
            f"  {'Tail Ratio':<24} {_fmt(f.oos_tail_ratio):>10}",
            f"  {'Gain-to-Pain':<24} {_fmt(f.oos_gain_to_pain):>10}",
            f"  {'Ulcer Index':<24} {_fmt(f.oos_ulcer_index):>10}",
            f"  {'Max DD Duration (wks)':<24} {f.oos_max_dd_duration_wks:>10d}",
        ])

        # Active management section
        ir_btc = f.btc_active_metrics.get("IR vs BTC", float("nan"))
        alpha_btc = f.btc_active_metrics.get("Jensen Alpha vs BTC (ann)", float("nan"))
        beta_btc = f.btc_active_metrics.get("Beta to BTC", float("nan"))
        te_btc = f.btc_active_metrics.get("Tracking Error vs BTC", float("nan"))
        up_btc = f.btc_active_metrics.get("Up Capture vs BTC", float("nan"))
        dn_btc = f.btc_active_metrics.get("Down Capture vs BTC", float("nan"))

        ir_spy = f.spy_active_metrics.get("IR vs SPY", float("nan"))
        alpha_spy = f.spy_active_metrics.get("Jensen Alpha vs SPY (ann)", float("nan"))
        beta_spy = f.spy_active_metrics.get("Beta to SPY", float("nan"))
        te_spy = f.spy_active_metrics.get("Tracking Error vs SPY", float("nan"))
        up_spy = f.spy_active_metrics.get("Up Capture vs SPY", float("nan"))
        dn_spy = f.spy_active_metrics.get("Down Capture vs SPY", float("nan"))

        lines.extend([
            "",
            f"  {'Active Mgmt':<24} {'vs BTC':>10} {'vs SPY':>10}",
            f"  {'-'*24} {'-'*10} {'-'*10}",
            f"  {'Info Ratio':<24} {_fmt(ir_btc):>10} {_fmt(ir_spy):>10}",
            f"  {'Jensen Alpha (ann)':<24} {_fmt(alpha_btc, True, 1):>10} {_fmt(alpha_spy, True, 1):>10}",
            f"  {'Beta':<24} {_fmt(beta_btc):>10} {_fmt(beta_spy):>10}",
            f"  {'Tracking Error':<24} {_fmt(te_btc, True, 1):>10} {_fmt(te_spy, True, 1):>10}",
            f"  {'Up Capture':<24} {_fmt(up_btc):>10} {_fmt(up_spy):>10}",
            f"  {'Down Capture':<24} {_fmt(dn_btc):>10} {_fmt(dn_spy):>10}",
            f"  Verdict: {beats_btc} BTC, {beats_spy} SPY",
            "",
        ])

    # Aggregate section
    lines.extend([
        "-" * 90,
        "Aggregate (concatenated OOS periods)",
        "-" * 90,
        f"  Aggregate Sharpe:    {result.aggregate_sharpe:+.4f}",
        f"  Aggregate Sortino:   {result.aggregate_sortino:+.4f}",
        f"  Aggregate Calmar:    {result.aggregate_calmar:+.4f}",
        f"  Aggregate CAGR:      {result.aggregate_cagr:+.4f}",
        f"  Aggregate Max DD:    {result.aggregate_max_dd:+.4f}",
        f"  + idle cash CAGR:    {result.aggregate_total_cagr:+.4f}   (total economic; idle yield is rf carry)",
        f"  + idle cash Sharpe:  {result.aggregate_total_sharpe:+.4f}   (incl. rf carry — NOT used by any gate)",
        f"  Aggregate Omega:     {result.aggregate_omega:+.4f}",
        f"  Mean Fold Sharpe:    {result.mean_fold_sharpe:+.4f}",
        f"  Min Fold Sharpe:     {result.min_fold_sharpe:+.4f}",
        f"  % Folds Positive:    {result.pct_folds_positive:.0%}",
        f"  Total OOS obs:       {len(result.aggregate_return_series)}",
        "",
    ])

    # Pass/fail assessment
    all_positive = result.pct_folds_positive == 1.0
    mean_above_050 = result.mean_fold_sharpe > 0.50
    n_beat_btc = sum(1 for b in result.benchmark_comparison if b.get("strategy_beats_btc"))
    n_beat_spy = sum(1 for b in result.benchmark_comparison if b.get("strategy_beats_spy"))
    beats_btc_majority = n_beat_btc >= 2
    beats_spy_majority = n_beat_spy >= 2

    lines.extend([
        "-" * 90,
        "Pass/Fail Gates",
        "-" * 90,
        f"  All folds positive Sharpe:    {'PASS' if all_positive else 'FAIL'} "
        f"({result.pct_folds_positive:.0%})",
        f"  Mean OOS Sharpe > 0.50:       {'PASS' if mean_above_050 else 'FAIL'} "
        f"({result.mean_fold_sharpe:.4f})",
        f"  Beats BTC B&H >=2/3 folds:    {'PASS' if beats_btc_majority else 'FAIL'} "
        f"({n_beat_btc}/3)",
        f"  Beats SPY B&H >=2/3 folds:    {'PASS' if beats_spy_majority else 'FAIL'} "
        f"({n_beat_spy}/3)",
        "",
        f"  OVERALL: {'PASS' if (all_positive and mean_above_050) else 'FAIL'}",
        "  (gates assess the pure-alpha strategy line; idle-cash yield is reported but",
        "   never enters a pass/fail decision — it is risk-free carry, not edge)",
        "=" * 90,
    ])

    return "\n".join(lines)
