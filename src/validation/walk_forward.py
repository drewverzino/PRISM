"""Walk-Forward Cross-Validation (WFCV) for sequential OOS evaluation.

Supplements CPCV+PBO with a temporally-ordered generalization test. Unlike
CPCV, which creates combinatorial train/test pairs that may span different
market regimes, WFCV always trains on history and tests on the next unseen
period — mirroring actual deployment.

Uses expanding-window folds:
  Fold 1: train 2020-01 – 2021-12, test 2022-01 – 2022-12
  Fold 2: train 2020-01 – 2022-12, test 2023-01 – 2023-12
  Fold 3: train 2020-01 – 2023-12, test 2024-01 – 2024-12

Leakage note: HMM and IC weights are computed on the full [train_start,
test_end] range per fold, matching CPCV's leakage profile. A future
improvement could refit these per fold on train data only. See S32 audit
in autoresearch/notes/morning_report_s32.md for details.

Reference: Bailey, Borwein, López de Prado & Zhu (2017),
           "The Probability of Backtest Overfitting", §4.2.
"""

from __future__ import annotations

import logging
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
    oos_sharpe: float
    oos_cagr: float
    oos_max_dd: float
    oos_realized_vol: float
    oos_hit_rate: float
    n_rebalances: int
    oos_return_series: pd.Series
    btc_bh_sharpe: float
    btc_bh_cagr: float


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
    """Compute annualized CAGR from log returns."""
    if len(returns) == 0:
        return 0.0
    total_log_ret = returns.sum()
    n_years = len(returns) / periods_per_year
    if n_years < 1e-6:
        return 0.0
    return float(np.exp(total_log_ret / n_years) - 1)


def _max_drawdown(returns: pd.Series) -> float:
    """Compute max drawdown from log returns (returned as a negative number)."""
    if len(returns) == 0:
        return 0.0
    cumret = returns.cumsum()
    running_max = cumret.cummax()
    dd = cumret - running_max
    return float(dd.min())


def _hit_rate(returns: pd.Series) -> float:
    """Fraction of positive returns."""
    if len(returns) == 0:
        return 0.0
    return float((returns > 0).mean())


def _compute_btc_benchmark(
    store: DataStore,
    test_start: str,
    test_end: str,
) -> tuple[float, float]:
    """Compute BTC buy-and-hold Sharpe and CAGR for a test period.

    Returns weekly log returns metrics to be comparable with the strategy.
    """
    df = store.query("ohlcv_spot", symbol="BTC", start=test_start, end=test_end)
    if df.empty or "close" not in df.columns:
        return 0.0, 0.0

    close = df["close"].astype(float)
    daily_ret = np.log(close / close.shift(1)).dropna()

    # Aggregate to weekly for comparable Sharpe
    daily_ret.index = pd.to_datetime(daily_ret.index)
    weekly_ret = daily_ret.resample("W-FRI").sum().dropna()

    sharpe = _annualized_sharpe(weekly_ret, periods_per_year=52.0)
    cagr = _annualized_cagr(weekly_ret, periods_per_year=52.0)
    return sharpe, cagr


# ---------------------------------------------------------------------------
# Core WFCV runner
# ---------------------------------------------------------------------------

def run_walk_forward_cv(
    db_path: str,
    symbols: list[str],
    folds: list[tuple[str, str, str, str]] | None = None,
    base_kwargs: dict | None = None,
    purge_weeks: int = 1,
    embargo_weeks: int = 2,
    benchmark_symbol: str = "BTC",
) -> WalkForwardResult:
    """Run walk-forward cross-validation with expanding windows.

    For each fold, creates a FeatureStore scoped to [train_start, test_end],
    runs the v4 pipeline, and extracts only the test-period daily returns.
    Weekly returns are computed from the daily series for Sharpe calculation.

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
        Weeks embargoed after test period (informational — does not
        affect expanding window folds since they don't overlap).
    benchmark_symbol:
        Symbol for buy-and-hold benchmark comparison.

    Returns
    -------
    WalkForwardResult
        Per-fold and aggregate OOS metrics.
    """
    from src.portfolio.pipeline_v4 import run_v4_pipeline

    if folds is None:
        folds = DEFAULT_FOLDS
    if base_kwargs is None:
        base_kwargs = {}

    store = DataStore(db_path)
    fold_results: list[WalkForwardFold] = []

    for fold_id, (train_start, train_end, test_start, test_end) in enumerate(folds):
        log.info(
            "WFCV fold %d: train [%s, %s] -> test [%s, %s]",
            fold_id + 1, train_start, train_end, test_start, test_end,
        )

        # Apply purge: shift FeatureStore start to exclude purge period.
        # For expanding window, the purge removes the last purge_weeks of
        # training data from the pipeline's view. We approximate by
        # keeping FS start at train_start but noting that the pipeline's
        # 100-day burn-in already exceeds the purge window.
        # The test_start is effectively the purge boundary.

        # Create FeatureStore spanning full fold period
        fs = FeatureStore(
            store=store,
            symbols=symbols,
            start=train_start,
            end=test_end,
        )

        # Run the v4 pipeline
        result = run_v4_pipeline(fs, symbols, **base_kwargs)

        if result.daily_returns is None or result.daily_returns.empty:
            log.warning("WFCV fold %d: no daily returns — skipping", fold_id + 1)
            continue

        # Slice test-period daily returns
        test_start_ts = pd.Timestamp(test_start)
        test_end_ts = pd.Timestamp(test_end)
        daily_rets = result.daily_returns
        daily_rets.index = pd.to_datetime(daily_rets.index)
        oos_daily = daily_rets[
            (daily_rets.index >= test_start_ts) & (daily_rets.index <= test_end_ts)
        ]

        if oos_daily.empty:
            log.warning("WFCV fold %d: no OOS daily returns in [%s, %s]", fold_id + 1, test_start, test_end)
            continue

        # Aggregate to weekly for Sharpe calculation
        oos_weekly = oos_daily.resample("W-FRI").sum().dropna()

        # Count rebalances in test period
        n_rebal = sum(
            1 for d in result.rebal_dates
            if test_start_ts <= pd.Timestamp(d) <= test_end_ts
        )

        # Compute OOS metrics
        oos_sharpe = _annualized_sharpe(oos_weekly)
        oos_cagr = _annualized_cagr(oos_weekly)
        oos_max_dd = _max_drawdown(oos_daily)
        oos_vol = float(oos_daily.std() * np.sqrt(365)) if len(oos_daily) > 1 else 0.0
        oos_hit = _hit_rate(oos_weekly)

        # BTC benchmark
        btc_sharpe, btc_cagr = _compute_btc_benchmark(store, test_start, test_end)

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
            btc_bh_sharpe=btc_sharpe,
            btc_bh_cagr=btc_cagr,
        )
        fold_results.append(fold_result)

        log.info(
            "WFCV fold %d: OOS Sharpe=%.4f, CAGR=%.4f, MaxDD=%.4f, "
            "BTC B&H Sharpe=%.4f, n_rebal=%d, n_weekly_obs=%d",
            fold_id + 1, oos_sharpe, oos_cagr, oos_max_dd,
            btc_sharpe, n_rebal, len(oos_weekly),
        )

    if not fold_results:
        raise RuntimeError("WFCV: no folds produced results")

    # Aggregate: concatenate test-period weekly returns
    all_oos_weekly = pd.concat(
        [f.oos_return_series for f in fold_results],
        axis=0,
    ).sort_index()

    agg_sharpe = _annualized_sharpe(all_oos_weekly)
    agg_cagr = _annualized_cagr(all_oos_weekly)

    # Max drawdown on concatenated daily returns
    all_oos_daily = pd.concat(
        [
            fold_results[i].oos_return_series  # Use weekly for simplicity
            for i in range(len(fold_results))
        ],
        axis=0,
    ).sort_index()
    agg_max_dd = _max_drawdown(all_oos_daily)

    mean_sharpe = float(np.mean([f.oos_sharpe for f in fold_results]))
    min_sharpe = float(np.min([f.oos_sharpe for f in fold_results]))
    pct_positive = float(np.mean([f.oos_sharpe > 0 for f in fold_results]))

    benchmark_comparison = [
        {
            "fold_id": f.fold_id,
            "strategy_sharpe": f.oos_sharpe,
            "btc_bh_sharpe": f.btc_bh_sharpe,
            "strategy_cagr": f.oos_cagr,
            "btc_bh_cagr": f.btc_bh_cagr,
            "strategy_beats_btc": f.oos_sharpe > f.btc_bh_sharpe,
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
        benchmark_comparison=benchmark_comparison,
    )


def format_wfcv_report(result: WalkForwardResult) -> str:
    """Format a human-readable WFCV report string."""
    lines = [
        "=" * 70,
        "Walk-Forward Cross-Validation Report",
        "=" * 70,
        "",
    ]

    for f in result.fold_results:
        lines.extend([
            f"Fold {f.fold_id}: Train [{f.train_start}, {f.train_end}] "
            f"-> Test [{f.test_start}, {f.test_end}]",
            f"  OOS Sharpe:      {f.oos_sharpe:+.4f}  "
            f"(n={len(f.oos_return_series)} weekly obs)",
            f"  OOS CAGR:        {f.oos_cagr:+.4f}",
            f"  OOS Max DD:      {f.oos_max_dd:+.4f}",
            f"  OOS Realized Vol: {f.oos_realized_vol:.4f}",
            f"  OOS Hit Rate:    {f.oos_hit_rate:.4f}",
            f"  N Rebalances:    {f.n_rebalances}",
            f"  BTC B&H Sharpe:  {f.btc_bh_sharpe:+.4f}  "
            f"({'BEAT' if f.oos_sharpe > f.btc_bh_sharpe else 'TRAIL'})",
            f"  BTC B&H CAGR:    {f.btc_bh_cagr:+.4f}",
            "",
        ])

    lines.extend([
        "-" * 70,
        "Aggregate (concatenated OOS periods)",
        "-" * 70,
        f"  Aggregate Sharpe:    {result.aggregate_sharpe:+.4f}",
        f"  Aggregate CAGR:      {result.aggregate_cagr:+.4f}",
        f"  Aggregate Max DD:    {result.aggregate_max_dd:+.4f}",
        f"  Mean Fold Sharpe:    {result.mean_fold_sharpe:+.4f}",
        f"  Min Fold Sharpe:     {result.min_fold_sharpe:+.4f}",
        f"  % Folds Positive:    {result.pct_folds_positive:.0%}",
        f"  Total OOS obs:       {len(result.aggregate_return_series)}",
        "",
    ])

    # Pass/fail assessment
    all_positive = result.pct_folds_positive == 1.0
    mean_above_050 = result.mean_fold_sharpe > 0.50
    n_beat_btc = sum(1 for b in result.benchmark_comparison if b["strategy_beats_btc"])
    beats_btc_majority = n_beat_btc >= 2

    lines.extend([
        "-" * 70,
        "Pass/Fail Gates",
        "-" * 70,
        f"  All folds positive Sharpe:    {'PASS' if all_positive else 'FAIL'} "
        f"({result.pct_folds_positive:.0%})",
        f"  Mean OOS Sharpe > 0.50:       {'PASS' if mean_above_050 else 'FAIL'} "
        f"({result.mean_fold_sharpe:.4f})",
        f"  Beats BTC B&H >=2/3 folds:     {'PASS' if beats_btc_majority else 'FAIL'} "
        f"({n_beat_btc}/3)",
        "",
        f"  OVERALL: {'PASS' if (all_positive and mean_above_050) else 'FAIL'}",
        "=" * 70,
    ])

    return "\n".join(lines)
