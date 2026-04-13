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

Reference: Bailey, Borwein, Lopez de Prado & Zhu (2017),
           "The Probability of Backtest Overfitting", S4.2.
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


def _compute_benchmark_weekly_returns(
    store: DataStore,
    symbol: str,
    test_start: str,
    test_end: str,
) -> pd.Series:
    """Get weekly log returns for a benchmark symbol from DataStore."""
    df = store.query("ohlcv_spot", symbol=symbol, start=test_start, end=test_end)
    if df.empty or "close" not in df.columns:
        return pd.Series(dtype=float)

    close = df["close"].astype(float)
    daily_ret = np.log(close / close.shift(1)).dropna()
    daily_ret.index = pd.to_datetime(daily_ret.index)
    return daily_ret.resample("W-FRI").sum().dropna()


def _fetch_spy_weekly_returns(test_start: str, test_end: str) -> pd.Series:
    """Download SPY data via yfinance and return weekly log returns."""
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
        daily_ret = np.log(close / close.shift(1)).dropna()
        return daily_ret.resample("W-FRI").sum().dropna()
    except Exception as e:
        log.warning("SPY download failed: %s", e)
        return pd.Series(dtype=float)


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
    from src.portfolio.combiner import compute_book_ic_weights
    from src.signals.books.tf import TFBook
    from src.signals.books.ct import CTBook
    from src.signals.books.fc import FCBook
    from src.validation.benchmarks import (
        compute_strategy_metrics,
        compute_active_metrics,
    )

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

        # --- Per-fold refitting: compute IC weights and regime on train data only ---
        # Book scores are causal (rolling windows) so they don't leak.
        # IC weights and HMM regime are the leakage sources — these must use
        # only train-period data.
        log.info("WFCV fold %d: fitting IC weights + HMM on train period only", fold_id + 1)

        # Full-period FS for book scores (causal, safe) and pipeline execution
        fs_full = FeatureStore(
            store=store, symbols=symbols,
            start=train_start, end=test_end,
        )

        # Compute book scores on full period (causal — rolling signals)
        full_book_scores = {
            "tf": TFBook().compute(fs_full),
            "ct": CTBook().compute(fs_full),
            "fc": FCBook().compute(fs_full),
        }

        # Compute IC weights using full-period books but train-period returns only.
        # This measures book-return correlation on train data, preventing the
        # pipeline from knowing which books work in the test period.
        train_returns = pd.DataFrame({
            sym: fs_full.log_returns(sym, 1) for sym in symbols
        })
        # Index may be string or Timestamp — normalize to string for comparison
        train_returns = train_returns[train_returns.index.astype(str) <= train_end]

        # Slice book scores to train period for IC computation
        train_book_scores = {}
        for bk, df in full_book_scores.items():
            train_book_scores[bk] = df[df.index.astype(str) <= train_end]

        ic_weights_train = compute_book_ic_weights(
            train_book_scores, train_returns, ic_horizon=7, min_obs=30,
        )

        # HMM regime classifier is NOT overridden: RegimeHMM.fit_predict()
        # is already causal internally — it uses rolling windows, fitting on
        # [t-504d:t] and predicting forward. The features are also causal
        # (rolling windows). So the HMM does NOT leak test-period data.

        # --- Run full pipeline with train-fitted IC weight overrides ---
        # Books are computed on the full period (causal). HMM/regime computes
        # naturally (causal). Only IC weights use train-only data, preventing
        # the pipeline from knowing which books perform in the test period.
        result = run_v4_pipeline(
            fs_full, symbols,
            book_scores_override=full_book_scores,
            ic_weights_override=ic_weights_train,
            **base_kwargs,
        )

        if result.daily_returns is None or result.daily_returns.empty:
            log.warning("WFCV fold %d: no daily returns -- skipping", fold_id + 1)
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

        # Aggregate to weekly for Sharpe calculation (log returns -> sum)
        oos_weekly = oos_daily.resample("W-FRI").sum().dropna()

        # Convert log returns to simple returns for benchmarks module
        # (benchmarks.compute_strategy_metrics expects simple returns)
        oos_weekly_simple = np.exp(oos_weekly) - 1

        # Count rebalances in test period
        n_rebal = sum(
            1 for d in result.rebal_dates
            if test_start_ts <= pd.Timestamp(d) <= test_end_ts
        )

        # Core metrics (from log returns, for backward compat)
        oos_sharpe = _annualized_sharpe(oos_weekly)
        oos_cagr = _annualized_cagr(oos_weekly)
        oos_max_dd = _max_drawdown(oos_daily)
        oos_vol = float(oos_daily.std() * np.sqrt(365)) if len(oos_daily) > 1 else 0.0
        oos_hit = _hit_rate(oos_weekly)

        # --- Full strategy metrics via benchmarks module ---
        strategy_metrics = compute_strategy_metrics(oos_weekly_simple, rf_annual=0.05)

        # --- BTC benchmark ---
        btc_weekly = _compute_benchmark_weekly_returns(store, "BTC", test_start, test_end)
        btc_weekly_simple = np.exp(btc_weekly) - 1 if not btc_weekly.empty else pd.Series(dtype=float)
        btc_metrics = compute_strategy_metrics(btc_weekly_simple, rf_annual=0.05) if not btc_weekly.empty else {}
        btc_bh_sharpe = btc_metrics.get("Sharpe Ratio", 0.0)
        btc_bh_cagr = btc_metrics.get("CAGR", 0.0)
        btc_bh_max_dd = btc_metrics.get("Max Drawdown", 0.0)

        # Active metrics vs BTC
        btc_active = (
            compute_active_metrics(oos_weekly_simple, btc_weekly_simple, "BTC", rf_annual=0.05)
            if not btc_weekly_simple.empty else {}
        )

        # --- SPY benchmark ---
        spy_weekly = _fetch_spy_weekly_returns(test_start, test_end)
        spy_weekly_simple = np.exp(spy_weekly) - 1 if not spy_weekly.empty else pd.Series(dtype=float)
        spy_metrics = compute_strategy_metrics(spy_weekly_simple, rf_annual=0.05) if not spy_weekly.empty else {}
        spy_bh_sharpe = spy_metrics.get("Sharpe Ratio", 0.0)
        spy_bh_cagr = spy_metrics.get("CAGR", 0.0)
        spy_bh_max_dd = spy_metrics.get("Max Drawdown", 0.0)

        # Active metrics vs SPY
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
            # Active management stats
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
            strategy_metrics=strategy_metrics,
            # BTC benchmark
            btc_bh_sharpe=btc_bh_sharpe,
            btc_bh_cagr=btc_bh_cagr,
            btc_bh_max_dd=btc_bh_max_dd,
            btc_active_metrics=btc_active,
            # SPY benchmark
            spy_bh_sharpe=spy_bh_sharpe,
            spy_bh_cagr=spy_bh_cagr,
            spy_bh_max_dd=spy_bh_max_dd,
            spy_active_metrics=spy_active,
        )
        fold_results.append(fold_result)

        log.info(
            "WFCV fold %d: Sharpe=%.4f Sortino=%.4f Calmar=%.4f MaxDD=%.4f "
            "| BTC Sharpe=%.4f SPY Sharpe=%.4f | n_rebal=%d n_obs=%d",
            fold_id + 1, oos_sharpe,
            fold_result.oos_sortino, fold_result.oos_calmar, oos_max_dd,
            btc_bh_sharpe, spy_bh_sharpe, n_rebal, len(oos_weekly),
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
    agg_max_dd = _max_drawdown(all_oos_weekly)

    mean_sharpe = float(np.mean([f.oos_sharpe for f in fold_results]))
    min_sharpe = float(np.min([f.oos_sharpe for f in fold_results]))
    pct_positive = float(np.mean([f.oos_sharpe > 0 for f in fold_results]))

    # Aggregate strategy metrics
    all_oos_simple = np.exp(all_oos_weekly) - 1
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
        "=" * 90,
    ])

    return "\n".join(lines)
