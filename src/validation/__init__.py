"""Validation framework for PRISM.

Statistical gates that must pass sequentially before live deployment:
1. CPCV — walk-forward consistency (≥60% of 15 paths positive Sharpe)
2. PBO  — probability of backtest overfitting (< 0.30)
3. DSR  — deflated Sharpe ratio (p < 0.05)
4. Regime stability — 2×2 grid (positive Sharpe in ≥3/4 cells)
5. Holdout — final OOS evaluation (touch exactly once)
"""

from src.validation.benchmarks import (
    compute_active_metrics,
    compute_drawdown_episodes,
    compute_full_benchmark_report,
    compute_strategy_metrics,
    format_benchmark_table,
    format_compact_summary,
    load_btc_benchmark,
    load_spy_benchmark,
)
from src.validation.bootstrap_ci import sharpe_bootstrap_ci
from src.validation.cpcv import generate_cpcv_splits, run_cpcv
from src.validation.dsr import deflated_sharpe_ratio
from src.validation.holdout import evaluate_holdout
from src.validation.pbo import compute_pbo
from src.validation.regime_stability import regime_stability_test

__all__ = [
    "compute_active_metrics",
    "compute_drawdown_episodes",
    "compute_full_benchmark_report",
    "compute_strategy_metrics",
    "format_benchmark_table",
    "format_compact_summary",
    "load_btc_benchmark",
    "load_spy_benchmark",
    "sharpe_bootstrap_ci",
    "generate_cpcv_splits",
    "run_cpcv",
    "compute_pbo",
    "deflated_sharpe_ratio",
    "regime_stability_test",
    "evaluate_holdout",
]
