"""Portfolio construction layer for PRISM.

Pipeline: net forecast → conviction → vol-targeting → risk controls → target weights.
"""

from src.portfolio.combiner import compute_net_forecast, normalize_book_signals
from src.portfolio.conviction import compute_conviction, compute_vol_stability
from src.portfolio.constructor import (
    apply_granularity_filter,
    compute_target_weights,
    ledoit_wolf_correlation_adjust,
)
from src.portfolio.risk import RiskManager, drawdown_scale_factor

__all__ = [
    "compute_net_forecast",
    "compute_conviction",
    "compute_vol_stability",
    "compute_target_weights",
    "ledoit_wolf_correlation_adjust",
    "apply_granularity_filter",
    "drawdown_scale_factor",
    "RiskManager",
]
