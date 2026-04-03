"""Final holdout evaluation — touch exactly once.

The holdout is the last 20% of data, reserved for a single honest OOS test.
It can ONLY be evaluated after all other gates pass:
1. CPCV: ≥60% of paths positive Sharpe
2. PBO: < 0.30
3. DSR: p < 0.05
4. Paper trading: ≥4 weeks

Running the holdout prematurely contaminates the estimate and cannot be undone.
This module logs the evaluation date and result to prevent repeat use.

Pass criterion: holdout Sharpe ≥ 70% of IS mean Sharpe.
Realistic target: 0.6–0.9 × IS mean (some degradation is expected and healthy).

Reference: CLAUDE.md §Rule 7 (The holdout is sacred), PRISM_spec_v2 §9.5.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

_HOLDOUT_LOG_PATH = Path("data/holdout_log.json")


def evaluate_holdout(
    holdout_returns: pd.Series,
    is_mean_sharpe: float,
    degradation_target: float = 0.70,
    cost_per_period: float = 0.0,
    log_path: Path | None = None,
) -> dict:
    """Evaluate strategy on the sacred holdout set.

    Parameters
    ----------
    holdout_returns:
        Portfolio-level weekly returns on the holdout period.
    is_mean_sharpe:
        Mean annualized Sharpe across CPCV IS paths.
    degradation_target:
        Minimum fraction of IS Sharpe required for a pass. Default 0.70.
    cost_per_period:
        Flat cost per period (e.g., 12 bps = 0.0012).
    log_path:
        Path to write the evaluation log. Default ``data/holdout_log.json``.

    Returns
    -------
    dict
        ``holdout_sharpe``: annualized Sharpe on holdout.
        ``is_mean_sharpe``: input IS mean for reference.
        ``sharpe_threshold``: degradation_target × is_mean_sharpe.
        ``passed``: True if holdout_sharpe >= sharpe_threshold.
        ``n_obs``: number of holdout observations.
        ``period``: date range of holdout.
        ``evaluated_at``: ISO timestamp of evaluation.
    """
    if log_path is None:
        log_path = _HOLDOUT_LOG_PATH

    net_returns = holdout_returns - cost_per_period
    n = len(net_returns)

    if n < 10:
        result = {
            "holdout_sharpe": None,
            "is_mean_sharpe": is_mean_sharpe,
            "sharpe_threshold": degradation_target * is_mean_sharpe,
            "passed": False,
            "n_obs": n,
            "period": None,
            "evaluated_at": datetime.now().isoformat(),
            "error": "Insufficient holdout observations (< 10)",
        }
        _log_result(result, log_path)
        return result

    sharpe = float(
        net_returns.mean() / (net_returns.std() + 1e-10) * np.sqrt(52)
    )
    threshold = degradation_target * is_mean_sharpe

    result = {
        "holdout_sharpe": sharpe,
        "is_mean_sharpe": is_mean_sharpe,
        "sharpe_threshold": threshold,
        "passed": sharpe >= threshold,
        "n_obs": n,
        "period": f"{holdout_returns.index.min()} to {holdout_returns.index.max()}",
        "evaluated_at": datetime.now().isoformat(),
    }

    log.info(
        "HOLDOUT EVALUATION — Sharpe: %.3f (threshold: %.3f, IS mean: %.3f) — %s",
        sharpe, threshold, is_mean_sharpe,
        "PASSED" if result["passed"] else "FAILED",
    )

    _log_result(result, log_path)
    return result


def _log_result(result: dict, log_path: Path) -> None:
    """Append the holdout result to a JSON log file."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    history = []
    if log_path.exists():
        try:
            history = json.loads(log_path.read_text())
        except (json.JSONDecodeError, ValueError):
            history = []

    history.append(result)
    log_path.write_text(json.dumps(history, indent=2, default=str))

    if len(history) > 1:
        log.warning(
            "HOLDOUT HAS BEEN EVALUATED %d TIMES. Only the first evaluation "
            "is the honest OOS estimate. Subsequent runs are contaminated.",
            len(history),
        )
