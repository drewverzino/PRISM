"""IC-proportional feature and book weighting -- PRISM v4 Step 7.

⚠️ DORMANT INFRASTRUCTURE — NOT WIRED (verified 2026-07-06: zero callers in the
repo; the only reference is a docstring mention in src/signals/books/fc.py).
What actually runs instead:
  * Within-book: books combine feature panels with STATIC *_PRIOR_WEIGHTS via
    signal_processing.weighted_composite — no IC refit, no shrinkage.
  * Cross-book: pipeline_v4 routes via combiner.compute_rolling_book_ic_weights
    (expanding window, monthly refit, causal — S32) — no James-Stein.
This module implements the spec design (PRISM_spec.md §4.1 gate replacement,
§5.3 within-book IC-proportional weights) that was never activated. Kept as the
reference implementation of that spec section — do NOT cite it as live behavior.
Before wiring: the S32 cross-book ablation found ANY ic_shrinkage_lambda > 0
destroys the edge (Sharpe 1.24 → 0.24 at λ=0.05); the within-book variant here
is untested and needs its own net-of-cost gate.

Computes per-feature IC weights within each book and per-book IC weights
across books, applying James-Stein shrinkage to both levels.

Within-book weighting
---------------------
Raw weight = max(IC_i, 0) / sum_j max(IC_j, 0)  (positive IC only)
James-Stein: w* = (1 - LAMBDA_WITHIN) * w_raw + LAMBDA_WITHIN * (1/N)
Floor: delta = 0.05; any w* < delta is raised to delta, then renormalized.

Cross-book weighting
--------------------
Same procedure over (IC_TF, IC_CT, IC_FC).
James-Stein: w* = (1 - LAMBDA_CROSS) * w_raw + LAMBDA_CROSS * (1/3)
Floor: delta = 0.05.

Monthly refit cadence
---------------------
compute_book_weights() recomputes on the first Friday of each month (or any
Friday if no refit has occurred in the last 21 days).  The caller is
responsible for tracking the last refit date.

Shrinkage rationale (James-Stein for IC)
-----------------------------------------
IC estimates from 63-day windows are noisy (SE ~ 0.03-0.05). Raw IC weights
over-concentrate on features whose IC was recently positive by luck. The
JS shrinkage pulls every weight toward uniform (1/N), improving OOS stability.
Lambda=0.30 within-book, 0.20 cross-book (cross-book has fewer features,
less noise, less shrinkage needed).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.signals.ic_estimator import compute_pooled_ic

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shrinkage constants (locked -- never tune these on backtest results)
# ---------------------------------------------------------------------------

LAMBDA_WITHIN: float = 0.30   # James-Stein lambda for within-book feature weights
LAMBDA_CROSS: float = 0.20    # James-Stein lambda for cross-book weights
FLOOR_DELTA: float = 0.05     # Minimum weight after shrinkage + floor

# Book IC horizon and default window (days).
# Horizon source of truth: autoresearch/evaluate.py BOOK_IC_HORIZONS
# (TF moved 5d→14d in S17-0). Synced manually — this module has no callers,
# so nothing reads these at runtime. W_default values are the spec §5.1 fixed
# estimation windows (the adaptive BOCPD window was likewise never wired).
BOOK_IC_PARAMS: dict[str, dict] = {
    "tf": {"h": 14, "W_default": 63},
    "ct": {"h": 21, "W_default": 84},
    "fc": {"h": 7,  "W_default": 70},
}


# ---------------------------------------------------------------------------
# James-Stein shrinkage
# ---------------------------------------------------------------------------

def _james_stein_shrink(
    ic_values: dict[str, float],
    lam: float,
    floor: float = FLOOR_DELTA,
) -> dict[str, float]:
    """Apply James-Stein shrinkage to a dict of IC values.

    Steps:
    1. Clip IC to 0 (negative IC gets zero raw weight).
    2. Normalize to raw weights (uniform if all zero).
    3. JS shrink: w* = (1-lam)*w_raw + lam*(1/N).
    4. Floor at delta; renormalize.

    Parameters
    ----------
    ic_values : dict[str, float]
        Feature or book IC estimates.
    lam : float
        Shrinkage intensity in [0, 1].
    floor : float
        Minimum weight post-shrinkage.

    Returns
    -------
    dict[str, float]
        Shrinkage-adjusted, floored, normalized weights.
    """
    names = list(ic_values.keys())
    n = len(names)
    raw_ic = np.array([max(ic_values[k], 0.0) for k in names])

    total = raw_ic.sum()
    if total < 1e-12:
        # All IC <= 0: fall back to uniform
        w_raw = np.ones(n) / n
    else:
        w_raw = raw_ic / total

    # JS shrink toward uniform
    w_star = (1.0 - lam) * w_raw + lam * (1.0 / n)

    # Floor at delta
    w_star = np.maximum(w_star, floor)

    # Renormalize
    w_star = w_star / w_star.sum()

    return dict(zip(names, w_star.tolist()))


# ---------------------------------------------------------------------------
# Within-book feature weight computation
# ---------------------------------------------------------------------------

def compute_feature_weights(
    feature_panels: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    t: pd.Timestamp,
    h: int,
    W: int,
) -> dict[str, float]:
    """Compute James-Stein-shrunk feature weights for one book at rebalance t.

    Parameters
    ----------
    feature_panels : dict[str, pd.DataFrame]
        Mapping from feature name to its z-score panel (dates x assets).
    returns : pd.DataFrame
        Forward log return panel (dates x assets).
    t : pd.Timestamp
        Rebalance date. Data from t onward is NOT used.
    h : int
        IC horizon (days).
    W : int
        Estimation window (days). May be adaptive.

    Returns
    -------
    dict[str, float]
        Feature name -> normalized weight in (0, 1], summing to 1.
    """
    ic_values: dict[str, float] = {}
    for fname, panel in feature_panels.items():
        ic = compute_pooled_ic(panel, returns, t=t, h=h, W=W)
        ic_values[fname] = ic
        log.debug("IC[%s] at %s = %.4f", fname, t.date(), ic)

    weights = _james_stein_shrink(ic_values, lam=LAMBDA_WITHIN)
    return weights


# ---------------------------------------------------------------------------
# Cross-book weight computation
# ---------------------------------------------------------------------------

def compute_book_weights(
    book_ic: dict[str, float],
) -> dict[str, float]:
    """Compute James-Stein-shrunk cross-book weights from per-book IC.

    Parameters
    ----------
    book_ic : dict[str, float]
        Mapping from book name (e.g. "tf", "ct", "fc") to its aggregate IC.
        Aggregate IC = mean of per-feature IC values within the book.

    Returns
    -------
    dict[str, float]
        Book name -> cross-book weight, summing to 1.
    """
    weights = _james_stein_shrink(book_ic, lam=LAMBDA_CROSS)
    log.debug("Cross-book weights: %s", {k: f"{v:.3f}" for k, v in weights.items()})
    return weights


# ---------------------------------------------------------------------------
# Monthly refit scheduler helper
# ---------------------------------------------------------------------------

def should_refit(
    current_date: pd.Timestamp,
    last_refit: pd.Timestamp | None,
    min_days: int = 21,
) -> bool:
    """Return True if a monthly IC refit should run on current_date.

    Refit triggers when:
    1. No prior refit (last_refit is None), OR
    2. At least min_days since last refit AND current_date is a Friday.

    Parameters
    ----------
    current_date : pd.Timestamp
        Today.
    last_refit : pd.Timestamp or None
        Date of the most recent successful refit.
    min_days : int
        Minimum calendar days between refits. Default 21 (~monthly).

    Returns
    -------
    bool
    """
    if last_refit is None:
        return True
    days_since = (current_date - last_refit).days
    is_friday = current_date.weekday() == 4
    return is_friday and days_since >= min_days
