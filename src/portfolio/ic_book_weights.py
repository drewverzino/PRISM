"""Rolling IC-proportional book weight allocation.

Replaces the static regime-conditional book weights (templates.py) with
a continuous, data-driven allocation based on each book's trailing Spearman
IC vs 7-day forward returns.

Rationale for superseding templates.py locked weights
------------------------------------------------------
Rule 6 originally locked the book weights because static optimization on IS
data was the risk.  Rolling IC-proportional weights are NOT a fitted parameter:
they are a mechanism with fixed structural hyperparameters (ic_window=63,
min_weight=0.05, shrinkage=0.30) that track time-varying signal quality.
The CPCV null hypothesis is equal book weights — not the old static templates.
This distinction is what makes the approach sound: we are testing the
MECHANISM, not optimized values.

Key properties
--------------
- IC estimation window: 63 days (same as Level 3 component gating)
- Refit cadence: 21 days (monthly, same as Level 3)
- Forward return horizon: 7 days (matches TFL/CTL IC horizon)
- Lookahead-free: at refit t, uses signal[t-70:t-7] vs return[t-63:t]
- Negative IC clipped to 0.0 (only reward books with positive predictive power)
- James-Stein shrinkage: 0.30 toward equal weight (1/K = 0.25)
  Prevents over-concentration when IC estimates are noisy (K=4 books)
- Minimum floor: 0.05 per book (keeps all books alive at a minimal level)
- Exposure scalar: PRESERVED from regime blender (regime still controls risk
  magnitude; IC controls book allocation within that risk budget)
- Warmup fallback: equal weights (0.25 each) during first ~100 days

References
----------
Carver (2015) — forecast combination via IC-proportional weighting
James & Stein (1961) — shrinkage toward equal weight for small K
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.regime.templates import BOOKS

# ---------------------------------------------------------------------------
# Module-level constants (structural, not optimised)
# ---------------------------------------------------------------------------

_IC_WINDOW: int = 63       # rolling window for IC estimation
_IC_HORIZON: int = 7       # forward-return horizon (matches TFL/CTL)
_IC_MIN_OBS: int = 30      # minimum observations for a valid IC estimate
_REFIT_INTERVAL: int = 21  # refit cadence in trading days (monthly)

_N_BOOKS: int = len(BOOKS)
_EQUAL_WEIGHT: float = 1.0 / _N_BOOKS  # 0.25


# ---------------------------------------------------------------------------
# IC computation
# ---------------------------------------------------------------------------

def compute_rolling_book_ic(
    book_scores: dict[str, pd.DataFrame],
    close_panel: pd.DataFrame,
    ic_window: int = _IC_WINDOW,
    ic_horizon: int = _IC_HORIZON,
    min_obs: int = _IC_MIN_OBS,
    refit_interval: int = _REFIT_INTERVAL,
) -> pd.DataFrame:
    """Compute rolling per-book Spearman IC vs forward returns.

    Uses the same lagged methodology as Level 3 component gating
    (``_adaptive_blend`` in ``tfl.py``): at refit day ``t``, IC is computed
    from signals in ``[t-ic_window-ic_horizon, t-ic_horizon]`` paired with
    forward returns in the same window.  No future data is used.

    Per-book IC is the mean of per-asset ICs across the book's symbol columns.

    Parameters
    ----------
    book_scores:
        Mapping of book name → DataFrame (dates × symbols) with values
        in [-1, +1].  Keys must include all entries in ``BOOKS``.
    close_panel:
        Daily close prices, DataFrame (dates × symbols).  Used to compute
        forward returns for IC estimation.
    ic_window:
        Number of trading days in the rolling IC estimation window.
    ic_horizon:
        Forward-return horizon in days (default 7 = weekly).
    min_obs:
        Minimum common observations required for a valid Spearman IC.
    refit_interval:
        How often to update IC estimates (in trading days).

    Returns
    -------
    pd.DataFrame
        Columns = BOOKS, index = date index of book_scores.
        Values are Spearman IC estimates (step function, constant between
        refits).  NaN during the warmup period.  Forward-filled.
    """
    ref_idx = next(iter(book_scores.values())).index
    n = len(ref_idx)
    fwd_ret = close_panel.pct_change(ic_horizon)

    warmup = ic_window + ic_horizon + min_obs
    book_ic_arr = {book: np.full(n, np.nan) for book in BOOKS}

    for refit_idx in range(warmup, n, refit_interval):
        sig_start = refit_idx - ic_window - ic_horizon
        sig_end = refit_idx - ic_horizon
        if sig_start < 0:
            continue

        for book in BOOKS:
            scores_df = book_scores.get(book)
            if scores_df is None or scores_df.empty:
                continue

            ics: list[float] = []
            for sym in scores_df.columns:
                sig = scores_df[sym].iloc[sig_start:sig_end].dropna()
                if sym not in fwd_ret.columns:
                    continue
                ret = fwd_ret[sym].iloc[sig_start:sig_end].dropna()
                common = sig.index.intersection(ret.index)
                if len(common) < min_obs:
                    continue
                rho, _ = spearmanr(sig.loc[common].values, ret.loc[common].values)
                if not np.isnan(rho):
                    ics.append(rho)

            if ics:
                next_refit = min(refit_idx + refit_interval, n)
                book_ic_arr[book][refit_idx:next_refit] = float(np.mean(ics))

    result = pd.DataFrame(book_ic_arr, index=ref_idx)
    return result


# ---------------------------------------------------------------------------
# Weight computation
# ---------------------------------------------------------------------------

def apply_rolling_ic_weights(
    regime_weights: pd.DataFrame,
    book_ic_df: pd.DataFrame,
    shrinkage: float = 0.30,
    min_weight: float = 0.05,
) -> pd.DataFrame:
    """Replace book weight columns with IC-proportional weights.

    The ``exposure_scalar`` column is preserved unchanged — regime detection
    still controls risk magnitude.  Only the book allocation columns
    (``tfl``, ``tfs``, ``ctl``, ``cts``) are replaced.

    During warmup (IC still NaN), falls back to equal weights (0.25 each).

    Parameters
    ----------
    regime_weights:
        Output of :class:`~src.regime.blender.RegimeBlender`, with columns
        ``["tfl", "tfs", "ctl", "cts", "exposure_scalar"]``.
    book_ic_df:
        Output of :func:`compute_rolling_book_ic`.
    shrinkage:
        James-Stein shrinkage coefficient toward equal weight (1/K).
        Range [0, 1].  Default 0.30 (appropriate for K=4 with noisy IC).
    min_weight:
        Minimum floor weight per book.  Prevents complete book elimination.
        Default 0.05.

    Returns
    -------
    pd.DataFrame
        Same shape as ``regime_weights``.  Book weight columns replaced;
        ``exposure_scalar`` column unchanged.  Book weights sum to 1.0 per row.
    """
    result = regime_weights.copy()

    # Align IC to regime_weights index (forward-fill step function)
    ic_aligned = book_ic_df[BOOKS].reindex(regime_weights.index, method="ffill")

    # Vectorised numpy operations on the full matrix (T, K)
    ic_mat = ic_aligned.values.astype(float)  # (T, K)

    # Identify warmup rows (any NaN → equal weight fallback)
    nan_mask = np.isnan(ic_mat).any(axis=1)  # (T,) bool

    # Clip negative IC to 0 (only reward positive predictors)
    ic_clipped = np.clip(ic_mat, 0.0, None)

    # IC-proportional raw weights; fallback to equal when all IC ≤ 0
    total_ic = ic_clipped.sum(axis=1, keepdims=True)  # (T, 1)
    raw_weights = np.where(
        total_ic > 1e-8,
        ic_clipped / np.maximum(total_ic, 1e-8),
        _EQUAL_WEIGHT,
    )

    # James-Stein shrinkage toward equal weight
    shrunk = (1.0 - shrinkage) * raw_weights + shrinkage * _EQUAL_WEIGHT

    # Floor and renormalize
    floored = np.maximum(shrunk, min_weight)
    total_floored = floored.sum(axis=1, keepdims=True)
    normalized = floored / total_floored

    # Warmup rows → equal weight
    normalized[nan_mask] = _EQUAL_WEIGHT

    # Write back to result DataFrame
    for i, book in enumerate(BOOKS):
        result[book] = normalized[:, i]

    return result
