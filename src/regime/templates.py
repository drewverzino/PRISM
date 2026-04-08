"""Regime-conditional book weight templates.

WARNING: These weights are derived from first principles and are LOCKED.
They are NOT parameters to be optimised based on backtest results.
Changing them based on IS performance destroys the DSR trial-count
protection. Amend the spec document first if there is strong theoretical
reason to change a weight -- never do so based on backtest outcomes.

v2 ATTEMPTED AND REVERTED (2026-04-06): Redistributed TFL->CTS based on
IC decay evidence. PBO degraded 0.250->0.500 -- the change was data-mined
despite IC justification. CSCV sub-intervals disagreed on direction.
Template weights remain at v1 values.

v4 (2026-04-08): Added SCALAR_MATRIX M (3 books x 3 regimes) for the new
TF/CT/FC architecture. BOOK_WEIGHTS retained for backward compatibility
with v3 backtest comparisons.

Reference: CLAUDE.md §Regime layer, Template weights table.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Regime state identifiers
# ---------------------------------------------------------------------------

TRENDING: int = 0   # Low vol, directional price action, high ADX
CHOPPY: int = 1     # Moderate vol, mean-reverting, low trend strength
STRESS: int = 2     # High vol spike, macro fear, liquidation risk

# ---------------------------------------------------------------------------
# Book identifiers
# ---------------------------------------------------------------------------

BOOKS: list[str] = ["tfl", "tfs", "ctl", "cts"]   # v3 (legacy)
V4_BOOKS: list[str] = ["tf", "ct", "fc"]            # v4

# ---------------------------------------------------------------------------
# v3 Template weights (locked, legacy)
# ---------------------------------------------------------------------------

BOOK_WEIGHTS: dict[int, dict[str, float]] = {
    TRENDING: {"tfl": 0.55, "tfs": 0.20, "ctl": 0.15, "cts": 0.10},
    CHOPPY:   {"tfl": 0.15, "tfs": 0.08, "ctl": 0.45, "cts": 0.32},
    STRESS:   {"tfl": 0.20, "tfs": 0.05, "ctl": 0.55, "cts": 0.20},
}

EXPOSURE_SCALAR: dict[int, float] = {
    TRENDING: 1.00,
    CHOPPY:   0.60,
    STRESS:   0.40,
}

# ---------------------------------------------------------------------------
# v4 Scalar matrix M (LOCKED — derived from first principles)
#
# Rows: books in V4_BOOKS order  [TF, CT, FC]
# Cols: regimes in order         [Trending, Choppy, Stress]
#
# Interpretation: M[i, j] is the multiplier applied to book i's IC-derived
# weight when the regime posterior is concentrated on state j.
# phi = M @ regime_posterior gives the blended scalar vector.
#
# Design rationale (from spec, never optimize these):
#   TF: strongest in Trending (1.20), suppressed in Stress (0.30)
#   CT: strongest in Stress (1.20), moderate in Choppy (1.10)
#   FC: nearly uniform; slight suppression in Trending (0.90)
# ---------------------------------------------------------------------------

SCALAR_MATRIX: np.ndarray = np.array([
    # Trending  Choppy  Stress
    [1.20,      0.50,   0.30],   # TF
    [0.60,      1.10,   1.20],   # CT
    [0.90,      1.00,   0.80],   # FC
], dtype=float)


def compute_regime_scalar(regime_posterior: np.ndarray) -> np.ndarray:
    """Compute per-book scalar weights from the HMM/rule-based regime posterior.

    Parameters
    ----------
    regime_posterior : np.ndarray
        Shape (3,). Probability vector over [Trending, Choppy, Stress].
        Must sum to 1.0 (within floating-point tolerance).

    Returns
    -------
    np.ndarray
        Shape (3,). phi = M @ posterior -- scalar multiplier for each book
        in V4_BOOKS order [TF, CT, FC].
    """
    posterior = np.asarray(regime_posterior, dtype=float)
    if posterior.shape != (3,):
        raise ValueError(f"regime_posterior must have shape (3,), got {posterior.shape}")
    if abs(posterior.sum() - 1.0) > 1e-6:
        raise ValueError(f"regime_posterior must sum to 1.0, got {posterior.sum():.6f}")
    return SCALAR_MATRIX @ posterior


# ---------------------------------------------------------------------------
# Sanity assertions (fail loudly at import time if templates are corrupted)
# ---------------------------------------------------------------------------

_REGIMES = [TRENDING, CHOPPY, STRESS]
for _r in _REGIMES:
    _total = sum(BOOK_WEIGHTS[_r].values())
    assert abs(_total - 1.0) < 1e-9, (
        f"BOOK_WEIGHTS[{_r}] sums to {_total:.6f}, not 1.0 -- templates corrupted"
    )
    assert 0.0 < EXPOSURE_SCALAR[_r] <= 1.0, (
        f"EXPOSURE_SCALAR[{_r}] = {EXPOSURE_SCALAR[_r]} out of (0, 1]"
    )

assert SCALAR_MATRIX.shape == (3, 3), (
    f"SCALAR_MATRIX must be (3, 3), got {SCALAR_MATRIX.shape}"
)
assert (SCALAR_MATRIX > 0).all(), "All scalar matrix entries must be positive"
