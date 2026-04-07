"""Regime-conditional book weight templates.

WARNING: These weights are derived from first principles and are LOCKED.
They are NOT parameters to be optimised based on backtest results.
Changing them based on IS performance destroys the DSR trial-count
protection. Amend the spec document first if there is strong theoretical
reason to change a weight — never do so based on backtest outcomes.

v2 ATTEMPTED AND REVERTED (2026-04-06): Redistributed TFL->CTS based on
IC decay evidence. PBO degraded 0.250->0.500 — the change was data-mined
despite IC justification. CSCV sub-intervals disagreed on direction.
Template weights remain at v1 values.

Reference: CLAUDE.md §Regime layer, Template weights table.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Regime state identifiers
# ---------------------------------------------------------------------------

TRENDING: int = 0   # Low vol, directional price action, high ADX
CHOPPY: int = 1     # Moderate vol, mean-reverting, low trend strength
STRESS: int = 2     # High vol spike, macro fear, liquidation risk

# ---------------------------------------------------------------------------
# Book identifiers (ordered — used for DataFrame columns throughout the layer)
# ---------------------------------------------------------------------------

BOOKS: list[str] = ["tfl", "tfs", "ctl", "cts"]

# ---------------------------------------------------------------------------
# Template weights (locked)
# ---------------------------------------------------------------------------

BOOK_WEIGHTS: dict[int, dict[str, float]] = {
    TRENDING: {"tfl": 0.55, "tfs": 0.20, "ctl": 0.15, "cts": 0.10},
    CHOPPY:   {"tfl": 0.15, "tfs": 0.08, "ctl": 0.45, "cts": 0.32},
    STRESS:   {"tfl": 0.20, "tfs": 0.05, "ctl": 0.55, "cts": 0.20},
}

EXPOSURE_SCALAR: dict[int, float] = {
    TRENDING: 1.00,
    CHOPPY:   0.60,  # Kelly-optimal: SR_choppy/SR_trending ≈ 0.45; conservative step from 0.80
    STRESS:   0.40,  # now handles short-book conflicts that made 0.70 necessary
}

# ---------------------------------------------------------------------------
# Sanity assertions (fail loudly at import time if templates are corrupted)
# ---------------------------------------------------------------------------

_REGIMES = [TRENDING, CHOPPY, STRESS]
for _r in _REGIMES:
    _total = sum(BOOK_WEIGHTS[_r].values())
    assert abs(_total - 1.0) < 1e-9, (
        f"BOOK_WEIGHTS[{_r}] sums to {_total:.6f}, not 1.0 — templates corrupted"
    )
    assert 0.0 < EXPOSURE_SCALAR[_r] <= 1.0, (
        f"EXPOSURE_SCALAR[{_r}] = {EXPOSURE_SCALAR[_r]} out of (0, 1]"
    )
