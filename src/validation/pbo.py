"""Probability of Backtest Overfitting (PBO).

⚠️ IMPLEMENTATION CAVEAT (be honest about this): this is a SIMPLIFIED
APPROXIMATION of CSCV, NOT canonical Bailey-López de Prado CSCV. Canonical CSCV
requires an N-configurations × T-periods performance matrix and measures how
often the best IS *configuration* underperforms OOS — i.e. overfitting from
*selection across competing strategies*. This routine instead takes the 15 CPCV
path-Sharpes of a SINGLE configuration, randomly bisects them S times, and maps
"best IS" to OOS by shared ordinal position (compute_pbo lines 48-70). With one
config there is nothing to select among, and the position-index mapping does not
correspond to a real config identity, so the resulting number is a rough
diagnostic of the path-Sharpe distribution's symmetry, not a true PBO. Treat it
as indicative only; a faithful PBO would log the performance matrix across every
configuration tried in autoresearch and run canonical CSCV on that.

Pass threshold: PBO < 0.30 (conservative; standard in literature is 0.50).

Reference: Bailey, Borwein, López de Prado & Zhu (2014),
           "Pseudo-Mathematics and Financial Charlatanism."
"""

from __future__ import annotations

import numpy as np


def compute_pbo(
    path_sharpes: list[float] | np.ndarray,
    n_submatrices: int = 8,
) -> dict:
    """Estimate PBO from CPCV path Sharpes.

    Parameters
    ----------
    path_sharpes:
        Annualized Sharpe from each CPCV path (typically 15 values).
    n_submatrices:
        Number of random partitions for the CSCV estimate. Default 8.

    Returns
    -------
    dict
        ``pbo``: PBO statistic in [0, 1].
        ``passed``: True if PBO < 0.30.
        ``n_submatrices``: number of partitions used.
        ``logit_values``: per-partition logit of relative OOS rank.
    """
    sharpes = np.asarray(path_sharpes, dtype=float)
    n = len(sharpes)
    if n < 4:
        return {"pbo": 1.0, "passed": False, "n_submatrices": 0, "logit_values": []}

    rng = np.random.default_rng(42)
    logit_values = []

    for _ in range(n_submatrices):
        # Random partition into two halves
        perm = rng.permutation(n)
        half = n // 2
        is_idx = perm[:half]
        oos_idx = perm[half: 2 * half]

        is_sharpes = sharpes[is_idx]
        oos_sharpes = sharpes[oos_idx]

        # Rank the IS Sharpes; find where the best IS performer ranks in OOS
        best_is_pos = np.argmax(is_sharpes)

        # Map best IS config to OOS: use same position index
        # (CSCV assumes a mapping between IS and OOS halves)
        if best_is_pos < len(oos_sharpes):
            oos_best_sharpe = oos_sharpes[best_is_pos]
        else:
            oos_best_sharpe = oos_sharpes[-1]

        # Relative rank of the best-IS performer in the OOS set
        oos_rank = (oos_sharpes < oos_best_sharpe).sum()
        relative_rank = oos_rank / max(len(oos_sharpes) - 1, 1)

        # Logit: log(p / (1-p)), clamped to avoid ±inf
        p = np.clip(relative_rank, 0.01, 0.99)
        logit = np.log(p / (1 - p))
        logit_values.append(float(logit))

    # PBO = fraction of partitions where logit < 0
    # (logit < 0 means the best IS performer ranked below median OOS)
    pbo = sum(1 for lv in logit_values if lv < 0) / len(logit_values)

    return {
        "pbo": float(pbo),
        "passed": pbo < 0.30,
        "n_submatrices": n_submatrices,
        "logit_values": logit_values,
    }
