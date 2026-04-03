"""Book 2: Trend-Follow Short (TFS).

Captures sustained downtrends. Short-side momentum earns significantly
less than long-side in crypto (Dobrynskaya 2021), so TFS receives 50%
of the capital budget allocated to TFL.

Signal budget
-------------
40%  TFS-1  Negative TSMOM (clipped to short direction only)
30%  TFS-2  Funding decline from elevated levels
30%  TFS-3  Breadth deterioration (% above 20d MA, clipped to short)

Multi-confirm gate (hard constraint, not a parameter)
-----------------------------------------------------
ALL 3 signals must agree (be non-zero in the short direction):
  3/3 agree → full strength
  2/3 agree → 50% size
  1/3 agree → 0 (no position)

Applies to BTC and ETH only (CFM nano perp availability).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.features import FeatureStore, z_score_normalize
from src.signals.base import BaseBook
from src.signals.books.tfl import _tfl_tsmom

# Signals are "active" (pointing short) when value < this threshold.
# Allows a tiny tolerance around zero.
_ACTIVE_THRESHOLD: float = -1e-6

# Assets this book applies to (CFM nano perp constraint)
_TFS_SYMBOLS: frozenset[str] = frozenset({"BTC", "ETH"})


class TFSBook(BaseBook):
    """Trend-Follow Short signal book."""

    name: str = "tfs"

    def compute(self, fs: FeatureStore) -> pd.DataFrame:
        """Return TFS scores for BTC and ETH only.

        Assets not in ``_TFS_SYMBOLS`` are returned as all-NaN columns.

        Parameters
        ----------
        fs:
            FeatureStore loaded for the desired date range.

        Returns
        -------
        pd.DataFrame
            Shape ``(dates × symbols)``, values in ``(-1, 0]`` for
            eligible assets.  All NaN for ineligible assets.
        """
        price_panel = fs.price_panel()
        breadth_det = _tfs_breadth_deterioration(price_panel)

        scores: dict[str, pd.Series] = {}
        for sym in fs._symbols:
            if sym not in _TFS_SYMBOLS:
                close = fs.close(sym)
                scores[sym] = pd.Series(np.nan, index=close.index)
                continue

            log_ret = fs.log_returns(sym, horizon=1)
            funding_ann = fs.funding_rate(sym) * 3 * 365

            s1 = _tfs_tsmom(log_ret)
            s2 = _tfs_funding_decline(funding_ann)
            s3 = breadth_det

            # Multi-confirm scaling: count signals pointing short (< threshold)
            active = pd.DataFrame({"s1": s1, "s2": s2, "s3": s3})
            n_active = (active < _ACTIVE_THRESHOLD).sum(axis=1)
            scale = n_active.map({3: 1.0, 2: 0.5, 1: 0.0, 0: 0.0})

            blend = (0.40 * s1 + 0.30 * s2 + 0.30 * s3).clip(-1, 0)
            scores[sym] = (blend * scale).clip(-1, 0)

        return pd.DataFrame(scores)


# ---------------------------------------------------------------------------
# Signal component functions (spec §4 / TFS-1 through TFS-3)
# ---------------------------------------------------------------------------

def _tfs_tsmom(log_returns: pd.Series) -> pd.Series:
    """TFS-1: Negative TSMOM (weight 0.40).

    Uses TFL TSMOM but clips to upper=0 — only passes through when the
    trend signal is negative (downtrend).
    """
    return _tfl_tsmom(log_returns).clip(upper=0)


def _tfs_funding_decline(funding_8h_ann: pd.Series) -> pd.Series:
    """TFS-2: Funding decline from elevated levels (weight 0.30).

    Funding declining from above 20% APR = crowded longs unwinding.
    Elevated AND falling funding confirms distribution (short setup).

    Parameters
    ----------
    funding_8h_ann:
        Daily funding rate annualized (rate × 3 × 365).
    """
    if funding_8h_ann.empty:
        return pd.Series(dtype=float)
    level = z_score_normalize(funding_8h_ann, window=30)
    momentum = z_score_normalize(funding_8h_ann.diff(7), window=30)
    # Positive when level is elevated AND momentum is negative (declining)
    signal = level * (-momentum)
    return (-signal).clip(-1, 0)  # invert: high-and-falling = negative


def _tfs_breadth_deterioration(prices_wide: pd.DataFrame) -> pd.Series:
    """TFS-3: Breadth deterioration (weight 0.30).

    Below 40% of universe above 20d MA = broad internal weakness.
    Clipped to upper=0: only fires when breadth is weak (short direction).
    """
    above_20 = (prices_wide > prices_wide.rolling(20, min_periods=10).mean()).mean(axis=1)
    signal = z_score_normalize(above_20, window=63)
    return signal.clip(upper=0)
