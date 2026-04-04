"""Book 2: Trend-Follow Short (TFS).

Captures sustained downtrends. Short-side momentum earns significantly
less than long-side in crypto (Dobrynskaya 2021), so TFS receives 50%
of the capital budget allocated to TFL.

Signal budget
-------------
40%  TFS-1  Negative TSMOM (clipped to short direction only)
30%  TFS-2  Funding decline from elevated levels
30%  TFS-3  Asset-specific price-vs-63d-MA deviation (clipped to short)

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
        scores: dict[str, pd.Series] = {}
        for sym in fs._symbols:
            if sym not in _TFS_SYMBOLS:
                close = fs.close(sym)
                scores[sym] = pd.Series(np.nan, index=close.index)
                continue

            log_ret = fs.log_returns(sym, horizon=1)
            funding_ann = fs.funding_rate(sym) * 3 * 365
            close = fs.close(sym)

            s1 = _tfs_tsmom(log_ret)
            s2 = _tfs_funding_decline(funding_ann)
            s3 = _tfs_price_vs_ma(close)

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


def _tfs_price_vs_ma(close: pd.Series) -> pd.Series:
    """TFS-3: Asset-specific price-vs-63d-MA deviation (weight 0.30).

    Normalized price deviation below the 63d MA = specific asset in a sustained
    downtrend. Asset-specific (unlike market-wide breadth) — BTC and ETH can
    diverge, allowing position-level differentiation within the short book.

    Fires only when negative (price below MA = short direction), maintaining
    the 3/3 multi-confirm gate semantics.

    Reuses zscore_window_63d=63 — no new parameters.
    """
    if close.empty:
        return pd.Series(dtype=float)
    ma_63 = close.rolling(63, min_periods=32).mean()
    dev = z_score_normalize(close - ma_63, window=63)
    return dev.clip(upper=0)
