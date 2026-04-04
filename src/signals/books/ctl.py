"""Book 3: Contrarian Long (CTL).

Identifies capitulation / extreme undervaluation events to go long
against the prevailing trend. Fires infrequently (10–20% of weeks)
but with high conviction when conditions align.

Signal budget
-------------
35%  CTL-1  MVRV/NUPL undervaluation composite   (BTC/ETH only)
30%  CTL-2  Extreme negative funding (crowded shorts)
20%  CTL-3  Post-liquidation-cascade mean reversion
15%  CTL-4  DVOL implied-vol fear spike           (BTC/ETH only)

Activation gate
---------------
Fires at full strength only when ≥2 of 4 components are in their
extreme range (|normalized value| > ACTIVATION_THRESHOLD ≈ 0.46,
equivalent to |z-score| > 1.0 pre-tanh).
With only 1 component active: reduce signal by 70% (multiply by 0.30).

For alts (SOL/AVAX/LINK): CTL-1 and CTL-4 are unavailable (NaN).
The gate is applied to the available components only; ≥2 available
components active still triggers full strength.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.features import FeatureStore, z_score_normalize
from src.signals.base import ACTIVATION_THRESHOLD, BaseBook


class CTLBook(BaseBook):
    """Contrarian Long signal book."""

    name: str = "ctl"

    def compute(self, fs: FeatureStore) -> pd.DataFrame:
        """Return CTL scores for all symbols in *fs*.

        Parameters
        ----------
        fs:
            FeatureStore loaded for the desired date range.

        Returns
        -------
        pd.DataFrame
            Shape ``(dates × symbols)``, values in ``[0, +1]``.
            (CTL is a long-only book; negative blend values are floored at 0.)
        """
        scores: dict[str, pd.Series] = {}
        for sym in fs._symbols:
            close = fs.close(sym)
            funding_ann = fs.funding_rate(sym) * 3 * 365
            liq = fs.liquidations(sym)
            mvrv_fd = fs.mvrv_fd(sym)
            dvol = fs.dvol(sym)
            park_vol_30 = fs.parkinson_vol(sym, window=30)

            # Component signals (NaN when data unavailable)
            c1 = _ctl_cycle_position(mvrv_fd)  # BTC/ETH only, frac-diff input
            c2 = _ctl_funding_extreme(funding_ann)
            c3 = _ctl_liquidation_cascade(
                liq.get("liq_long", pd.Series(dtype=float)),
                liq.get("liq_short", pd.Series(dtype=float)),
                close,
            )
            c4 = _ctl_dvol_fear(dvol, park_vol_30)    # BTC/ETH only

            # Activation gate: count components in extreme range
            components = pd.DataFrame({"c1": c1, "c2": c2, "c3": c3, "c4": c4})
            n_active = (components.abs() > ACTIVATION_THRESHOLD).sum(axis=1)
            scale = n_active.apply(lambda n: 1.0 if n >= 2 else (0.30 if n == 1 else 0.0))

            # Weighted blend (NaN components drop out of blend via skipna default)
            blend = (
                0.35 * c1.reindex(close.index).fillna(0)
                + 0.30 * c2.reindex(close.index).fillna(0)
                + 0.20 * c3.reindex(close.index).fillna(0)
                + 0.15 * c4.reindex(close.index).fillna(0)
            ).clip(0, 1)  # CTL is long-only — floor at 0

            scores[sym] = (blend * scale).clip(0, 1)

        return pd.DataFrame(scores)


# ---------------------------------------------------------------------------
# Signal component functions (spec §4 / CTL-1 through CTL-4)
# ---------------------------------------------------------------------------

def _ctl_cycle_position(mvrv_fd: pd.Series) -> pd.Series:
    """CTL-1: MVRV undervaluation signal (weight 0.35).

    CHANGED FROM v1: Input is fractionally-differenced MVRV (d=0.4).
    Normalization window reduced from 252 → 63 days because frac-diff
    preserves the long-run memory the 252d window was attempting to capture.

    NUPL removed: r=0.997 with MVRV after frac-diff (NUPL = (MVRV-1)/MVRV,
    mathematically linked). The 50/50 blend was cosmetically two signals
    but functionally one. Using MVRV alone is cleaner and avoids
    double-counting in the activation gate.

    Low frac-diff MVRV = realized market cap well below cost basis = bullish.
    """
    if mvrv_fd.empty:
        return pd.Series(dtype=float)
    return z_score_normalize(-mvrv_fd, window=63).clip(-1, 1)


def _ctl_funding_extreme(
    funding_8h_ann: pd.Series,
    threshold_ann: float = -0.40,
) -> pd.Series:
    """CTL-2: Extreme negative funding (crowded shorts) (weight 0.30).

    Funding below -40% APR = extreme short crowding = contrarian long setup.
    Captures both the binary extreme condition and its magnitude below the threshold.

    Parameters
    ----------
    funding_8h_ann:
        Daily funding rate annualized (rate × 3 × 365).
    threshold_ann:
        Annualized funding threshold for "extreme short crowding" (default -40% APR).
    """
    if funding_8h_ann.empty:
        return pd.Series(dtype=float)
    # How far below the threshold (positive = more extreme short crowding).
    # Uses absolute level (not z-scored) so a persistently low funding rate
    # still produces a positive signal rather than collapsing to zero.
    excess = (threshold_ann - funding_8h_ann).clip(lower=0)
    return (excess / abs(threshold_ann)).clip(0, 1)


def _ctl_liquidation_cascade(
    liq_long: pd.Series,
    liq_short: pd.Series,
    close: pd.Series,
) -> pd.Series:
    """CTL-3: Post-liquidation-cascade mean reversion (weight 0.20).

    Large long-liquidation events during price declines mark exhaustion.
    Signal fires 2 days after the event (mean reversion lag).

    CHANGED: uses net long liquidations (liq_long - liq_short) clipped at 0.
    When liq_long >> liq_short = one-sided long capitulation = genuine exhaustion.
    When both liq_long and liq_short are large (mutual liquidation / volatility spike),
    the net is near zero — signal correctly suppressed.  liq_short was passed but
    previously unused.
    """
    if liq_long.empty:
        return pd.Series(dtype=float, index=close.index)
    liq_s = liq_short.reindex(liq_long.index).fillna(0)
    net_long_liq = (liq_long - liq_s).clip(lower=0)  # only one-sided long liquidation
    large_event = z_score_normalize(net_long_liq, window=14)
    price_fall = (close.pct_change(3) < -0.05).astype(float)
    raw = (large_event * price_fall).shift(2)
    return z_score_normalize(raw.clip(lower=0), window=14).clip(-1, 1)


def _ctl_dvol_fear(dvol: pd.Series, realized_vol_30: pd.Series) -> pd.Series:
    """CTL-4: Implied vol spike / fear signal (weight 0.15).

    VRP spike (implied > realized) = peak fear = contrarian long entry.
    VRP = DVOL - realized_vol_30 (both annualized percent).
    Applied to BTC and ETH only (DVOL available only for these).

    Parameters
    ----------
    dvol:
        Deribit 30-day implied vol index (annualized percent).
    realized_vol_30:
        30-day Parkinson realized vol (annualized, from FeatureStore).
    """
    if dvol.empty or realized_vol_30.empty:
        return pd.Series(dtype=float)
    # Align on common index before subtracting
    vrp = (dvol - realized_vol_30 * 100).dropna()  # DVOL is %, realized is decimal
    if vrp.empty:
        return pd.Series(dtype=float)
    return z_score_normalize(vrp, window=63).clip(-1, 1)
