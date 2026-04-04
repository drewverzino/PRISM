"""Book 4: Contrarian Short (CTS).

Identifies overextension / extreme overvaluation to short against a
late-stage uptrend. Captures cycle tops and FOMO blow-offs.

Signal budget
-------------
30%  CTS-1  MVRV/NUPL overvaluation composite   (BTC/ETH only)
30%  CTS-2  Sustained elevated funding
25%  CTS-3  OI exhaustion at price highs (event-driven distribution signal)
15%  CTS-4  DVOL complacency at price highs     (BTC/ETH only)

Activation gate
---------------
Same ≥2/4 logic as CTL: fires at full strength when ≥2 components are
in their extreme range (|value| > ACTIVATION_THRESHOLD ≈ 0.46).
With only 1 active: 30% size.

Applies to BTC and ETH only (CFM nano perp constraint).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.features import FeatureStore, z_score_normalize
from src.signals.base import ACTIVATION_THRESHOLD, BaseBook
from src.signals.books.tfl import _tfl_tsmom

# Assets this book applies to (CFM nano perp constraint)
_CTS_SYMBOLS: frozenset[str] = frozenset({"BTC", "ETH"})


class CTSBook(BaseBook):
    """Contrarian Short signal book."""

    name: str = "cts"

    def compute(self, fs: FeatureStore) -> pd.DataFrame:
        """Return CTS scores for BTC and ETH only.

        Assets not in ``_CTS_SYMBOLS`` are returned as all-NaN columns.

        Parameters
        ----------
        fs:
            FeatureStore loaded for the desired date range.

        Returns
        -------
        pd.DataFrame
            Shape ``(dates × symbols)``, values in ``[-1, 0]`` for
            eligible assets.  All NaN for ineligible assets.
        """
        scores: dict[str, pd.Series] = {}
        for sym in fs._symbols:
            if sym not in _CTS_SYMBOLS:
                close = fs.close(sym)
                scores[sym] = pd.Series(np.nan, index=close.index)
                continue

            close = fs.close(sym)
            funding_ann = fs.funding_rate(sym) * 3 * 365
            oi = fs.open_interest(sym)
            mvrv_fd = fs.mvrv_fd(sym)
            dvol = fs.dvol(sym)

            c1 = _cts_cycle_top(mvrv_fd)
            c2 = _cts_sustained_funding(funding_ann)
            c3 = _cts_oi_exhaustion(oi, close)
            c4 = _cts_dvol_complacency(dvol, close)

            # Activation gate — tighter than CTL: requires ≥3/4 for full strength.
            # In a persistent bull market, 2/4 conditions (MVRV + funding) often coexist
            # without a genuine top forming.  Requiring 3/4 filters to genuine extremes.
            components = pd.DataFrame({"c1": c1, "c2": c2, "c3": c3, "c4": c4})
            n_active = (components.abs() > ACTIVATION_THRESHOLD).sum(axis=1)
            scale = n_active.apply(lambda n: 1.0 if n >= 3 else (0.30 if n >= 2 else 0.0))

            # Weighted blend (NaN components replaced with 0)
            blend = (
                0.30 * c1.reindex(close.index).fillna(0)
                + 0.30 * c2.reindex(close.index).fillna(0)
                + 0.25 * c3.reindex(close.index).fillna(0)
                + 0.15 * c4.reindex(close.index).fillna(0)
            ).clip(-1, 0)  # CTS is short-only — cap at 0

            scores[sym] = (blend * scale).clip(-1, 0)

        return pd.DataFrame(scores)


# ---------------------------------------------------------------------------
# Signal component functions (spec §4 / CTS-1 through CTS-4)
# ---------------------------------------------------------------------------

def _cts_cycle_top(mvrv_fd: pd.Series) -> pd.Series:
    """CTS-1: MVRV overvaluation signal (weight 0.30).

    Input is fractionally-differenced MVRV (d=0.4). Since frac-diff is
    stationary, a 63d z-score window normalizes only against the recent 2
    months — when MVRV stays elevated for >63 days in a bull market, the
    z-score resets toward zero and CTS-1 stops firing.

    CHANGED: window expanded 63d → 252d (annual context). The 252d window
    requires frac-diff MVRV to be elevated vs the full-year distribution,
    making CTS-1 fire less persistently during sustained uptrends and more
    selectively at genuine cycle extremes.

    Uses zscore_window_63d × 4 = 252 (derived; no new free parameter).
    """
    if mvrv_fd.empty:
        return pd.Series(dtype=float)
    return (-z_score_normalize(mvrv_fd, window=252)).clip(-1, 1)


def _cts_sustained_funding(
    funding_8h_ann: pd.Series,
    threshold_ann: float = 0.15,
    persistence_days: int = 14,
) -> pd.Series:
    """CTS-2: Sustained elevated funding (weight 0.30).

    Funding above 15% APR for 14+ consecutive days = structurally crowded longs.
    Combines persistence (rolling fraction above threshold) with level magnitude.

    Parameters
    ----------
    funding_8h_ann:
        Daily funding rate annualized (rate × 3 × 365).
    threshold_ann:
        Annualized threshold for "elevated" funding (default 15% APR).
    persistence_days:
        Rolling window for persistence fraction (default 14 days).
    """
    if funding_8h_ann.empty:
        return pd.Series(dtype=float)
    above_threshold = (funding_8h_ann > threshold_ann)
    persistence = above_threshold.rolling(
        persistence_days, min_periods=persistence_days // 2
    ).mean()
    magnitude = z_score_normalize(
        funding_8h_ann.clip(lower=threshold_ann), window=30
    )
    return (-z_score_normalize(persistence * magnitude, window=30)).clip(-1, 0)


def _cts_oi_exhaustion(oi: pd.Series, close: pd.Series) -> pd.Series:
    """CTS-3: OI exhaustion at price highs (weight 0.25).

    Price near a 28-day high while OI is declining = distribution.
    Smart money reduces exposure while price is still elevated — a genuine
    top setup rather than a persistent-state indicator.

    Event-driven: fires only when BOTH conditions hold simultaneously,
    returning near-zero otherwise. This sparsity reduces correlation with
    TFL's continuous trend signal and avoids the persistent-bull-market
    false-positive problem of the prior L/S leverage proxy.

    Parameters: reuses oi_confirm_window=7 (OI delta, no new param) and
    tsmom_28d_weight window=28 (new-high lookback, no new param).
    """
    if oi.empty or close.empty:
        return pd.Series(dtype=float)

    idx = close.index.intersection(oi.index)
    if len(idx) < 28:
        return pd.Series(dtype=float)
    c = close.reindex(idx)
    o = oi.reindex(idx)

    # Continuous high-percentile: 1.0 = at 28d high, 0.0 = at 28d low
    rolling_high = c.rolling(28, min_periods=14).max()
    rolling_low = c.rolling(28, min_periods=14).min()
    high_pct = (c - rolling_low) / (rolling_high - rolling_low + 1e-8)

    # OI declining over 7 days (positive value when OI falls)
    oi_decline = (-o.pct_change(7)).clip(lower=0)

    # Combined: high price percentile × OI declining = exhaustion
    exhaustion = high_pct * oi_decline

    return (-z_score_normalize(exhaustion, window=63)).clip(-1, 0)


def _cts_dvol_complacency(dvol: pd.Series, close: pd.Series) -> pd.Series:
    """CTS-4: DVOL complacency at price highs (weight 0.15).

    Low implied volatility at elevated prices = market complacency.
    Option participants underpricing tail risk while prices are elevated
    → mean-reversion of vol will coincide with price decline.

    Unlike the prior DVOL VRP signal (which measured implied-realized gap),
    this measures complacency: DVOL low relative to its own history while
    prices are near highs.  The interaction term ensures the signal is
    event-driven: low DVOL alone (during bearish periods) doesn't fire;
    high prices alone (with elevated DVOL) doesn't fire.

    Asset-specific: BTC uses BTC DVOL, ETH uses ETH DVOL.  No cross-asset
    common factor since each asset has its own DVOL series.

    Theoretical basis: Bates (2000): implied vol levels predict future
    realized vol and returns; low IV regimes precede vol spikes.

    Parameters: reuses zscore_window_63d=63 for normalization and
    tsmom_28d_weight=28 for high-price lookback — no new parameters.

    Parameters
    ----------
    dvol:
        Deribit 30-day implied volatility for the asset.
    close:
        Daily close price of the crypto asset.
    """
    if dvol.empty or close.empty:
        return pd.Series(dtype=float)
    # Low DVOL relative to recent history: invert z-score so LOW dvol = positive
    dvol_low = -z_score_normalize(dvol, window=63)
    dvol_low = dvol_low.clip(lower=0)  # only care about below-average DVOL

    # Price near 28-day highs
    rolling_high = close.rolling(28, min_periods=14).max()
    rolling_low = close.rolling(28, min_periods=14).min()
    high_pct = (close - rolling_low) / (rolling_high - rolling_low + 1e-8)

    # Complacency = low DVOL × price at highs
    complacency = dvol_low * high_pct
    # Align DVOL index to close index
    complacency_aligned = complacency.reindex(close.index, method="ffill")

    return (-z_score_normalize(complacency_aligned, window=63)).clip(-1, 0)
