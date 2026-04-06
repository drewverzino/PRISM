"""Book 4: Contrarian Short (CTS).

Identifies overextension / extreme overvaluation to short against a
late-stage uptrend. Captures cycle tops and FOMO blow-offs.

Signal budget
-------------
30%  CTS-1  MVRV/NUPL overvaluation composite   (BTC/ETH only)
30%  CTS-2  Sustained elevated funding
25%  CTS-3  OI exhaustion at price highs (event-driven distribution signal)
15%  CTS-4  Recession probability momentum       (BTC/ETH only)

Activation gate
---------------
Same ≥2/4 logic as CTL: fires at full strength when ≥2 components are
in their extreme range (|value| > ACTIVATION_THRESHOLD ≈ 0.46).
With only 1 active: 30% size.

Applies to BTC, ETH, SOL, LINK (CFM nano perps).
AVAX excluded pending funding rate data backfill.
For SOL/LINK: CTS-1 (MVRV) unavailable — activation gate adjusts to 3 components.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.features import FeatureStore, z_score_normalize
from src.signals.base import ACTIVATION_THRESHOLD, BaseBook
from src.signals.books.tfl import _tfl_tsmom

# Assets this book applies to (CFM nano perps available)
_CTS_SYMBOLS: frozenset[str] = frozenset({"BTC", "ETH", "SOL", "LINK"})
# Assets with MVRV data (Coin Metrics only covers BTC/ETH)
_MVRV_SYMBOLS: frozenset[str] = frozenset({"BTC", "ETH"})


class CTSBook(BaseBook):
    """Contrarian Short signal book."""

    name: str = "cts"

    def compute(self, fs: FeatureStore) -> pd.DataFrame:
        """Return CTS scores for eligible assets (BTC, ETH, SOL, LINK).

        Assets not in ``_CTS_SYMBOLS`` are returned as all-NaN columns.
        For alts without MVRV data, CTS-1 is skipped and the activation
        gate adjusts to require >=2/3 components (same pattern as CTL).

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
        # Credit spread stress scaler: wide HY OAS spreads confirm stress.
        # credit_signal < -0.75 → stress confirmed → amplify CTS by 1.2×.
        # Loaded once outside the loop (market-wide signal).
        credit_signal = fs.credit_spread()

        scores: dict[str, pd.Series] = {}
        for sym in fs._symbols:
            if sym not in _CTS_SYMBOLS:
                close = fs.close(sym)
                scores[sym] = pd.Series(np.nan, index=close.index)
                continue

            close = fs.close(sym)
            funding_ann = fs.funding_rate(sym) * 3 * 365
            oi = fs.open_interest(sym)
            log_ret = fs.log_returns(sym, horizon=1)

            # CTS-1: MVRV decline — BTC/ETH only (Coin Metrics coverage)
            if sym in _MVRV_SYMBOLS:
                mvrv_fd = fs.mvrv_fd(sym)
                c1 = _cts_cycle_top(mvrv_fd)
            else:
                c1 = pd.Series(np.nan, index=close.index)

            c2 = _cts_sustained_funding(funding_ann)
            c3 = _cts_oi_exhaustion(oi, close)
            c4 = _cts_recession_momentum(fs.recession_prob(), close)

            # Activation gate — component-aware.
            # BTC/ETH: 4 components available, require >=3 for full strength.
            # Alts: 3 components (no MVRV), require >=2 for full strength.
            # Same pattern as CTL (ctl.py lines 94-97).
            components = pd.DataFrame({"c1": c1, "c2": c2, "c3": c3, "c4": c4})
            n_active = (components.abs() > ACTIVATION_THRESHOLD).sum(axis=1)
            n_available = 4 if sym in _MVRV_SYMBOLS else 3
            full_threshold = n_available - 2    # 2/4 or 1/3 (relaxed)
            partial_threshold = max(n_available - 3, 0)  # 1/4 or 0/3
            scale = n_active.apply(
                lambda n, ft=full_threshold, pt=partial_threshold: (
                    1.0 if n >= ft else (0.30 if n >= pt else 0.0)
                )
            )

            # Min-of-components blend: for short-only books, the most extreme
            # single short signal should dominate.  min() on [−1,0] components
            # selects the strongest short conviction on each day.
            c1_r = c1.reindex(close.index).fillna(0).clip(upper=0)
            c2_r = c2.reindex(close.index).fillna(0).clip(upper=0)
            c3_r = c3.reindex(close.index).fillna(0).clip(upper=0)
            c4_r = c4.reindex(close.index).fillna(0).clip(upper=0)
            blend = pd.concat([c1_r, c2_r, c3_r, c4_r], axis=1).min(axis=1).clip(-1, 0)

            # Track 5: Mean-reversion regime scaling.
            # Negative autocorr = mean-reverting = contrarian shorts more reliable.
            # Positive autocorr = trending = contrarian fires against trend (noise).
            # No new parameters — reuses 20d from TFL autocorr and HMM.
            autocorr = log_ret.rolling(20, min_periods=10).apply(
                lambda x: x.autocorr(lag=1) if len(x) >= 10 else 0.0,
                raw=False,
            ).fillna(0)
            cts_regime_scale = (1.0 - 0.5 * autocorr).clip(0.5, 1.5)
            regime_s = cts_regime_scale.reindex(close.index).fillna(1.0)

            # Credit stress scaler: wide credit spreads confirm contrarian opportunity.
            # credit_signal < -0.75 → stress confirmed → amplify CTS by 1.2×.
            credit = credit_signal.reindex(close.index, method="ffill").fillna(0)
            credit_stress_scale = pd.Series(1.0, index=close.index)
            credit_stress_scale[credit < -0.75] = 1.2

            scores[sym] = (blend * scale * regime_s * credit_stress_scale).clip(-1, 0)

        return pd.DataFrame(scores)


# ---------------------------------------------------------------------------
# Signal component functions (spec §4 / CTS-1 through CTS-4)
# ---------------------------------------------------------------------------

def _cts_cycle_top(mvrv_fd: pd.Series) -> pd.Series:
    """CTS-1: MVRV decline from elevated levels (weight 0.30).

    Input is fractionally-differenced MVRV (d=0.4). Instead of firing
    whenever MVRV is elevated (persistent in bull markets, anti-predictive
    at 7d), this version gates on MVRV DECLINE: only fires when MVRV
    is above its 252d mean AND its 14d change is negative.

    This converts CTS-1 from a persistent level signal into an event-
    driven reversal signal. Elevated MVRV declining = market cap falling
    relative to realized value = value destruction beginning. This
    captures the actual START of the cycle top, not just "MVRV is high."

    Reuses zscore_window_63d × 4 = 252 for level normalization and
    tfs_funding_window = 14 for decline detection — no new parameters.
    """
    if mvrv_fd.empty:
        return pd.Series(dtype=float)
    # MVRV elevated relative to annual context
    mvrv_z = z_score_normalize(mvrv_fd, window=252)
    mvrv_elevated = (mvrv_z > 0).astype(float)  # above 252d mean
    # MVRV declining over 14 days
    mvrv_declining = (mvrv_fd.diff(14) < 0).astype(float)
    # Combined: elevated AND declining = reversal from top
    reversal = mvrv_elevated * mvrv_declining
    # Scale by how elevated MVRV is (higher = more conviction)
    raw = reversal * mvrv_z.clip(lower=0)
    return (-z_score_normalize(raw, window=63)).clip(-1, 1)


def _cts_sustained_funding(
    funding_8h_ann: pd.Series,
    threshold_ann: float = 0.15,
) -> pd.Series:
    """CTS-2: Funding decline from elevated levels (weight 0.30).

    CHANGED: Same decline-gating approach as CTS-1 MVRV. Instead of
    "funding is persistently elevated" (which fires throughout bull
    markets), this fires when funding is elevated AND declining.

    The combination of elevated funding + declining momentum = crowded
    longs starting to unwind = the distribution phase that precedes
    price declines. This is event-driven and better timed at 7d horizon
    than the prior persistence-based approach.

    Reuses cts_funding_window=21 (z-score window) and existing 14d
    window for decline detection — no new parameters.

    Parameters
    ----------
    funding_8h_ann:
        Daily funding rate annualized (rate × 3 × 365).
    threshold_ann:
        Annualized threshold for "elevated" funding (default 15% APR).
    """
    if funding_8h_ann.empty:
        return pd.Series(dtype=float)
    # Funding elevated relative to recent history
    funding_z = z_score_normalize(funding_8h_ann, window=63)
    funding_elevated = (funding_z > 0).astype(float)  # above 63d mean
    # Funding declining over 14 days (was high, now falling)
    funding_declining = (funding_8h_ann.diff(14) < 0).astype(float)
    # Combined: elevated AND declining = unwinding from crowded longs
    reversal = funding_elevated * funding_declining
    # Scale by how elevated funding is (higher = more conviction)
    raw = reversal * funding_z.clip(lower=0)
    return (-z_score_normalize(raw, window=63)).clip(-1, 0)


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


def _cts_recession_momentum(
    recession_prob: pd.Series,
    close: pd.Series,
) -> pd.Series:
    """CTS-4: Recession probability momentum (weight 0.15).

    Rising recession probability = deteriorating macro conditions.
    When recession risk is accelerating while crypto prices are still
    elevated, the bull market's macro support is eroding.

    Different risk factor from other CTS components:
    - CTS-1 (MVRV) = on-chain cycle position
    - CTS-2 (funding) = derivatives positioning
    - CTS-3 (OI exhaustion) = microstructure distribution
    - CTS-4 (this) = macro economic regime deterioration

    Recession probability (FRED RECPROUSM156N) is smoothed monthly
    data. The 30-day pct_change captures the monthly direction change.
    Gated by price being above its 63d mean — only fires when macro
    deterioration coincides with still-elevated prices (not during
    already-crashed markets).

    Theoretical basis: macro-finance linkage — tightening financial
    conditions (rising recession risk) precede crypto drawdowns because
    risk budgets contract before prices adjust (Adrian & Shin 2014).

    Reuses zscore_window_63d=63. 30-day lookback matches the monthly
    reporting frequency of the underlying FRED series — not optimized.

    Parameters
    ----------
    recession_prob:
        Smoothed US recession probability (0–100 scale), daily.
    close:
        Daily close price of the crypto asset.
    """
    if recession_prob.empty or close.empty:
        return pd.Series(dtype=float)
    # 30-day change in recession probability (monthly natural frequency)
    rec_momentum = recession_prob.pct_change(30)
    rec_z = z_score_normalize(rec_momentum, window=63)
    # Gate: only fire when crypto price is above its 63d mean
    # (elevated prices + rising recession risk = vulnerable)
    price_above_mean = (close > close.rolling(63, min_periods=32).mean()).astype(float)
    # Align recession prob (daily FRED) to crypto daily index
    rec_aligned = rec_z.reindex(close.index, method="ffill")
    # Rising recession prob + elevated price = bearish for CTS
    raw = rec_aligned * price_above_mean
    return (-raw).clip(-1, 0)
