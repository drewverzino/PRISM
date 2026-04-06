"""Book 2: Trend-Follow Short (TFS).

Captures sustained downtrends. Short-side momentum earns significantly
less than long-side in crypto (Dobrynskaya 2021), so TFS receives 50%
of the capital budget allocated to TFL.

Signal budget (core gate)
-------------------------
35%  TFS-1  Short-term negative momentum (7d only, faster response)
25%  TFS-2  Funding decline from elevated levels
25%  TFS-3  Asset-specific price-vs-63d-MA deviation (clipped to short)
15%  TFS-4  DXY momentum (dollar strength as macro risk-off)

Additive post-gate (macro context, not gate participants)
---------------------------------------------------------
10%  TFS-5  Copper/gold ratio momentum (risk-off = gold outperforming)
10%  TFS-6  HY credit spread (risk-off = wide spreads)

The additive blend is: 80% gated core + 10% TFS-5 + 10% TFS-6.
Core signals pass through the multi-confirm gate; macro signals are
continuous and applied AFTER the gate. When the gate outputs 0
(≤2 active), macro signals provide a small residual (up to -0.20).

Multi-confirm gate (hard constraint, not a parameter)
-----------------------------------------------------
4/4 agree → full strength
3/4 agree → 50% size
≤2/4 agree → 0 (no position)

Applies to BTC, ETH, SOL, LINK (CFM nano perps).
AVAX excluded pending funding rate data backfill.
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

# Assets this book applies to (CFM nano perps available)
_TFS_SYMBOLS: frozenset[str] = frozenset({"BTC", "ETH", "SOL", "LINK"})


class TFSBook(BaseBook):
    """Trend-Follow Short signal book."""

    name: str = "tfs"

    def compute(self, fs: FeatureStore) -> pd.DataFrame:
        """Return TFS scores for eligible assets (BTC, ETH, SOL, LINK).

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
        # DXY is market-wide — load once outside the loop
        dxy = fs.dxy()

        # Macro signals (market-wide, additive post-gate)
        cu_au_ratio = fs.copper_gold_ratio()
        credit_signal = fs.credit_spread()

        # Track 5: Cross-asset vol dispersion (same metric as TFL/CTL).
        vol_panel = pd.DataFrame({
            sym: fs.parkinson_vol(sym, window=21)
            for sym in fs._symbols
        })
        vol_dispersion = vol_panel.std(axis=1) / (vol_panel.mean(axis=1) + 1e-8)
        vol_disp_z = z_score_normalize(vol_dispersion, window=63)
        vol_disp_scale = (1.0 + 0.5 * vol_disp_z).clip(0.5, 1.5)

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
            s4 = _tfs_dxy_momentum(dxy, close)

            # Multi-confirm scaling: count signals pointing short (< threshold)
            active = pd.DataFrame({"s1": s1, "s2": s2, "s3": s3, "s4": s4})
            n_active = (active < _ACTIVE_THRESHOLD).sum(axis=1)
            scale = n_active.map({4: 1.0, 3: 0.5, 2: 0.0, 1: 0.0, 0: 0.0})

            blend = (
                0.35 * s1
                + 0.25 * s2
                + 0.25 * s3
                + 0.15 * s4.reindex(s1.index).fillna(0)
            ).clip(-1, 0)
            vd = vol_disp_scale.reindex(blend.index).fillna(1.0)

            # Mean-reversion autocorrelation scaling (same pattern as CTS).
            # TFS fires at trend breaks — negative autocorr = mean-reverting
            # = trend breaks are genuine, not noise. Positive autocorr =
            # trending = trend breaks are temporary pullbacks (suppress).
            # No new parameters — reuses 20d from TFL/CTS/HMM.
            autocorr = log_ret.rolling(20, min_periods=10).apply(
                lambda x: x.autocorr(lag=1) if len(x) >= 10 else 0.0,
                raw=False,
            ).fillna(0)
            tfs_regime_scale = (1.0 - 0.5 * autocorr).clip(0.5, 1.5)
            rs = tfs_regime_scale.reindex(blend.index).fillna(1.0)

            gated_blend = (blend * scale * vd * rs).clip(-1, 0)

            # Additive macro components (post-gate, continuous, not binary).
            # Negative copper/gold ratio = gold outperforming = risk-off → short signal.
            # Negative credit spread = wide spreads = risk-off → short signal.
            # Clip to [0, 1] range to extract only the risk-off direction.
            cu_au = cu_au_ratio.reindex(blend.index, method="ffill").fillna(0)
            credit = credit_signal.reindex(blend.index, method="ffill").fillna(0)
            macro_cu_au = (-cu_au).clip(0, 1)    # Negative ratio → positive short conviction
            macro_credit = (-credit).clip(0, 1)   # Negative credit → positive short conviction

            # Additive blend: 80% gated core + 10% copper/gold + 10% credit
            scores[sym] = (
                0.80 * gated_blend
                - 0.10 * macro_cu_au
                - 0.10 * macro_credit
            ).clip(-1, 0)

        return pd.DataFrame(scores)


# ---------------------------------------------------------------------------
# Signal component functions (spec §4 / TFS-1 through TFS-3)
# ---------------------------------------------------------------------------

def _tfs_tsmom(log_returns: pd.Series) -> pd.Series:
    """TFS-1: Momentum reversal — positive→negative transition (weight 0.35).

    CHANGED: Apply reversal gating. Instead of "momentum is negative"
    (persistent during bear markets), fires when 7d momentum has just
    turned negative from positive — the actual trend break.

    Uses 7d cumulative return z-scored, gated by 14d return being positive
    (market was recently trending up). The combination captures the
    TRANSITION from uptrend to downtrend, which is more event-driven and
    better timed than persistent negative momentum.

    This also temporally separates TFS-1 from TFL-1 more effectively:
    TFL fires throughout uptrends, TFS fires at the exact moment the
    trend breaks — reducing TFL-TFS pairwise correlation.

    Reuses tsmom_7d_weight (7d), tfs_funding_window (14d), and
    zscore_window_63d — no new params.
    """
    r7 = log_returns.rolling(7, min_periods=4).sum()
    mom_z = z_score_normalize(r7, window=63)
    # Gate: 7d momentum negative AND 14d momentum was positive
    # This captures the transition, not the steady-state
    r14 = log_returns.rolling(14, min_periods=7).sum()
    short_neg = (mom_z < 0).astype(float)
    medium_was_pos = (r14 > 0).astype(float)
    # Transition: short-term turned negative but medium-term still positive
    transition = short_neg * medium_was_pos
    # Scale by momentum magnitude (more negative = stronger short)
    raw = transition * (-mom_z).clip(lower=0)
    return (-z_score_normalize(raw, window=63)).clip(-1, 0)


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


def _tfs_dxy_momentum(dxy: pd.Series, close: pd.Series) -> pd.Series:
    """TFS-4: DXY momentum as macro risk-off confirmation (weight 0.15).

    Rising USD (strengthening dollar) compresses global risk budgets and
    reduces capital flows to crypto. DXY momentum captures a genuinely
    different risk factor than crypto-native signals (funding, TSMOM,
    price-MA).

    Signal: z-score of 14-day DXY return, clipped to short direction.
    Fires when: dollar is strengthening (positive DXY momentum) →
    negative (short) signal for crypto.

    DXY is a market-wide factor, but the per-asset crypto-decline gate
    provides differentiation (each asset must independently be declining).

    Gated by crypto also declining (3d return < 0) to avoid firing during
    dollar-only moves that don't affect crypto.

    Theoretical basis: Borri (2019): crypto returns have significant
    negative beta to USD strength.

    Reuses tfs_funding_window=14 for DXY momentum lookback and
    zscore_window_63d=63 for normalization — no new parameters.

    Parameters
    ----------
    dxy:
        DXY close (US Dollar Index proxy via UUP ETF). Weekday-frequency.
    close:
        Daily close of the crypto asset.
    """
    if dxy.empty or close.empty:
        return pd.Series(dtype=float)
    # DXY 14-day return, z-scored: positive when dollar is strengthening
    dxy_ret = dxy.pct_change(14)
    dxy_z = z_score_normalize(dxy_ret, window=63)
    # Gate: crypto must also be declining (not just dollar rising)
    crypto_decline = (close.pct_change(3) < 0).astype(float)
    # Align DXY (weekday) to crypto (daily) — ffill for weekends
    dxy_aligned = dxy_z.reindex(close.index, method="ffill")
    # Positive DXY momentum + crypto declining → negative (short) signal
    raw = dxy_aligned * crypto_decline
    return (-raw).clip(-1, 0)
