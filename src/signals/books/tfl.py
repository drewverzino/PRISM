"""Book 1: Trend-Follow Long (TFL).

Captures sustained uptrends across the full universe.

Signal budget
-------------
28%  TFL-1  Multi-speed TSMOM (7d / 14d / 28d blend)
20%  TFL-2  Cross-sectional momentum, OI-growth-weighted (XSMOM)
12%  TFL-3  OI delta confirmation
 8%  TFL-4  Trend confirmation: CME basis carry (BTC) / volume-trend (others)
12%  TFL-5  Funding rate carry (asset-specific; positive carry = trend health)
 8%  TFL-6  Copper/gold ratio momentum (macro growth vs. safe-haven)
 7%  TFL-7  Credit spread signal (HY OAS, inverted: tight = bullish)
 5%  TFL-8  (reserved for VRP, Wave 2)

Weights sum to 100%.  TFL-8 is reserved but not yet implemented, so the
active blend uses 7 components summing to 95%.  The 5% gap is filled by VRP
in Wave 2; until then the signal is slightly conservative by design.

No multi-confirm gate — TFL fires on any non-zero blend.
Applies to all universe assets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.features import FeatureStore, cross_sectional_rank, z_score_normalize
from src.signals.base import BaseBook


class TFLBook(BaseBook):
    """Trend-Follow Long signal book."""

    name: str = "tfl"

    def compute(self, fs: FeatureStore) -> pd.DataFrame:
        """Return TFL scores for all symbols in *fs*.

        Parameters
        ----------
        fs:
            FeatureStore loaded for the desired date range.

        Returns
        -------
        pd.DataFrame
            Shape ``(dates × symbols)``, values in ``(-1, +1)``.
        """
        price_panel = fs.price_panel()
        log_ret_panel = fs.log_returns_panel(horizon=1)

        # Panel-level signals (computed once)
        xsmom_panel = _tfl_xsmom(log_ret_panel, price_panel, fs)
        # CME basis (BTC only) — loaded once outside the loop
        cme_basis = fs.cme_basis()

        # Track 5: Cross-asset vol dispersion (same as CTL).
        # When assets diverge, TFL's asset-specific signals are more differentiated.
        vol_panel = pd.DataFrame({
            sym: fs.parkinson_vol(sym, window=21)
            for sym in fs._symbols
        })
        vol_dispersion = vol_panel.std(axis=1) / (vol_panel.mean(axis=1) + 1e-8)
        vol_disp_z = z_score_normalize(vol_dispersion, window=63)
        vol_disp_scale = (1.0 + 0.5 * vol_disp_z).clip(0.5, 1.5)

        # Breadth confirmation scaling: fraction of universe above 50d MA.
        # High breadth = broad-based trend = TFL more reliable (amplify).
        # Low breadth = narrow market = TFL less reliable (suppress).
        # Market-wide, but used as a SCALER (not a component) to avoid
        # adding a directional common factor to book output.
        # Z-score then sigmoid to [0.7, 1.3] — moderate range.
        # No new parameters (reuses breadth_ma_window=50 from param registry).
        breadth = fs.breadth(ma_window=50)
        breadth_z = z_score_normalize(breadth, window=63)
        breadth_scale = (1.0 + 0.3 * breadth_z).clip(0.7, 1.3)

        # Macro signals (market-wide, weekly) — loaded once before per-symbol loop
        cu_au_ratio = fs.copper_gold_ratio()
        credit_signal = fs.credit_spread()

        # Track 11: BTC lead-lag for alt signals.
        # BTC momentum changes lead alt price moves by 1-3 days because BTC
        # is the market bellwether.  Use BTC 7d TSMOM as a confirmation
        # scaler for non-BTC assets.  No new parameters.
        btc_ret = fs.log_returns("BTC", horizon=1)
        btc_mom_7d = btc_ret.rolling(7, min_periods=4).sum()
        btc_mom_z = z_score_normalize(btc_mom_7d, window=63)

        scores: dict[str, pd.Series] = {}
        for sym in fs._symbols:
            log_ret = fs.log_returns(sym, horizon=1)
            oi = fs.open_interest(sym)
            close = fs.close(sym)
            funding_ann = fs.funding_rate(sym) * 3 * 365
            ohlcv = fs.ohlcv(sym)

            tsmom = _tfl_tsmom(log_ret)
            xsmom = xsmom_panel[sym] if sym in xsmom_panel.columns else pd.Series(
                dtype=float, index=tsmom.index
            )
            oi_confirm = _tfl_oi_confirm(oi, close)
            # TFL-4: CME basis carry for BTC; volume-trend for all others
            if sym == "BTC" and not cme_basis.empty:
                trend_confirm = _tfl_cme_basis_carry(cme_basis, close)
            else:
                trend_confirm = _tfl_volume_trend(ohlcv, close)
            carry = _tfl_funding_carry(funding_ann)

            # Track 5: Autocorrelation trend confirmation.
            # Scale TSMOM weight by 20d return autocorrelation.
            # Positive autocorr = trending = TSMOM reliable.
            # Negative autocorr = mean-reverting = TSMOM unreliable.
            # No new parameters — 20d matches HMM autocorr feature.
            autocorr = log_ret.rolling(20, min_periods=10).apply(
                lambda x: x.autocorr(lag=1) if len(x) >= 10 else 0.0,
                raw=False,
            ).fillna(0)
            tsmom_scale = (1.0 + 0.5 * autocorr).clip(0.5, 1.5)

            # Reindex onto tsmom's index (handles both empty and aligned series)
            oi_c = oi_confirm.reindex(tsmom.index).fillna(0)
            vol_t = trend_confirm.reindex(tsmom.index).fillna(0)
            carry_r = carry.reindex(tsmom.index).fillna(0)
            # TFL-6: Copper/gold ratio — risk-on tailwind
            cu_au = cu_au_ratio.reindex(tsmom.index, method="ffill").fillna(0)
            # TFL-7: Credit spread — tight credit = strong risk appetite
            credit = credit_signal.reindex(tsmom.index, method="ffill").fillna(0)
            ac = tsmom_scale.reindex(tsmom.index).fillna(1.0)

            vd = vol_disp_scale.reindex(tsmom.index).fillna(1.0)

            # BTC lead-lag: for non-BTC assets, scale by BTC momentum direction.
            # When BTC momentum is positive, alts tend to follow → amplify.
            # When BTC momentum is negative, alts face headwinds → suppress.
            # For BTC itself, no scaling (would just double-count own momentum).
            if sym != "BTC":
                btc_lead = btc_mom_z.reindex(tsmom.index).fillna(0)
                btc_scale = (1.0 + 0.3 * btc_lead).clip(0.5, 1.5)
            else:
                btc_scale = pd.Series(1.0, index=tsmom.index)

            bs = breadth_scale.reindex(tsmom.index).fillna(1.0)

            scores[sym] = (
                (0.28 * tsmom * ac
                + 0.20 * xsmom
                + 0.12 * oi_c
                + 0.08 * vol_t
                + 0.12 * carry_r
                + 0.08 * cu_au
                + 0.07 * credit
                ) * vd * btc_scale * bs
            ).clip(-1, 1)

        return pd.DataFrame(scores)


# ---------------------------------------------------------------------------
# Signal component functions (spec §4 / TFL-1 through TFL-4)
# ---------------------------------------------------------------------------

def _tfl_tsmom(log_returns: pd.Series) -> pd.Series:
    """TFL-1: Multi-speed TSMOM (weight 0.40).

    Blend of 7d, 14d, 28d cumulative return signals, each normalized via
    rolling z-score + tanh.  Weights: 0.25 / 0.35 / 0.40 (longer = more weight).
    Han, Kang & Ryu (2024): optimal crypto TSMOM at 28d; blending reduces variance.
    """
    r7 = log_returns.rolling(7, min_periods=4).sum()
    r14 = log_returns.rolling(14, min_periods=7).sum()
    r28 = log_returns.rolling(28, min_periods=14).sum()
    s7 = z_score_normalize(r7, window=63)
    s14 = z_score_normalize(r14, window=63)
    s28 = z_score_normalize(r28, window=63)
    return 0.25 * s7 + 0.35 * s14 + 0.40 * s28


def _tfl_xsmom(
    log_ret_panel: pd.DataFrame,
    price_panel: pd.DataFrame,
    fs: FeatureStore,
) -> pd.DataFrame:
    """TFL-2: Cross-sectional momentum, OI-growth-weighted (weight 0.25).

    Ranks 21d cumulative returns cross-sectionally, weighted by OI growth rank.
    Assets with above-median 7d OI growth (new capital entering) are amplified;
    below-median OI growth (positioning unwinding) is down-weighted.

    OI growth window (7d) reuses the oi_window_7d parameter from TFL-3 — no
    new parameters added.  OI data is not used in TFS/CTL/CTS, so this change
    does not increase cross-book correlation.

    Replaces market-cap inverse weighting: OI growth is a more direct measure
    of demand-driven momentum sustainability than the small-cap premium.
    """
    r21 = log_ret_panel.rolling(21, min_periods=11).sum()
    xs = cross_sectional_rank(r21)

    # OI growth panel: 7d pct_change, ranked cross-sectionally (reuses oi_window_7d)
    oi_panel = pd.DataFrame({sym: fs.open_interest(sym) for sym in fs._symbols})
    oi_growth_rank = cross_sectional_rank(oi_panel.pct_change(7)).reindex(xs.index)

    # Weight range [0.5, 1.5]: above-median OI growth amplified, NaN → neutral 1.0
    oi_weight = 0.5 + oi_growth_rank.fillna(0.5)
    row_sums = oi_weight.sum(axis=1).replace(0, np.nan)
    n = oi_weight.shape[1]
    oi_weight_norm = oi_weight.div(row_sums, axis=0) * n

    return (xs * oi_weight_norm).clip(-1, 1)


def _tfl_oi_confirm(oi_usd: pd.Series, close: pd.Series) -> pd.Series:
    """TFL-3: OI delta confirmation (weight 0.20).

    Rising OI + rising price = new capital entering = trend confirmation.
    OI declining during price rise = potential exhaustion → signal weakens.
    """
    if oi_usd.empty:
        return pd.Series(dtype=float)
    oi_delta = z_score_normalize(oi_usd.pct_change(7), window=30)
    price_dir = np.sign(close.pct_change(7))
    return (oi_delta * price_dir).clip(-1, 1)


def _tfl_funding_carry(funding_8h_ann: pd.Series) -> pd.Series:
    """TFL-5: Funding rate carry — trend health signal (weight 0.15).

    Positive funding = longs pay shorts premium = demand-driven crowding.
    Moderate positive funding confirms a healthy uptrend (crowd is long but not
    yet over-extended). Extremely negative funding signals short crowding, which
    is CTL territory (not TFL) — here it acts as a TFL suppressor.

    This signal is anti-correlated with CTL-2 (extreme negative funding), which
    reduces the TFL-CTL pairwise correlation: when CTL fires (negative funding),
    TFL-5 is negative (below its norm), partially suppressing TFL output.
    This also provides asset-specific carry information orthogonal to breadth.

    No new parameters: uses existing zscore_window_63d=63.
    Carry / momentum interaction literature: Asness, Moskowitz & Pedersen (2013).
    """
    if funding_8h_ann.empty:
        return pd.Series(dtype=float)
    return z_score_normalize(funding_8h_ann, window=63).clip(-1, 1)


def _tfl_volume_trend(ohlcv: dict, close: pd.Series) -> pd.Series:
    """TFL-4: Volume-trend confirmation (weight 0.10).

    High volume in the direction of the 21d trend = genuine participation.
    Asset-specific (unlike market-wide breadth) — reduces TFL's common-factor
    overlap with TFS-3 breadth deterioration.

    Formula: z_score(volume, 50d) × sign(close.pct_change(21))
    Reuses breadth_ma_window=50 and xsmom_lookback=21 — no new parameters.

    Volume surge in uptrend → positive (trend has conviction).
    Volume surge in downtrend → negative (distribution / panic = TFL suppressor).
    """
    vol = ohlcv.get("volume", pd.Series(dtype=float))
    if vol.empty or close.empty:
        return pd.Series(dtype=float)
    vol_z = z_score_normalize(vol, window=50)
    price_dir = np.sign(close.pct_change(21))
    return (vol_z * price_dir).clip(-1, 1)


def _tfl_cme_basis_carry(cme_basis: pd.Series, close: pd.Series) -> pd.Series:
    """TFL-4 (BTC only): CME basis carry — institutional demand signal.

    Positive CME futures basis (contango) = institutions paying a premium
    for BTC futures exposure = institutional demand confirmation.  Captures
    a different risk factor from TSMOM (price momentum) and funding rate
    carry (retail perpetual market): the CME futures market is dominated
    by institutional participants whose positioning intent is expressed
    through the basis.

    Used only for BTC (CME BTC=F futures contract). Non-BTC assets use
    the volume-trend signal, preserving asset-specific diversity.

    Theoretical basis: Cong, Li, Tang & Yang (2021): CME futures premium
    captures institutional flow that predicts BTC returns.

    Reuses zscore_window_63d=63 — no new parameters.

    Parameters
    ----------
    cme_basis:
        CME BTC futures basis (premium/spot - 1), weekday-frequency.
    close:
        BTC daily close price (used for index alignment).
    """
    if cme_basis.empty or close.empty:
        return pd.Series(dtype=float)
    # Z-score the basis: positive = contango (bullish institutional demand)
    basis_z = z_score_normalize(cme_basis, window=63)
    # Align weekday CME data to crypto daily index
    basis_aligned = basis_z.reindex(close.index, method="ffill")
    return basis_aligned.clip(-1, 1)
