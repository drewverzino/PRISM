"""Risk controls: drawdown scaling and circuit breakers.

Applied daily — not just on Friday rebalance.

Drawdown scaling
----------------
Convex: ``max(floor, (1 - DD/DDmax)^exponent)`` with DDmax=-35%,
exponent=1.5, floor=10%.

At -15% DD → ~63% exposure (vs 50% under old linear/-30%).
At -25% DD → ~30% exposure (vs 17% under old linear/-30%).
At -35% DD → 10% exposure (floor; old linear hit 0% at -30%).

Convex scaling preserves more exposure during routine crypto corrections
(30% drawdowns are common in bull markets) while still deleveraging
aggressively in true tail events.

Asymmetric recovery: scale back up at half the rate (2% NAV recovery →
1% scale-up).  This hysteresis prevents whipsaw on/off at the boundary.

Literature: Chassang (2019, NYU) MinMax Drawdown Control.
            Nystrup, Boyd et al. (2019, Stanford / Annals of OR).

Circuit breakers (override scaling, applied in order)
----------------------------------------------------
1. NAV < 0.50 × initial → full liquidation (manual restart required)
2. 5d portfolio vol > 2× 60d portfolio vol → halve all positions for 5 days
3. Single asset loss > 15% in one day → zero that position immediately
4. Avg pairwise correlation > 0.85 → reduce 50% (handled in Ledoit-Wolf step)

Reference: CLAUDE.md §Portfolio layer, PRISM_spec_v2 §8.4.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def drawdown_scale_factor(
    nav: float,
    hwm: float,
    dd_full_exit: float = -0.35,
    exponent: float = 1.5,
    floor: float = 0.10,
) -> float:
    """Convex drawdown scaling factor.

    Formula: ``max(floor, 1 - (DD/DDmax)^exponent)``

    The exponent is applied to the **delevering amount** (DD/DDmax), not to
    the exposure.  This makes delevering convex: slow to start (preserving
    exposure at moderate drawdowns) and accelerating toward DDmax.

    At exponent=1.5, DDmax=-35%, floor=0.10:
      -15% DD → ~72% exposure (vs 50% under old linear/-30%)
      -25% DD → ~40% exposure (vs 17% under old linear/-30%)
      -35% DD → 10% exposure (floor; old linear hit 0% at -30%)

    Parameters
    ----------
    nav:
        Current portfolio NAV.
    hwm:
        High-water mark (highest NAV observed).
    dd_full_exit:
        Drawdown level at which the scale factor reaches the floor.
        Default -35% (extended from -30% for crypto's routine corrections).
    exponent:
        Convexity exponent on the delevering ratio.  1.0 = linear (old
        behavior).  1.5 = mildly convex (preserves more exposure at
        moderate drawdowns).  Literature-sourced from Chassang (2019).
    floor:
        Minimum exposure fraction.  Prevents full cash-lock, which
        permanently forfeits recovery capture.  Default 10%.

    Returns
    -------
    float
        Scale factor in [floor, 1.0]. Multiply target weights by this value.
    """
    if hwm <= 0:
        return 1.0
    dd = (nav / hwm) - 1.0
    if dd >= 0:
        return 1.0
    # ratio: how far through the DDmax range (positive number in [0, ∞))
    ratio = dd / dd_full_exit
    if ratio >= 1.0:
        # Past DDmax — return the floor
        return floor
    # Convex delevering: delevering_amount = ratio^exponent
    # Exposure = 1 - delevering_amount
    raw = 1.0 - ratio ** exponent
    return float(np.clip(raw, floor, 1.0))


class RiskManager:
    """Stateful risk manager that tracks NAV, HWM, and applies all risk controls.

    Parameters
    ----------
    initial_nav:
        Starting portfolio value in USD.
    dd_full_exit:
        Drawdown level for minimum exposure. Default -35%.
    dd_exponent:
        Convexity exponent for drawdown scaling. Default 1.5.
    dd_floor:
        Minimum exposure fraction at/past DDmax. Default 0.10.
    liquidation_threshold:
        Fraction of initial NAV below which full liquidation triggers.
        Default 0.50.
    vol_spike_days:
        Number of days to maintain halved positions after a vol spike.
        Default 5.
    single_asset_loss_threshold:
        Single-day loss threshold for zeroing an asset. Default -0.15.
    """

    def __init__(
        self,
        initial_nav: float,
        dd_full_exit: float = -0.35,
        dd_exponent: float = 1.5,
        dd_floor: float = 0.10,
        liquidation_threshold: float = 0.50,
        vol_spike_days: int = 5,
        single_asset_loss_threshold: float = -0.15,
    ) -> None:
        self.initial_nav = initial_nav
        self.dd_full_exit = dd_full_exit
        self.dd_exponent = dd_exponent
        self.dd_floor = dd_floor
        self.liquidation_threshold = liquidation_threshold
        self.vol_spike_days = vol_spike_days
        self.single_asset_loss_threshold = single_asset_loss_threshold

        self.hwm = initial_nav
        self.nav = initial_nav
        self._dd_scale = 1.0  # current drawdown scale (asymmetric recovery)
        self._vol_spike_remaining: int = 0  # days left in vol-spike halving

    def apply(
        self,
        weights: pd.Series,
        nav: float,
        asset_returns: pd.Series | None = None,
        portfolio_vol_5d: float = 0.0,
        portfolio_vol_60d: float = 0.0,
    ) -> pd.Series:
        """Apply all risk controls and return adjusted weights.

        Parameters
        ----------
        weights:
            Raw target weights per asset (from constructor).
        nav:
            Current NAV.
        asset_returns:
            Today's daily return per asset (for single-asset loss check).
            Optional — skipped if not provided.
        portfolio_vol_5d:
            5-day realised portfolio vol (annualised).
        portfolio_vol_60d:
            60-day realised portfolio vol (annualised).

        Returns
        -------
        pd.Series
            Risk-adjusted weights.
        """
        self.nav = nav
        adjusted = weights.copy()

        # --- 1. Full liquidation check ---
        if nav < self.initial_nav * self.liquidation_threshold:
            return pd.Series(0.0, index=weights.index)

        # --- 2. Update HWM and drawdown scaling ---
        if nav > self.hwm:
            self.hwm = nav
        target_scale = drawdown_scale_factor(
            nav, self.hwm, self.dd_full_exit, self.dd_exponent, self.dd_floor,
        )
        # Asymmetric recovery: scale up at half the rate it scaled down
        if target_scale > self._dd_scale:
            self._dd_scale += (target_scale - self._dd_scale) * 0.5
        else:
            self._dd_scale = target_scale
        adjusted = adjusted * self._dd_scale

        # --- 3. Vol spike: halve for vol_spike_days ---
        if portfolio_vol_60d > 1e-6 and portfolio_vol_5d > 2.0 * portfolio_vol_60d:
            self._vol_spike_remaining = self.vol_spike_days
        if self._vol_spike_remaining > 0:
            adjusted = adjusted * 0.5
            self._vol_spike_remaining -= 1

        # --- 4. Single-asset loss > threshold → zero that asset ---
        if asset_returns is not None:
            for asset in adjusted.index:
                if asset in asset_returns.index:
                    if asset_returns[asset] < self.single_asset_loss_threshold:
                        adjusted[asset] = 0.0

        return adjusted
