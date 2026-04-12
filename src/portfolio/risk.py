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
        stop_loss_sigma: float = 3.0,
    ) -> None:
        self.initial_nav = initial_nav
        self.dd_full_exit = dd_full_exit
        self.dd_exponent = dd_exponent
        self.dd_floor = dd_floor
        self.liquidation_threshold = liquidation_threshold
        self.vol_spike_days = vol_spike_days
        self.single_asset_loss_threshold = single_asset_loss_threshold
        self.stop_loss_sigma = stop_loss_sigma  # multiples of weekly vol for stop-loss

        self.hwm = initial_nav
        self.nav = initial_nav
        self._dd_scale = 1.0  # current drawdown scale (asymmetric recovery)
        self._vol_spike_remaining: int = 0  # days left in vol-spike halving

        # Per-position stop-loss state (v2 addendum)
        # Reset on each call to notify_rebalance().
        self._position_cumret: dict[str, float] = {}   # cumulative log-return since last rebalance
        self._current_weights: dict[str, float] = {}   # weights at last rebalance
        self._stopped_out: set[str] = set()            # assets currently zeroed by stop-loss

    def notify_rebalance(self, weights: pd.Series) -> None:
        """Record new target weights at each Friday rebalance.

        Resets the per-position stop-loss tracking so cumulative returns
        are measured from each new entry, not carried across rebalances.
        Must be called BEFORE the first apply() call of the new rebalance period.

        Parameters
        ----------
        weights:
            New target weights from the portfolio constructor.
        """
        self._current_weights = weights.to_dict()
        self._position_cumret = {asset: 0.0 for asset in weights.index}
        self._stopped_out.clear()

    def apply(
        self,
        weights: pd.Series,
        nav: float,
        asset_returns: pd.Series | None = None,
        realized_vol: pd.Series | None = None,
        portfolio_vol_5d: float = 0.0,
        portfolio_vol_60d: float = 0.0,
        periods_per_step: int = 7,
    ) -> pd.Series:
        """Apply all risk controls and return adjusted weights.

        Parameters
        ----------
        weights:
            Raw target weights per asset (from constructor).
        nav:
            Current NAV.
        asset_returns:
            Today's daily return per asset (for single-asset loss check
            and per-position stop-loss tracking).
            Optional — both checks skipped if not provided.
        realized_vol:
            Annualised Parkinson vol per asset (for stop-loss threshold).
            Optional — stop-loss threshold defaults to 0.5 annualised if absent.
        portfolio_vol_5d:
            5-day realised portfolio vol (annualised).
        portfolio_vol_60d:
            60-day realised portfolio vol (annualised).
        periods_per_step:
            Number of calendar days between calls to ``apply()``. Default 7
            (weekly rebalance) preserves pre-v5 behavior. Pass 1 for daily
            iteration (v5 pipeline daily mode). Used to compute the
            per-position stop-loss threshold as 3σ of the expected return
            over ``periods_per_step`` days.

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

        # --- 5. Per-position stop-loss (v2 addendum, S30 Track 2 fix) ---
        # Track each position's WEIGHTED cumulative log-return contribution to
        # portfolio P&L since the last rebalance, then compare against a 3σ
        # threshold on that same portfolio-contribution scale.
        #
        # S30 Track 2 fix (Bug 6 from v5_baselines.md): the pre-S30 code
        # accumulated the UNWEIGHTED asset return (`ret_today`) into
        # `_position_cumret`, but compared it against a WEIGHT-SCALED threshold
        # (`w * vol * sqrt(step/252)`). The two sides were in incompatible units:
        # an asset cumret of -0.10 would stop out a 10% position against a
        # threshold of roughly -0.0945% NAV — 10× too tight for routine 1-2%
        # daily moves. The fix is to weight the cumret by the position size,
        # so both `_position_cumret[asset]` and `threshold` are expressed in
        # portfolio-contribution units.
        if asset_returns is not None and realized_vol is not None:
            for asset in adjusted.index:
                if asset in self._stopped_out:
                    adjusted[asset] = 0.0
                    continue
                ret_today = float(asset_returns.get(asset, 0.0))
                w = abs(float(self._current_weights.get(asset, 0.0)))
                # Weighted contribution to portfolio return over the step.
                # Weight is fixed within a rebalance period (reset in
                # notify_rebalance), so this accumulation is self-consistent.
                self._position_cumret[asset] = (
                    self._position_cumret.get(asset, 0.0) + ret_today * w
                )
                # Expected vol over `periods_per_step` days, in portfolio
                # contribution units:
                #   step_vol = w × asset_vol × sqrt(periods_per_step / 252)
                # At the default 7 this is the pre-v5 weekly threshold scale.
                # v5 daily mode passes periods_per_step=1 for the per-day threshold.
                vol = float(realized_vol.get(asset, 0.5))
                step_vol = w * vol * np.sqrt(float(periods_per_step) / 252.0)
                threshold = -self.stop_loss_sigma * step_vol
                if step_vol > 1e-6 and self._position_cumret[asset] < threshold:
                    adjusted[asset] = 0.0
                    self._stopped_out.add(asset)

        return adjusted


# ---------------------------------------------------------------------------
# Funding carry (v4 — Amendment B: symmetric, both long and short legs)
# ---------------------------------------------------------------------------

def compute_funding_pnl(
    weights: pd.Series,
    funding_rates: pd.Series,
    nav: float,
    holding_period_days: float = 7.0,
) -> pd.Series:
    """Funding P&L for all positions (long and short) over the holding period.

    v4 change from v3: previously only applied to short positions (weight < 0).
    Now applied universally to all positions regardless of direction.

    Formula: pnl_i = -funding_rate_i × weight_i × NAV × (holding_period / 365)

    Sign algebra:
      Long position (weight > 0), positive funding:  -positive × positive → negative (cost) ✓
      Short position (weight < 0), positive funding: -positive × negative → positive (income) ✓
      Long position (weight > 0), negative funding:  -negative × positive → positive (income) ✓
      Short position (weight < 0), negative funding: -negative × negative → negative (cost) ✓

    Dollar-neutral portfolio (Σ weights = 0) with uniform funding rate → zero net P&L ✓

    Parameters
    ----------
    weights:
        Target fractional weights per asset, signed (positive = long perp).
        Must use the same index as funding_rates.
    funding_rates:
        Annualised funding rate per asset. Positive = longs pay shorts.
        Typically in range [-0.5, +2.0] (annualised; daily ~0.01%-0.5%).
    nav:
        Portfolio NAV in USD at the start of the holding period.
    holding_period_days:
        Duration of the holding period in calendar days. Default 7 (weekly rebalance).

    Returns
    -------
    pd.Series
        Funding P&L per asset in USD. Negative = cost. Positive = income.
        Index matches the intersection of weights and funding_rates indices.
    """
    holding_fraction = holding_period_days / 365.0
    common = weights.index.intersection(funding_rates.index)
    w = weights.loc[common]
    f = funding_rates.loc[common]
    return -f * w * nav * holding_fraction


def check_margin_buffer(
    target_weights: pd.Series,
    nav: float,
    initial_margin_rate: float,
    buffer_threshold: float = 0.30,
) -> tuple[bool, pd.Series]:
    """Check whether target weights leave sufficient free margin.

    Returns True if the rebalance is safe to execute. Returns False if
    the resulting positions would leave less than buffer_threshold free margin.

    When False: scale all target weights proportionally until the buffer is
    satisfied. Proportional scaling preserves signal direction and conviction.

    Parameters
    ----------
    target_weights:
        Signed fractional weights (fraction of NAV per asset).
    nav:
        Portfolio NAV in USD.
    initial_margin_rate:
        CFM (or Kraken) initial margin requirement as fraction of notional.
    buffer_threshold:
        Minimum free margin as fraction of NAV. Default 0.30 (30%).

    Returns
    -------
    (is_safe, adjusted_weights)
        is_safe: True if no scaling was required.
        adjusted_weights: weights after scaling (unchanged if is_safe=True).

    Notes
    -----
    This function is a LIVE EXECUTION guard. In the backtest, margin is assumed
    to be non-binding at PRISM's gross leverage levels (mean 0.29×, max 1.04×).
    Do not use this function to gate backtest positions.
    """
    gross_notional = target_weights.abs().sum() * nav
    required_margin = gross_notional * initial_margin_rate
    free_fraction = (nav - required_margin) / nav

    if free_fraction >= buffer_threshold:
        return True, target_weights.copy()

    # Scale down proportionally until free margin constraint is satisfied.
    # At scale s: required_margin = gross_notional × s × margin_rate
    # free_fraction at scale s = 1 - gross_notional × s × margin_rate / nav
    # Set equal to buffer_threshold → solve for s:
    # s = (1 - buffer_threshold) × nav / (gross_notional × margin_rate)
    if gross_notional * initial_margin_rate < 1e-10:
        return True, target_weights.copy()

    scale = (1.0 - buffer_threshold) * nav / (gross_notional * initial_margin_rate)
    scale = min(scale, 1.0)  # never scale up
    return False, target_weights * scale
