r"""Idle-cash yield accounting (spec §8.3).

PRISM is a long/short perpetual book: positions are held on margin, so only a small
fraction of NAV is posted as collateral and the rest sits idle. That idle collateral
should earn the short risk-free rate (T-bills / effective fed funds), NOT zero.

This is a CASH-ACCOUNTING OVERLAY, not strategy alpha — it is computed from the
strategy's gross leverage and added to the period return *outside* the signal P&L, so
the core backtest (``run_v4_pipeline.daily_returns``) stays a pure measure of the
trading edge and remains bit-exact. Total economic return = strategy return + idle yield.

Mechanics (per spec §8.2/8.3):

.. math::
    \text{idle\_frac}_t   &= \mathrm{clip}(1 - \text{gross}_t \cdot m,\ 0,\ 1) \\
    \text{idle\_yield}_t  &= \text{idle\_frac}_t \cdot (\text{rf}_t - \text{spread}) / D

where ``gross_t = Σ_i |w_i|`` is gross leverage, ``m`` the per-unit-notional margin rate
(~0.10 for crypto perps), ``rf_t`` the annualised risk-free rate, ``spread`` a venue
haircut (10 bps), and ``D`` the day count (365, crypto clock).

The risk-free series is the real FRED **DFF** (effective fed funds) when backfilled into
the DB (``risk_free_rate`` table; see ``fetchers/fred.py``); otherwise a documented
annual-average fallback is used so the accounting works before the series is fetched.
"""
from __future__ import annotations

import pandas as pd

# Annual-average effective fed funds rate (FRED DFF). Used ONLY as a fallback when the
# daily ``risk_free_rate`` table has not been backfilled. Public, stable, well-documented.
# Productionize by backfilling the real daily DFF (FredFetcher._fetch_dff).
FALLBACK_DFF_ANNUAL: dict[int, float] = {
    2018: 0.0183, 2019: 0.0216, 2020: 0.0036, 2021: 0.0008, 2022: 0.0168,
    2023: 0.0503, 2024: 0.0513, 2025: 0.0433, 2026: 0.0433,
}
_FALLBACK_DEFAULT = 0.0433  # for years beyond the table (assume current regime)

DEFAULT_MARGIN_RATE = 0.10   # per-unit-notional initial margin for crypto perps (spec §8.2)
DEFAULT_SPREAD = 0.0010      # 10 bps venue haircut on idle yield (spec §8.3)
DAYS_PER_YEAR = 365.0        # crypto clock


def _annual_rf(dates: pd.DatetimeIndex, rf_series: pd.Series | None) -> pd.Series:
    """Annualised risk-free rate aligned to *dates*. Real DFF if given, else annual fallback."""
    if rf_series is not None and len(rf_series) > 0:
        s = rf_series.copy()
        s.index = pd.to_datetime(s.index)
        return s.reindex(dates, method="ffill").bfill()
    return pd.Series([FALLBACK_DFF_ANNUAL.get(d.year, _FALLBACK_DEFAULT) for d in dates],
                     index=dates, dtype=float)


def idle_fraction(gross_leverage: pd.Series, margin_rate: float = DEFAULT_MARGIN_RATE) -> pd.Series:
    """Fraction of NAV sitting idle = ``clip(1 - gross * margin_rate, 0, 1)`` per date."""
    return (1.0 - gross_leverage.astype(float) * margin_rate).clip(0.0, 1.0)


def idle_yield(
    daily_weights: pd.DataFrame,
    rf_series: pd.Series | None = None,
    *,
    margin_rate: float = DEFAULT_MARGIN_RATE,
    spread: float = DEFAULT_SPREAD,
) -> pd.Series:
    """Daily idle-cash yield contribution (fraction of NAV per day), indexed like *daily_weights*.

    Parameters
    ----------
    daily_weights:
        (dates × assets) portfolio weights (signed). Gross leverage = ``Σ_i |w_i|`` per day.
    rf_series:
        Annualised risk-free rate (real daily DFF). ``None`` → documented annual fallback.
    margin_rate, spread:
        Per-unit-notional margin and venue haircut.
    """
    if daily_weights is None or daily_weights.empty:
        return pd.Series(dtype=float)
    dates = pd.to_datetime(daily_weights.index)
    gross = daily_weights.abs().sum(axis=1)
    gross.index = dates
    frac = idle_fraction(gross, margin_rate)
    rf = (_annual_rf(dates, rf_series) - spread).clip(lower=0.0)
    return (frac * rf / DAYS_PER_YEAR).rename("idle_yield")


def annual_rf_on(date, rf_series: pd.Series | None = None) -> float:
    """Annualised risk-free rate for a single *date* — real DFF (ffill) if given, else fallback."""
    if rf_series is not None and len(rf_series) > 0:
        s = rf_series.copy()
        s.index = pd.to_datetime(s.index)
        v = s.reindex([pd.to_datetime(date)], method="ffill")
        if len(v) and pd.notna(v.iloc[0]):
            return float(v.iloc[0])
    return FALLBACK_DFF_ANNUAL.get(pd.to_datetime(date).year, _FALLBACK_DEFAULT)


def period_idle_yield(
    gross_leverage: float,
    rf_annual: float,
    period_days: float,
    *,
    margin_rate: float = DEFAULT_MARGIN_RATE,
    spread: float = DEFAULT_SPREAD,
) -> float:
    """Idle-cash return over a holding period (live/weekly path): a single scalar to ADD to the
    period strategy return. ``gross_leverage`` = Σ|w| of the held book over the period."""
    frac = max(0.0, min(1.0, 1.0 - float(gross_leverage) * margin_rate))
    return frac * max(0.0, rf_annual - spread) * float(period_days) / DAYS_PER_YEAR


def add_idle_cash(
    daily_returns: pd.Series,
    daily_weights: pd.DataFrame,
    rf_series: pd.Series | None = None,
    *,
    margin_rate: float = DEFAULT_MARGIN_RATE,
    spread: float = DEFAULT_SPREAD,
) -> pd.Series:
    """Total economic daily return = strategy return + idle-cash yield (aligned on dates)."""
    iy = idle_yield(daily_weights, rf_series, margin_rate=margin_rate, spread=spread)
    dr = daily_returns.copy()
    dr.index = pd.to_datetime(dr.index)
    return dr.add(iy.reindex(dr.index).fillna(0.0), fill_value=0.0).rename("total_return")


def total_economic_weekly_returns(
    daily_returns: pd.Series,
    daily_weights: pd.DataFrame,
    rf_series: pd.Series | None = None,
    *,
    margin_rate: float = DEFAULT_MARGIN_RATE,
    spread: float = DEFAULT_SPREAD,
) -> pd.Series:
    """Weekly (W-FRI) total-economic returns = strategy return + idle-cash yield.

    Convenience for reporting paths that summarise on a weekly basis (WFCV, CLI
    backtests, the baseline scripts). Composes :func:`add_idle_cash` (daily) and the
    project's W-FRI simple-return bucketing, so a caller can feed the result straight
    into ``benchmarks.compute_strategy_metrics`` as a *second, total-economic* line.

    This is reporting-only: idle yield is risk-free carry on idle collateral, NOT
    trading edge — keep it OUT of CPCV/PBO/DSR/bootstrap and out of any pass/fail gate.
    """
    total_daily = add_idle_cash(
        daily_returns, daily_weights, rf_series, margin_rate=margin_rate, spread=spread
    )
    if total_daily.empty:
        return pd.Series(dtype=float, name="total_economic_weekly")
    return (((1.0 + total_daily).resample("W-FRI").prod() - 1.0)
            .dropna().rename("total_economic_weekly"))
