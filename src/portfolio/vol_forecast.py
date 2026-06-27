"""Causal one-step / h-step-ahead volatility forecasters for the Stage-0 bake-off.

Two forecasters are provided, both producing an **annualized decimal volatility**
series aligned to the input's date index. They are pure forecasters: the value at
date ``t`` uses only information observable at or before ``t`` (Rule 5 / no
lookahead). Nothing here is wired into the production pipeline — this module exists
solely to answer the Stage-0 question: *do HAR-RV or GARCH(1,1) forecast realized
volatility better than the incumbent trailing Parkinson-21d estimator?*

Annualization
-------------
Every forecaster annualizes on the **365-day crypto clock** (``sqrt(365)``), to
match the stored ``rv_5m`` truth proxy (``src/data/lake/refine.py``,
``ANNUALIZATION_DAYS = 365``). Note that production ``parkinson_vol`` annualizes on
252; reconciling the 252 -> 365 mismatch is a *Stage-1 wiring TODO*, not a Stage-0
concern (the bake-off puts every model on the SAME 365 clock).

References
----------
- Corsi, F. (2009). "A Simple Approximate Long-Memory Model of Realized
  Volatility." *Journal of Financial Econometrics* 7(2), 174-196.  The HAR-RV
  regression of future average RV on daily / weekly / monthly RV averages.
- Bollerslev, T. (1986). "Generalized Autoregressive Conditional
  Heteroskedasticity." *Journal of Econometrics* 31(3), 307-327.  GARCH(1,1).
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

#: Crypto trades 365 days/year. Matches ``rv_5m`` annualization in refine.py.
ANNUALIZATION_DAYS: float = 365.0
_SQRT_ANN: float = float(np.sqrt(ANNUALIZATION_DAYS))


# ---------------------------------------------------------------------------
# HAR-RV (Corsi 2009)
# ---------------------------------------------------------------------------

def _har_design_matrix(rv_daily: pd.Series) -> pd.DataFrame:
    """Build the causal HAR regressor matrix [RV_d, RV_w, RV_m].

    At date ``t`` (all lags are strictly past, so the row at ``t`` is observable
    at ``t``):

    - ``RV_d`` = lag-1 daily RV = ``rv_daily.shift(1)``
    - ``RV_w`` = mean of the last 5 daily RVs (lags 1..5)
    - ``RV_m`` = mean of the last 22 daily RVs (lags 1..22)

    Parameters
    ----------
    rv_daily:
        Daily (non-annualized) realized-volatility series. Note Corsi's HAR is
        usually stated on realized *variance*; we regress on the RV (vol) level,
        which is the common practitioner variant and keeps units in decimal vol.
    """
    rv = rv_daily.astype(float)
    rv_lag = rv.shift(1)
    # rolling(...).mean() is computed on the lag-1 series so window [t-1 .. t-w]
    # contains only strictly-past observations.
    rv_w = rv_lag.rolling(5, min_periods=5).mean()
    rv_m = rv_lag.rolling(22, min_periods=22).mean()
    return pd.DataFrame({"rv_d": rv_lag, "rv_w": rv_w, "rv_m": rv_m})


def har_rv_forecast(
    rv_daily: pd.Series,
    horizon: int = 1,
    min_train: int = 504,
    window: int | None = None,
    refit_every: int = 21,
) -> pd.Series:
    """Causal HAR-RV forecast of *annualized* vol over the next ``horizon`` days.

    Implements the Corsi (2009) heterogeneous-autoregressive model. The target is
    the mean **daily** RV over ``[t+1, t+h]``; the OLS is fit on data with both
    regressors and target fully observed (i.e. targets at training rows ``s`` use
    RV up to ``s+h``, all of which is <= ``t`` at fit time). The fitted
    coefficients are applied to the regressor row at ``t`` to forecast the next
    window's mean daily RV, which is then annualized by ``sqrt(365)``.

    Causality guarantee: the coefficients used for the forecast at ``t`` come from
    a refit whose training window ends at the most recent refit anchor ``<= t`` and
    whose target rows are all fully realized by that anchor. Appending future data
    cannot change the forecast at ``t`` (see the invariance test).

    Parameters
    ----------
    rv_daily:
        Daily (non-annualized, decimal) realized-vol series.
    horizon:
        Forecast horizon in days (1 = next day; 7 = mean of next 7 days).
    min_train:
        Minimum number of usable training rows before the first forecast is
        emitted (default 504 ~ 2 trading years).
    window:
        ``None`` -> expanding training window; ``int`` -> rolling window of that
        many *calendar* rows ending at each refit anchor.
    refit_every:
        Refit cadence in days (monthly ~ 21). Between refits the most recent
        coefficients are reused (still causal — they were fit on past data).
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    rv = rv_daily.dropna().astype(float)
    if rv.empty:
        return pd.Series(dtype=float, name="har_rv_forecast")

    X = _har_design_matrix(rv)
    # Target: mean daily RV over [t+1, t+h], aligned to date t.
    #   y[t] = mean(rv[t+1 .. t+h])  -> forward-looking ONLY as a training target,
    #   never as a regressor. It is used solely where fully realized (s + h <= anchor).
    fwd_mean = rv.shift(-1).rolling(horizon, min_periods=horizon).mean()
    y = fwd_mean  # index t -> mean(rv[t+1..t+h])

    n = len(rv)
    dates = rv.index
    out = pd.Series(np.nan, index=dates, name="har_rv_forecast")

    coef: np.ndarray | None = None
    Xv = X.values  # columns: rv_d, rv_w, rv_m
    yv = y.values

    # Positions where the design row is fully populated (>= 22 lags available).
    design_ok = X.notna().all(axis=1).values

    last_refit = -(10**9)
    for i in range(n):
        if not design_ok[i]:
            continue
        # Decide whether to refit at this position.
        if coef is None or (i - last_refit) >= refit_every:
            # Training rows s must satisfy: design row valid AND target fully
            # realized by i, i.e. s + horizon <= i  (so y[s] uses rv up to <= i).
            train_hi = i - horizon  # inclusive last training index
            if train_hi >= 0:
                lo = 0 if window is None else max(0, train_hi - window + 1)
                sl = slice(lo, train_hi + 1)
                mask = design_ok[sl] & ~np.isnan(yv[sl])
                Xtr = Xv[sl][mask]
                ytr = yv[sl][mask]
                if Xtr.shape[0] >= min_train:
                    Xd = np.column_stack([np.ones(Xtr.shape[0]), Xtr])
                    # Least squares with intercept; rcond=None for numerical stability.
                    beta, *_ = np.linalg.lstsq(Xd, ytr, rcond=None)
                    coef = beta
                    last_refit = i
        if coef is not None:
            xrow = np.concatenate([[1.0], Xv[i]])
            pred_daily = float(xrow @ coef)
            # Guard against a (rare) negative OLS extrapolation -> clip at a tiny
            # positive floor before annualizing; QLIKE needs strictly positive.
            pred_daily = max(pred_daily, 1e-6)
            out.iloc[i] = pred_daily * _SQRT_ANN

    return out.reindex(rv_daily.index)


# ---------------------------------------------------------------------------
# GARCH(1,1) (Bollerslev 1986)
# ---------------------------------------------------------------------------

def garch_forecast(
    returns: pd.Series,
    horizon: int = 1,
    refit_window: int = 504,
    refit_every: int = 21,
) -> pd.Series:
    """Causal rolling GARCH(1,1) forecast of *annualized* vol over ``horizon`` days.

    Uses ``arch.arch_model(vol='Garch', p=1, q=1, dist='normal', mean='Constant')``.
    The ``arch`` package expects returns in **percent**, so the input decimal
    returns are multiplied by 100 before fitting and the forecast variance is
    converted back (``/ 1e4``) afterward.

    At each refit anchor ``t`` (every ``refit_every`` days), the model is fit on the
    trailing ``refit_window`` returns (data <= ``t`` only) and the conditional
    variance is forecast for steps ``1..horizon``. The h-step forecast is the
    **mean** of the per-step variances (i.e. the expected variance of the average
    daily return over the window), converted to vol and annualized by ``sqrt(365)``.
    Between refits the most recent anchor's forecast is carried forward (still
    causal).

    Causality guarantee: each fit uses only the trailing window ending at the
    anchor; appending future returns cannot change a forecast at an earlier date
    (see the invariance test).

    Parameters
    ----------
    returns:
        Daily log returns (decimal). NaNs are dropped.
    horizon:
        Forecast horizon in days.
    refit_window:
        Trailing window length (rows) used at each refit.
    refit_every:
        Refit cadence in days.
    """
    from arch import arch_model  # local import: heavy, optional dependency

    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    r = returns.dropna().astype(float)
    if r.empty:
        return pd.Series(dtype=float, name="garch_forecast")

    r_pct = r * 100.0  # arch convention
    rv_pct = r_pct.values
    dates = r.index
    n = len(r)
    out = pd.Series(np.nan, index=dates, name="garch_forecast")

    last_ann_vol: float | None = None
    last_refit = -(10**9)

    for i in range(n):
        # Need at least refit_window observations up to and including i to fit.
        if i + 1 < refit_window:
            continue
        if last_ann_vol is None or (i - last_refit) >= refit_every:
            lo = i - refit_window + 1
            window_returns = rv_pct[lo : i + 1]  # data <= date i only
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    am = arch_model(
                        window_returns,
                        vol="Garch",
                        p=1,
                        q=1,
                        dist="normal",
                        mean="Constant",
                        rescale=False,
                    )
                    res = am.fit(disp="off", show_warning=False)
                    fc = res.forecast(horizon=horizon, reindex=False)
                # Per-step conditional variance (pct^2), shape (1, horizon).
                var_path_pct2 = np.asarray(fc.variance.values[-1], dtype=float)
                mean_var_pct2 = float(np.mean(var_path_pct2))
                var_decimal = mean_var_pct2 / 1e4  # back to decimal^2
                last_ann_vol = float(np.sqrt(max(var_decimal, 1e-12)) * _SQRT_ANN)
                last_refit = i
            except Exception as exc:  # noqa: BLE001 — a failed fit shouldn't kill the run
                log.warning("GARCH fit failed at %s: %s", dates[i], exc)
                # leave last_ann_vol as-is (carry forward previous); if None, skip.
        if last_ann_vol is not None:
            out.iloc[i] = last_ann_vol

    return out.reindex(returns.index)
