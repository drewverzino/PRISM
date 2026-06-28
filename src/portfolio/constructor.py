"""Portfolio construction: vol-targeting, correlation adjustment, granularity filter.

Implements the Carver (ex-Man AHL) position sizing framework with a
correlation-adjusted diversification divisor:

    raw_weight = forecast x conviction x vol_target / (inst_vol x div_mult)

where div_mult = sqrt(N / (1 + (N-1) * avg_corr)) adjusts for the actual
diversification benefit given correlated assets. The standard sqrt(N)
overcorrects by ~1.7x for crypto (avg pairwise corr ~0.50).

Then applies:
1. Per-asset cap (+/-30% of NAV)
2. Gross leverage cap (2.0x)
3. Exposure scalar from regime blender
4. Ledoit-Wolf correlation adjustment (scale down when avg pairwise > 0.85)
5. Granularity filter ($50 minimum position)

Reference: CLAUDE.md, PRISM_spec_v2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr



# ---------------------------------------------------------------------------
# Level 5: IC-based adaptive vol target
# ---------------------------------------------------------------------------

_VOL_IC_WINDOW = 63       # trailing days for IC estimation (matches book gating)
_VOL_IC_HORIZON = 7       # forward return horizon (matches TFL/CTL)
_VOL_IC_MIN_OBS = 30      # minimum observations for valid IC
_VOL_REFIT_INTERVAL = 21  # monthly refit (matches book gating cadence)


def compute_portfolio_ic(
    net_forecast: pd.DataFrame,
    close_panel: pd.DataFrame,
) -> pd.Series:
    """Rolling portfolio-level IC of net forecast vs trailing returns.

    Uses the same lagged Spearman methodology as book-level IC gating
    (``_adaptive_blend``): at refit day ``t``, IC is computed from signals
    in ``[t-70, t-7]`` paired with trailing returns over the same window.
    Refits every 21 trading days (monthly cadence).

    Returns a daily Series (step function, constant between refits).
    NaN during warmup period.
    """
    trailing_ret = close_panel.pct_change(_VOL_IC_HORIZON)
    idx = net_forecast.index
    n = len(idx)
    warmup = _VOL_IC_WINDOW + _VOL_IC_HORIZON + _VOL_IC_MIN_OBS

    ic_arr = np.full(n, np.nan)

    for refit_idx in range(warmup, n, _VOL_REFIT_INTERVAL):
        sig_start = refit_idx - _VOL_IC_WINDOW - _VOL_IC_HORIZON
        sig_end = refit_idx - _VOL_IC_HORIZON
        if sig_start < 0:
            continue

        ics: list[float] = []
        for sym in net_forecast.columns:
            sig = net_forecast[sym].iloc[sig_start:sig_end].dropna()
            ret = trailing_ret[sym].iloc[sig_start:sig_end].dropna()
            common = sig.index.intersection(ret.index)
            if len(common) < _VOL_IC_MIN_OBS:
                continue
            rho, _ = spearmanr(sig.loc[common].values, ret.loc[common].values)
            if not np.isnan(rho):
                ics.append(rho)

        if ics:
            next_refit = min(refit_idx + _VOL_REFIT_INTERVAL, n)
            ic_arr[refit_idx:next_refit] = float(np.mean(ics))

    result = pd.Series(ic_arr, index=idx, name="portfolio_ic")
    return result.ffill()


def compute_vol_scalar(
    portfolio_ic: pd.Series,
    longrun_window: int = 252,
    ewm_span: int = 4,
    lower: float = 0.5,
    upper: float = 1.5,
) -> pd.Series:
    """IC-ratio vol-target scalar (Level 5 adaptivity).

    Divides current portfolio IC by its 252-day rolling mean, clips to
    ``[lower, upper]``, and applies EWMA smoothing.  The result multiplies
    the base vol target (15%) to produce a time-varying target.

    Motivated by fractional Kelly: when IC exceeds long-run mean, expected
    Sharpe is above average — increase bet size proportionally.
    """
    ic_longrun = portfolio_ic.rolling(
        longrun_window, min_periods=longrun_window // 2,
    ).mean()
    ratio = portfolio_ic / ic_longrun.clip(lower=0.01)
    scalar = ratio.clip(lower=lower, upper=upper).ewm(span=ewm_span).mean()
    return scalar.fillna(1.0)


# ---------------------------------------------------------------------------
# Core sizing
# ---------------------------------------------------------------------------

def _correlation_adjusted_divisor(n: int, avg_corr: float) -> float:
    """Diversification divisor adjusted for correlated assets.

    Standard Carver uses sqrt(N), which assumes independent bets.
    For N crypto assets with average pairwise correlation rho:

        div = sqrt(N / (1 + (N-1) * rho))

    At rho=0 (independent): div = sqrt(N) (standard Carver)
    At rho=1 (perfect corr): div = 1.0 (no diversification benefit)
    At rho=0.5, N=5: div = sqrt(5/3) = 1.29 vs sqrt(5) = 2.24
    """
    if n <= 1:
        return 1.0
    rho = np.clip(avg_corr, 0.0, 1.0)
    return np.sqrt(n / (1.0 + (n - 1) * rho))


def compute_target_weights(
    forecasts: pd.Series,
    conviction: pd.Series,
    realized_vol: pd.Series,
    nav: float,
    vol_target: float = 0.15,
    exposure_scalar: float = 1.0,
    avg_correlation: float = 0.50,
    max_per_asset: float = 0.30,
    max_gross_leverage: float = 2.0,
    hhi_penalty_weight: float = 0.0,
) -> pd.Series:
    """Compute target portfolio weights for a single date.

    Uses correlation-adjusted Carver formula:
        raw = forecast x conviction x vol_target / (vol x div_mult)

    where div_mult = sqrt(N / (1 + (N-1) * avg_corr)).

    Parameters
    ----------
    forecasts:
        Net signed forecast per asset (from combiner).
    conviction:
        Conviction multiplier per asset, in [0, 1].
    realized_vol:
        Annualised Parkinson vol per asset.
    nav:
        Current portfolio NAV in USD.
    vol_target:
        Annualised portfolio vol target (default 15%).
    exposure_scalar:
        Regime-conditional exposure multiplier (0.4-1.0).
    avg_correlation:
        Average pairwise correlation for diversification adjustment.
        Default 0.50 (typical for crypto). Pass actual Ledoit-Wolf
        estimate when available.
    max_per_asset:
        Maximum absolute weight per asset (default 30% of NAV).
    max_gross_leverage:
        Maximum sum of |weights| (default 2.0x).
    hhi_penalty_weight:
        S31 Track 4. Herfindahl-Hirschman Index concentration penalty applied
        after the per-asset cap and before the gross leverage cap.
        Scales all weights by ``(1 - hhi_penalty_weight * excess_hhi / max_excess)``,
        clamped to [0.5, 1.0]. ``excess_hhi = max(0, HHI - 1/N)`` measures
        concentration above the equal-weight baseline.
        Default 0.0 (no penalty, bit-exact with pre-S31 behavior).
        Retiring tsmom_63d_window (ablated weight=0.0, S16-4) to free budget slot.

    Returns
    -------
    pd.Series
        Target weights as fraction of NAV. Positive = long, negative = short.
    """
    n = len(forecasts)
    if n == 0:
        return pd.Series(dtype=float)

    div_mult = _correlation_adjusted_divisor(n, avg_correlation)

    raw = pd.Series(0.0, index=forecasts.index)
    for asset in forecasts.index:
        vol = realized_vol.get(asset, 0.0)
        if vol < 1e-6:
            continue
        raw[asset] = (
            forecasts[asset] * conviction[asset] * vol_target
            / (vol * div_mult)
        )

    # Apply exposure scalar
    raw = raw * exposure_scalar

    # Per-asset cap
    raw = raw.clip(-max_per_asset, max_per_asset)

    # HHI concentration penalty (S31 Track 4 — default 0.0 = no-op)
    # Applied after per-asset cap, before gross leverage cap.
    # Scales all weights by (1 - hhi_penalty_weight * excess_hhi / max_excess),
    # clamped to [0.5, 1.0]. Penalizes concentrated bets to improve IS/OOS
    # rank monotonicity (reduce PBO).
    if hhi_penalty_weight > 0.0:
        abs_w = raw.abs()
        gross_pre = abs_w.sum()
        if gross_pre > 1e-12:
            n_assets = len(raw)
            hhi = float((abs_w ** 2).sum()) / float(gross_pre ** 2)
            hhi_equal = 1.0 / n_assets  # minimum HHI (equal weights)
            hhi_max = 1.0  # maximum HHI (single asset)
            excess_hhi = max(0.0, hhi - hhi_equal)
            max_excess = hhi_max - hhi_equal + 1e-12
            penalty = 1.0 - hhi_penalty_weight * (excess_hhi / max_excess)
            penalty = float(np.clip(penalty, 0.5, 1.0))
            raw = raw * penalty

    # Gross leverage cap
    gross = raw.abs().sum()
    if gross > max_gross_leverage:
        raw = raw * (max_gross_leverage / gross)

    # Net exposure cap: keep net long/short within ±20% of NAV.
    # When the portfolio drifts too net-long, scale down the long book
    # proportionally (and vice versa for net-short). This preserves relative
    # position sizing within the long or short book while trimming the bias.
    # v2 addendum — not a parameter: 0.20 is set from first principles as
    # the threshold beyond which net directional bias dominates alpha.
    net = raw.sum()
    _NET_CAP = 0.20
    if net > _NET_CAP:
        excess = net - _NET_CAP
        long_total = raw[raw > 0].sum()
        if long_total > 1e-8:
            raw[raw > 0] *= 1.0 - (excess / long_total)
    elif net < -_NET_CAP:
        excess = abs(net) - _NET_CAP
        short_total = raw[raw < 0].abs().sum()
        if short_total > 1e-8:
            raw[raw < 0] *= 1.0 - (excess / short_total)

    return raw


def compute_target_weights_cvx(
    forecasts: pd.Series,
    conviction: pd.Series,
    realized_vol: pd.Series,
    cov: pd.DataFrame,
    w_prev: pd.Series,
    cost: pd.Series,
    nav: float,
    vol_target: float = 0.15,
    exposure_scalar: float = 1.0,
    max_per_asset: float = 0.30,
    max_gross_leverage: float = 2.0,
    ic_assumed: float = 0.05,
) -> pd.Series:
    """OPTIONAL cost-aware mean-variance sizer (not the default).

    Solves, for a single rebalance::

        maximize   mu' w  -  cost' |w - w_prev|
        s.t.       w' Σ w <= (vol_target * exposure_scalar)^2     (vol-target constraint)
                   ||w||_1 <= max_gross_leverage
                   |w_i|   <= max_per_asset
                   -0.20 <= sum(w) <= 0.20                         (net-exposure cap)

    where the expected return is ``mu_i = ic_assumed · σ_i · z(forecast_i · conviction_i)``
    (cross-sectional z of the conviction-weighted forecast scaled to a return by an assumed
    IC and the asset vol — same construction as the standalone cvx study). ``Σ`` is the
    annualized covariance, ``cost`` is the per-asset one-way cost rate (fraction of notional)
    used to penalize turnover. cvxpy/CLARABEL; on any solver failure or non-finite input the
    function returns ``w_prev`` (hold) rather than raising — the backtest must never crash on a
    bad covariance. This is the in-pipeline counterpart of ``scripts/cvx_sizing.py:cvx_w``.
    """
    n = len(forecasts)
    if n == 0:
        return pd.Series(dtype=float)
    idx = list(forecasts.index)
    wp = w_prev.reindex(idx).fillna(0.0)

    conv = conviction.reindex(idx).fillna(0.0)
    raw_alpha = forecasts * conv
    z = (raw_alpha - raw_alpha.mean()) / (raw_alpha.std() + 1e-9)
    vol = realized_vol.reindex(idx).fillna(0.0)
    mu = (ic_assumed * vol * z).fillna(0.0).to_numpy()

    Sigma = cov.reindex(index=idx, columns=idx).to_numpy()
    cvec = cost.reindex(idx).fillna(0.0).to_numpy()
    vt = float(vol_target * exposure_scalar)

    if not (np.all(np.isfinite(Sigma)) and np.all(np.isfinite(mu)) and np.all(np.isfinite(cvec))):
        return wp  # degenerate inputs -> hold previous book

    import cvxpy as cp

    w = cp.Variable(n)
    objective = cp.Maximize(mu @ w - cvec @ cp.abs(w - wp.to_numpy()))
    constraints = [
        cp.quad_form(w, cp.psd_wrap(Sigma)) <= vt ** 2,
        cp.norm1(w) <= max_gross_leverage,
        cp.abs(w) <= max_per_asset,
        cp.sum(w) <= 0.20,
        cp.sum(w) >= -0.20,
    ]
    try:
        cp.Problem(objective, constraints).solve(solver=cp.CLARABEL)
        if w.value is None:
            return wp
        return pd.Series(np.nan_to_num(w.value), index=idx)
    except Exception:
        return wp


# ---------------------------------------------------------------------------
# Correlation adjustment
# ---------------------------------------------------------------------------

def ledoit_wolf_correlation_adjust(
    weights: pd.Series,
    returns_df: pd.DataFrame,
    corr_cap: float = 0.85,
) -> pd.Series:
    """Scale down positions when average pairwise correlation exceeds *corr_cap*.

    Uses Ledoit-Wolf shrinkage estimator on the last 30 rows of *returns_df*
    for a well-conditioned covariance estimate with N=5–7 assets and T=30.

    Parameters
    ----------
    weights:
        Target weights per asset (from ``compute_target_weights``).
    returns_df:
        Daily log-return DataFrame (dates × symbols). Uses last 30 rows.
    corr_cap:
        Average pairwise correlation threshold (default 0.85).

    Returns
    -------
    pd.Series
        Possibly scaled-down weights. Minimum scale factor is 0.50
        (50% reduction per spec).
    """
    from sklearn.covariance import LedoitWolf

    # Adaptive Ledoit-Wolf window (v4 — Amendment F):
    # N ≤ 15 assets: 30-day window (T/N = 3.0, well-conditioned).
    # N > 15 assets: 60-day window (T/N = 2.4 at N=25, required for conditioning).
    # At N=25 with T=30: T/N = 1.2 — near the lower bound of reliable estimation.
    n_assets = len(weights)
    lw_window = 60 if n_assets > 15 else 30

    if len(returns_df) < lw_window:
        return weights

    tail = returns_df.tail(lw_window).dropna(axis=1, how="all").dropna()
    if tail.shape[0] < max(10, lw_window // 3) or tail.shape[1] < 2:
        return weights

    lw = LedoitWolf().fit(tail)
    cov = pd.DataFrame(lw.covariance_, index=tail.columns, columns=tail.columns)
    vd = np.sqrt(np.diag(cov.values))
    # Avoid division by zero
    vd = np.where(vd < 1e-10, 1.0, vd)
    corr = cov.values / np.outer(vd, vd)
    np.fill_diagonal(corr, 0)

    n = corr.shape[0]
    avg_corr = corr.sum() / (n * (n - 1))

    if avg_corr > corr_cap:
        scale = max(1.0 - (avg_corr - corr_cap) / (1 - corr_cap), 0.5)
        return weights * scale

    return weights


# ---------------------------------------------------------------------------
# Rolling Ledoit-Wolf pairwise correlation
# ---------------------------------------------------------------------------

def compute_rolling_lw_corr(
    returns_panel: pd.DataFrame,
    window: int = 63,
    refit_freq: int = 7,
    default_corr: float = 0.50,
) -> pd.Series:
    """Rolling Ledoit-Wolf mean pairwise correlation for the sizing divisor.

    Computes the average off-diagonal Pearson correlation from a
    Ledoit-Wolf shrunk covariance every ``refit_freq`` days, using a
    ``window``-day trailing window.  Returns a step-function Series
    (constant between refits).  Uses ``default_corr`` during warmup.

    Intended as the ``avg_correlation`` argument to
    :func:`compute_target_weights`, replacing the fixed 0.50 default with
    a time-varying estimate that responds to regime shifts in crypto
    cross-asset correlation (range: 0.30 in idiosyncratic moves to 0.80
    in macro stress events).

    Parameters
    ----------
    returns_panel:
        Daily log-return panel (dates x assets).
    window:
        Lookback in trading days for LW estimation (default 63 = 1 quarter).
    refit_freq:
        How often to refit in trading days (default 7 = weekly).
    default_corr:
        Correlation to use before enough data is available.

    Returns
    -------
    pd.Series
        Step-function avg pairwise correlation, indexed by trading day.
    """
    from sklearn.covariance import LedoitWolf

    dates = returns_panel.index
    n = len(dates)
    arr = np.full(n, default_corr)

    for i in range(window, n, refit_freq):
        tail = returns_panel.iloc[i - window:i].dropna(axis=1, how="any").dropna()
        if tail.shape[0] < max(15, window // 4) or tail.shape[1] < 2:
            continue
        lw = LedoitWolf().fit(tail)
        cov = lw.covariance_
        vd = np.sqrt(np.diag(cov))
        vd = np.where(vd < 1e-10, 1.0, vd)
        corr = cov / np.outer(vd, vd)
        np.fill_diagonal(corr, 0)
        nc = corr.shape[0]
        rho = float(corr.sum() / (nc * (nc - 1))) if nc > 1 else default_corr
        next_i = min(i + refit_freq, n)
        arr[i:next_i] = np.clip(rho, 0.0, 1.0)

    return pd.Series(arr, index=dates)


# ---------------------------------------------------------------------------
# Granularity filter
# ---------------------------------------------------------------------------

def apply_position_filters(
    weights: pd.Series,
    nav: float,
    contract_notionals: pd.Series | None = None,
    min_position_usd: float = 50.0,
) -> pd.Series:
    """Apply contract rounding then granularity filter (Amendment C order).

    This is the canonical post-processing step after ``compute_target_weights``.
    It enforces the Amendment C ordering:
      1. Round to whole contracts (if contract_notionals provided)
      2. Apply $50 minimum granularity filter

    When contract_notionals is None, rounding is skipped and behaviour is
    identical to the v3 ``apply_granularity_filter`` call. The backtest loop
    should pass contract_notionals at each weekly rebalance date.

    Parameters
    ----------
    weights:
        Fractional weights from ``compute_target_weights``.
    nav:
        Current NAV in USD.
    contract_notionals:
        Dollar value of one contract per asset at current prices. When None,
        contract rounding is not applied (v3 behaviour — continuous sizing).
    min_position_usd:
        Minimum position notional. Default $50.

    Returns
    -------
    pd.Series
        Filtered (and optionally rounded) fractional weights.
    """
    if contract_notionals is not None:
        from src.portfolio.execution_realism import apply_contract_rounding
        target_dollars = weights * nav
        rounded_dollars = apply_contract_rounding(target_dollars, contract_notionals)
        weights = rounded_dollars / nav

    return apply_granularity_filter(weights, nav, min_position_usd)


def apply_granularity_filter(
    weights: pd.Series,
    nav: float,
    min_position_usd: float = 50.0,
) -> pd.Series:
    """Zero out positions smaller than *min_position_usd*.

    The default $50 is calibrated for $10-25K accounts. At $20K NAV with
    typical 1-2% weights, positions are $200-400 — comfortably above $50.
    The prior $150 default zeroed 55-85% of positions, leaving the portfolio
    with only 1.3 active positions on average.

    Parameters
    ----------
    weights:
        Target weights (fraction of NAV).
    nav:
        Current NAV in USD.
    min_position_usd:
        Minimum position notional. Default $50.

    Returns
    -------
    pd.Series
        Weights with sub-minimum positions zeroed out.
    """
    return weights.where(weights.abs() * nav >= min_position_usd, 0.0)
