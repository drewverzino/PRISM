"""Canonical v4 portfolio pipeline — single source of truth.

This module replaces three previously-divergent pipelines:
- `cli.py._run_pipeline_v4` (production)
- `autoresearch/evaluate_portfolio.py._run_pipeline` (autoresearch Tier 2)
- `autoresearch/_pipeline.py` (diagnostics)

All three are thin wrappers around `run_v4_pipeline` after the Phase 2 refactor.

The pipeline supports two execution modes:
- Legacy weekly mode (`enable_daily_mode=False`, default during Phase 2/3): exact
  reproduction of the current `cli.py._run_pipeline_v4` behavior for backward compat.
- Daily mode (`enable_daily_mode=True`, default after Phase 4): iterates day-by-day
  with full RiskManager and global CUSUM-cadence rebalancing.

Design spec: docs/superpowers/specs/2026-04-11-v5-pipeline-refactor-design.md
Implementation plan: docs/superpowers/plans/2026-04-11-v5-pipeline-refactor.md
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from src.data.features import FeatureStore

log = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Full output of a v4 pipeline run.

    The first two fields (`weekly_returns`, `rule_states`) match the legacy tuple
    return so existing callers can unpack them unchanged. Additional fields are
    new diagnostics introduced by the v5 refactor.
    """
    weekly_returns: pd.Series
    rule_states: pd.Series   # dominant regime state per day (Int64 coded)
    # New in v5 — all optional for backward compat with the legacy tuple return
    daily_returns: Optional[pd.Series] = None
    daily_weights: Optional[pd.DataFrame] = None
    daily_nav: Optional[pd.Series] = None
    rebal_dates: list[pd.Timestamp] = field(default_factory=list)
    blended_posterior: Optional[pd.DataFrame] = None
    book_scores: Optional[dict[str, pd.DataFrame]] = None
    cusum_events: Optional[pd.DatetimeIndex] = None
    trading_symbols: list[str] = field(default_factory=list)
    config: dict = field(default_factory=dict)
    # Additional fields exposed for diagnose.py backward compat (v5 Phase 2 Task 9)
    net_forecast: Optional[pd.DataFrame] = None
    conviction: Optional[pd.DataFrame] = None
    weekly_weights: list = field(default_factory=list)  # target weights per rebal date (weekly mode)
    sizing_diagnostics: dict = field(default_factory=dict)  # mean_abs_forecast, mean_conviction, etc.


def run_v4_pipeline(
    fs: FeatureStore,
    symbols: list[str],
    *,
    nav_start: float = 20_000,
    rebal_threshold: float = 0.02,
    cusum_threshold: float = 0.05,
    max_rebal_interval_days: int = 14,
    dd_full_exit: float = -0.35,
    dd_exponent: float = 1.5,
    dd_floor: float = 0.10,
    base_vol_target: float = 0.30,
    ic_curation_threshold: float = 0.08,
    # v5 defaults: daily-iteration mode with RiskManager and global CUSUM
    # cadence. Callers that want the legacy weekly-mode behavior must
    # explicitly pass enable_*=False (used by the Phase 2 golden test in
    # tests/test_portfolio/test_pipeline_v4.py).
    enable_risk_manager: bool = True,    # Phase 4 default (was False in Phases 2-3)
    enable_cusum_gating: bool = True,    # Phase 4 default (was False in Phases 2-3)
    enable_daily_mode: bool = True,      # Phase 4 default (was False in Phases 2-3)
    cost_bps_overrides: Optional[dict[str, float]] = None,
    book_scores_override: Optional[dict[str, pd.DataFrame]] = None,
    log_prefix: str = "v4",
) -> PipelineResult:
    """Run the v4 portfolio pipeline and return a PipelineResult.

    See the design spec for full parameter documentation.

    Parameters
    ----------
    book_scores_override:
        If provided, skips book computation and uses these scores instead.
        Used by ablation studies in autoresearch/diagnose.py to zero out
        individual books and measure marginal contribution.
    """
    if enable_daily_mode:
        return _run_daily_mode(
            fs, symbols,
            nav_start=nav_start,
            rebal_threshold=rebal_threshold,
            cusum_threshold=cusum_threshold,
            max_rebal_interval_days=max_rebal_interval_days,
            dd_full_exit=dd_full_exit,
            dd_exponent=dd_exponent,
            dd_floor=dd_floor,
            base_vol_target=base_vol_target,
            ic_curation_threshold=ic_curation_threshold,
            enable_risk_manager=enable_risk_manager,
            enable_cusum_gating=enable_cusum_gating,
            book_scores_override=book_scores_override,
        )

    return _run_weekly_mode(
        fs, symbols,
        nav_start=nav_start,
        rebal_threshold=rebal_threshold,
        book_scores_override=book_scores_override,
    )


def _run_weekly_mode(
    fs: FeatureStore,
    symbols: list[str],
    *,
    nav_start: float,
    rebal_threshold: float,
    book_scores_override: Optional[dict[str, pd.DataFrame]] = None,
) -> PipelineResult:
    """Legacy weekly-mode pipeline — verbatim reproduction of cli._run_pipeline_v4.

    This function MUST produce bit-exact numbers matching the pre-v5 cli.py
    behavior. Do not "clean up" anything here — any behavior change belongs in
    _run_daily_mode (Task 14/15).
    """
    from src.signals.books.tf import TFBook
    from src.signals.books.ct import CTBook
    from src.signals.books.fc import FCBook
    from src.regime.rule_based import RuleBasedClassifier
    from src.regime.hmm import RegimeHMM, build_hmm_features
    from src.regime.blender import RegimeBlender
    from src.regime.bocpd import compute_bocpd
    from src.portfolio.combiner import compute_net_forecast_v4, compute_book_ic_weights
    from src.portfolio.conviction import compute_conviction
    from src.portfolio.constructor import (
        compute_target_weights, apply_granularity_filter,
        compute_portfolio_ic, compute_vol_scalar, compute_rolling_lw_corr,
    )
    from src.portfolio.costs import DEFAULT_COST_BPS, compute_tiered_cost, compute_funding_carry

    if book_scores_override is not None:
        log.info("v4: using injected book_scores override (ablation mode)")
        book_scores = book_scores_override
    else:
        log.info("v4: computing TF/CT/FC book scores...")
        book_scores = {
            "tf": TFBook().compute(fs),
            "ct": CTBook().compute(fs),
            "fc": FCBook().compute(fs),
        }

    log.info("v4: computing static per-asset IC weights (full window)...")
    returns_panel_for_ic = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
    ic_weights = compute_book_ic_weights(
        book_scores, returns_panel_for_ic,
        ic_horizon=7, min_obs=30,
    )

    _IC_SUM_THRESHOLD = 0.08
    ic_sums = {
        sym: sum(float(ic_weights[b].get(sym, 0.0)) for b in ic_weights)
        for sym in symbols
    }
    trading_symbols = [s for s in symbols if ic_sums.get(s, 0.0) >= _IC_SUM_THRESHOLD]
    excluded_syms = [s for s in symbols if s not in set(trading_symbols)]
    log.info(
        "v4: IC curation: trading %d/%d assets  excluded=%s",
        len(trading_symbols), len(symbols), excluded_syms or "none",
    )

    rule_states = RuleBasedClassifier().compute(fs)
    features = build_hmm_features(fs)
    _, hmm_post, hmm_trans = RegimeHMM(n_restarts=5).fit_predict(features)

    blended_posterior = RegimeBlender().blend_v4(
        rule_states, hmm_post.reindex(rule_states.index),
        transition_probs=hmm_trans.reindex(rule_states.index),
    )

    btc_log_ret = fs.log_returns("BTC", horizon=1).dropna()
    bocpd_pi_t = compute_bocpd(btc_log_ret).reindex(blended_posterior.index).fillna(0.0)

    net_forecast = compute_net_forecast_v4(
        book_scores, blended_posterior,
        bocpd_pi_t=bocpd_pi_t,
        ic_book_weights=ic_weights,
    )
    conviction = compute_conviction(net_forecast, blended_posterior, fs)

    close_panel = pd.DataFrame({sym: fs.close(sym) for sym in trading_symbols})
    port_ic = compute_portfolio_ic(net_forecast[trading_symbols], close_panel)
    vol_scalar_series = compute_vol_scalar(port_ic)

    dates = net_forecast.index[100:]
    rebal_dates_iter = dates[::7]
    returns_panel = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
    trading_returns_panel = returns_panel[trading_symbols]
    prev_weights: pd.Series | None = None
    weekly_rets: list[float] = []
    # Sizing chain diagnostics (for diagnose.py backward compat)
    weekly_weights_list: list[pd.Series] = []
    _sum_abs_forecast = 0.0
    _sum_conviction = 0.0
    _sum_exposure = 0.0
    _sum_abs_weight = 0.0
    _count_datapoints = 0
    _gran_killed_slots = 0
    _gran_total_slots = 0

    funding_panel = pd.DataFrame({
        sym: fs.funding_rate(sym) * 3 * 365 for sym in trading_symbols
    })

    log.info(
        "v4: computing rolling LW avg correlation (63d, weekly refit, %d assets)...",
        len(trading_symbols),
    )
    lw_corr_series = compute_rolling_lw_corr(
        trading_returns_panel, window=63, refit_freq=7, default_corr=0.50
    )

    _N_FULL = len(symbols)
    _N_TRADE = len(trading_symbols)
    _BASE_VOL_TARGET = 0.30 * (_N_FULL / _N_TRADE)

    for i, dt in enumerate(rebal_dates_iter[:-1]):
        next_dt = rebal_dates_iter[i + 1]
        forecasts_t = net_forecast.loc[dt, trading_symbols]
        conviction_t = conviction.loc[dt, trading_symbols]
        vol_t = pd.Series({
            sym: fs.parkinson_vol(sym, 21).reindex([dt]).iloc[0]
            if dt in fs.parkinson_vol(sym, 21).index else 0.5
            for sym in trading_symbols
        })
        exposure = blended_posterior.loc[dt, "exposure_scalar"] if dt in blended_posterior.index else 0.7

        avg_corr = float(
            lw_corr_series.reindex([dt], method="ffill").iloc[0]
            if dt in lw_corr_series.index else 0.50
        )

        vs = float(vol_scalar_series.get(dt, 1.0)) if dt in vol_scalar_series.index else 1.0
        target_weights = compute_target_weights(
            forecasts_t, conviction_t, vol_t, nav=nav_start,
            vol_target=_BASE_VOL_TARGET * vs,
            exposure_scalar=exposure,
            avg_correlation=avg_corr,
        )
        pre_gran_nonzero = int((target_weights.abs() > 1e-9).sum())
        target_weights = apply_granularity_filter(target_weights, nav_start)
        post_gran_nonzero = int((target_weights.abs() > 1e-9).sum())
        _gran_killed_slots += max(0, pre_gran_nonzero - post_gran_nonzero)
        _gran_total_slots += pre_gran_nonzero

        # Accumulate sizing chain diagnostics
        _sum_abs_forecast += float(forecasts_t.abs().sum())
        _sum_conviction += float(conviction_t.sum())
        _sum_exposure += float(exposure)
        _sum_abs_weight += float(target_weights.abs().sum())
        _count_datapoints += 1

        if prev_weights is not None:
            max_delta = max(
                abs(target_weights.get(sym, 0) - prev_weights.get(sym, 0))
                for sym in trading_symbols
            )
            if max_delta < rebal_threshold:
                actual_weights = prev_weights
                txn_cost = 0.0
            else:
                actual_weights = target_weights
                txn_cost = compute_tiered_cost(actual_weights, prev_weights, DEFAULT_COST_BPS)
        else:
            actual_weights = target_weights
            txn_cost = compute_tiered_cost(actual_weights, prev_weights, DEFAULT_COST_BPS)

        period_mask = (returns_panel.index > dt) & (returns_panel.index <= next_dt)
        period_rets = returns_panel.loc[period_mask]
        if period_rets.empty:
            weekly_rets.append(0.0)
            continue

        period_total = period_rets.sum()
        port_ret = sum(actual_weights.get(sym, 0) * period_total.get(sym, 0) for sym in trading_symbols)
        fund_idx = funding_panel.index.searchsorted(dt, side="right") - 1
        fund_rates = (
            funding_panel.iloc[fund_idx]
            if fund_idx >= 0
            else pd.Series(0.0, index=trading_symbols)
        )
        funding_pnl = compute_funding_carry(actual_weights, fund_rates)
        weekly_rets.append(port_ret - txn_cost + funding_pnl)
        weekly_weights_list.append(actual_weights.copy() if hasattr(actual_weights, "copy") else pd.Series(actual_weights))
        prev_weights = actual_weights.copy()

    weekly_returns = pd.Series(
        weekly_rets,
        index=rebal_dates_iter[:-1],
        name="portfolio_return",
    )

    # Finalize sizing chain diagnostics
    n_dp = max(1, _count_datapoints)
    n_syms_trade = max(1, len(trading_symbols))
    sizing_diagnostics = {
        "mean_abs_forecast": _sum_abs_forecast / (n_dp * n_syms_trade),
        "mean_conviction": _sum_conviction / (n_dp * n_syms_trade),
        "mean_exposure_scalar": _sum_exposure / n_dp,
        "mean_abs_weight": _sum_abs_weight / (n_dp * n_syms_trade),
        "pct_granularity_killed": (
            _gran_killed_slots / _gran_total_slots if _gran_total_slots > 0 else 0.0
        ),
    }

    return PipelineResult(
        weekly_returns=weekly_returns,
        rule_states=rule_states,
        blended_posterior=blended_posterior,
        book_scores=book_scores,
        trading_symbols=trading_symbols,
        net_forecast=net_forecast,
        conviction=conviction,
        weekly_weights=weekly_weights_list,
        sizing_diagnostics=sizing_diagnostics,
        config={
            "nav_start": nav_start,
            "rebal_threshold": rebal_threshold,
            "mode": "weekly",
        },
    )


# ---------------------------------------------------------------------------
# Phase 3 helpers — CUSUM event precomputation + portfolio vol proxy
# ---------------------------------------------------------------------------

def _precompute_cusum_events(
    fs: FeatureStore,
    cusum_threshold: float,
) -> pd.DatetimeIndex:
    """Pre-compute the CUSUM event date index from BTC daily log returns.

    Delegates to src.portfolio.cusum.symmetric_cusum_filter. Called once
    during the daily-mode setup phase so the main loop can do O(1)
    membership checks.

    Parameters
    ----------
    fs:
        FeatureStore for loading BTC returns.
    cusum_threshold:
        Cumulative-return threshold for the CUSUM filter. Default in the
        v4 pipeline is 0.05 (5% cumulative move triggers an event).

    Returns
    -------
    pd.DatetimeIndex
        Dates on which the CUSUM filter fires.
    """
    from src.portfolio.cusum import symmetric_cusum_filter
    btc_returns = fs.log_returns("BTC", horizon=1).dropna()
    return symmetric_cusum_filter(btc_returns, threshold=cusum_threshold)


def _precompute_portfolio_vol_proxy(
    returns_panel: pd.DataFrame,
    window_5d: int = 5,
    window_60d: int = 60,
) -> tuple[pd.Series, pd.Series]:
    """Compute rolling 5d and 60d portfolio vol proxies for RiskManager.

    Used by the daily-mode pipeline to feed RiskManager's vol-spike halving
    check: if `portfolio_vol_5d > 2 * portfolio_vol_60d`, positions are
    halved for `vol_spike_days` days.

    The proxy is equal-weighted: `returns_panel.mean(axis=1).rolling().std()`.
    The true weighted portfolio vol depends on positions that evolve intraday,
    but the spike multiplier (`2x`) dominates the absolute level, so the
    proxy is sufficient for the heuristic. Refine to actual weighted vol
    in a future iteration if false positives appear.

    Returns
    -------
    tuple[pd.Series, pd.Series]
        ``(port_vol_5d_annualized, port_vol_60d_annualized)``, both as
        pd.Series indexed by date. NaN entries filled with 0.0 so
        downstream `.get()` calls return a neutral value.
    """
    ew_rets = returns_panel.mean(axis=1).dropna()
    vol_5d = ew_rets.rolling(window_5d, min_periods=3).std() * np.sqrt(252.0)
    vol_60d = ew_rets.rolling(window_60d, min_periods=20).std() * np.sqrt(252.0)
    return vol_5d.fillna(0.0), vol_60d.fillna(0.0)


# ---------------------------------------------------------------------------
# Phase 3: daily-iteration pipeline with full RiskManager + global CUSUM cadence
# ---------------------------------------------------------------------------

def _run_daily_mode(
    fs: FeatureStore,
    symbols: list[str],
    *,
    nav_start: float,
    rebal_threshold: float,
    cusum_threshold: float,
    max_rebal_interval_days: int,
    dd_full_exit: float,
    dd_exponent: float,
    dd_floor: float,
    base_vol_target: float,
    ic_curation_threshold: float,
    enable_risk_manager: bool,
    enable_cusum_gating: bool,
    book_scores_override: Optional[dict[str, pd.DataFrame]] = None,
) -> PipelineResult:
    """Daily-iteration pipeline with full RiskManager and global CUSUM cadence.

    Fundamental change from weekly mode:
    1. The rebalance loop iterates daily (not weekly).
    2. RiskManager.apply() is called each day with periods_per_step=1, so
       drawdown scaling, vol-spike halving, and per-position stop-losses
       are tracked at the natural cadence.
    3. Rebalance triggers: CUSUM event on BTC daily returns OR
       max_rebal_interval_days elapsed (whichever comes first). Replaces
       the weekly clock.
    4. Weekly returns are aggregated from daily log returns with a
       Friday-anchored resample (W-FRI) so CPCV/PBO interfaces stay
       backward-compatible.

    Turnover costs are subtracted on the rebalance day (not smoothed).
    Funding carry accrues daily via compute_funding_carry(periods_per_year=365).
    """
    # --- All imports local to the function to match _run_weekly_mode pattern ---
    from src.signals.books.tf import TFBook
    from src.signals.books.ct import CTBook
    from src.signals.books.fc import FCBook
    from src.regime.rule_based import RuleBasedClassifier
    from src.regime.hmm import RegimeHMM, build_hmm_features
    from src.regime.blender import RegimeBlender
    from src.regime.bocpd import compute_bocpd
    from src.portfolio.combiner import compute_net_forecast_v4, compute_book_ic_weights
    from src.portfolio.conviction import compute_conviction
    from src.portfolio.constructor import (
        compute_target_weights, apply_granularity_filter,
        compute_portfolio_ic, compute_vol_scalar, compute_rolling_lw_corr,
    )
    from src.portfolio.costs import DEFAULT_COST_BPS, compute_tiered_cost, compute_funding_carry
    from src.portfolio.risk import RiskManager

    # === Setup phase (identical to weekly mode through vol_scalar) ===
    if book_scores_override is not None:
        log.info("v4 daily: using injected book_scores override (ablation mode)")
        book_scores = book_scores_override
    else:
        log.info("v4 daily: computing TF/CT/FC book scores...")
        book_scores = {
            "tf": TFBook().compute(fs),
            "ct": CTBook().compute(fs),
            "fc": FCBook().compute(fs),
        }

    log.info("v4 daily: computing static per-asset IC weights (full window)...")
    returns_panel_for_ic = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
    ic_weights = compute_book_ic_weights(
        book_scores, returns_panel_for_ic,
        ic_horizon=7, min_obs=30,
    )

    ic_sums = {
        sym: sum(float(ic_weights[b].get(sym, 0.0)) for b in ic_weights)
        for sym in symbols
    }
    trading_symbols = [s for s in symbols if ic_sums.get(s, 0.0) >= ic_curation_threshold]
    excluded_syms = [s for s in symbols if s not in set(trading_symbols)]
    log.info(
        "v4 daily: IC curation: trading %d/%d assets  excluded=%s",
        len(trading_symbols), len(symbols), excluded_syms or "none",
    )

    rule_states = RuleBasedClassifier().compute(fs)
    features = build_hmm_features(fs)
    _, hmm_post, hmm_trans = RegimeHMM(n_restarts=5).fit_predict(features)
    blended_posterior = RegimeBlender().blend_v4(
        rule_states, hmm_post.reindex(rule_states.index),
        transition_probs=hmm_trans.reindex(rule_states.index),
    )

    btc_log_ret = fs.log_returns("BTC", horizon=1).dropna()
    bocpd_pi_t = compute_bocpd(btc_log_ret).reindex(blended_posterior.index).fillna(0.0)

    net_forecast = compute_net_forecast_v4(
        book_scores, blended_posterior,
        bocpd_pi_t=bocpd_pi_t,
        ic_book_weights=ic_weights,
    )
    conviction = compute_conviction(net_forecast, blended_posterior, fs)

    close_panel = pd.DataFrame({sym: fs.close(sym) for sym in trading_symbols})
    port_ic = compute_portfolio_ic(net_forecast[trading_symbols], close_panel)
    vol_scalar_series = compute_vol_scalar(port_ic)

    returns_panel = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
    trading_returns_panel = returns_panel[trading_symbols]

    funding_panel = pd.DataFrame({
        sym: fs.funding_rate(sym) * 3 * 365 for sym in trading_symbols
    })

    log.info(
        "v4 daily: computing rolling LW avg correlation (63d, weekly refit, %d assets)...",
        len(trading_symbols),
    )
    lw_corr_series = compute_rolling_lw_corr(
        trading_returns_panel, window=63, refit_freq=7, default_corr=0.50
    )

    # === NEW in daily mode: CUSUM + portfolio vol proxies + parkinson panel ===
    cusum_events = (
        _precompute_cusum_events(fs, cusum_threshold)
        if enable_cusum_gating else pd.DatetimeIndex([])
    )
    cusum_event_set = set(cusum_events)

    port_vol_5d_series, port_vol_60d_series = _precompute_portfolio_vol_proxy(returns_panel)

    # Pre-compute parkinson vol panel for trading symbols (used by RiskManager
    # each day and by target-weight vol_t at rebalances)
    parkinson_21d_panel = pd.DataFrame(
        {sym: fs.parkinson_vol(sym, 21) for sym in trading_symbols}
    )

    _N_FULL = len(symbols)
    _N_TRADE = len(trading_symbols)
    _BASE_VOL_TARGET_FACTOR = base_vol_target * (_N_FULL / _N_TRADE)

    # === State initialization ===
    current_nav = nav_start
    prev_weights: pd.Series | None = None
    last_rebal_idx: int = -max_rebal_interval_days  # forces first rebal
    rm = RiskManager(
        initial_nav=nav_start,
        dd_full_exit=dd_full_exit,
        dd_exponent=dd_exponent,
        dd_floor=dd_floor,
    )

    dates = net_forecast.index[100:]  # same burn-in as weekly mode
    daily_returns_out: list[float] = []
    daily_nav_out: list[float] = []
    daily_weights_out = pd.DataFrame(
        0.0, index=dates, columns=list(symbols)
    )
    rebal_dates_out: list[pd.Timestamp] = []

    # Sizing chain diagnostics (for diagnose.py)
    _sum_abs_forecast = 0.0
    _sum_conviction = 0.0
    _sum_exposure = 0.0
    _sum_abs_weight = 0.0
    _count_rebal_points = 0
    _gran_killed_slots = 0
    _gran_total_slots = 0

    # === Main daily loop ===
    for day_idx, dt in enumerate(dates):
        if dt in returns_panel.index:
            # fillna(0) is load-bearing: even `0.0 * NaN` is NaN, which would
            # poison the port_log_ret sum whenever any universe asset has a
            # missing return (common at universe edges and during outages).
            asset_rets_today = returns_panel.loc[dt].fillna(0.0)
        else:
            asset_rets_today = pd.Series(0.0, index=symbols)

        # --- Step 1: mark-to-market yesterday's position ---
        if prev_weights is not None:
            port_log_ret = float(sum(
                float(prev_weights.get(s, 0.0)) * float(asset_rets_today.get(s, 0.0))
                for s in trading_symbols
            ))
            if not np.isfinite(port_log_ret):
                port_log_ret = 0.0   # defensive: never let NaN poison NAV
        else:
            port_log_ret = 0.0

        # --- Step 2: daily funding carry accrual ---
        # costs.compute_funding_carry(weights, funding_rates_ann, periods_per_year=365)
        # This is the short-only symmetric carry model (spot-long, perp-short).
        if prev_weights is not None and dt in funding_panel.index:
            fund_rates_today = funding_panel.loc[dt]
            try:
                funding_today = float(
                    compute_funding_carry(
                        prev_weights, fund_rates_today, periods_per_year=365.0
                    )
                )
            except TypeError:
                # costs.compute_funding_carry has optional periods_per_year;
                # fall back to default if the signature differs.
                funding_today = float(compute_funding_carry(prev_weights, fund_rates_today))
                funding_today = funding_today * (52.0 / 365.0)  # normalize to daily
            port_log_ret += funding_today

        # --- Step 3: rebalance decision ---
        is_first_rebal = (prev_weights is None)
        cusum_fire_today = enable_cusum_gating and (dt in cusum_event_set)
        time_elapsed_cusum = (
            enable_cusum_gating
            and (day_idx - last_rebal_idx) >= max_rebal_interval_days
        )
        weekly_fallback = (
            (not enable_cusum_gating)
            and (day_idx - last_rebal_idx) >= 7
        )
        should_rebal = (
            is_first_rebal or cusum_fire_today or time_elapsed_cusum or weekly_fallback
        )

        actual_weights = prev_weights
        txn_cost = 0.0

        if should_rebal:
            # Compute target weights at dt
            vol_t = pd.Series({
                sym: (
                    parkinson_21d_panel[sym].reindex([dt]).iloc[0]
                    if dt in parkinson_21d_panel[sym].index else 0.5
                )
                for sym in trading_symbols
            })
            exposure = (
                blended_posterior.loc[dt, "exposure_scalar"]
                if dt in blended_posterior.index else 0.7
            )
            avg_corr = float(
                lw_corr_series.reindex([dt], method="ffill").iloc[0]
                if dt in lw_corr_series.index else 0.50
            )
            vs = float(vol_scalar_series.get(dt, 1.0)) if dt in vol_scalar_series.index else 1.0

            forecasts_t = net_forecast.loc[dt, trading_symbols]
            conviction_t = conviction.loc[dt, trading_symbols]

            target_weights = compute_target_weights(
                forecasts_t, conviction_t, vol_t,
                nav=current_nav,
                vol_target=_BASE_VOL_TARGET_FACTOR * vs,
                exposure_scalar=exposure,
                avg_correlation=avg_corr,
            )
            pre_gran_nonzero = int((target_weights.abs() > 1e-9).sum())
            target_weights = apply_granularity_filter(target_weights, current_nav)
            post_gran_nonzero = int((target_weights.abs() > 1e-9).sum())
            _gran_killed_slots += max(0, pre_gran_nonzero - post_gran_nonzero)
            _gran_total_slots += pre_gran_nonzero

            # Sizing chain accumulators
            _sum_abs_forecast += float(forecasts_t.abs().sum())
            _sum_conviction += float(conviction_t.sum())
            _sum_exposure += float(exposure)
            _sum_abs_weight += float(target_weights.abs().sum())
            _count_rebal_points += 1

            # rebal_threshold skip check
            if prev_weights is not None:
                max_delta = max(
                    abs(target_weights.get(sym, 0.0) - prev_weights.get(sym, 0.0))
                    for sym in trading_symbols
                )
                if max_delta < rebal_threshold:
                    # Skip rebalance; keep old weights. Do NOT update last_rebal_idx
                    # so the next trigger check re-fires soon.
                    actual_weights = prev_weights
                    txn_cost = 0.0
                else:
                    txn_cost = float(
                        compute_tiered_cost(target_weights, prev_weights, DEFAULT_COST_BPS)
                    )
                    rm.notify_rebalance(target_weights)
                    actual_weights = target_weights
                    last_rebal_idx = day_idx
                    rebal_dates_out.append(dt)
            else:
                txn_cost = float(
                    compute_tiered_cost(target_weights, None, DEFAULT_COST_BPS)
                )
                rm.notify_rebalance(target_weights)
                actual_weights = target_weights
                last_rebal_idx = day_idx
                rebal_dates_out.append(dt)

            port_log_ret -= txn_cost

        # --- Step 4: daily RiskManager application ---
        if enable_risk_manager and actual_weights is not None:
            realized_vol_today = (
                parkinson_21d_panel.loc[dt] if dt in parkinson_21d_panel.index else None
            )
            actual_weights = rm.apply(
                pd.Series(actual_weights) if not isinstance(actual_weights, pd.Series) else actual_weights,
                nav=current_nav,
                asset_returns=asset_rets_today,
                realized_vol=realized_vol_today,
                portfolio_vol_5d=float(port_vol_5d_series.get(dt, 0.0)),
                portfolio_vol_60d=float(port_vol_60d_series.get(dt, 0.0)),
                periods_per_step=1,
            )

        # --- Step 5: NAV and state update ---
        # Guard: if port_log_ret ended up non-finite after all the steps,
        # treat this day as a 0 return rather than poisoning NAV forever.
        if not np.isfinite(port_log_ret):
            port_log_ret = 0.0
        current_nav = current_nav * float(np.exp(port_log_ret))
        if not np.isfinite(current_nav) or current_nav <= 0:
            current_nav = nav_start  # hard reset on corruption (shouldn't happen)
        daily_returns_out.append(port_log_ret)
        daily_nav_out.append(current_nav)
        if actual_weights is not None:
            for sym in trading_symbols:
                daily_weights_out.at[dt, sym] = float(actual_weights.get(sym, 0.0))
        prev_weights = (
            actual_weights.copy() if actual_weights is not None and hasattr(actual_weights, "copy")
            else (pd.Series(actual_weights) if actual_weights is not None else None)
        )

    # === Post-loop: build outputs ===
    # Force a DatetimeIndex so .resample() works regardless of the source
    # index type (some FeatureStores deliver Int64 or object indexes).
    dt_index = pd.DatetimeIndex(pd.to_datetime(dates))
    daily_returns_series = pd.Series(
        daily_returns_out, index=dt_index, name="portfolio_return_daily"
    )
    # Friday-anchored weekly aggregation for CPCV/PBO backward compat
    weekly_returns = daily_returns_series.resample("W-FRI").sum()
    weekly_returns.name = "portfolio_return"

    daily_nav_series = pd.Series(daily_nav_out, index=dt_index, name="nav")

    # Finalize sizing chain diagnostics
    n_rb = max(1, _count_rebal_points)
    n_syms_trade = max(1, len(trading_symbols))
    sizing_diagnostics = {
        "mean_abs_forecast": _sum_abs_forecast / (n_rb * n_syms_trade),
        "mean_conviction": _sum_conviction / (n_rb * n_syms_trade),
        "mean_exposure_scalar": _sum_exposure / n_rb,
        "mean_abs_weight": _sum_abs_weight / (n_rb * n_syms_trade),
        "pct_granularity_killed": (
            _gran_killed_slots / _gran_total_slots if _gran_total_slots > 0 else 0.0
        ),
    }

    # Normalize cusum_events to DatetimeIndex for external consumers
    # (internal cusum_event_set lookups used the original string index, which
    # was correct for the loop but cleaner to expose as datetime to callers).
    if enable_cusum_gating:
        cusum_events_out = pd.DatetimeIndex(pd.to_datetime(cusum_events))
    else:
        cusum_events_out = None

    return PipelineResult(
        weekly_returns=weekly_returns,
        rule_states=rule_states,
        daily_returns=daily_returns_series,
        daily_weights=daily_weights_out,
        daily_nav=daily_nav_series,
        rebal_dates=rebal_dates_out,
        blended_posterior=blended_posterior,
        book_scores=book_scores,
        cusum_events=cusum_events_out,
        trading_symbols=trading_symbols,
        net_forecast=net_forecast,
        conviction=conviction,
        weekly_weights=[],  # daily mode uses daily_weights instead
        sizing_diagnostics=sizing_diagnostics,
        config={
            "nav_start": nav_start,
            "rebal_threshold": rebal_threshold,
            "cusum_threshold": cusum_threshold,
            "max_rebal_interval_days": max_rebal_interval_days,
            "dd_full_exit": dd_full_exit,
            "dd_exponent": dd_exponent,
            "dd_floor": dd_floor,
            "base_vol_target": base_vol_target,
            "ic_curation_threshold": ic_curation_threshold,
            "enable_risk_manager": enable_risk_manager,
            "enable_cusum_gating": enable_cusum_gating,
            "mode": "daily",
        },
    )
