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
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from src.data.features import FeatureStore
from src.signals.books.tf import TFBook
from src.signals.books.ct import CTBook
from src.signals.books.fc import FCBook
from src.regime.rule_based import RuleBasedClassifier
from src.regime.hmm import RegimeHMM, build_hmm_features, _KNOWN_EXTRA_EMISSIONS
from src.regime.blender import RegimeBlender
from src.regime.bocpd import compute_bocpd
from src.portfolio.combiner import (
    compute_net_forecast_v4,
    compute_book_ic_weights,
    compute_rolling_book_ic_weights,
    compute_rolling_book_icir_weights,
    compute_rolling_regime_authority,
)
from src.portfolio.conviction import compute_conviction
from src.portfolio.constructor import (
    compute_target_weights,
    compute_target_weights_cvx,
    apply_granularity_filter,
    compute_portfolio_ic,
    compute_vol_scalar,
    compute_rolling_lw_corr,
)
from src.portfolio.costs import (
    DEFAULT_COST_BPS, compute_tiered_cost, compute_funding_carry, drift_weights,
    abs_delta_weights, tiered_cost_breakdown,
)
from src.portfolio.risk import RiskManager
from src.utils.profiling import PipelineTimer

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# S30 combined default — regime-conditional CUSUM with stress-high threshold
# ---------------------------------------------------------------------------
# Track 1 found that raising ONLY the stress threshold from 0.06 to 0.08
# improves IS Sharpe (+0.057), CPCV mean (+0.058), and CPCV std (-0.021)
# over the static (0.06, 0.06, 0.06) baseline while matching PBO and daily
# MaxDD. See autoresearch/notes/morning_report_s30.md Track 1 for the full
# analysis. Exported so external callers can reference the default.
S30_REGIME_CUSUM: dict[str, float] = {
    "trending": 0.06,
    "choppy": 0.06,
    "stress": 0.08,
}


def weighted_simple_return(
    weights: pd.Series,
    asset_log_returns: pd.Series,
) -> float:
    """Aggregate per-asset LOG returns into a portfolio SIMPLE return.

    .. math:: R_p = \\sum_i w_i \\cdot (e^{\\ell_i} - 1)

    where :math:`\\ell_i` is asset *i*'s cumulative log return over the interval.
    Each leg is converted to a simple (arithmetic) return via ``expm1`` BEFORE the
    weighted sum, because simple returns are cross-sectionally additive — a
    portfolio's return is the weighted sum of its constituents' simple returns —
    while log returns are not. The pipeline stores per-asset returns as log returns
    (:meth:`FeatureStore.log_returns`); this is the single conversion point for
    PnL/equity aggregation. IC, volatility, correlation, and momentum features
    deliberately stay in log space and must NOT use this helper.

    Parameters
    ----------
    weights:
        Position weights, indexed by asset. Defines the position universe; returns
        are aligned to this index. Assets in ``weights`` but missing from
        ``asset_log_returns`` are treated as a 0% bar.
    asset_log_returns:
        Per-asset cumulative log returns over the aggregation interval.

    Returns
    -------
    float
        Portfolio simple return over the interval.
    """
    if weights.empty:
        return 0.0
    simple = np.expm1(asset_log_returns.reindex(weights.index).fillna(0.0))
    return float(weights.dot(simple))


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
    # Single source of truth for traded turnover and per-asset charged cost.
    # Emitted at the charge site, keyed by executed rebalance date. Readers MUST
    # consume these instead of re-deriving turnover from daily_weights.
    turnover_per_rebal: Optional[pd.Series] = None          # Σ_i |Δw_i| per rebal
    cost_per_rebal_by_asset: Optional[pd.DataFrame] = None   # rebal × asset, NAV fraction


def run_v4_pipeline(
    fs: FeatureStore,
    symbols: list[str],
    *,
    nav_start: float = 20_000,
    rebal_threshold: float = 0.02,
    cusum_threshold: float = 0.06,
    max_rebal_interval_days: int = 14,
    dd_full_exit: float = -0.35,
    dd_exponent: float = 1.5,
    dd_floor: float = 0.10,
    stop_loss_sigma: float = 3.0,
    base_vol_target: float = 0.26,
    vol_estimator: str = "parkinson",   # "parkinson" (default, bit-exact) | "realized"
    #   Selects the per-asset SIZING vol estimator only (denominator of vol targeting +
    #   RiskManager stop-loss). "realized" uses the 5m realized-vol table (252-rescaled).
    #   Conviction / HMM / rule-based / book signals stay on Parkinson (Phase-1 scope).
    hmm_vol_feature: str = "parkinson",   # "parkinson" (default, bit-exact) | "realized"
    #   Selects the HMM APMEM vol-innovation emission source. Independent of vol_estimator
    #   (sizing). "realized" uses the 5m RV table. Daily mode only (weekly is golden).
    hmm_extra_features: tuple[str, ...] = (),   # extra HMM emissions (Phase 2b)
    #   e.g. ("vol_of_vol", "order_flow_imbalance"). Default () = bit-exact. Daily only.
    hmm_pca_components: Optional[int] = None,   # if set, per-fold PCA reduces the HMM
    #   emissions to k orthogonal PCs (causal, train-only fit). None = no PCA. Daily only.
    ic_curation_threshold: float = 0.08,
    min_active_assets: int = 1,  # WS0 graceful-degradation: hold cash if fewer
    #   than this many assets carry a position (no-op at 1; raise to ~3 to protect
    #   the sparse early-history era from trading on thin signal).
    # v5+S30 defaults: daily-iteration mode with regime-conditional CUSUM
    # cadence (stress threshold raised to 0.08 for FTX-style damping) and
    # base_vol_target=0.26 (Track 3: reduces over-leverage into noise, giving
    # +0.045 Sharpe, +0.064 CPCV mean, +1.21pp MaxDD vs 0.30). RM off: the
    # S30 Track 2 Bug 6 fix is applied in risk.py but RM-on drops CPCV mean
    # Sharpe by ~0.4, so it stays disabled pending RM design rework (S31+).
    # See autoresearch/notes/morning_report_s30.md for the full analysis.
    enable_risk_manager: bool = False,   # RM fix applied but Sharpe cost too high
    enable_cusum_gating: bool = True,    # Phase 4 default (Sharpe 1.24 -> 1.42)
    enable_daily_mode: bool = True,      # Phase 4 default (behavior-preserving vs weekly when rm/cusum off)
    hhi_penalty_weight: float = 0.0,    # S31 Track 4: HHI concentration penalty (0.0 = off)
    ic_shrinkage_lambda: float = 0.0,  # S32 ablation: shrinkage destroys edge; default off
    cost_drift_correction: bool = False,  # WS-A 2026-06: buy-and-hold drift between
    #   rebalances. Held positions propagate by realized returns, so cost is charged on
    #   |target - drifted_held|, not the naive |target - stale_target| which over-states
    #   turnover (Alexei review). The same drifted weights drive P&L, funding, and the
    #   turnover figure — one consistent convention. Default False = bit-exact with the
    #   pre-fix constant-weight path; the deck dump opts in. Daily mode only.
    cost_bps_overrides: Optional[dict[str, float]] = None,
    cost_model: str = "flat",            # "flat" (default, bit-exact) | "empirical"
    cost_nav: Optional[float] = None,    # AUM scale for size-aware impact; None -> $10MM in empirical
    participation_cap: Optional[float] = None,  # e.g. 0.10 = cap each position at 10% of ADV
    sizer: str = "carver",  # "carver" (default, bit-exact Carver inverse-vol) | "cvx" (optional MVO)
    book_scores_override: Optional[dict[str, pd.DataFrame]] = None,
    regime_conditional_cusum: Optional[dict[str, float]] = S30_REGIME_CUSUM,
    rebalance_events_override: Optional[pd.DatetimeIndex] = None,  # dollar-clock A/B
    #   (2026-07-03): externally supplied rebalance-eligibility event dates that REPLACE
    #   the internal BTC price-CUSUM event set. The max_rebal_interval_days forced path,
    #   advance-on-attempt semantics, and rebal_threshold band are untouched. Only
    #   meaningful with enable_cusum_gating=True in daily mode. None = bit-exact default.
    ic_weights_override: Optional[dict[str, dict[str, float]]] = None,
    blended_posterior_override: Optional[pd.DataFrame] = None,
    net_forecast_override: Optional[pd.DataFrame] = None,
    log_prefix: str = "v4",
    enable_fitted_authority: bool = False,  # WS-B 2026-06: causal fitted regime
    #   authority (compute_rolling_regime_authority) replacing the heuristic
    #   SCALAR_MATRIX. Default False = bit-exact with the heuristic. Daily mode only.
    authority_shrinkage: float = 0.5,       # shrink fitted authority toward the prior
    ic_routing: str = "ic",                 # WS-ICIR: "ic" (default, bit-exact) or "icir"
    #   — route the forecast by IC *quality* (mean/σ, Grinold-Kahn) not magnitude.
    crash_exposure_override: Optional[pd.Series] = None,  # E10e: per-date crash exposure
    #   multiplier in (0,1] applied to the regime exposure_scalar at each daily-mode
    #   rebalance, so a crash/de-risk signal flows through the REAL cvx sizer + empirical
    #   cost + event-driven rebalancing (cost-aware, no whipsaw). None = bit-exact (no-op).
) -> PipelineResult:
    """Run the v4 portfolio pipeline and return a PipelineResult.

    See the design spec for full parameter documentation.

    Parameters
    ----------
    book_scores_override:
        If provided, skips book computation and uses these scores instead.
        Used by ablation studies in autoresearch/diagnose.py to zero out
        individual books and measure marginal contribution.
    regime_conditional_cusum:
        S30 Track 1. Map of regime name (``"trending"`` / ``"choppy"`` /
        ``"stress"``) to CUSUM threshold. When provided (and
        ``enable_cusum_gating=True``), the static ``cusum_threshold`` is
        ignored and CUSUM events are computed with a per-day threshold driven
        by the dominant regime state from the blended posterior. When ``None``,
        the pipeline uses the static CUSUM path (bit-exact with pre-S30).
        Defaults to ``S30_REGIME_CUSUM`` (stress=0.08, trending=choppy=0.06).
    ic_weights_override:
        S32 walk-forward CV. Pre-computed IC weights from a train-only period.
        When provided, skips IC weight computation and uses these instead.
        Format: ``{book_name: {symbol: weight}}``.
    blended_posterior_override:
        S32 walk-forward CV. Pre-computed blended posterior from a train-only
        period. When provided, skips HMM fitting and regime blending. The
        override is reindexed to the full FeatureStore date range; dates
        beyond the train period receive the last available posterior values
        via forward-fill (causal: last known regime persists).
    """
    if cost_model not in ("flat", "empirical"):
        raise ValueError(f"cost_model must be 'flat' or 'empirical', got {cost_model!r}")
    if cost_model == "empirical" and not enable_daily_mode:
        raise ValueError(
            "cost_model='empirical' is supported in daily mode only "
            "(enable_daily_mode=True). Weekly mode stays flat/golden."
        )
    if vol_estimator not in ("parkinson", "realized"):
        raise ValueError(
            f"vol_estimator must be 'parkinson' or 'realized', got {vol_estimator!r}"
        )
    if vol_estimator == "realized" and not enable_daily_mode:
        raise ValueError(
            "vol_estimator='realized' is supported in daily mode only "
            "(enable_daily_mode=True); weekly mode stays on Parkinson/golden."
        )
    if hmm_vol_feature not in ("parkinson", "realized"):
        raise ValueError(
            f"hmm_vol_feature must be 'parkinson' or 'realized', got {hmm_vol_feature!r}"
        )
    if hmm_vol_feature == "realized" and not enable_daily_mode:
        raise ValueError(
            "hmm_vol_feature='realized' is supported in daily mode only "
            "(enable_daily_mode=True); weekly mode stays golden."
        )
    for _ef in hmm_extra_features:
        if _ef not in _KNOWN_EXTRA_EMISSIONS:
            raise ValueError(
                f"hmm_extra_features entries must be in {_KNOWN_EXTRA_EMISSIONS}, got {_ef!r}"
            )
    if hmm_extra_features and not enable_daily_mode:
        raise ValueError(
            "hmm_extra_features is supported in daily mode only (weekly is golden)."
        )
    if hmm_pca_components is not None:
        if not isinstance(hmm_pca_components, int) or hmm_pca_components < 1:
            raise ValueError(
                f"hmm_pca_components must be a positive int, got {hmm_pca_components!r}"
            )
        if not enable_daily_mode:
            raise ValueError(
                "hmm_pca_components is supported in daily mode only (weekly is golden)."
            )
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
            stop_loss_sigma=stop_loss_sigma,
            base_vol_target=base_vol_target,
            vol_estimator=vol_estimator,
            hmm_vol_feature=hmm_vol_feature,
            hmm_extra_features=hmm_extra_features,
            hmm_pca_components=hmm_pca_components,
            ic_curation_threshold=ic_curation_threshold,
            min_active_assets=min_active_assets,
            enable_risk_manager=enable_risk_manager,
            enable_cusum_gating=enable_cusum_gating,
            hhi_penalty_weight=hhi_penalty_weight,
            ic_shrinkage_lambda=ic_shrinkage_lambda,
            cost_drift_correction=cost_drift_correction,
            enable_fitted_authority=enable_fitted_authority,
            authority_shrinkage=authority_shrinkage,
            ic_routing=ic_routing,
            book_scores_override=book_scores_override,
            regime_conditional_cusum=regime_conditional_cusum,
            rebalance_events_override=rebalance_events_override,
            ic_weights_override=ic_weights_override,
            blended_posterior_override=blended_posterior_override,
            net_forecast_override=net_forecast_override,
            crash_exposure_override=crash_exposure_override,
            cost_bps_overrides=cost_bps_overrides,
            cost_model=cost_model,
            cost_nav=cost_nav,
            participation_cap=participation_cap,
            sizer=sizer,
        )

    return _run_weekly_mode(
        fs, symbols,
        nav_start=nav_start,
        rebal_threshold=rebal_threshold,
        book_scores_override=book_scores_override,
        cost_bps_overrides=cost_bps_overrides,
    )


def _compute_books_parallel(fs: FeatureStore) -> dict[str, pd.DataFrame]:
    """Compute TF/CT/FC book scores in parallel threads.

    Each book only reads from FeatureStore (which is session-cached and
    thread-safe for reads after initial population). Pre-warm the
    FeatureStore cache before calling to avoid concurrent first-writes.
    """
    # Pre-warm all panel caches (single-threaded) so book threads
    # only do reads — avoids concurrent first-write races.
    fs.warmup_panels(horizons=[1, 7, 14, 21, 63])

    book_classes = {"tf": TFBook, "ct": CTBook, "fc": FCBook}

    def _compute_one(name: str) -> tuple[str, pd.DataFrame]:
        return name, book_classes[name]().compute(fs)

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(_compute_one, name): name for name in book_classes}
        results = {}
        for future in futures:
            name, scores = future.result()
            results[name] = scores
    return results


def _compute_ic_sums(
    ic_weights: dict,
    symbols: list[str],
) -> dict[str, float]:
    """Compute IC sum per symbol, handling both static and rolling IC weights."""
    _first_val = next(iter(ic_weights.values())) if ic_weights else None
    if isinstance(_first_val, pd.DataFrame):
        # Rolling: use the last available IC row (most recent refit estimate)
        ic_sums = {}
        for sym in symbols:
            total = 0.0
            for b in ic_weights:
                if sym in ic_weights[b].columns:
                    col = ic_weights[b][sym].dropna()
                    total += float(col.iloc[-1]) if len(col) > 0 else 0.0
            ic_sums[sym] = total
    else:
        ic_sums = {
            sym: sum(float(ic_weights[b].get(sym, 0.0)) for b in ic_weights)
            for sym in symbols
        }
    return ic_sums


@dataclass
class _ChargeResult:
    """One rebalance's charged cost, traded turnover, and per-asset cost.

    ``cost`` is bit-exact with the prior scalar charge (computed by the
    unchanged ``compute_tiered_cost`` / ``EmpiricalCostModel.turnover_cost``).
    ``turnover`` (Σ|Δw|) and ``cost_by_asset`` are parallel emissions from the
    same ``|Δw|`` vector — the single source of truth for turnover reporting.
    """
    cost: float                  # NAV fraction
    turnover: float              # Σ_i |Δw_i|
    cost_by_asset: pd.Series     # per-asset NAV fraction, sums to ~cost


def _charge_turnover(new_w, prev_w, cost_bps, emp_cost, dt) -> _ChargeResult:
    """One-way turnover cost + traded turnover + per-asset cost breakdown.

    Flat path is bit-exact with costs.compute_tiered_cost. Empirical path
    charges Σ |Δw_i| · bps_i(dt, Q_i=cost_nav·|Δw_i|)/1e4. The scalar ``cost``
    is computed by the UNCHANGED charge path so NAV stays bit-exact;
    ``turnover`` and ``cost_by_asset`` are emitted from the same ``|Δw|``.
    """
    adw = abs_delta_weights(new_w, prev_w)
    turnover = float(adw.sum())
    if emp_cost is None:
        cost = float(compute_tiered_cost(new_w, prev_w, cost_bps))
        cost_by_asset = tiered_cost_breakdown(new_w, prev_w, cost_bps)
    else:
        cost = float(emp_cost.turnover_cost(dt, adw))
        cost_by_asset = emp_cost.turnover_cost_breakdown(dt, adw)
    return _ChargeResult(cost=cost, turnover=turnover, cost_by_asset=cost_by_asset)


def _run_weekly_mode(
    fs: FeatureStore,
    symbols: list[str],
    *,
    nav_start: float,
    rebal_threshold: float,
    book_scores_override: Optional[dict[str, pd.DataFrame]] = None,
    cost_bps_overrides: Optional[dict[str, float]] = None,
) -> PipelineResult:
    """Legacy weekly-mode pipeline — verbatim reproduction of cli._run_pipeline_v4.

    This function MUST produce bit-exact numbers matching the pre-v5 cli.py
    behavior. Do not "clean up" anything here — any behavior change belongs in
    _run_daily_mode (Task 14/15).
    """
    if book_scores_override is not None:
        log.info("v4: using injected book_scores override (ablation mode)")
        book_scores = book_scores_override
    else:
        log.info("v4: computing TF/CT/FC book scores (parallel)...")
        book_scores = _compute_books_parallel(fs)

    # Per-asset round-trip cost table; overrides win, defaults fill the rest.
    _cost_bps = {**DEFAULT_COST_BPS, **(cost_bps_overrides or {})}

    # --- Perf: compute returns_panel ONCE, reuse for IC and period returns ---
    returns_panel = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})

    log.info("v4: computing static per-asset IC weights (full window)...")
    ic_weights = compute_book_ic_weights(
        book_scores, returns_panel,
        ic_horizon=7, min_obs=30,
    )

    _IC_SUM_THRESHOLD = 0.08
    ic_sums = _compute_ic_sums(ic_weights, symbols)
    trading_symbols = [s for s in symbols if ic_sums.get(s, 0.0) >= _IC_SUM_THRESHOLD]
    excluded_syms = [s for s in symbols if s not in set(trading_symbols)]
    log.info(
        "v4: IC curation: trading %d/%d assets  excluded=%s",
        len(trading_symbols), len(symbols), excluded_syms or "none",
    )

    rule_states = RuleBasedClassifier().compute(fs)
    features = build_hmm_features(fs)
    # DEPRECATED legacy weekly path. These throttled HMM settings (5/2 restarts,
    # 500 iters) are pinned by the golden regression test
    # (tests/test_portfolio/test_pipeline_v4.py GOLDEN_SHARPE) and are intentionally
    # NOT changed. The canonical daily path (_run_daily_mode) uses the robust
    # RegimeHMM(20, 8) / n_iter=1000 settings, which the health probe
    # (scripts/diagnostic_hmm_health.py) confirms are non-degenerate
    # (2/91 stale refits, balanced occupancy). Do not "fix" the HMM here — see
    # the 2026-06 HMM-health finding. Changing these re-pins the golden test.
    _, hmm_post, hmm_trans = RegimeHMM(n_restarts=5, n_restarts_subsequent=2, n_iter=500).fit_predict(features)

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
    trading_returns_panel = returns_panel[trading_symbols]
    prev_weights: pd.Series | None = None
    weekly_rets: list[float] = []
    # Sizing chain diagnostics (for diagnose.py backward compat)
    weekly_weights_list: list[pd.Series] = []
    # Single source of truth for traded turnover + per-asset charged cost.
    weekly_turnover_dates: list = []
    weekly_turnover_vals: list = []
    weekly_cost_by_asset_rows: list = []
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

    # --- Perf: pre-cache parkinson vol series (avoid 2x lookup per sym per rebal) ---
    _parkinson_cache: dict[str, pd.Series] = {
        sym: fs.parkinson_vol(sym, 21) for sym in trading_symbols
    }

    for i, dt in enumerate(rebal_dates_iter[:-1]):
        next_dt = rebal_dates_iter[i + 1]
        forecasts_t = net_forecast.loc[dt, trading_symbols]
        conviction_t = conviction.loc[dt, trading_symbols]
        vol_t = pd.Series({
            sym: _parkinson_cache[sym].reindex([dt]).iloc[0]
            if dt in _parkinson_cache[sym].index else 0.5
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
            max_delta = float(
                (target_weights.reindex(trading_symbols, fill_value=0.0)
                 - prev_weights.reindex(trading_symbols, fill_value=0.0)).abs().max()
            )
            if max_delta < rebal_threshold:
                actual_weights = prev_weights
                txn_cost = 0.0
            else:
                actual_weights = target_weights
                _cr = _charge_turnover(actual_weights, prev_weights, _cost_bps, None, dt)
                txn_cost = _cr.cost
                weekly_turnover_dates.append(dt)
                weekly_turnover_vals.append(_cr.turnover)
                weekly_cost_by_asset_rows.append(_cr.cost_by_asset.rename(dt))
        else:
            actual_weights = target_weights
            _cr = _charge_turnover(actual_weights, None, _cost_bps, None, dt)
            txn_cost = _cr.cost
            weekly_turnover_dates.append(dt)
            weekly_turnover_vals.append(_cr.turnover)
            weekly_cost_by_asset_rows.append(_cr.cost_by_asset.rename(dt))

        period_mask = (returns_panel.index > dt) & (returns_panel.index <= next_dt)
        period_rets = returns_panel.loc[period_mask]
        if period_rets.empty:
            weekly_rets.append(0.0)
            continue

        # period_total[i] = Σ daily log returns over (dt, next_dt] = asset i's
        # cumulative LOG return for the holding period. Aggregate into a portfolio
        # SIMPLE return (cross-sectionally additive) via weighted_simple_return.
        period_total = period_rets.sum()
        _aw = actual_weights.reindex(trading_symbols, fill_value=0.0)
        port_ret = weighted_simple_return(_aw, period_total)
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

    _weekly_rebal_idx = pd.DatetimeIndex(pd.to_datetime(weekly_turnover_dates))
    weekly_turnover_out = pd.Series(
        weekly_turnover_vals, index=_weekly_rebal_idx, name="turnover_per_rebal",
    ) if weekly_turnover_dates else None
    weekly_cost_panel_out = None
    if weekly_cost_by_asset_rows:
        weekly_cost_panel_out = pd.DataFrame(weekly_cost_by_asset_rows).fillna(0.0)
        weekly_cost_panel_out.index = _weekly_rebal_idx

    return PipelineResult(
        weekly_returns=weekly_returns,
        rule_states=rule_states,
        blended_posterior=blended_posterior,
        book_scores=book_scores,
        trading_symbols=trading_symbols,
        net_forecast=net_forecast,
        conviction=conviction,
        turnover_per_rebal=weekly_turnover_out,
        cost_per_rebal_by_asset=weekly_cost_panel_out,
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


def _precompute_regime_conditional_cusum(
    fs: FeatureStore,
    blended_posterior: pd.DataFrame,
    thresholds: dict[str, float],
) -> pd.Index:
    """Pre-compute CUSUM events with a regime-conditional threshold (S30 Track 1).

    For each day, looks up the dominant regime state from ``blended_posterior``
    (argmax over ``p_trending``, ``p_choppy``, ``p_stress``), applies the
    corresponding threshold from ``thresholds``, and fires an event if the
    running BTC symmetric CUSUM state breaches it.

    The CUSUM accumulator is stateful across regime changes: ``s_pos`` and
    ``s_neg`` carry across days regardless of which regime is active. Only the
    threshold that they are compared against is looked up fresh each day. This
    matches ``symmetric_cusum_filter``'s semantics when the regime is constant,
    so uniform thresholds reproduce the static path exactly.

    Hypothesis (S29 Track 5): CUSUM events cluster ~1.57× in stress regimes
    and ~0.77× in trending regimes at the static ``0.05`` threshold. Raising
    the threshold in stress damps the FTX-style over-reaction; lowering it in
    trending reacts faster to rally starts. See
    ``autoresearch/prompts/session30_post_s29_research_plan.md`` Track 1.

    Parameters
    ----------
    fs:
        FeatureStore for loading BTC log returns.
    blended_posterior:
        Output of ``RegimeBlender.blend_v4()``, with columns
        ``["p_trending", "p_choppy", "p_stress", "exposure_scalar"]``.
        Indexed by date.
    thresholds:
        Regime-name to CUSUM threshold. Keys must be ``"trending"``,
        ``"choppy"``, ``"stress"``. Missing keys fall back to the
        ``choppy`` threshold (the most common regime on BTC's IS window).

    Returns
    -------
    pd.DatetimeIndex
        Dates on which the regime-conditional CUSUM filter fires.

    Notes
    -----
    Bit-exactness: when ``thresholds`` is uniform
    (e.g. ``{"trending": 0.06, "choppy": 0.06, "stress": 0.06}``), the
    returned events match ``_precompute_cusum_events(fs, 0.06)`` exactly,
    because the per-date threshold lookup always returns the same value.

    Return type: ``pd.Index`` (NOT ``pd.DatetimeIndex``). This matches
    :func:`src.portfolio.cusum.symmetric_cusum_filter`'s return type. Wrapping
    in ``pd.DatetimeIndex(...)`` at this layer would coerce the Timestamps via
    ``pd.to_datetime``, which produces subtly different hash-equivalence
    semantics than the raw Timestamps from ``returns.index``. Downstream code
    uses ``dt in cusum_event_set`` (where ``dt`` comes from ``net_forecast.index``),
    and a coerced-vs-raw mismatch silently breaks membership lookup even when
    the two Index objects print equal.
    """
    btc_returns = fs.log_returns("BTC", horizon=1).dropna()

    # Build a Timestamp → regime_name dict for O(1) per-day threshold lookup.
    # blended_posterior.index comes from RuleBasedClassifier().compute(fs) which
    # returns a DATE-STRING index (per rule_based.py.compute's docstring), while
    # btc_returns.index is a pd.DatetimeIndex of Timestamps. A naive membership
    # check `t in dominant_regime.index` silently returns False for every day,
    # causing the function to collapse to `default_thresh` for every iteration
    # (bit-exact-with-static-choppy but regime-unconditional). We normalize by
    # converting the blended_posterior index to Timestamps on the way into a dict.
    regime_cols = ["p_trending", "p_choppy", "p_stress"]
    _col_to_name = {"p_trending": "trending", "p_choppy": "choppy", "p_stress": "stress"}
    dominant_col = blended_posterior[regime_cols].idxmax(axis=1)
    dominant_regime = dominant_col.map(_col_to_name)

    dominant_regime_map: dict[pd.Timestamp, str] = {}
    for date_label, regime_name in dominant_regime.items():
        dominant_regime_map[pd.Timestamp(date_label)] = regime_name

    default_thresh = float(thresholds.get("choppy", 0.05))

    t_events: list = []
    s_pos = 0.0
    s_neg = 0.0

    for t, r in btc_returns.items():
        if np.isnan(r):
            continue
        s_pos = max(0.0, s_pos + r)
        s_neg = min(0.0, s_neg + r)

        # pd.Timestamp(t) is idempotent when t is already a Timestamp but handles
        # the rare case where the index contains numpy datetime64 values.
        regime_name = dominant_regime_map.get(pd.Timestamp(t))
        if regime_name is not None:
            thresh = float(thresholds.get(regime_name, default_thresh))
        else:
            thresh = default_thresh

        if s_pos > thresh:
            s_pos = 0.0
            t_events.append(t)
        elif s_neg < -thresh:
            s_neg = 0.0
            t_events.append(t)

    return pd.Index(t_events)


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
    stop_loss_sigma: float,
    base_vol_target: float,
    vol_estimator: str = "parkinson",
    hmm_vol_feature: str = "parkinson",
    hmm_extra_features: tuple[str, ...] = (),
    hmm_pca_components: Optional[int] = None,
    ic_curation_threshold: float,
    min_active_assets: int,
    enable_risk_manager: bool,
    enable_cusum_gating: bool,
    hhi_penalty_weight: float = 0.0,
    ic_shrinkage_lambda: float = 0.0,  # S32 ablation: shrinkage destroys edge; default off
    cost_drift_correction: bool = False,  # WS-A: buy-and-hold drift (see run_v4_pipeline)
    enable_fitted_authority: bool = False,  # WS-B: causal fitted regime authority
    authority_shrinkage: float = 0.5,
    ic_routing: str = "ic",  # WS-ICIR: "ic" (default) or "icir"
    book_scores_override: Optional[dict[str, pd.DataFrame]] = None,
    regime_conditional_cusum: Optional[dict[str, float]] = None,
    rebalance_events_override: Optional[pd.DatetimeIndex] = None,
    ic_weights_override: Optional[dict[str, dict[str, float]]] = None,
    blended_posterior_override: Optional[pd.DataFrame] = None,
    net_forecast_override: Optional[pd.DataFrame] = None,
    crash_exposure_override: Optional[pd.Series] = None,
    cost_bps_overrides: Optional[dict[str, float]] = None,
    cost_model: str = "flat",
    cost_nav: Optional[float] = None,
    participation_cap: Optional[float] = None,
    sizer: str = "carver",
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
    _timer = PipelineTimer(label="v4_daily")

    # Per-asset round-trip cost table; overrides win, defaults fill the rest.
    _cost_bps = {**DEFAULT_COST_BPS, **(cost_bps_overrides or {})}

    # --- Empirical cost model (size/regime-aware). None => flat path unchanged. ---
    _emp_cost = None
    if cost_model == "empirical":
        from src.data.lake.transaction_cost import DEFAULT_COST_NAV, EmpiricalCostModel
        _start, _end = fs.date_range
        # Per task §4: the cost-model NAV defaults to the $10MM presentation
        # baseline (where impact is material), NOT nav_start. Pass an explicit
        # small cost_nav (e.g. 20_000) to recover the retail "impact ≈ 0" regime.
        # This does NOT affect the flat/golden path (which ignores cost_nav).
        _cost_nav_eff = cost_nav if cost_nav is not None else DEFAULT_COST_NAV
        _emp_cost = EmpiricalCostModel(
            fs.store, list(symbols), _start, _end, cost_nav=_cost_nav_eff,
        )
        log.info(
            "v4 daily: EMPIRICAL cost model active (cost_nav=$%.0f, participation_cap=%s)",
            _cost_nav_eff, participation_cap if participation_cap is not None else "off",
        )

    # === Setup phase (identical to weekly mode through vol_scalar) ===
    with _timer.phase("book_compute"):
        if book_scores_override is not None:
            log.info("v4 daily: using injected book_scores override (ablation mode)")
            book_scores = book_scores_override
        else:
            log.info("v4 daily: computing TF/CT/FC book scores (parallel)...")
            book_scores = _compute_books_parallel(fs)

    with _timer.phase("ic_weights"):
        if ic_weights_override is not None:
            log.info("v4 daily: using injected IC weights override (walk-forward mode)")
            ic_weights = ic_weights_override
        else:
            # S32: expanding-window IC weights (causal, no lookahead).
            log.info("v4 daily: computing expanding-window IC weights (causal)...")
            returns_panel_for_ic = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
            ic_weights = compute_rolling_book_ic_weights(
                book_scores, returns_panel_for_ic,
                lookback=None,    # expanding window (all history up to refit date)
                refit_freq=21,    # monthly refit
                ic_horizon=7,
                min_obs=90,
                shrinkage_lambda=ic_shrinkage_lambda,
            )

    # IC curation (CAUSAL, point-in-time). The legacy behavior selected a single
    # fixed universe from the END-OF-SAMPLE IC (`_compute_ic_sums` -> `col.iloc[-1]`)
    # and applied that choice retroactively to the whole backtest — a selection
    # lookahead that silently dropped assets which only turned out to have low IC
    # by 2026. Here, when IC weights are time-varying (the live rolling/causal
    # path), `trading_symbols` is the FULL plumbing universe and the eligible set
    # is recomputed at each rebalance from the IC sum known AS OF that date (see
    # the daily loop). Static IC overrides (WFCV injection) retain the legacy
    # fixed-list behavior, which is already causal within each fold.
    _ic_first = next(iter(ic_weights.values())) if ic_weights else None
    if isinstance(_ic_first, pd.DataFrame):
        _ic_sum_panel = None
        for _b in ic_weights:
            _ic_sum_panel = (
                ic_weights[_b].copy() if _ic_sum_panel is None
                else _ic_sum_panel.add(ic_weights[_b], fill_value=0.0)
            )
        eligible_panel = (_ic_sum_panel >= ic_curation_threshold)
        trading_symbols = list(symbols)
        _time_varying_curation = True
        log.info(
            "v4 daily: CAUSAL point-in-time IC curation (time-varying universe, "
            "threshold=%.3f over %d candidate assets)",
            ic_curation_threshold, len(symbols),
        )
    else:
        ic_sums = _compute_ic_sums(ic_weights, symbols)
        trading_symbols = [s for s in symbols if ic_sums.get(s, 0.0) >= ic_curation_threshold]
        eligible_panel = None
        _time_varying_curation = False
        excluded_syms = [s for s in symbols if s not in set(trading_symbols)]
        log.info(
            "v4 daily: static IC curation (override): trading %d/%d assets  excluded=%s",
            len(trading_symbols), len(symbols), excluded_syms or "none",
        )

    with _timer.phase("regime"):
        if blended_posterior_override is not None:
            log.info("v4 daily: using injected blended posterior override (walk-forward mode)")
            rule_states = RuleBasedClassifier().compute(fs)
            blended_posterior = blended_posterior_override.reindex(
                rule_states.index
            ).ffill()
            blended_posterior = blended_posterior.bfill()
        else:
            rule_states = RuleBasedClassifier().compute(fs)
            features = build_hmm_features(
                fs, vol_feature=hmm_vol_feature, extra_features=hmm_extra_features
            )
            _, hmm_post, hmm_trans = RegimeHMM(
                n_restarts=20, n_restarts_subsequent=8, pca_components=hmm_pca_components
            ).fit_predict(features)
            blended_posterior = RegimeBlender().blend_v4(
                rule_states, hmm_post.reindex(rule_states.index),
                transition_probs=hmm_trans.reindex(rule_states.index),
            )

    with _timer.phase("forecast_combine"):
        btc_log_ret = fs.log_returns("BTC", horizon=1).dropna()
        bocpd_pi_t = compute_bocpd(btc_log_ret).reindex(blended_posterior.index).fillna(0.0)

        authority_override = None
        if enable_fitted_authority:
            log.info("v4 daily: computing CAUSAL fitted regime authority "
                     "(WS-B, shrinkage=%.2f)...", authority_shrinkage)
            _ret_panel_auth = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
            authority_override = compute_rolling_regime_authority(
                book_scores, _ret_panel_auth, rule_states,
                dates=blended_posterior.index,
                refit_freq=21, ic_horizon=7,
                shrinkage_lambda=authority_shrinkage,
            )
        # WS-ICIR: route the forecast by ICIR (IC quality = mean/σ) instead of raw
        # IC magnitude when ic_routing="icir". The raw IC weights still drive
        # universe curation above (they share the 0.08 IC-sum threshold's scale);
        # only the forecast-combination routing switches. Default "ic" is bit-exact.
        routing_weights = ic_weights
        if ic_routing == "icir":
            log.info("v4 daily: routing by ICIR (IC quality, not magnitude)...")
            _ret_panel_icir = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
            routing_weights = compute_rolling_book_icir_weights(
                book_scores, _ret_panel_icir,
                lookback=None, refit_freq=21, ic_horizon=7, min_obs=90,
            )
        net_forecast = compute_net_forecast_v4(
            book_scores, blended_posterior,
            bocpd_pi_t=bocpd_pi_t,
            ic_book_weights=routing_weights,
            authority_override=authority_override,
        )
        if net_forecast_override is not None:
            # The ML forecast IS the alpha: replace the book-combined forecast and
            # bypass book-IC curation (eligibility = per-date forecast availability).
            # Placed before compute_conviction so conviction uses the overridden forecast.
            net_forecast = net_forecast_override.reindex(
                index=net_forecast.index, columns=net_forecast.columns
            )
            eligible_panel = net_forecast.notna()
            trading_symbols = list(symbols)
            _time_varying_curation = True
            log.info(
                "v4 daily: net_forecast_override active — book-IC curation bypassed; "
                "eligibility = per-date forecast availability"
            )
        conviction = compute_conviction(net_forecast, blended_posterior, fs)

    with _timer.phase("data_panels"):
        close_panel = fs.price_panel()[trading_symbols]
        port_ic = compute_portfolio_ic(net_forecast[trading_symbols], close_panel)
        vol_scalar_series = compute_vol_scalar(port_ic)

        returns_panel = fs.log_returns_panel(horizon=1)
        trading_returns_panel = returns_panel[trading_symbols]

        funding_panel = fs.funding_rate_panel()[trading_symbols] * 3 * 365

        log.info(
            "v4 daily: computing rolling LW avg correlation (63d, weekly refit, %d assets)...",
            len(trading_symbols),
        )
        lw_corr_series = compute_rolling_lw_corr(
            trading_returns_panel, window=63, refit_freq=7, default_corr=0.50
        )

    # === NEW in daily mode: CUSUM + portfolio vol proxies + parkinson panel ===
    # S30 Track 1: route to the regime-conditional CUSUM path when a regime
    # threshold dict is provided. Falls back to the static filter otherwise
    # (bit-exact with pre-S30). The regime-conditional path consumes the
    # blended_posterior computed above (line ~497), so its dispatch must
    # happen after blended_posterior is built.
    if enable_cusum_gating:
        if rebalance_events_override is not None:
            # Dollar-clock A/B (2026-07-03): externally supplied event dates replace
            # the internal price-CUSUM set. Membership downstream is `dt in
            # cusum_event_set` with dt drawn from net_forecast.index (raw values), so
            # we materialize the event index as the SUBSET of net_forecast.index whose
            # normalized Timestamp matches a supplied date — immune to the
            # coerced-vs-raw Timestamp hash footgun documented on
            # _precompute_regime_conditional_cusum.
            _ov_norm = {pd.Timestamp(d).normalize() for d in rebalance_events_override}
            cusum_events = pd.Index(
                [d for d in net_forecast.index if pd.Timestamp(d).normalize() in _ov_norm]
            )
            log.info(
                "v4 daily: rebalance_events_override ACTIVE — %d/%d supplied event "
                "dates mapped onto the trading index (internal CUSUM bypassed)",
                len(cusum_events), len(_ov_norm),
            )
        elif regime_conditional_cusum is not None:
            cusum_events = _precompute_regime_conditional_cusum(
                fs, blended_posterior, regime_conditional_cusum,
            )
        else:
            cusum_events = _precompute_cusum_events(fs, cusum_threshold)
    else:
        cusum_events = pd.DatetimeIndex([])
    cusum_event_set = set(cusum_events)

    port_vol_5d_series, port_vol_60d_series = _precompute_portfolio_vol_proxy(returns_panel)

    # Pre-compute parkinson vol as a dict of per-symbol series. Intentionally
    # NOT a DataFrame: the DataFrame constructor aligns to the UNION of all
    # symbol indices, padding missing dates with NaN. That corrupts the
    # `dt in series.index` check used downstream by weekly mode's vol_t
    # fallback — panel version always returns True (unified index), then
    # the value is NaN, then NaN flows through compute_target_weights
    # and gets zeroed by the granularity filter even when weekly mode
    # would have returned a 0.5 fallback for that symbol. Using per-symbol
    # series with their native (ragged) indices preserves weekly-mode
    # semantics exactly.
    # vol_estimator selects the per-asset SIZING vol at this single chokepoint;
    # both vol_t (sizing denominator) and the RiskManager stop-loss vol below
    # consume this dict, so the swap stays consistent. Per-symbol series (NOT a
    # DataFrame) preserves the ragged-index / dt-membership semantics the 0.5
    # fallback relies on (see the comment above).
    if vol_estimator == "realized":
        sizing_vol_series: dict[str, pd.Series] = {
            sym: fs.realized_vol(sym, 21) for sym in trading_symbols
        }
    else:  # "parkinson" — default, bit-exact with pre-flag behavior
        sizing_vol_series = {
            sym: fs.parkinson_vol(sym, 21) for sym in trading_symbols
        }

    # --- Optional cvx MVO sizer: rolling Ledoit-Wolf covariance (annualized),
    # refit monthly on a trailing 252d window. None when sizer != "cvx" so the
    # default Carver path is untouched / bit-exact. ---
    _cvx_cov: Optional[dict] = None
    _cvx_cov_dates: list = []
    if sizer == "cvx":
        from sklearn.covariance import LedoitWolf
        _cvx_cov = {}
        _tr = trading_returns_panel.fillna(0.0)
        for _i in range(252, len(_tr.index), 21):
            try:
                _c = LedoitWolf().fit(_tr.iloc[_i - 252:_i].to_numpy()).covariance_ * 365.0
                _cvx_cov[_tr.index[_i]] = pd.DataFrame(_c, index=trading_symbols, columns=trading_symbols)
            except Exception:
                pass
        _cvx_cov_dates = sorted(_cvx_cov)

    def _cvx_cost_rate(dt, names):
        """Per-asset one-way cost rate (fraction) for the MVO turnover penalty."""
        if _emp_cost is not None:
            hs = _emp_cost._half_spread.reindex([dt], method="ffill").iloc[0]
            return pd.Series({s: (float(_emp_cost._fee.get(s, 0.0))
                                  + float(hs.get(s, 0.0) or 0.0)) / 1e4 for s in names})
        return pd.Series({s: float(_cost_bps.get(s, 0.0)) / 2.0 for s in names})  # RT->one-way

    _N_FULL = len(symbols)
    _N_TRADE = len(trading_symbols)
    _BASE_VOL_TARGET_FACTOR = base_vol_target * (_N_FULL / _N_TRADE)
    # Union of assets that are ever eligible under causal curation (for honest
    # reporting of the realized universe; replaces the static trading_symbols).
    _ever_eligible: set[str] = set()

    # === State initialization ===
    current_nav = nav_start
    prev_weights: pd.Series | None = None
    # target_weights_last_rebal holds the UNSCALED target weights from the
    # most recent rebal. Daily RiskManager application uses this as the
    # input (not the previously-scaled weights), so the daily DD scaling
    # doesn't compound exponentially. Critical bug fix from the first
    # Phase 4 v5 baseline run: calling rm.apply(prev_weights, ...) daily
    # was multiplying weights by _dd_scale every day, producing exponential
    # decay to zero (RM-on Sharpe dropped from 1.24 to 0.17).
    target_weights_last_rebal: pd.Series | None = None
    last_rebal_idx: int = -max_rebal_interval_days  # forces first rebal
    # Pending cost carries the rebal-day transaction cost to the NEXT day.
    # Weekly mode attributes cost at rebal day dt_i to weekly_rets[i], which
    # represents the period (dt_i, dt_{i+1}] — the rebal day itself is not in
    # its own bin. For bit-exact aggregation, daily mode must subtract the
    # cost from day_{i+1}'s return (first day of the period) rather than
    # day_i's return (the rebal day, which has no MTM anyway).
    pending_cost: float = 0.0
    rm = RiskManager(
        initial_nav=nav_start,
        dd_full_exit=dd_full_exit,
        dd_exponent=dd_exponent,
        dd_floor=dd_floor,
        stop_loss_sigma=stop_loss_sigma,
    )

    dates = net_forecast.index[100:]  # same burn-in as weekly mode
    daily_returns_out: list[float] = []
    daily_nav_out: list[float] = []
    daily_weights_out = pd.DataFrame(
        0.0, index=dates, columns=list(symbols)
    )
    rebal_dates_out: list[pd.Timestamp] = []
    # Single source of truth for traded turnover + per-asset charged cost,
    # recorded at the charge site on every executed rebalance.
    turnover_dates_out: list[pd.Timestamp] = []
    turnover_vals_out: list[float] = []
    cost_by_asset_rows: list[pd.Series] = []

    # Sizing chain diagnostics (for diagnose.py)
    _sum_abs_forecast = 0.0
    _sum_conviction = 0.0
    _sum_exposure = 0.0
    _sum_abs_weight = 0.0
    _count_rebal_points = 0
    _gran_killed_slots = 0
    _gran_total_slots = 0
    _cash_held_rebals = 0  # WS0 activity guard: rebals forced to cash (too few active)

    # === Main daily loop ===
    _daily_loop_t0 = time.perf_counter()
    for day_idx, dt in enumerate(dates):
        if dt in returns_panel.index:
            # fillna(0) is load-bearing: even `0.0 * NaN` is NaN, which would
            # poison the port_simple_ret sum whenever any universe asset has a
            # missing return (common at universe edges and during outages).
            asset_rets_today = returns_panel.loc[dt].fillna(0.0)
        else:
            asset_rets_today = pd.Series(0.0, index=symbols)

        # --- Step 0: apply yesterday's rebal cost (pending_cost) ---
        # Cost is carried from the rebal day to the first day of the new
        # period to match weekly mode's (dt, next_dt] bin semantics.
        # port_simple_ret accumulates the day's portfolio SIMPLE return
        # (MTM + funding − cost); NAV compounds via (1 + port_simple_ret) below.
        port_simple_ret = -pending_cost
        pending_cost = 0.0

        # --- Step 1: mark-to-market yesterday's position ---
        if prev_weights is not None:
            _pw = prev_weights.reindex(trading_symbols, fill_value=0.0)
            # SIMPLE-return MTM: convert each asset's daily LOG return to a simple
            # return (expm1) before the weighted sum. See weighted_simple_return.
            mtm = weighted_simple_return(_pw, asset_rets_today)
            port_simple_ret += mtm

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
            port_simple_ret += funding_today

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
            # --- Causal eligible set at dt (point-in-time curation) ---
            # Time-varying path: eligibility = (IC sum known as of dt) >= threshold.
            # Static-override path: the fixed curated list. N and the vol-target
            # factor are recomputed from the eligible count so leverage scales
            # exactly as the legacy fixed-universe heuristic did (at full
            # eligibility len==N_FULL the factor equals base_vol_target).
            if _time_varying_curation:
                _elig_row = (
                    eligible_panel.loc[dt] if dt in eligible_panel.index
                    else eligible_panel.reindex([dt], method="ffill").iloc[0]
                )
                eligible_t = [s for s in symbols if bool(_elig_row.get(s, False))]
                if not eligible_t:
                    eligible_t = list(symbols)  # never rebalance into an empty book
            else:
                eligible_t = trading_symbols
            _ever_eligible.update(eligible_t)
            _vt_factor = base_vol_target * (_N_FULL / max(1, len(eligible_t)))

            # Compute target weights at dt. Match weekly mode's vol_t semantics
            # exactly: use per-symbol series indices (not a DataFrame panel),
            # fall back to 0.5 only when `dt` is outside the symbol's series
            # range, and let NaN values inside the series propagate through
            # compute_target_weights (weekly mode does this too, and the NaN
            # gets zeroed by the granularity filter downstream — e.g. SOL
            # during its 21-day burn-in from 2020-04-10 to 2020-04-30).
            vol_t = pd.Series({
                sym: (
                    sizing_vol_series[sym].reindex([dt]).iloc[0]
                    if dt in sizing_vol_series[sym].index else 0.5
                )
                for sym in eligible_t
            })
            exposure = (
                blended_posterior.loc[dt, "exposure_scalar"]
                if dt in blended_posterior.index else 0.7
            )
            # E10e: crash de-risk multiplier (cost-aware — applied to the target exposure so
            # the cvx sizer + empirical cost + event-driven rebalance handle the trade). No-op
            # (×1.0) when no override supplied, preserving bit-exactness.
            if crash_exposure_override is not None:
                exposure = float(exposure) * float(crash_exposure_override.get(dt, 1.0))
            avg_corr = float(
                lw_corr_series.reindex([dt], method="ffill").iloc[0]
                if dt in lw_corr_series.index else 0.50
            )
            vs = float(vol_scalar_series.get(dt, 1.0)) if dt in vol_scalar_series.index else 1.0

            forecasts_t = net_forecast.loc[dt, eligible_t]
            conviction_t = conviction.loc[dt, eligible_t]

            _cvx_sig = None
            if sizer == "cvx" and _cvx_cov:
                _cd = [d for d in _cvx_cov_dates if d <= dt]
                if _cd:
                    _Sig = _cvx_cov[_cd[-1]].reindex(index=eligible_t, columns=eligible_t)
                    if not _Sig.isna().any().any():
                        _cvx_sig = _Sig
            if _cvx_sig is not None:
                _wprev = (target_weights_last_rebal if target_weights_last_rebal is not None
                          else pd.Series(0.0, index=eligible_t))
                target_weights = compute_target_weights_cvx(
                    forecasts_t, conviction_t, vol_t, _cvx_sig,
                    _wprev.reindex(eligible_t).fillna(0.0), _cvx_cost_rate(dt, eligible_t),
                    nav=nav_start, vol_target=_vt_factor * vs, exposure_scalar=exposure,
                )
            else:
                target_weights = compute_target_weights(
                    forecasts_t, conviction_t, vol_t,
                    nav=nav_start,  # constant — matches weekly mode (compute_target_weights is NAV-independent anyway)
                    vol_target=_vt_factor * vs,
                    exposure_scalar=exposure,
                    avg_correlation=avg_corr,
                    hhi_penalty_weight=hhi_penalty_weight,
                )
            # Re-expand to the full plumbing universe (zeros for ineligible names)
            # so all downstream MTM / cost / weights code keyed on trading_symbols
            # works unchanged.
            target_weights = target_weights.reindex(list(symbols), fill_value=0.0)
            # --- Participation cap (feasibility at scale) ---
            # Cap |w_i| so |w_i|*cost_nav <= participation_cap * ADV_i(dt). This is a
            # FEASIBILITY constraint that alters the realized book at scale (it changes
            # returns, not just cost) — only active with an empirical model + a cap set.
            # No-op at retail NAV (10% of $100M ADV >> any position). See
            # docs/presentation/2026-06-27-cost-capacity-10MM.md.
            if _emp_cost is not None and participation_cap is not None:
                max_w = _emp_cost.max_weight_for_participation(dt, participation_cap)
                for sym in list(target_weights.index):
                    cap = float(max_w.get(sym, float("inf")))
                    if pd.notna(cap) and abs(target_weights[sym]) > cap:
                        target_weights[sym] = float(np.sign(target_weights[sym])) * cap
            pre_gran_nonzero = int((target_weights.abs() > 1e-9).sum())
            # Granularity threshold: match weekly mode's frozen-NAV semantics.
            # Weekly mode uses nav_start ($20k) for the $50 minimum-position
            # threshold — i.e. a position must be >= $50/$20k = 0.25%. Daily
            # mode previously used current_nav, which made the threshold more
            # lenient as NAV grew, admitting small positions that accumulated
            # into a ~40pp divergence from weekly mode over 5 years.
            # For bit-exact matching, freeze the filter at nav_start.
            target_weights = apply_granularity_filter(target_weights, nav_start)
            post_gran_nonzero = int((target_weights.abs() > 1e-9).sum())
            _gran_killed_slots += max(0, pre_gran_nonzero - post_gran_nonzero)
            _gran_total_slots += pre_gran_nonzero

            # --- WS0 graceful-degradation activity guard ---
            # Hold cash when too few assets carry a meaningful position. Protects
            # the sparse early-history era (e.g. 2015-2018: only TF momentum + CT
            # on-chain, on 2-3 assets) from trading on thin, noisy signal. With the
            # default min_active_assets=1 this is a strict no-op; raise it (~3) to
            # enable. Cash is the right default when the strategy has no breadth.
            if post_gran_nonzero < min_active_assets:
                target_weights = target_weights * 0.0
                _cash_held_rebals += 1

            # Sizing chain accumulators
            _sum_abs_forecast += float(forecasts_t.abs().sum())
            _sum_conviction += float(conviction_t.sum())
            _sum_exposure += float(exposure)
            _sum_abs_weight += float(target_weights.abs().sum())
            _count_rebal_points += 1

            # Advance last_rebal_idx on every rebal ATTEMPT (not just on
            # successful execution). Weekly mode's rebal_dates_iter = dates[::7]
            # advances every 7 days regardless of whether the rebal executed.
            # In CUSUM mode, advancing on attempt still gives CUSUM events a
            # chance to re-trigger between max_interval windows. The critical
            # property is: trigger cadence matches weekly mode when
            # enable_cusum_gating=False. Without this fix, rebal_threshold
            # skips cause last_rebal_idx to stall and the trigger to fire
            # daily afterward — diverging from weekly mode's every-7-days
            # cadence and compounding into a ~40pp NAV gap over 5 years.
            last_rebal_idx = day_idx

            # rebal_threshold skip check
            if prev_weights is not None:
                max_delta = max(
                    abs(target_weights.get(sym, 0.0) - prev_weights.get(sym, 0.0))
                    for sym in trading_symbols
                )
                if max_delta < rebal_threshold:
                    # Skip rebalance; keep old weights. Do NOT append to
                    # rebal_dates_out. last_rebal_idx was updated above.
                    actual_weights = prev_weights
                    txn_cost = 0.0
                    # Do NOT update target_weights_last_rebal — the unscaled
                    # target from the last actual rebal is still in effect.
                else:
                    _cr = _charge_turnover(
                        target_weights, prev_weights, _cost_bps, _emp_cost, dt)
                    txn_cost = _cr.cost
                    turnover_dates_out.append(dt)
                    turnover_vals_out.append(_cr.turnover)
                    cost_by_asset_rows.append(_cr.cost_by_asset.rename(dt))
                    rm.notify_rebalance(target_weights)
                    actual_weights = target_weights
                    target_weights_last_rebal = target_weights.copy()
                    rebal_dates_out.append(dt)
            else:
                _cr = _charge_turnover(
                    target_weights, None, _cost_bps, _emp_cost, dt)
                txn_cost = _cr.cost
                turnover_dates_out.append(dt)
                turnover_vals_out.append(_cr.turnover)
                cost_by_asset_rows.append(_cr.cost_by_asset.rename(dt))
                rm.notify_rebalance(target_weights)
                actual_weights = target_weights
                target_weights_last_rebal = target_weights.copy()
                rebal_dates_out.append(dt)

            # Carry cost to tomorrow (pending_cost). This matches weekly mode,
            # which attributes txn_cost to weekly_rets[i] covering the period
            # (dt_i, dt_{i+1}] — i.e. the cost "belongs to" the 7-day forward
            # period, not the rebal day itself.
            pending_cost = txn_cost

        # --- Step 4: daily RiskManager application ---
        # CRITICAL: rm.apply() must be called with the UNSCALED target weights
        # (target_weights_last_rebal), not the previously-adjusted weights.
        # Otherwise the dd_scale multiplier compounds daily — 0.1 * 0.95 * 0.95
        # * ... = exponential decay to zero. The RiskManager is designed to
        # take fresh target weights each call and return the scaled version
        # for THIS day's MTM.
        if enable_risk_manager and target_weights_last_rebal is not None:
            # Build per-symbol realized_vol snapshot from the per-symbol
            # series cache (same semantics as vol_t above). Fall back to
            # 0.5 for symbols without data at this date; treat NaN (burn-in)
            # the same way — RiskManager's stop-loss needs a non-NaN vol
            # to compute a threshold.
            realized_vol_today = pd.Series({
                sym: (
                    sizing_vol_series[sym].reindex([dt]).iloc[0]
                    if dt in sizing_vol_series[sym].index else 0.5
                )
                for sym in trading_symbols
            }).fillna(0.5)
            actual_weights = rm.apply(
                target_weights_last_rebal.copy(),
                nav=current_nav,
                asset_returns=asset_rets_today,
                realized_vol=realized_vol_today,
                portfolio_vol_5d=float(port_vol_5d_series.get(dt, 0.0)),
                portfolio_vol_60d=float(port_vol_60d_series.get(dt, 0.0)),
                periods_per_step=1,
            )

        # --- Step 5: NAV and state update ---
        # Guard: if port_simple_ret ended up non-finite after all the steps,
        # treat this day as a 0 return rather than poisoning NAV forever.
        if not np.isfinite(port_simple_ret):
            port_simple_ret = 0.0
        # SIMPLE-return compounding: NAV *= (1 + r), not exp(r). port_simple_ret
        # is the day's arithmetic portfolio return (MTM + funding − cost).
        current_nav = current_nav * (1.0 + port_simple_ret)
        if not np.isfinite(current_nav) or current_nav <= 0:
            current_nav = nav_start  # hard reset on corruption (shouldn't happen)
        daily_returns_out.append(port_simple_ret)
        daily_nav_out.append(current_nav)
        if actual_weights is not None:
            for sym in trading_symbols:
                daily_weights_out.at[dt, sym] = float(actual_weights.get(sym, 0.0))
        # Carry weights into tomorrow. Default: hold flat (constant-weight convention,
        # bit-exact with pre-WS-A). With cost_drift_correction the held position drifts
        # by the day's realized returns (buy-and-hold between rebalances) per
        # costs.drift_weights: w_i(1+r_i) / (1 + Σ_j w_j r_j). The next rebalance then
        # charges cost on |target - drifted_held| rather than the naive
        # |target - stale_target|, which over-states turnover (Alexei review, 2026-06).
        # returns_panel holds daily LOG returns, so convert to simple (expm1) for the
        # drift formula. The same drifted prev_weights drive Step-1 MTM and Step-2
        # funding next day, keeping P&L and cost on one consistent convention.
        if actual_weights is None:
            prev_weights = None
        else:
            _held = actual_weights if hasattr(actual_weights, "copy") else pd.Series(actual_weights)
            if cost_drift_correction:
                _simple_today = np.expm1(asset_rets_today.reindex(_held.index).fillna(0.0))
                prev_weights = drift_weights(_held, _simple_today)
            else:
                prev_weights = _held.copy()

    _timer._phases.append(("daily_loop", time.perf_counter() - _daily_loop_t0))

    # === Post-loop: build outputs ===
    # Force a DatetimeIndex so .resample() works regardless of the source
    # index type (some FeatureStores deliver Int64 or object indexes).
    dt_index = pd.DatetimeIndex(pd.to_datetime(dates))
    daily_returns_series = pd.Series(
        daily_returns_out, index=dt_index, name="portfolio_return_daily"
    )

    # Weekly aggregation using weekly mode's EXACT binning:
    # weekly_rets[i] covers (dt_i, dt_{i+1}] where dt_i = dates[i*7].
    # daily_returns are SIMPLE (arithmetic) portfolio returns, so the weekly
    # return COMPOUNDS them: Π(1 + r_day) − 1 (NOT a sum, which is only valid in
    # log space). This matches the per-day NAV path. NOTE: simple returns are not
    # time-additive, so daily mode is no longer bit-exact with weekly mode even at
    # a matched 7-day cadence (the log-space bit-exact equivalence was lost in the
    # 2026-06 simple-return migration — see weighted_simple_return).
    rebal_buckets = dt_index[::7]
    weekly_rets_list: list[float] = []
    weekly_idx_list: list[pd.Timestamp] = []
    for i in range(len(rebal_buckets) - 1):
        bucket_start = rebal_buckets[i]
        bucket_end = rebal_buckets[i + 1]
        mask = (daily_returns_series.index > bucket_start) & (
            daily_returns_series.index <= bucket_end
        )
        weekly_rets_list.append(
            float((1.0 + daily_returns_series.loc[mask]).prod() - 1.0)
        )
        weekly_idx_list.append(bucket_start)
    weekly_returns = pd.Series(
        weekly_rets_list,
        index=pd.DatetimeIndex(weekly_idx_list),
        name="portfolio_return",
    )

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
        "cash_held_rebals": _cash_held_rebals,
    }

    # Normalize cusum_events to DatetimeIndex for external consumers
    # (internal cusum_event_set lookups used the original string index, which
    # was correct for the loop but cleaner to expose as datetime to callers).
    if enable_cusum_gating:
        cusum_events_out = pd.DatetimeIndex(pd.to_datetime(cusum_events))
    else:
        cusum_events_out = None

    _timer.report()

    _rebal_idx = pd.DatetimeIndex(pd.to_datetime(turnover_dates_out))
    turnover_per_rebal_out = pd.Series(
        turnover_vals_out, index=_rebal_idx, name="turnover_per_rebal",
    ) if turnover_dates_out else None
    cost_per_rebal_by_asset_out = None
    if cost_by_asset_rows:
        cost_per_rebal_by_asset_out = pd.DataFrame(cost_by_asset_rows).fillna(0.0)
        cost_per_rebal_by_asset_out.index = _rebal_idx  # same DatetimeIndex as turnover

    return PipelineResult(
        weekly_returns=weekly_returns,
        rule_states=rule_states,
        daily_returns=daily_returns_series,
        daily_weights=daily_weights_out,
        daily_nav=daily_nav_series,
        rebal_dates=rebal_dates_out,
        turnover_per_rebal=turnover_per_rebal_out,
        cost_per_rebal_by_asset=cost_per_rebal_by_asset_out,
        blended_posterior=blended_posterior,
        book_scores=book_scores,
        cusum_events=cusum_events_out,
        trading_symbols=(
            sorted(_ever_eligible)
            if _time_varying_curation and _ever_eligible
            else trading_symbols
        ),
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
            "stop_loss_sigma": stop_loss_sigma,
            "base_vol_target": base_vol_target,
            "ic_curation_threshold": ic_curation_threshold,
            "enable_risk_manager": enable_risk_manager,
            "enable_cusum_gating": enable_cusum_gating,
            "hhi_penalty_weight": hhi_penalty_weight,
            "regime_conditional_cusum": regime_conditional_cusum,
            "rebalance_events_override": (
                len(rebalance_events_override)
                if rebalance_events_override is not None else None
            ),
            "mode": "daily",
        },
    )
