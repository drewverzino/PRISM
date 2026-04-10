"""Shared pipeline runner for PRISM autoresearch evaluation.

Extracts the signal -> regime -> portfolio backtest pipeline into a
reusable module that returns rich intermediate results.  Both
evaluate_portfolio.py (Tier 3 eval) and diagnose.py (diagnostic toolkit)
use this as their shared dependency.

The key difference from the private ``_run_pipeline`` in evaluate_portfolio.py:
this version captures and returns ALL intermediate values (regime labels,
per-date weights, sizing chain stats, book scores, net forecast, conviction)
so downstream callers can analyse any part of the pipeline without re-running it.

Design constraints
------------------
- Zero new parameters.  All sizing constants match the production pipeline.
- Signals are always computed from scratch unless ``book_scores`` is supplied
  (pre-computed scores are accepted to support autoresearch experiment injection).
- The function signature is intentionally narrow: it takes a FeatureStore and
  returns a PipelineResult dataclass.  Callers own data loading and date slicing.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# ---------------------------------------------------------------------------
# Project root on path (allows running this module standalone and from tests)
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.features import FeatureStore  # noqa: E402
from src.portfolio.combiner import compute_net_forecast_v4  # noqa: E402
from src.portfolio.constructor import (  # noqa: E402
    apply_granularity_filter,
    compute_target_weights,
)
from src.portfolio.conviction import compute_conviction  # noqa: E402
from src.regime.blender import RegimeBlender  # noqa: E402
from src.regime.bocpd import compute_bocpd  # noqa: E402
from src.regime.hmm import RegimeHMM, build_hmm_features  # noqa: E402
from src.regime.rule_based import RuleBasedClassifier  # noqa: E402
from src.signals.books.ct import CTBook  # noqa: E402
from src.signals.books.fc import FCBook  # noqa: E402
from src.signals.books.tf import TFBook  # noqa: E402
from src.signals.ic_weighting import compute_book_weights  # noqa: E402

# ---------------------------------------------------------------------------
# Constants — must match production pipeline in evaluate_portfolio.py
# ---------------------------------------------------------------------------
COST_PER_TURNOVER: float = 0.0012   # 12 bps round-trip
BURN_IN: int = 100                   # bars dropped from the front of the series
REBALANCE_FREQ: int = 7              # resample every N daily bars
NAV_DEFAULT: float = 20_000          # default portfolio NAV for granularity filter

# v4 book IC horizons (spec Section 12, fixed from theory)
_BOOK_IC_HORIZONS: dict[str, int] = {"tf": 5, "ct": 21, "fc": 7}


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class PipelineResult:
    """Rich output from :func:`run_backtest_pipeline`.

    Attributes
    ----------
    weekly_returns:
        Net-of-cost weekly log-returns (pd.Series indexed by rebalance dates).
    weekly_weights:
        Per-date target weights after granularity filter
        (list of pd.Series, parallel to weekly_dates).
    weekly_dates:
        Rebalance dates used in the backtest loop (pd.DatetimeIndex or Index).
    regime_labels:
        Dominant regime label per date from the blender
        (pd.Series[str] indexed by daily dates).
    book_scores:
        Raw (pre-normalization) book score DataFrames keyed by book name.
    net_forecast:
        Regime-weighted net forecast DataFrame (dates x symbols).
    conviction:
        Conviction DataFrame (dates x symbols), values in [0, 1].
    n_weeks:
        Number of rebalance periods in the backtest.
    blended_posterior:
        v4 blender output: columns [p_trending, p_choppy, p_stress, exposure_scalar].
        posterior columns sum to 1.0 per row.
    bocpd_pi_t:
        BOCPD changepoint posterior per daily bar, pd.Series in [0, 1].
    ic_book_weights:
        JS-shrunk cross-book weights computed from full-period IC.
        Keys: "tf", "ct", "fc"; values sum to 1.0.
    mean_abs_forecast:
        Mean |net_forecast| across all dates and symbols (sizing chain diagnostic).
    mean_conviction:
        Mean conviction across all dates and symbols.
    mean_exposure_scalar:
        Mean exposure scalar across all rebalance dates.
    mean_abs_weight:
        Mean |target weight| across all rebalance periods (post-granularity).
    pct_granularity_killed:
        Fraction of rebalance-asset slots zeroed by the granularity filter.
    """

    # Core backtest outputs
    weekly_returns: pd.Series
    weekly_weights: list[pd.Series]
    weekly_dates: pd.Index
    regime_labels: pd.Series
    book_scores: dict[str, pd.DataFrame]
    net_forecast: pd.DataFrame
    conviction: pd.DataFrame
    n_weeks: int
    blended_posterior: pd.DataFrame   # v4: [p_trending, p_choppy, p_stress, exposure_scalar]
    bocpd_pi_t: pd.Series             # changepoint posterior per daily bar
    ic_book_weights: dict[str, float]  # JS-shrunk cross-book weights {tf, ct, fc}

    # Sizing chain diagnostics
    mean_abs_forecast: float = 0.0
    mean_conviction: float = 0.0
    mean_exposure_scalar: float = 0.0
    mean_abs_weight: float = 0.0
    pct_granularity_killed: float = 0.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _full_period_ic(
    scores: pd.DataFrame,
    close_panel: pd.DataFrame,
    horizon: int,
) -> float:
    """Full-period mean Spearman IC (mirrors evaluate.py's _compute_book_ic).

    Used to compute aggregate per-book IC for compute_book_weights().
    Pools all available IS dates rather than using a rolling window.
    """
    fwd_ret = close_panel.pct_change(horizon).shift(-horizon)
    ics: list[float] = []
    for sym in scores.columns:
        if sym not in fwd_ret.columns:
            continue
        sig = scores[sym].dropna()
        fwd = fwd_ret[sym].reindex(sig.index).dropna()
        common = sig.index.intersection(fwd.index)
        if len(common) < 30:
            continue
        rho, _ = spearmanr(sig.loc[common], fwd.loc[common])
        if not np.isnan(rho):
            ics.append(rho)
    return float(np.mean(ics)) if ics else 0.0


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------

def run_backtest_pipeline(
    fs: FeatureStore,
    symbols: Optional[list[str]] = None,
    end_idx: Optional[int] = None,
    book_scores: Optional[dict[str, pd.DataFrame]] = None,
    nav: float = NAV_DEFAULT,
    cost_bps: float = COST_PER_TURNOVER,
) -> PipelineResult:
    """Run the full signal -> regime -> portfolio backtest pipeline.

    This is the canonical shared implementation used by Tier 3 evaluation
    (``evaluate_portfolio.py``) and the diagnostic toolkit (``diagnose.py``).

    Parameters
    ----------
    fs:
        FeatureStore pre-configured for the desired date range (IS slice or
        custom window).  All signal computation is driven from this store.
    symbols:
        Universe of symbols.  Defaults to ``fs.symbols`` if not provided.
    end_idx:
        If set, truncate all dates to ``dates[:end_idx]`` before the rebalance
        loop.  Used by CPCV harnesses to define OOS windows.
    book_scores:
        Pre-computed book scores (mapping book_name -> DataFrame).  When
        provided, the signal computation step is skipped.  Pass None (default)
        to compute fresh book scores from the FeatureStore.
    nav:
        Portfolio NAV used for the granularity filter.  Default $20,000.
    cost_bps:
        Cost per unit of one-way turnover (half-turnover basis).
        Default 0.0012 (12 bps round-trip).

    Returns
    -------
    PipelineResult
        Dataclass carrying all intermediate pipeline values and sizing
        chain diagnostics.
    """
    if symbols is None:
        symbols = list(fs.symbols)

    # ------------------------------------------------------------------
    # 1. Book scores (v4: TF, CT, FC)
    # ------------------------------------------------------------------
    if book_scores is None:
        book_scores = {
            "tf": TFBook().compute(fs),
            "ct": CTBook().compute(fs),
            "fc": FCBook().compute(fs),
        }

    # ------------------------------------------------------------------
    # 2. Regime: rule-based + HMM + blend_v4
    # ------------------------------------------------------------------
    rule_states = RuleBasedClassifier().compute(fs)
    hmm_features = build_hmm_features(fs)
    _, hmm_post, _ = RegimeHMM(n_restarts=5).fit_predict(hmm_features)
    blended_posterior = RegimeBlender().blend_v4(
        rule_states, hmm_post.reindex(rule_states.index)
    )

    # Dominant regime label per date: argmax of the three posterior columns
    regime_labels = (
        blended_posterior[["p_trending", "p_choppy", "p_stress"]]
        .idxmax(axis=1)
        .str.replace("p_", "", regex=False)
        .rename("regime_label")
    )

    # ------------------------------------------------------------------
    # 3. IC book weights (full-period aggregate IC → JS shrinkage)
    # ------------------------------------------------------------------
    close_panel = fs.price_panel()
    per_book_ic = {
        b: _full_period_ic(book_scores[b], close_panel, horizon=_BOOK_IC_HORIZONS[b])
        for b in ("tf", "ct", "fc")
    }
    ic_book_weights = compute_book_weights(per_book_ic)

    # ------------------------------------------------------------------
    # 4. BOCPD changepoint posterior on BTC daily log-returns
    # ------------------------------------------------------------------
    btc_returns = fs.log_returns("BTC", 1)
    bocpd_pi_t = compute_bocpd(btc_returns, hazard_lambda=1.0 / 252)

    # ------------------------------------------------------------------
    # 5. Net forecast + conviction (v4)
    # ------------------------------------------------------------------
    net_forecast = compute_net_forecast_v4(
        book_scores,
        blended_posterior,
        bocpd_pi_t=bocpd_pi_t,
        ic_book_weights=ic_book_weights,
    )
    conviction = compute_conviction(net_forecast, blended_posterior, fs)

    # ------------------------------------------------------------------
    # 6. Weekly rebalance loop
    # ------------------------------------------------------------------
    all_dates = net_forecast.index[BURN_IN:]
    if end_idx is not None:
        all_dates = all_dates[:end_idx]
    rebal_dates = all_dates[::REBALANCE_FREQ]

    returns_panel = pd.DataFrame(
        {sym: fs.log_returns(sym, 1) for sym in symbols}
    )

    weekly_rets: list[float] = []
    weights_list: list[pd.Series] = []

    # Sizing chain accumulators
    total_abs_weight: float = 0.0
    total_weight_slots: int = 0
    total_killed_slots: int = 0

    for i, dt in enumerate(rebal_dates[:-1]):
        next_dt = rebal_dates[i + 1]

        forecasts_t = net_forecast.loc[dt]
        conviction_t = conviction.loc[dt]

        vol_t = pd.Series({
            sym: (
                fs.parkinson_vol(sym, 21).reindex([dt]).iloc[0]
                if dt in fs.parkinson_vol(sym, 21).index
                else 0.5
            )
            for sym in symbols
        })

        exposure = float(
            blended_posterior.loc[dt, "exposure_scalar"]
            if dt in blended_posterior.index
            else 0.7
        )

        # Rolling 30-bar average pairwise correlation for diversification adj.
        dt_idx = returns_panel.index.searchsorted(dt)
        if dt_idx >= 30:
            tail = (
                returns_panel.iloc[dt_idx - 30: dt_idx]
                .dropna(axis=1, how="all")
                .dropna()
            )
            if tail.shape[1] >= 2:
                corr_matrix = tail.corr().values.copy()
                np.fill_diagonal(corr_matrix, 0)
                nn = corr_matrix.shape[0]
                avg_corr = float(
                    corr_matrix.sum() / (nn * (nn - 1)) if nn > 1 else 0.5
                )
            else:
                avg_corr = 0.5
        else:
            avg_corr = 0.5

        raw_weights = compute_target_weights(
            forecasts_t,
            conviction_t,
            vol_t,
            nav=nav,
            exposure_scalar=exposure,
            avg_correlation=avg_corr,
        )
        filtered_weights = apply_granularity_filter(raw_weights, nav)

        # Sizing chain diagnostics
        n_symbols = len(symbols)
        total_weight_slots += n_symbols
        killed = int((filtered_weights.abs() < 1e-9).sum())
        total_killed_slots += killed
        total_abs_weight += filtered_weights.abs().sum()

        weights_list.append(filtered_weights)

        # Portfolio return for the period
        period_mask = (
            (returns_panel.index > dt) & (returns_panel.index <= next_dt)
        )
        period_rets = returns_panel.loc[period_mask]
        if period_rets.empty:
            weekly_rets.append(0.0)
            continue

        period_total = period_rets.sum()
        port_ret = float(sum(
            filtered_weights.get(sym, 0) * period_total.get(sym, 0)
            for sym in symbols
        ))
        turnover = filtered_weights.abs().sum() / 2.0
        cost = float(turnover * cost_bps)
        weekly_rets.append(port_ret - cost)

    weekly_returns = pd.Series(
        weekly_rets, index=rebal_dates[:-1], name="portfolio_return"
    )
    n_weeks = len(weekly_rets)

    # ------------------------------------------------------------------
    # 7. Sizing chain summary statistics
    # ------------------------------------------------------------------
    mean_abs_forecast = float(net_forecast.abs().mean().mean())
    mean_conviction = float(conviction.mean().mean())

    exp_scalar_at_rebal = blended_posterior["exposure_scalar"].reindex(
        rebal_dates[:-1], method="ffill"
    )
    mean_exposure_scalar = float(exp_scalar_at_rebal.mean()) if not exp_scalar_at_rebal.empty else 0.0

    n_rebal = max(n_weeks, 1)
    mean_abs_weight = float(total_abs_weight / n_rebal)
    pct_granularity_killed = (
        float(total_killed_slots / total_weight_slots)
        if total_weight_slots > 0
        else 0.0
    )

    return PipelineResult(
        weekly_returns=weekly_returns,
        weekly_weights=weights_list,
        weekly_dates=rebal_dates[:-1],
        regime_labels=regime_labels,
        book_scores=book_scores,
        net_forecast=net_forecast,
        conviction=conviction,
        n_weeks=n_weeks,
        blended_posterior=blended_posterior,
        bocpd_pi_t=bocpd_pi_t,
        ic_book_weights=ic_book_weights,
        mean_abs_forecast=mean_abs_forecast,
        mean_conviction=mean_conviction,
        mean_exposure_scalar=mean_exposure_scalar,
        mean_abs_weight=mean_abs_weight,
        pct_granularity_killed=pct_granularity_killed,
    )
