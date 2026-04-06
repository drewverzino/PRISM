#!/usr/bin/env python
"""
PRISM Parameter Sensitivity & Stress Test Suite
================================================
Adversarial parameter sweep: tries to BREAK the strategy by perturbing
every key parameter and measuring how performance degrades.

Six sensitivity dimensions
--------------------------
1. CUSUM adaptive-k (1.0 → 4.0, step 0.25)
   Vary how many events/year the filter fires.  Low k = hair-trigger (fires
   on every ripple); high k = near-silent (fires only on extreme moves).

2. Portfolio vol target (5% → 30%, step 2.5%)
   Tests whether the Calmar-optimal 15% is genuinely optimal or whether
   the strategy degrades gracefully on either side.

3. Regime template weight perturbation (±5% / ±10% / ±20% / ±30%, 50 draws each)
   The template weights are locked from first principles.  This test checks
   whether that locking matters: does ±5% noise collapse performance, or is
   the strategy robust to imprecise regime routing?

4. Book activation gate thresholds
   TFS:  strict (4/4 only) → production (4/4 + 3/4 half) → relaxed (3+/4)
   CTS:  strict (3/4) → production (2/4) → relaxed (1/4)

5. Drawdown scaler modes
   No scaling / linear old (-30% floor) / convex production / tight convex

6. Transaction cost breakeven
   Sweep flat round-trip cost 0 → 150 bps until Sharpe crosses zero.

Output
------
analysis/parameter_sensitivity/
    cusum_sensitivity.png
    vol_target_sensitivity.png
    regime_weight_perturbation.png
    gate_threshold_sensitivity.png
    drawdown_scaler_comparison.png
    cost_breakeven.png
    sensitivity_results.json
    sensitivity_results.csv

Usage
-----
    uv run python analysis/parameter_sensitivity/run_sensitivity.py

Estimated runtime: ~35-45 min  (dominated by book pre-computation ~5 min,
regime HMM ~2 min, then 200 regime-perturb runs ~20 min).
"""

from __future__ import annotations

import io
import json
import sys
import time
import warnings
from pathlib import Path

# Force UTF-8 on Windows consoles that default to cp1252
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import seaborn as sns

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

OUTPUT_DIR = _THIS_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------

from src.config import DEFAULT_SYMBOLS

# The worktree does not contain a data/ directory; the database lives in
# the main repository root.  Walk up from the project root to find it.
from src.config import DB_PATH as _CONFIGURED_DB_PATH
# Worktree lives at <main_repo>/.claude/worktrees/<name>  (3 levels deep)
_MAIN_REPO_DB = _PROJECT_ROOT.parent.parent.parent / "data" / "prism.db"
DB_PATH = _MAIN_REPO_DB if _MAIN_REPO_DB.exists() else _CONFIGURED_DB_PATH
from src.data.features import FeatureStore, z_score_normalize
from src.data.store import DataStore
from src.portfolio.combiner import compute_net_forecast
from src.portfolio.conviction import compute_conviction
from src.portfolio.constructor import apply_granularity_filter, compute_target_weights
from src.portfolio.costs import DEFAULT_COST_BPS, compute_funding_carry, compute_tiered_cost
from src.portfolio.cusum import adaptive_cusum_filter, symmetric_cusum_filter
from src.portfolio.risk import RiskManager
from src.regime.blender import RegimeBlender
from src.regime.hmm import RegimeHMM, build_hmm_features
from src.regime.rule_based import RuleBasedClassifier
from src.signals.base import ACTIVATION_THRESHOLD
from src.signals.books.ctl import CTLBook
from src.signals.books.cts import (
    CTSBook,
    _CTS_SYMBOLS,
    _MVRV_SYMBOLS,
    _cts_cycle_top,
    _cts_oi_exhaustion,
    _cts_recession_momentum,
    _cts_sustained_funding,
)
from src.signals.books.tfl import TFLBook
from src.signals.books.tfs import (
    TFSBook,
    _TFS_SYMBOLS,
    _ACTIVE_THRESHOLD as TFS_ACTIVE_THRESHOLD,
    _tfs_dxy_momentum,
    _tfs_funding_decline,
    _tfs_price_vs_ma,
    _tfs_tsmom,
)

# ---------------------------------------------------------------------------
# Global constants
# ---------------------------------------------------------------------------

NAV = 20_000
SYMBOLS = DEFAULT_SYMBOLS
BURN_IN = 100
REBALANCE_FREQ = 7
PRODUCTION_VOL_TARGET = 0.15
REGIME_PERTURB_N_SAMPLES = 50     # draws per noise level
REGIME_PERTURB_LEVELS = [0.05, 0.10, 0.20, 0.30]  # ±σ as fraction of weight

# --- Chart aesthetics ---
PRISM_BLUE   = "#1a5276"
PRISM_RED    = "#c0392b"
PRISM_GREEN  = "#1e8449"
PRISM_ORANGE = "#e67e22"
PRISM_GRAY   = "#7f8c8d"
PROD_COLOR   = PRISM_BLUE
HIGHLIGHT    = PRISM_ORANGE

sns.set_theme(style="whitegrid", font_scale=1.1)


# ============================================================
# METRICS & LOOP HELPERS
# ============================================================

def compute_metrics(weekly_returns: pd.Series) -> dict:
    """Annualised Sharpe, CAGR, MaxDD, Calmar from weekly return series."""
    r = weekly_returns.dropna()
    if len(r) < 10:
        return {"sharpe": np.nan, "cagr": np.nan, "max_dd": np.nan,
                "calmar": np.nan, "n_obs": 0}
    nav_series = (1.0 + r).cumprod()
    total_ret   = nav_series.iloc[-1] - 1.0
    years       = len(r) / 52.0
    cagr        = float((1 + total_ret) ** (1 / max(years, 0.1)) - 1) if total_ret > -1 else -1.0
    roll_max    = nav_series.cummax()
    max_dd      = float((nav_series / roll_max - 1).min())
    sharpe      = float(r.mean() / (r.std() + 1e-12) * np.sqrt(52))
    calmar      = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-6 else np.nan
    return {
        "sharpe": round(sharpe, 4),
        "cagr":   round(cagr,   4),
        "max_dd": round(max_dd, 4),
        "calmar": round(calmar, 4) if not np.isnan(calmar) else np.nan,
        "n_obs":  int(len(r)),
    }


def run_production_backtest(
    net_forecast: pd.DataFrame,
    conviction: pd.DataFrame,
    vol_cache: dict[str, pd.Series],
    returns_panel: pd.DataFrame,
    funding_panel: pd.DataFrame,
    regime_weights: pd.DataFrame,
    symbols: list[str],
    nav: float = NAV,
    vol_target: float = PRODUCTION_VOL_TARGET,
    cost_bps_override: dict[str, float] | None = None,
    dd_full_exit: float = -0.35,
    dd_exponent: float = 1.5,
    dd_floor: float = 0.10,
    use_dd_scaling: bool = True,
) -> tuple[pd.Series, list[float]]:
    """Parameterised production backtest.

    Identical to the CLI pipeline but fully parameterised so each sensitivity
    sweep can override exactly one dimension.

    Parameters
    ----------
    cost_bps_override:
        If provided, replaces DEFAULT_COST_BPS entirely (e.g. for flat-cost
        breakeven sweep).  Pass ``None`` to use production tiered costs.
    """
    effective_cost = cost_bps_override if cost_bps_override is not None else DEFAULT_COST_BPS

    dates       = net_forecast.index[BURN_IN:]
    rebal_dates = dates[::REBALANCE_FREQ]

    rm = RiskManager(
        nav,
        dd_full_exit=dd_full_exit,
        dd_exponent=dd_exponent,
        dd_floor=dd_floor,
    )
    current_nav  = nav
    equity       = [nav]
    prev_weights = None
    weekly_rets: list[float] = []

    for i, dt in enumerate(rebal_dates[:-1]):
        next_dt = rebal_dates[i + 1]

        if dt not in net_forecast.index:
            weekly_rets.append(0.0)
            equity.append(current_nav)
            continue

        forecasts_t  = net_forecast.loc[dt]
        conviction_t = (
            conviction.loc[dt] if dt in conviction.index
            else pd.Series(0.5, index=symbols)
        )

        vol_t = pd.Series({
            sym: (
                float(vol_cache[sym].reindex([dt]).iloc[0])
                if dt in vol_cache[sym].index else 0.5
            )
            for sym in symbols
        })
        exposure = float(
            regime_weights.loc[dt, "exposure_scalar"]
            if dt in regime_weights.index else 0.7
        )

        # Rolling 30-bar avg pairwise correlation
        dt_idx = returns_panel.index.searchsorted(dt)
        if dt_idx >= 30:
            tail = (
                returns_panel.iloc[dt_idx - 30: dt_idx]
                .dropna(axis=1, how="all").dropna()
            )
            if tail.shape[1] >= 2:
                cm = tail.corr().values.copy()
                np.fill_diagonal(cm, 0)
                nn = cm.shape[0]
                avg_corr = float(cm.sum() / (nn * (nn - 1)) if nn > 1 else 0.5)
            else:
                avg_corr = 0.5
        else:
            avg_corr = 0.5

        weights = compute_target_weights(
            forecasts_t, conviction_t, vol_t,
            nav=current_nav,
            vol_target=vol_target,
            exposure_scalar=exposure,
            avg_correlation=avg_corr,
        )
        weights = apply_granularity_filter(weights, current_nav)
        if use_dd_scaling:
            weights = rm.apply(weights, current_nav)

        # Forward returns
        period_mask = (returns_panel.index > dt) & (returns_panel.index <= next_dt)
        period_rets = returns_panel.loc[period_mask]
        if period_rets.empty:
            weekly_rets.append(0.0)
            equity.append(current_nav)
            continue

        period_total = period_rets.sum()
        port_ret = float(sum(
            weights.get(sym, 0) * period_total.get(sym, 0) for sym in symbols
        ))
        txn_cost    = compute_tiered_cost(weights, prev_weights, effective_cost)
        fund_idx    = funding_panel.index.searchsorted(dt, side="right") - 1
        fund_rates  = (
            funding_panel.iloc[fund_idx] if fund_idx >= 0
            else pd.Series(0.0, index=symbols)
        )
        funding_pnl = compute_funding_carry(weights, fund_rates)

        current_nav = current_nav * (1 + port_ret - txn_cost + funding_pnl)
        weekly_rets.append(port_ret - txn_cost + funding_pnl)
        equity.append(current_nav)
        prev_weights = weights.copy()

    weekly_returns = pd.Series(
        weekly_rets, index=rebal_dates[: len(weekly_rets)], name="portfolio_return"
    )
    return weekly_returns, equity


# ============================================================
# TFS / CTS COMPONENT CACHING (for gate sensitivity)
# ============================================================

def precompute_tfs_components(fs: FeatureStore) -> dict:
    """Compute all TFS signal primitives for every eligible symbol.

    Returns
    -------
    dict : {sym -> {"blend", "n_active", "vd", "rs"} | None}
        ``None`` for symbols not in _TFS_SYMBOLS.
    """
    dxy       = fs.dxy()
    vol_panel = pd.DataFrame({sym: fs.parkinson_vol(sym, window=21) for sym in fs._symbols})
    vol_disp  = vol_panel.std(axis=1) / (vol_panel.mean(axis=1) + 1e-8)
    vd_scale  = (1.0 + 0.5 * z_score_normalize(vol_disp, window=63)).clip(0.5, 1.5)

    cache: dict = {}
    for sym in fs._symbols:
        close = fs.close(sym)
        if sym not in _TFS_SYMBOLS:
            cache[sym] = None
            continue

        log_ret     = fs.log_returns(sym, horizon=1)
        funding_ann = fs.funding_rate(sym) * 3 * 365

        s1 = _tfs_tsmom(log_ret)
        s2 = _tfs_funding_decline(funding_ann)
        s3 = _tfs_price_vs_ma(close)
        s4 = _tfs_dxy_momentum(dxy, close)

        active   = pd.DataFrame({"s1": s1, "s2": s2, "s3": s3, "s4": s4})
        n_active = (active < TFS_ACTIVE_THRESHOLD).sum(axis=1)

        blend = (
            0.35 * s1
            + 0.25 * s2
            + 0.25 * s3
            + 0.15 * s4.reindex(s1.index).fillna(0)
        ).clip(-1, 0)

        vd = vd_scale.reindex(blend.index).fillna(1.0)
        autocorr = log_ret.rolling(20, min_periods=10).apply(
            lambda x: x.autocorr(lag=1) if len(x) >= 10 else 0.0, raw=False
        ).fillna(0)
        rs = (1.0 - 0.5 * autocorr).clip(0.5, 1.5).reindex(blend.index).fillna(1.0)

        cache[sym] = {"blend": blend, "n_active": n_active, "vd": vd, "rs": rs}

    return cache


def apply_tfs_gate(tfs_cache: dict, gate_map: dict, symbols: list[str]) -> pd.DataFrame:
    """Apply *gate_map* {n_active -> scale} to pre-computed TFS primitives."""
    scores: dict = {}
    for sym in symbols:
        comp = tfs_cache.get(sym)
        if comp is None:
            # ineligible — return NaN column with shape matching an eligible asset
            ref = next(v["blend"] for v in tfs_cache.values() if v is not None)
            scores[sym] = pd.Series(np.nan, index=ref.index)
            continue
        scale        = comp["n_active"].map(gate_map).fillna(0.0)
        scores[sym]  = (comp["blend"] * scale * comp["vd"] * comp["rs"]).clip(-1, 0)
    return pd.DataFrame(scores)


def precompute_cts_components(fs: FeatureStore) -> dict:
    """Compute all CTS signal primitives for every eligible symbol.

    Returns
    -------
    dict : {sym -> {"blend", "n_active", "n_available", "regime_s"} | None}
    """
    rec_prob = fs.recession_prob()
    cache: dict = {}

    for sym in fs._symbols:
        close = fs.close(sym)
        if sym not in _CTS_SYMBOLS:
            cache[sym] = None
            continue

        funding_ann = fs.funding_rate(sym) * 3 * 365
        oi          = fs.open_interest(sym)
        log_ret     = fs.log_returns(sym, horizon=1)

        c1 = (
            _cts_cycle_top(fs.mvrv_fd(sym))
            if sym in _MVRV_SYMBOLS
            else pd.Series(np.nan, index=close.index)
        )
        c2 = _cts_sustained_funding(funding_ann)
        c3 = _cts_oi_exhaustion(oi, close)
        c4 = _cts_recession_momentum(rec_prob, close)

        comps_df = pd.DataFrame({"c1": c1, "c2": c2, "c3": c3, "c4": c4})
        n_active  = (comps_df.abs() > ACTIVATION_THRESHOLD).sum(axis=1)

        c1r = c1.reindex(close.index).fillna(0).clip(upper=0)
        c2r = c2.reindex(close.index).fillna(0).clip(upper=0)
        c3r = c3.reindex(close.index).fillna(0).clip(upper=0)
        c4r = c4.reindex(close.index).fillna(0).clip(upper=0)
        blend = pd.concat([c1r, c2r, c3r, c4r], axis=1).min(axis=1).clip(-1, 0)

        autocorr   = log_ret.rolling(20, min_periods=10).apply(
            lambda x: x.autocorr(lag=1) if len(x) >= 10 else 0.0, raw=False
        ).fillna(0)
        regime_s   = (1.0 - 0.5 * autocorr).clip(0.5, 1.5).reindex(close.index).fillna(1.0)
        n_available = 4 if sym in _MVRV_SYMBOLS else 3

        cache[sym] = {
            "blend":       blend,
            "n_active":    n_active,
            "n_available": n_available,
            "regime_s":    regime_s,
        }

    return cache


def apply_cts_gate(
    cts_cache: dict,
    full_thr_offset: int,
    partial_thr_offset: int,
    partial_scale: float,
    symbols: list[str],
) -> pd.DataFrame:
    """Apply CTS activation gate to pre-computed primitives.

    Gate logic (mirrors production CTSBook.compute):
        full_threshold    = n_available - full_thr_offset
        partial_threshold = max(n_available - partial_thr_offset, 0)

    Production values: full_thr_offset=2, partial_thr_offset=3, partial_scale=0.30
    Strict values:     full_thr_offset=1, partial_thr_offset=2, partial_scale=0.30
    Relaxed values:    full_thr_offset=3, partial_thr_offset=4, partial_scale=0.30
    """
    scores: dict = {}
    ref_index = None

    for sym in symbols:
        comp = cts_cache.get(sym)
        if comp is None:
            if ref_index is None:
                ref_index = next(v["blend"].index for v in cts_cache.values() if v is not None)
            scores[sym] = pd.Series(np.nan, index=ref_index)
            continue

        ft  = max(comp["n_available"] - full_thr_offset, 1)
        pt  = max(comp["n_available"] - partial_thr_offset, 0)
        ps  = partial_scale

        scale = comp["n_active"].apply(
            lambda n, _ft=ft, _pt=pt, _ps=ps: (
                1.0 if n >= _ft
                else (_ps if (n >= _pt and _pt > 0) else 0.0)
            )
        )
        scores[sym] = (comp["blend"] * scale * comp["regime_s"]).clip(-1, 0)
        if ref_index is None:
            ref_index = comp["blend"].index

    return pd.DataFrame(scores)


# ============================================================
# SECTION 1: CUSUM SENSITIVITY
# ============================================================

def run_cusum_sensitivity(
    fs, book_scores_base, regime_weights_base,
    vol_cache, returns_panel, funding_panel, symbols, btc_returns,
) -> list[dict]:
    """k from 1.0 to 4.0 in 0.25 steps using adaptive_cusum_filter."""
    print("\n[1] CUSUM sensitivity  (k = 1.0 → 4.0, step 0.25)")
    records: list[dict] = []
    k_values = np.arange(1.0, 4.25, 0.25)
    total_years = len(btc_returns) / 365.0

    for k in k_values:
        k = round(float(k), 2)
        events = adaptive_cusum_filter(btc_returns, k=k)
        n_events_yr = len(events) / max(total_years, 0.1)

        nf   = compute_net_forecast(book_scores_base, regime_weights_base, cusum_events=events)
        conv = compute_conviction(nf, regime_weights_base, fs)
        rets, _ = run_production_backtest(
            nf, conv, vol_cache, returns_panel, funding_panel,
            regime_weights_base, symbols,
        )
        m = compute_metrics(rets)
        m.update({"k": k, "n_events_yr": round(n_events_yr, 1), "is_production": False})
        records.append(m)
        print(f"   k={k:.2f}  events/yr={n_events_yr:5.1f}  Sharpe={m['sharpe']:+.3f}  "
              f"CAGR={m['cagr']:+.1%}  MaxDD={m['max_dd']:.1%}")

    # Production baseline (symmetric fixed threshold)
    ev_prod = symmetric_cusum_filter(btc_returns, threshold=0.05)
    nf_prod = compute_net_forecast(book_scores_base, regime_weights_base, cusum_events=ev_prod)
    cv_prod = compute_conviction(nf_prod, regime_weights_base, fs)
    r_prod, _ = run_production_backtest(
        nf_prod, cv_prod, vol_cache, returns_panel, funding_panel,
        regime_weights_base, symbols,
    )
    m_prod = compute_metrics(r_prod)
    m_prod.update({
        "k": 2.0,   # approximate adaptive equivalent
        "n_events_yr": round(len(ev_prod) / max(total_years, 0.1), 1),
        "is_production": True,
        "label": "Production\n(sym. 0.05)",
    })
    records.append(m_prod)
    print(f"   PRODUCTION (sym-0.05)  events/yr={m_prod['n_events_yr']:.1f}  "
          f"Sharpe={m_prod['sharpe']:+.3f}")

    return records


# ============================================================
# SECTION 2: VOL TARGET SENSITIVITY
# ============================================================

def run_vol_target_sensitivity(
    net_forecast_base, conviction_base,
    vol_cache, returns_panel, funding_panel, regime_weights_base, symbols,
) -> list[dict]:
    """Sweep annualised vol target from 5% to 30%."""
    print("\n[2] Vol target sensitivity  (5% → 30%, step 2.5%)")
    records: list[dict] = []
    vt_values = np.arange(0.05, 0.325, 0.025)

    for vt in vt_values:
        vt = round(float(vt), 3)
        rets, _ = run_production_backtest(
            net_forecast_base, conviction_base, vol_cache,
            returns_panel, funding_panel, regime_weights_base, symbols,
            vol_target=vt,
        )
        m = compute_metrics(rets)
        m.update({"vol_target": vt, "is_production": abs(vt - 0.15) < 1e-6})
        records.append(m)
        print(f"   vol_target={vt:.3f}  Sharpe={m['sharpe']:+.3f}  "
              f"CAGR={m['cagr']:+.1%}  MaxDD={m['max_dd']:.1%}  "
              f"Calmar={m['calmar']:.3f}" if not np.isnan(m['calmar']) else
              f"   vol_target={vt:.3f}  Sharpe={m['sharpe']:+.3f}  "
              f"CAGR={m['cagr']:+.1%}  MaxDD={m['max_dd']:.1%}  Calmar=nan")

    return records


# ============================================================
# SECTION 3: REGIME WEIGHT PERTURBATION
# ============================================================

def perturb_regime_weights(
    regime_weights_base: pd.DataFrame,
    noise_level: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Add Gaussian noise ± noise_level × weight to book weight columns.

    After perturbation the book-weight columns (tfl, tfs, ctl, cts) are
    renormalised to sum to 1.0.  The exposure_scalar column is perturbed
    and clipped to (0.10, 1.00).
    """
    perturbed = regime_weights_base.copy()
    book_cols = ["tfl", "tfs", "ctl", "cts"]

    for col in book_cols:
        base_vals = perturbed[col].values.copy()
        noise     = rng.normal(0, noise_level * np.abs(base_vals))
        perturbed[col] = np.clip(base_vals + noise, 0.0, None)

    # Renormalise book weights row-wise
    row_sums = perturbed[book_cols].sum(axis=1).clip(lower=1e-6)
    for col in book_cols:
        perturbed[col] = perturbed[col] / row_sums

    # Perturb exposure scalar
    base_exp  = regime_weights_base["exposure_scalar"].values.copy()
    exp_noise = rng.normal(0, noise_level * base_exp)
    perturbed["exposure_scalar"] = np.clip(base_exp + exp_noise, 0.10, 1.00)

    return perturbed


def run_regime_perturbation(
    fs,
    book_scores_base, cusum_events_base,
    vol_cache, returns_panel, funding_panel,
    regime_weights_base, symbols,
    n_samples: int = REGIME_PERTURB_N_SAMPLES,
    noise_levels: list[float] = REGIME_PERTURB_LEVELS,
) -> dict[float, list[float]]:
    """For each noise level, run n_samples perturbed regime-weight backtests.

    Returns
    -------
    dict : {noise_level -> [sharpe_1, ..., sharpe_n]}
    """
    print(f"\n[3] Regime weight perturbation  "
          f"({n_samples} draws × {len(noise_levels)} levels)")
    results: dict[float, list[float]] = {}
    base_seed = 42

    for lvl in noise_levels:
        sharpes: list[float] = []
        rng = np.random.default_rng(base_seed)
        print(f"   noise={lvl:.0%}  ...", end="", flush=True)
        t0 = time.time()

        for _ in range(n_samples):
            pw = perturb_regime_weights(regime_weights_base, lvl, rng)

            nf   = compute_net_forecast(book_scores_base, pw, cusum_events=cusum_events_base)
            conv = compute_conviction(nf, pw, fs)
            rets, _ = run_production_backtest(
                nf, conv, vol_cache, returns_panel, funding_panel, pw, symbols,
            )
            m = compute_metrics(rets)
            sharpes.append(m["sharpe"])

        results[lvl] = sharpes
        print(f"  median Sharpe={np.nanmedian(sharpes):+.3f}  "
              f"p10={np.nanpercentile(sharpes, 10):+.3f}  "
              f"p90={np.nanpercentile(sharpes, 90):+.3f}  "
              f"({time.time()-t0:.0f}s)")

    return results


# ============================================================
# SECTION 4: GATE THRESHOLD SENSITIVITY
# ============================================================

def run_gate_sensitivity(
    fs,
    tfs_cache, cts_cache,
    book_scores_base, cusum_events_base,
    vol_cache, returns_panel, funding_panel,
    regime_weights_base, symbols,
) -> dict:
    """
    TFS gate: strict (4/4) / production (4/4 + 3/4 half) / relaxed (3+) / very-relaxed (2+)
    CTS gate: strict (3/4) / production (2/4) / relaxed (1/4)

    Tests each independently (hold the other book at production baseline).
    """
    print("\n[4] Gate threshold sensitivity")

    # ---- TFS gate configs ----
    tfs_configs = {
        "Strict\n(4/4 only)": {4: 1.0, 3: 0.0, 2: 0.0, 1: 0.0, 0: 0.0},
        "Production\n(4+3/4)":   {4: 1.0, 3: 0.5, 2: 0.0, 1: 0.0, 0: 0.0},  # baseline
        "Relaxed\n(3+/4)":   {4: 1.0, 3: 1.0, 2: 0.5, 1: 0.0, 0: 0.0},
        "Very Relaxed\n(2+/4)":  {4: 1.0, 3: 1.0, 2: 1.0, 1: 0.5, 0: 0.0},
    }
    tfs_results: dict[str, dict] = {}
    print("   TFS gate:")

    for label, gate_map in tfs_configs.items():
        tfs_scores = apply_tfs_gate(tfs_cache, gate_map, symbols)
        bs = dict(book_scores_base)
        bs["tfs"] = tfs_scores

        nf   = compute_net_forecast(bs, regime_weights_base, cusum_events=cusum_events_base)
        conv = compute_conviction(nf, regime_weights_base, fs)
        rets, _ = run_production_backtest(
            nf, conv, vol_cache, returns_panel, funding_panel,
            regime_weights_base, symbols,
        )
        m = compute_metrics(rets)
        tfs_results[label] = m
        tag = " [PROD]" if "Production" in label else ""
        print(f"   {label.replace(chr(10), ' '):<22}{tag}  "
              f"Sharpe={m['sharpe']:+.3f}  CAGR={m['cagr']:+.1%}  MaxDD={m['max_dd']:.1%}")

    # ---- CTS gate configs ----
    # Production: full_thr_offset=2, partial_thr_offset=3, partial_scale=0.30
    # (BTC/ETH: n_avail=4, so full=2, partial=1)
    # (alts: n_avail=3, so full=1, partial=0)
    cts_configs = {
        "Strict\n(3/4 BTC/ETH)":       {"full_thr_offset": 1, "partial_thr_offset": 2, "partial_scale": 0.30},
        "Production\n(2/4 BTC/ETH)":   {"full_thr_offset": 2, "partial_thr_offset": 3, "partial_scale": 0.30},  # baseline
        "Relaxed\n(1/4 BTC/ETH)":      {"full_thr_offset": 3, "partial_thr_offset": 4, "partial_scale": 0.30},
    }
    cts_results: dict[str, dict] = {}
    print("   CTS gate:")

    for label, cfg in cts_configs.items():
        cts_scores = apply_cts_gate(
            cts_cache, cfg["full_thr_offset"],
            cfg["partial_thr_offset"], cfg["partial_scale"], symbols
        )
        bs = dict(book_scores_base)
        bs["cts"] = cts_scores

        nf   = compute_net_forecast(bs, regime_weights_base, cusum_events=cusum_events_base)
        conv = compute_conviction(nf, regime_weights_base, fs)
        rets, _ = run_production_backtest(
            nf, conv, vol_cache, returns_panel, funding_panel,
            regime_weights_base, symbols,
        )
        m = compute_metrics(rets)
        cts_results[label] = m
        tag = " [PROD]" if "Production" in label else ""
        print(f"   {label.replace(chr(10), ' '):<28}{tag}  "
              f"Sharpe={m['sharpe']:+.3f}  CAGR={m['cagr']:+.1%}  MaxDD={m['max_dd']:.1%}")

    return {"tfs": tfs_results, "cts": cts_results}


# ============================================================
# SECTION 5: DRAWDOWN SCALER SENSITIVITY
# ============================================================

def run_drawdown_sensitivity(
    net_forecast_base, conviction_base,
    vol_cache, returns_panel, funding_panel, regime_weights_base, symbols,
) -> dict[str, dict]:
    """Compare: no scaling / linear old / convex production / tight convex."""
    print("\n[5] Drawdown scaler comparison")
    configs = {
        "No scaling":           {"use_dd_scaling": False,  "dd_full_exit": -0.35, "dd_exponent": 1.0, "dd_floor": 0.0},
        "Linear −30% (old)":    {"use_dd_scaling": True,   "dd_full_exit": -0.30, "dd_exponent": 1.0, "dd_floor": 0.0},
        "Convex production\n(−35%, exp=1.5)": {
                                 "use_dd_scaling": True,   "dd_full_exit": -0.35, "dd_exponent": 1.5, "dd_floor": 0.10},
        "Tight convex\n(−20%, exp=2.0)": {
                                 "use_dd_scaling": True,   "dd_full_exit": -0.20, "dd_exponent": 2.0, "dd_floor": 0.05},
    }
    results: dict[str, dict] = {}
    for label, cfg in configs.items():
        rets, _ = run_production_backtest(
            net_forecast_base, conviction_base, vol_cache,
            returns_panel, funding_panel, regime_weights_base, symbols,
            **cfg,
        )
        m = compute_metrics(rets)
        results[label] = m
        tag = " [PROD]" if "production" in label.lower() else ""
        print(f"   {label.replace(chr(10), ' '):<28}{tag}  "
              f"Sharpe={m['sharpe']:+.3f}  CAGR={m['cagr']:+.1%}  "
              f"MaxDD={m['max_dd']:.1%}  Calmar={m['calmar']:.3f}"
              if not np.isnan(m['calmar'])
              else f"   {label.replace(chr(10), ' '):<28}  "
                   f"Sharpe={m['sharpe']:+.3f}  CAGR={m['cagr']:+.1%}  "
                   f"MaxDD={m['max_dd']:.1%}  Calmar=nan")
    return results


# ============================================================
# SECTION 6: TRANSACTION COST BREAKEVEN
# ============================================================

def run_cost_breakeven(
    net_forecast_base, conviction_base,
    vol_cache, returns_panel, funding_panel, regime_weights_base, symbols,
    max_bps: int = 155,
    step_bps: int = 5,
) -> list[dict]:
    """Sweep flat round-trip cost from 0 to max_bps bps."""
    print(f"\n[6] Transaction cost breakeven  (0 → {max_bps} bps, step {step_bps} bps)")
    records: list[dict] = []
    bps_values = range(0, max_bps, step_bps)

    for bps_int in bps_values:
        flat = bps_int / 10_000.0
        cost_override = {sym: flat for sym in symbols}
        rets, _ = run_production_backtest(
            net_forecast_base, conviction_base, vol_cache,
            returns_panel, funding_panel, regime_weights_base, symbols,
            cost_bps_override=cost_override,
        )
        m = compute_metrics(rets)
        # Mark approximate production cost (weighted avg BTC 10bps, LINK 40bps)
        prod_equiv_bps = sum(DEFAULT_COST_BPS.values()) / len(DEFAULT_COST_BPS) * 10_000
        m.update({
            "bps":             bps_int,
            "flat_cost":       flat,
            "is_production":   abs(bps_int - round(prod_equiv_bps)) <= step_bps,
        })
        records.append(m)
        print(f"   {bps_int:3d} bps → Sharpe={m['sharpe']:+.3f}  CAGR={m['cagr']:+.1%}")

    # Find breakeven
    sharpes = [r["sharpe"] for r in records]
    bps_list = [r["bps"]   for r in records]
    breakeven_bps = None
    for i in range(len(sharpes) - 1):
        if not (np.isnan(sharpes[i]) or np.isnan(sharpes[i+1])):
            if sharpes[i] > 0 and sharpes[i + 1] <= 0:
                # Linear interpolation
                frac = sharpes[i] / (sharpes[i] - sharpes[i + 1])
                breakeven_bps = bps_list[i] + frac * (bps_list[i+1] - bps_list[i])
                break

    if breakeven_bps:
        print(f"   ★ Sharpe = 0 at ~{breakeven_bps:.0f} bps round-trip  "
              f"({breakeven_bps / prod_equiv_bps:.1f}× production cost)")

    return records


# ============================================================
# CHART GENERATORS
# ============================================================

def _save(fig, name: str) -> None:
    path = OUTPUT_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"   Saved → {path}")


def plot_cusum_sensitivity(records: list[dict], baseline_sharpe: float) -> None:
    """Line chart: Sharpe vs k (and secondary axis: events/year)."""
    print("\n   Plotting CUSUM sensitivity...")
    adaptive = [r for r in records if not r.get("is_production", False)]
    prod_rec = next((r for r in records if r.get("is_production", False)), None)

    ks     = [r["k"] for r in adaptive]
    sharps = [r["sharpe"] for r in adaptive]
    events = [r["n_events_yr"] for r in adaptive]

    fig, ax1 = plt.subplots(figsize=(11, 6))
    ax2 = ax1.twinx()

    ax1.plot(ks, sharps, "o-", color=PRISM_BLUE, lw=2.5, ms=6, label="Sharpe (ann.)")
    ax1.axhline(0, color="black", lw=1, ls="--", alpha=0.4, label="Sharpe = 0")
    ax1.axhline(baseline_sharpe, color=PRISM_GRAY, lw=1.5, ls=":", label=f"Baseline Sharpe ({baseline_sharpe:.2f})")

    ax2.bar(ks, events, width=0.2, alpha=0.25, color=PRISM_ORANGE, label="Events/year (right)")
    ax2.set_ylabel("CUSUM Events / Year", color=PRISM_ORANGE, fontsize=12)
    ax2.tick_params(axis="y", labelcolor=PRISM_ORANGE)

    if prod_rec:
        ax1.axvline(prod_rec["k"], color=PROD_COLOR, ls="--", lw=1.5,
                    label=f"Production approx. (k≈{prod_rec['k']:.1f}, sym-0.05)")
        ax1.scatter([prod_rec["k"]], [prod_rec["sharpe"]], s=150,
                    color=PROD_COLOR, zorder=5, marker="*")

    ax1.set_xlabel("Adaptive CUSUM k  (higher k = fewer events, higher threshold)", fontsize=12)
    ax1.set_ylabel("Annualised Sharpe Ratio", fontsize=12)
    ax1.set_title("CUSUM Threshold Sensitivity\nAdaptive filter: threshold = k × σ_EWM(63d)",
                  fontsize=14, fontweight="bold")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=9)

    fig.text(0.5, -0.02,
             "Production uses symmetric CUSUM (fixed threshold=0.05). "
             "Adaptive k≈2.0 is approximately equivalent at typical BTC vol (σ≈2.5%).",
             ha="center", fontsize=9, color=PRISM_GRAY)
    _save(fig, "cusum_sensitivity.png")


def plot_vol_target_sensitivity(records: list[dict]) -> None:
    """4-panel: Sharpe / CAGR / MaxDD / Calmar vs vol target."""
    print("   Plotting vol target sensitivity...")
    df = pd.DataFrame(records).sort_values("vol_target")
    prod_row = df[df["is_production"]].iloc[0] if df["is_production"].any() else None

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    metrics_cfg = [
        ("sharpe", "Sharpe Ratio (ann.)",  PRISM_BLUE,   axes[0, 0]),
        ("cagr",   "CAGR",                 PRISM_GREEN,  axes[0, 1]),
        ("max_dd", "Max Drawdown",          PRISM_RED,    axes[1, 0]),
        ("calmar", "Calmar Ratio",          PRISM_ORANGE, axes[1, 1]),
    ]
    vt_pct = df["vol_target"] * 100

    for col, ylabel, color, ax in metrics_cfg:
        vals = df[col].values
        ax.plot(vt_pct, vals, "o-", color=color, lw=2.5, ms=5)
        if prod_row is not None:
            ax.axvline(prod_row["vol_target"] * 100, color=PRISM_GRAY,
                       ls="--", lw=1.5, label=f"Production ({prod_row['vol_target']*100:.0f}%)")
            ax.scatter([prod_row["vol_target"] * 100], [prod_row[col]],
                       s=150, color=PROD_COLOR, zorder=5, marker="*")
        if col == "cagr":
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
        elif col == "max_dd":
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
            ax.axhline(0, color="black", lw=0.8, ls="--", alpha=0.4)
        elif col == "sharpe":
            ax.axhline(0, color="black", lw=0.8, ls="--", alpha=0.4)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.4)

    for ax in axes[1]:
        ax.set_xlabel("Annualised Vol Target (%)", fontsize=11)

    fig.suptitle("Portfolio Vol Target Sensitivity\n"
                 "All other parameters held at production values",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "vol_target_sensitivity.png")


def plot_regime_perturbation(
    results_by_level: dict[float, list[float]],
    baseline_sharpe: float,
) -> None:
    """Violin + strip plot: Sharpe distribution by noise level."""
    print("   Plotting regime weight perturbation...")
    rows = []
    for lvl, sharpes in sorted(results_by_level.items()):
        for s in sharpes:
            rows.append({"noise_level": f"±{lvl:.0%}", "sharpe": s})
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(11, 7))

    palette = {
        f"±{lvl:.0%}": c
        for lvl, c in zip(sorted(results_by_level.keys()),
                          [PRISM_GREEN, PRISM_BLUE, PRISM_ORANGE, PRISM_RED])
    }
    sns.violinplot(data=df, x="noise_level", y="sharpe",
                   palette=palette, inner="box", ax=ax, width=0.7, cut=0)
    sns.stripplot(data=df, x="noise_level", y="sharpe",
                  color="black", alpha=0.25, size=3, jitter=True, ax=ax)

    ax.axhline(baseline_sharpe, color=PROD_COLOR, lw=2.5, ls="--",
               label=f"Production baseline Sharpe ({baseline_sharpe:.2f})")
    ax.axhline(0, color="black", lw=1.2, ls=":", alpha=0.5, label="Sharpe = 0")

    # Annotate % below zero
    for i, (lvl, sharpes) in enumerate(sorted(results_by_level.items())):
        pct_neg = 100 * sum(s < 0 for s in sharpes if not np.isnan(s)) / max(len(sharpes), 1)
        if pct_neg > 0:
            ax.text(i, ax.get_ylim()[0] * 0.85,
                    f"{pct_neg:.0f}% < 0", ha="center", va="bottom",
                    color=PRISM_RED, fontsize=9, fontweight="bold")

    ax.set_xlabel("Regime Template Weight Noise Level (Gaussian, ±σ × weight)", fontsize=12)
    ax.set_ylabel("Annualised Sharpe Ratio", fontsize=12)
    ax.set_title(
        "Regime Weight Perturbation Robustness Test\n"
        f"n={REGIME_PERTURB_N_SAMPLES} random draws per noise level  |  "
        "Book weights renormalised to sum=1.0 after perturbation",
        fontsize=13, fontweight="bold",
    )
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.4)
    _save(fig, "regime_weight_perturbation.png")


def plot_gate_threshold_sensitivity(gate_results: dict) -> None:
    """2-row grouped bar chart: TFS gate (top) and CTS gate (bottom)."""
    print("   Plotting gate threshold sensitivity...")
    fig, (ax_tfs, ax_cts) = plt.subplots(2, 1, figsize=(13, 11))

    def _grouped_bars(ax, results: dict, title: str, prod_label_substr: str) -> None:
        labels  = list(results.keys())
        n       = len(labels)
        metrics = ["sharpe", "calmar"]  # primary dual-metric view
        colors  = [PRISM_BLUE, PRISM_ORANGE]

        x   = np.arange(n)
        w   = 0.35

        for j, (metric, color) in enumerate(zip(metrics, colors)):
            vals = [results[lbl].get(metric, np.nan) for lbl in labels]
            bars = ax.bar(x + j * w - w / 2, vals, w, label=metric.capitalize(),
                          color=color, alpha=0.85, edgecolor="white", linewidth=0.5)
            for bar, val in zip(bars, vals):
                if not np.isnan(val):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.02,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=8.5,
                    )

        # Highlight production bar
        prod_idx = next(
            (i for i, lbl in enumerate(labels) if prod_label_substr in lbl), None
        )
        if prod_idx is not None:
            ax.axvspan(prod_idx - 0.5, prod_idx + 0.5, alpha=0.08,
                       color=PROD_COLOR, label="Production config")

        ax.axhline(0, color="black", lw=0.8, ls="--", alpha=0.3)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_ylabel("Metric Value", fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(True, axis="y", alpha=0.35)

    _grouped_bars(ax_tfs, gate_results["tfs"],
                  "TFS Multi-Confirm Gate Sensitivity  (CTS held at production baseline)",
                  "Production")
    _grouped_bars(ax_cts, gate_results["cts"],
                  "CTS Activation Gate Sensitivity  (TFS held at production baseline)",
                  "Production")

    fig.suptitle(
        "Book Activation Gate Threshold Sensitivity\n"
        "Sharpe and Calmar ratio across gate configurations",
        fontsize=14, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    _save(fig, "gate_threshold_sensitivity.png")


def plot_drawdown_scaler(dd_results: dict[str, dict]) -> None:
    """Horizontal bar chart for 4 DD scaling modes across Sharpe/CAGR/MaxDD/Calmar."""
    print("   Plotting drawdown scaler comparison...")
    labels  = list(dd_results.keys())
    metrics = ["sharpe", "cagr", "max_dd", "calmar"]
    colors  = [PRISM_BLUE, PRISM_GREEN, PRISM_RED, PRISM_ORANGE]

    fig, axes = plt.subplots(1, 4, figsize=(16, 5))

    for ax, metric, color in zip(axes, metrics, colors):
        vals = [dd_results[lbl].get(metric, np.nan) for lbl in labels]
        y    = np.arange(len(labels))
        bars = ax.barh(y, vals, color=color, alpha=0.85, edgecolor="white")
        ax.axvline(0, color="black", lw=0.8, ls="--", alpha=0.4)

        for bar, val in zip(bars, vals):
            if not np.isnan(val):
                ax.text(val + (0.01 if val >= 0 else -0.01),
                        bar.get_y() + bar.get_height() / 2,
                        f"{val:.3f}" if abs(val) < 10 else f"{val:.1f}",
                        ha="left" if val >= 0 else "right",
                        va="center", fontsize=8.5)

        # Highlight production
        prod_idx = next(
            (i for i, lbl in enumerate(labels) if "production" in lbl.lower()), None
        )
        if prod_idx is not None:
            bars[prod_idx].set_edgecolor(PROD_COLOR)
            bars[prod_idx].set_linewidth(2.5)

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_title(metric.replace("_", " ").capitalize(), fontsize=11, fontweight="bold")
        ax.grid(True, axis="x", alpha=0.3)

    fig.suptitle(
        "Drawdown Scaler Comparison\n"
        "No scaling / Linear −30% / Convex production / Tight convex",
        fontsize=13, fontweight="bold", y=1.03,
    )
    fig.tight_layout()
    _save(fig, "drawdown_scaler_comparison.png")


def plot_cost_breakeven(records: list[dict]) -> None:
    """Line chart: Sharpe vs round-trip cost with breakeven annotation."""
    print("   Plotting cost breakeven...")
    df = pd.DataFrame(records).sort_values("bps")

    # Avg production cost across asset universe
    prod_avg_bps = sum(DEFAULT_COST_BPS.values()) / len(DEFAULT_COST_BPS) * 10_000

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(df["bps"], df["sharpe"], "o-", color=PRISM_BLUE, lw=2.5, ms=5, label="Sharpe (ann.)")
    ax.fill_between(df["bps"], df["sharpe"], 0,
                    where=(df["sharpe"] >= 0), alpha=0.1, color=PRISM_GREEN,
                    label="Sharpe > 0 (profitable)")
    ax.fill_between(df["bps"], df["sharpe"], 0,
                    where=(df["sharpe"] < 0), alpha=0.1, color=PRISM_RED,
                    label="Sharpe < 0 (unprofitable)")
    ax.axhline(0, color="black", lw=1.5, ls="--", label="Sharpe = 0")

    # Annotate production cost level
    prod_sharpe = np.interp(prod_avg_bps, df["bps"], df["sharpe"])
    ax.axvline(prod_avg_bps, color=PROD_COLOR, lw=1.5, ls="--",
               label=f"Production avg cost ({prod_avg_bps:.0f} bps flat-equiv.)")
    ax.scatter([prod_avg_bps], [prod_sharpe], s=180, color=PROD_COLOR, zorder=6, marker="*")

    # Breakeven annotation
    sharpes = df["sharpe"].values
    bps_arr = df["bps"].values
    for i in range(len(sharpes) - 1):
        if not (np.isnan(sharpes[i]) or np.isnan(sharpes[i + 1])):
            if sharpes[i] > 0 >= sharpes[i + 1]:
                frac = sharpes[i] / (sharpes[i] - sharpes[i + 1])
                be   = bps_arr[i] + frac * (bps_arr[i + 1] - bps_arr[i])
                ax.axvline(be, color=PRISM_RED, lw=2, ls="-.",
                           label=f"Breakeven ≈ {be:.0f} bps ({be/prod_avg_bps:.1f}× prod cost)")
                ax.text(be + 1, ax.get_ylim()[1] * 0.9,
                        f"≈{be:.0f} bps\n({be/prod_avg_bps:.1f}× cost)",
                        color=PRISM_RED, fontsize=10, fontweight="bold")
                break

    ax.set_xlabel("Flat Round-Trip Transaction Cost (bps)", fontsize=12)
    ax.set_ylabel("Annualised Sharpe Ratio", fontsize=12)
    ax.set_title(
        "Transaction Cost Breakeven Analysis\n"
        "How many × production cost can the strategy absorb before turning unprofitable?",
        fontsize=14, fontweight="bold",
    )
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.35)
    _save(fig, "cost_breakeven.png")


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    print("=" * 72)
    print("  PRISM  PARAMETER SENSITIVITY & STRESS TEST SUITE")
    print("  Objective: BREAK the strategy — find where it fails.")
    print("=" * 72)

    # -------------------------------------------------------------------
    # PHASE 0: Pre-compute all expensive pipeline components
    # -------------------------------------------------------------------
    print("\n[PHASE 0] Pre-computing pipeline components (this takes ~7 min)...")
    t0_total = time.time()

    store = DataStore(DB_PATH)
    fs    = FeatureStore(store, SYMBOLS, "2022-01-01", "2026-01-01")

    print("  Book scores ...", end="", flush=True)
    t1 = time.time()
    book_scores_base = {
        "tfl": TFLBook().compute(fs),
        "tfs": TFSBook().compute(fs),
        "ctl": CTLBook().compute(fs),
        "cts": CTSBook().compute(fs),
    }
    print(f" {time.time()-t1:.0f}s")

    print("  Regime (rule + HMM + blend) ...", end="", flush=True)
    t1 = time.time()
    rule_states       = RuleBasedClassifier().compute(fs)
    hmm_features      = build_hmm_features(fs)
    _, hmm_post       = RegimeHMM(n_restarts=5).fit_predict(hmm_features)
    regime_weights_base = RegimeBlender().blend(
        rule_states, hmm_post.reindex(rule_states.index)
    )
    print(f" {time.time()-t1:.0f}s")

    btc_returns     = fs.log_returns("BTC", 1).dropna()
    cusum_events_base = symmetric_cusum_filter(btc_returns, threshold=0.05)

    print("  Baseline net forecast + conviction ...", end="", flush=True)
    t1 = time.time()
    net_forecast_base = compute_net_forecast(
        book_scores_base, regime_weights_base, cusum_events=cusum_events_base
    )
    conviction_base   = compute_conviction(net_forecast_base, regime_weights_base, fs)
    print(f" {time.time()-t1:.0f}s")

    print("  Caching per-asset data ...", end="", flush=True)
    vol_cache      = {sym: fs.parkinson_vol(sym, 21) for sym in SYMBOLS}
    returns_panel  = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in SYMBOLS})
    funding_panel  = pd.DataFrame({sym: fs.funding_rate(sym) * 3 * 365 for sym in SYMBOLS})
    print(" done")

    print("  TFS / CTS component caches ...", end="", flush=True)
    tfs_cache = precompute_tfs_components(fs)
    cts_cache = precompute_cts_components(fs)
    print(" done")

    print("  Baseline backtest ...", end="", flush=True)
    t1 = time.time()
    baseline_rets, _ = run_production_backtest(
        net_forecast_base, conviction_base, vol_cache,
        returns_panel, funding_panel, regime_weights_base, SYMBOLS,
    )
    baseline_metrics = compute_metrics(baseline_rets)
    print(f" {time.time()-t1:.0f}s")
    print(f"\n  ✓ Baseline: Sharpe={baseline_metrics['sharpe']:.2f}  "
          f"CAGR={baseline_metrics['cagr']:.1%}  MaxDD={baseline_metrics['max_dd']:.1%}  "
          f"Calmar={baseline_metrics['calmar']:.2f}" if not np.isnan(baseline_metrics['calmar'])
          else f"\n  ✓ Baseline: Sharpe={baseline_metrics['sharpe']:.2f}")

    phase0_time = time.time() - t0_total
    print(f"\n  Phase 0 total: {phase0_time:.0f}s\n")

    # -------------------------------------------------------------------
    # RUN SENSITIVITY SECTIONS
    # -------------------------------------------------------------------
    all_results: dict = {"baseline": baseline_metrics}

    cusum_records = run_cusum_sensitivity(
        fs, book_scores_base, regime_weights_base,
        vol_cache, returns_panel, funding_panel, SYMBOLS, btc_returns,
    )
    all_results["cusum"] = cusum_records

    vol_records = run_vol_target_sensitivity(
        net_forecast_base, conviction_base,
        vol_cache, returns_panel, funding_panel, regime_weights_base, SYMBOLS,
    )
    all_results["vol_target"] = vol_records

    perturb_results = run_regime_perturbation(
        fs, book_scores_base, cusum_events_base,
        vol_cache, returns_panel, funding_panel,
        regime_weights_base, SYMBOLS,
    )
    all_results["regime_perturb"] = {
        f"noise_{k:.0%}": v for k, v in perturb_results.items()
    }

    gate_results = run_gate_sensitivity(
        fs, tfs_cache, cts_cache,
        book_scores_base, cusum_events_base,
        vol_cache, returns_panel, funding_panel,
        regime_weights_base, SYMBOLS,
    )
    all_results["gate_threshold"] = {
        "tfs": {k.replace("\n", " "): v for k, v in gate_results["tfs"].items()},
        "cts": {k.replace("\n", " "): v for k, v in gate_results["cts"].items()},
    }

    dd_results = run_drawdown_sensitivity(
        net_forecast_base, conviction_base,
        vol_cache, returns_panel, funding_panel, regime_weights_base, SYMBOLS,
    )
    all_results["drawdown_scaler"] = {
        k.replace("\n", " "): v for k, v in dd_results.items()
    }

    cost_records = run_cost_breakeven(
        net_forecast_base, conviction_base,
        vol_cache, returns_panel, funding_panel, regime_weights_base, SYMBOLS,
    )
    all_results["cost_breakeven"] = cost_records

    # -------------------------------------------------------------------
    # GENERATE CHARTS
    # -------------------------------------------------------------------
    print("\n[CHARTS] Generating publication-quality charts...")

    plot_cusum_sensitivity(cusum_records, baseline_metrics["sharpe"])
    plot_vol_target_sensitivity(vol_records)
    plot_regime_perturbation(perturb_results, baseline_metrics["sharpe"])
    plot_gate_threshold_sensitivity(gate_results)
    plot_drawdown_scaler(dd_results)
    plot_cost_breakeven(cost_records)

    # -------------------------------------------------------------------
    # SAVE RESULTS
    # -------------------------------------------------------------------
    print("\n[SAVE] Writing results to disk...")

    # JSON
    json_path = OUTPUT_DIR / "sensitivity_results.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2, default=lambda x: None if np.isnan(float(x)) else float(x))
    print(f"   Saved → {json_path}")

    # CSV (flattened row per test-point)
    rows = []
    rows.append({"section": "baseline", "label": "production", **baseline_metrics})

    for r in cusum_records:
        rows.append({"section": "cusum", "label": f"k={r['k']:.2f}", **r})
    for r in vol_records:
        rows.append({"section": "vol_target", "label": f"vt={r['vol_target']:.3f}", **r})
    for lvl, sharpes in perturb_results.items():
        rows.append({"section": "regime_perturb", "label": f"noise={lvl:.0%}",
                     "sharpe_median": round(float(np.nanmedian(sharpes)), 4),
                     "sharpe_p10":    round(float(np.nanpercentile(sharpes, 10)), 4),
                     "sharpe_p90":    round(float(np.nanpercentile(sharpes, 90)), 4),
                     "pct_negative":  round(100 * sum(s < 0 for s in sharpes if not np.isnan(s)) / len(sharpes), 1)})
    for book in ("tfs", "cts"):
        for lbl, m in gate_results[book].items():
            rows.append({"section": f"gate_{book}", "label": lbl.replace("\n", " "), **m})
    for lbl, m in dd_results.items():
        rows.append({"section": "drawdown", "label": lbl.replace("\n", " "), **m})
    for r in cost_records:
        rows.append({"section": "cost_breakeven", "label": f"{r['bps']}bps", **r})

    csv_path = OUTPUT_DIR / "sensitivity_results.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"   Saved → {csv_path}")

    # -------------------------------------------------------------------
    # SUMMARY REPORT
    # -------------------------------------------------------------------
    total_time = time.time() - t0_total

    # Find CUSUM robustness
    cusum_sharpes = [r["sharpe"] for r in cusum_records if not r.get("is_production")]
    cusum_below_zero = sum(s < 0 for s in cusum_sharpes if not np.isnan(s))

    # Find vol target that maximises Calmar
    vt_df = pd.DataFrame(vol_records)
    best_calmar_row = vt_df.loc[vt_df["calmar"].idxmax()]

    # Regime perturb: worst-case p10 at ±30%
    worst_p10 = float(np.nanpercentile(perturb_results.get(0.30, [0]), 10))
    pct_neg_30 = 100 * sum(
        s < 0 for s in perturb_results.get(0.30, []) if not np.isnan(s)
    ) / max(len(perturb_results.get(0.30, [1])), 1)

    # Cost breakeven
    cs = [r["sharpe"] for r in cost_records]
    bs = [r["bps"]    for r in cost_records]
    be_bps = None
    for i in range(len(cs) - 1):
        if not (np.isnan(cs[i]) or np.isnan(cs[i+1])):
            if cs[i] > 0 >= cs[i+1]:
                frac   = cs[i] / (cs[i] - cs[i+1])
                be_bps = bs[i] + frac * (bs[i+1] - bs[i])
                break

    print("\n" + "=" * 72)
    print("  SENSITIVITY ANALYSIS SUMMARY")
    print("=" * 72)
    print(f"  Baseline Sharpe:              {baseline_metrics['sharpe']:.2f}")
    print(f"  Baseline CAGR:                {baseline_metrics['cagr']:.1%}")
    print(f"  Baseline MaxDD:               {baseline_metrics['max_dd']:.1%}")
    print(f"  Baseline Calmar:              {baseline_metrics['calmar']:.2f}" if not np.isnan(baseline_metrics['calmar']) else "  Baseline Calmar:              n/a")
    print()
    print(f"  [1] CUSUM  configs below Sharpe=0:  {cusum_below_zero}/{len(cusum_sharpes)}")
    print(f"  [2] Calmar-optimal vol target:      "
          f"{best_calmar_row['vol_target']:.0%}  "
          f"(Calmar={best_calmar_row['calmar']:.2f})")
    print(f"  [3] Regime perturb p10 at ±30%:     {worst_p10:.2f}  "
          f"({pct_neg_30:.0f}% of draws negative)")
    print(f"  [4] Gate results → see chart")
    print(f"  [5] Drawdown scaler → see chart")
    print(f"  [6] Cost breakeven:                 "
          + (f"≈{be_bps:.0f} bps ({be_bps / (sum(DEFAULT_COST_BPS.values()) / len(DEFAULT_COST_BPS) * 10_000):.1f}x prod avg cost)"
             if be_bps else "not reached within sweep range"))
    print()
    print(f"  Total runtime: {total_time/60:.1f} min")
    print(f"  Charts:        {OUTPUT_DIR}")
    print("=" * 72)


if __name__ == "__main__":
    main()
