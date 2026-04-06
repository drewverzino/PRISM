"""PRISM Final Holdout Evaluation — run EXACTLY ONCE.

The holdout period is the last 20% of available data (2025-03-15 to 2025-12-31).
This script runs the FULL production pipeline on the combined IS+holdout range,
carries RiskManager NAV/HWM state from IS into the holdout, and reports only
the holdout-period metrics.

Protocol
--------
- FeatureStore spans FULL range (IS start → holdout end) so rolling lookbacks
  have proper historical context in the holdout period.
- HMM uses rolling 504-day window: at any holdout date it only sees prior data
  (no contamination).
- RiskManager initialized at IS start and run continuously — HWM/NAV state
  from IS is carried into holdout (path-dependent, as in live trading).
- Only portfolio returns from rebalance dates >= holdout_start are reported
  as holdout metrics.

Pre-committed decision rules (from CLAUDE.md):
    Paper trading:  Holdout Sharpe > 0.8,  MaxDD > -30%,  >=60% weeks positive
    Back to research: Holdout Sharpe < 0.5 OR MaxDD < -40%
    Ambiguous (0.5-0.8): Run CPCV on combined IS+holdout, investigate regimes

Output saved to: analysis/holdout_test/holdout_results.json
               + analysis/holdout_test/holdout_weekly_returns.csv
               + analysis/holdout_test/holdout_summary.txt
"""

from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.combiner import compute_net_forecast
from src.portfolio.constructor import apply_granularity_filter, compute_target_weights
from src.portfolio.conviction import compute_conviction
from src.portfolio.costs import DEFAULT_COST_BPS, compute_funding_carry, compute_tiered_cost
from src.portfolio.cusum import symmetric_cusum_filter
from src.portfolio.risk import RiskManager
from src.regime.blender import RegimeBlender
from src.regime.hmm import RegimeHMM, build_hmm_features
from src.regime.rule_based import RuleBasedClassifier
from src.signals.books.ctl import CTLBook
from src.signals.books.cts import CTSBook
from src.signals.books.tfl import TFLBook
from src.signals.books.tfs import TFSBook
from src.validation.holdout import _log_result

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
IS_FRACTION = 0.80
NAV_INITIAL = 20_000
PERIODS_PER_YEAR = 52.0
OUTPUT_DIR = Path(__file__).resolve().parent

# Pre-committed decision thresholds
PAPER_TRADING_SHARPE_MIN = 0.8
PAPER_TRADING_DD_MIN = -0.30   # must be BETTER than -30%
PAPER_TRADING_PCT_POS_MIN = 0.60
BACK_TO_RESEARCH_SHARPE_MAX = 0.5
BACK_TO_RESEARCH_DD_MAX = -0.40  # must not be WORSE than -40%


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def annualized_sharpe(returns: np.ndarray) -> float:
    if len(returns) < 4 or np.std(returns) < 1e-10:
        return 0.0
    return float(np.mean(returns) / np.std(returns) * np.sqrt(PERIODS_PER_YEAR))


def cagr(nav_series: np.ndarray) -> float:
    if len(nav_series) < 2:
        return 0.0
    n_years = (len(nav_series) - 1) / PERIODS_PER_YEAR
    total = nav_series[-1] / nav_series[0]
    return float(total ** (1.0 / max(n_years, 0.01)) - 1.0)


def max_drawdown(nav_series: np.ndarray) -> float:
    hwm = np.maximum.accumulate(nav_series)
    dd = nav_series / hwm - 1.0
    return float(np.min(dd))


def sortino(returns: np.ndarray) -> float:
    excess = returns - 0.0
    mean_e = float(np.mean(excess))
    downside = excess[excess < 0]
    if len(downside) < 2:
        return 99.0 if mean_e > 0 else -99.0
    down_std = float(np.std(downside, ddof=1))
    if down_std < 1e-10:
        return 99.0 if mean_e > 0 else -99.0
    return mean_e / down_std * np.sqrt(PERIODS_PER_YEAR)


def calmar(cagr_val: float, max_dd_val: float) -> float:
    if abs(max_dd_val) < 1e-9:
        return 0.0
    return cagr_val / abs(max_dd_val)


# ---------------------------------------------------------------------------
# Full production pipeline
# ---------------------------------------------------------------------------

def run_full_pipeline(fs: FeatureStore, symbols: list[str], nav_initial: float):
    """Run full production pipeline from IS start through holdout end.

    Returns:
        weekly_returns: pd.Series (date-indexed weekly log returns, net of costs+carry)
        equity_curve: pd.Series (date-indexed NAV)
        regime_series: pd.Series (rule-based states)
        book_raw_scores: dict[str, pd.DataFrame] (raw book forecasts for contribution)
        rebal_dates: pd.Index (all rebalance dates)
    """
    # --- Books ---
    book_scores = {
        "tfl": TFLBook().compute(fs),
        "tfs": TFSBook().compute(fs),
        "ctl": CTLBook().compute(fs),
        "cts": CTSBook().compute(fs),
    }

    # --- CUSUM filter ---
    btc_returns = fs.log_returns("BTC", horizon=1).dropna()
    cusum_events = symmetric_cusum_filter(btc_returns, threshold=0.05)

    # --- Regime ---
    rule_states = RuleBasedClassifier().compute(fs)
    features = build_hmm_features(fs)
    _, hmm_post = RegimeHMM(n_restarts=5).fit_predict(features)
    regime_weights = RegimeBlender().blend(
        rule_states, hmm_post.reindex(rule_states.index)
    )

    # --- Net forecast + conviction ---
    net_forecast = compute_net_forecast(
        book_scores, regime_weights, cusum_events=cusum_events
    )
    conviction = compute_conviction(net_forecast, regime_weights, fs)

    # --- Rebalance loop ---
    dates = net_forecast.index[100:]
    rebal_dates = dates[::7]

    returns_panel = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
    funding_panel = pd.DataFrame({
        sym: fs.funding_rate(sym) * 3 * 365
        for sym in symbols
    })

    rm = RiskManager(nav_initial)
    current_nav = nav_initial
    equity = [nav_initial]
    equity_dates = [rebal_dates[0]]
    weekly_rets: list[float] = []
    rets_dates: list = []
    prev_weights: pd.Series | None = None

    # Track per-book contribution
    book_contribs: dict[str, list[float]] = {b: [] for b in book_scores}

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
        exposure = (
            regime_weights.loc[dt, "exposure_scalar"]
            if dt in regime_weights.index
            else 0.7
        )

        # Rolling 30-bar avg pairwise correlation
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
                avg_corr = corr_matrix.sum() / (nn * (nn - 1)) if nn > 1 else 0.5
            else:
                avg_corr = 0.5
        else:
            avg_corr = 0.5

        weights = compute_target_weights(
            forecasts_t,
            conviction_t,
            vol_t,
            nav=current_nav,
            exposure_scalar=exposure,
            avg_correlation=avg_corr,
        )
        weights = apply_granularity_filter(weights, current_nav)
        weights = rm.apply(weights, current_nav)

        # Forward returns
        period_mask = (returns_panel.index > dt) & (returns_panel.index <= next_dt)
        period_rets = returns_panel.loc[period_mask]
        if period_rets.empty:
            weekly_rets.append(0.0)
            rets_dates.append(dt)
            equity.append(current_nav)
            equity_dates.append(next_dt)
            for b in book_contribs:
                book_contribs[b].append(0.0)
            continue

        period_total = period_rets.sum()
        port_ret = sum(weights.get(sym, 0) * period_total.get(sym, 0) for sym in symbols)

        txn_cost = compute_tiered_cost(weights, prev_weights, DEFAULT_COST_BPS)
        fund_idx = funding_panel.index.searchsorted(dt, side="right") - 1
        fund_rates = (
            funding_panel.iloc[fund_idx]
            if fund_idx >= 0
            else pd.Series(0.0, index=symbols)
        )
        funding_pnl = compute_funding_carry(weights, fund_rates)

        net_ret = port_ret - txn_cost + funding_pnl
        weekly_rets.append(net_ret)
        rets_dates.append(dt)
        current_nav = current_nav * (1 + net_ret)
        prev_weights = weights.copy()
        equity.append(current_nav)
        equity_dates.append(next_dt)

        # Per-book contribution (proportional to book's share of gross forecast)
        gross_forecast = sum(abs(book_scores[b].loc[dt].sum()) for b in book_scores
                             if dt in book_scores[b].index)
        for b in book_contribs:
            if dt in book_scores[b].index:
                book_weight = (
                    abs(book_scores[b].loc[dt].sum()) / max(gross_forecast, 1e-9)
                )
                book_contribs[b].append(net_ret * book_weight)
            else:
                book_contribs[b].append(0.0)

    weekly_returns = pd.Series(weekly_rets, index=pd.Index(rets_dates), name="portfolio_return")
    equity_curve = pd.Series(equity, index=pd.Index(equity_dates), name="nav")

    return weekly_returns, equity_curve, rule_states, book_contribs, rebal_dates


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("PRISM HOLDOUT EVALUATION — ONE-SHOT SACRED TEST")
    print(f"Run time: {datetime.now().isoformat()}")
    print("=" * 70)

    store = DataStore(DB_PATH)
    try:
        # --- Determine date split ---
        ohlcv = store.query("ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01")
        all_dates = sorted(ohlcv.index.unique())
        n = len(all_dates)
        cutoff_idx = int(n * IS_FRACTION)

        is_start = str(all_dates[0].date()) if hasattr(all_dates[0], "date") else str(all_dates[0])
        is_end = str(all_dates[cutoff_idx].date()) if hasattr(all_dates[cutoff_idx], "date") else str(all_dates[cutoff_idx])
        holdout_start_str = str(all_dates[cutoff_idx + 1].date()) if hasattr(all_dates[cutoff_idx + 1], "date") else str(all_dates[cutoff_idx + 1])
        full_end = str(all_dates[-1].date()) if hasattr(all_dates[-1], "date") else str(all_dates[-1])

        print(f"\nDate split:")
        print(f"  IS period    : {is_start} to {is_end} ({cutoff_idx} days, {cutoff_idx/7:.0f} approx weeks)")
        print(f"  Holdout start: {holdout_start_str}")
        print(f"  Full end     : {full_end} ({n - cutoff_idx - 1} holdout days)")
        print(f"\nRunning full pipeline (IS + holdout)...")
        print("  This will take several minutes (HMM refits + all books)...")

        # --- FeatureStore: FULL range for proper rolling lookbacks ---
        fs = FeatureStore(store, DEFAULT_SYMBOLS, is_start, full_end)
        symbols = list(DEFAULT_SYMBOLS)

        weekly_returns, equity_curve, rule_states, book_contribs, rebal_dates = (
            run_full_pipeline(fs, symbols, NAV_INITIAL)
        )

    finally:
        store.close()

    # --- Carve out holdout period ---
    holdout_mask = weekly_returns.index.astype(str) >= holdout_start_str
    is_mask = weekly_returns.index.astype(str) < holdout_start_str

    holdout_rets = weekly_returns[holdout_mask]
    is_rets = weekly_returns[is_mask]

    holdout_equity_mask = equity_curve.index.astype(str) >= holdout_start_str
    holdout_equity = equity_curve[holdout_equity_mask]
    is_equity = equity_curve[~holdout_equity_mask]

    # Re-base holdout equity to 100 for drawdown calc
    holdout_nav_arr = holdout_equity.values
    is_nav_arr = is_equity.values

    print(f"\n  Total rebalance weeks: {len(weekly_returns)}")
    print(f"  IS weeks:      {len(is_rets)}")
    print(f"  Holdout weeks: {len(holdout_rets)}")

    # --- IS metrics (for comparison) ---
    is_arr = is_rets.values.astype(float)
    is_sharpe = annualized_sharpe(is_arr)
    is_cagr = cagr(is_nav_arr)
    is_mdd = max_drawdown(is_nav_arr)
    is_sortino = sortino(is_arr)
    is_calmar = calmar(is_cagr, is_mdd)
    is_pct_pos = float(np.mean(is_arr > 0)) if len(is_arr) > 0 else 0.0

    # --- Holdout metrics ---
    ho_arr = holdout_rets.values.astype(float)
    ho_sharpe = annualized_sharpe(ho_arr)
    ho_cagr = cagr(holdout_nav_arr)
    ho_mdd = max_drawdown(holdout_nav_arr)
    ho_sortino = sortino(ho_arr)
    ho_calmar = calmar(ho_cagr, ho_mdd)
    ho_pct_pos = float(np.mean(ho_arr > 0)) if len(ho_arr) > 0 else 0.0
    ho_total_ret = float(holdout_nav_arr[-1] / holdout_nav_arr[0] - 1) if len(holdout_nav_arr) > 1 else 0.0
    ho_ending_nav = float(holdout_nav_arr[-1]) if len(holdout_nav_arr) > 0 else NAV_INITIAL
    ho_vol = float(np.std(ho_arr) * np.sqrt(PERIODS_PER_YEAR)) if len(ho_arr) > 1 else 0.0

    # IS→OOS pass-through
    passthrough_sharpe = (ho_sharpe / is_sharpe) if abs(is_sharpe) > 1e-6 else float("nan")
    passthrough_calmar = (ho_calmar / is_calmar) if abs(is_calmar) > 1e-6 else float("nan")

    # --- Per-book contribution in holdout ---
    book_ho_contribs: dict[str, float] = {}
    book_ho_sharpe: dict[str, float] = {}
    for b, rets_list in book_contribs.items():
        b_rets = pd.Series(rets_list, index=weekly_returns.index)
        b_ho = b_rets[holdout_mask].values.astype(float)
        book_ho_contribs[b] = float(np.sum(b_ho))
        book_ho_sharpe[b] = annualized_sharpe(b_ho)

    # --- Regime distribution in holdout ---
    ho_regime_mask = rule_states.index.astype(str) >= holdout_start_str
    ho_regimes = rule_states[ho_regime_mask]
    regime_names = {0: "Trending", 1: "Choppy", 2: "Stress"}
    regime_dist: dict[str, float] = {}
    if len(ho_regimes) > 0:
        for code, name in regime_names.items():
            frac = float(np.mean(ho_regimes == code))
            regime_dist[name] = round(frac, 3)

    # --- Pre-committed decision rules ---
    paper_trading_condition = (
        ho_sharpe >= PAPER_TRADING_SHARPE_MIN
        and ho_mdd >= PAPER_TRADING_DD_MIN
        and ho_pct_pos >= PAPER_TRADING_PCT_POS_MIN
    )
    back_to_research_condition = (
        ho_sharpe < BACK_TO_RESEARCH_SHARPE_MAX
        or ho_mdd < BACK_TO_RESEARCH_DD_MAX
    )
    ambiguous = not paper_trading_condition and not back_to_research_condition

    if paper_trading_condition:
        verdict = "PROCEED TO PAPER TRADING"
        verdict_detail = (
            f"All 3 paper-trading criteria met: "
            f"Sharpe {ho_sharpe:.3f} >= {PAPER_TRADING_SHARPE_MIN}, "
            f"MaxDD {ho_mdd:.1%} >= {PAPER_TRADING_DD_MIN:.0%}, "
            f"% positive {ho_pct_pos:.0%} >= {PAPER_TRADING_PCT_POS_MIN:.0%}"
        )
    elif back_to_research_condition:
        verdict = "BACK TO RESEARCH"
        reasons = []
        if ho_sharpe < BACK_TO_RESEARCH_SHARPE_MAX:
            reasons.append(f"Sharpe {ho_sharpe:.3f} < {BACK_TO_RESEARCH_SHARPE_MAX}")
        if ho_mdd < BACK_TO_RESEARCH_DD_MAX:
            reasons.append(f"MaxDD {ho_mdd:.1%} < {BACK_TO_RESEARCH_DD_MAX:.0%}")
        verdict_detail = "Criterion failed: " + "; ".join(reasons)
    else:
        verdict = "AMBIGUOUS — INVESTIGATE"
        verdict_detail = (
            f"Sharpe {ho_sharpe:.3f} in ambiguous zone [0.5, 0.8). "
            "Run CPCV on combined IS+holdout, investigate regime anomalies."
        )

    # --- Print results ---
    sep = "-" * 70

    print(f"\n{sep}")
    print("IN-SAMPLE METRICS (reference, {n_is} weeks)".format(n_is=len(is_rets)))
    print(sep)
    print(f"  Sharpe (ann.):   {is_sharpe:.3f}")
    print(f"  CAGR:            {is_cagr:+.1%}")
    print(f"  Max drawdown:    {is_mdd:.1%}")
    print(f"  Sortino:         {is_sortino:.3f}")
    print(f"  Calmar:          {is_calmar:.3f}")
    print(f"  % weeks positive:{is_pct_pos:.0%}")
    print(f"  Realized vol:    {float(np.std(is_arr) * np.sqrt(PERIODS_PER_YEAR)):.1%}")

    print(f"\n{sep}")
    print(f"HOLDOUT METRICS ({len(ho_arr)} weeks: {holdout_start_str} to {full_end})")
    print(sep)
    print(f"  Sharpe (ann.):   {ho_sharpe:.3f}")
    print(f"  CAGR:            {ho_cagr:+.1%}")
    print(f"  Max drawdown:    {ho_mdd:.1%}")
    print(f"  Sortino:         {ho_sortino:.3f}")
    print(f"  Calmar:          {ho_calmar:.3f}")
    print(f"  % weeks positive:{ho_pct_pos:.0%}")
    print(f"  Realized vol:    {ho_vol:.1%}")
    print(f"  Total return:    {ho_total_ret:+.1%}")
    print(f"  Starting NAV:    ${holdout_nav_arr[0]:,.0f}")
    print(f"  Ending NAV:      ${ho_ending_nav:,.0f}")

    print(f"\n{sep}")
    print("IS -> HOLDOUT PASS-THROUGH")
    print(sep)
    print(f"  Sharpe pass-through: {passthrough_sharpe:.1%}" if not np.isnan(passthrough_sharpe) else "  Sharpe pass-through: N/A")
    print(f"  Calmar pass-through: {passthrough_calmar:.1%}" if not np.isnan(passthrough_calmar) else "  Calmar pass-through: N/A")
    print(f"  (Tier-3->pipeline compression was ~76%; target holdout degradation <=30%)")

    print(f"\n{sep}")
    print("PER-BOOK HOLDOUT CONTRIBUTION")
    print(sep)
    for b in ["tfl", "tfs", "ctl", "cts"]:
        total_b = book_ho_contribs.get(b, 0.0)
        sh_b = book_ho_sharpe.get(b, 0.0)
        print(f"  {b.upper():4s}: total_return_contrib {total_b:+.3f}  approx_Sharpe {sh_b:.3f}")

    print(f"\n{sep}")
    print("REGIME DISTRIBUTION (holdout period)")
    print(sep)
    for name, frac in regime_dist.items():
        print(f"  {name:10s}: {frac:.0%}")

    print(f"\n{'=' * 70}")
    print(f"VERDICT: {verdict}")
    print(f"  {verdict_detail}")
    print(f"{'=' * 70}\n")

    # --- Save results ---
    results = {
        "run_timestamp": datetime.now().isoformat(),
        "is_period": {"start": is_start, "end": is_end, "n_weeks": int(len(is_rets))},
        "holdout_period": {
            "start": holdout_start_str,
            "end": full_end,
            "n_weeks": int(len(ho_arr)),
        },
        "is_metrics": {
            "sharpe": round(is_sharpe, 4),
            "cagr": round(is_cagr, 4),
            "max_dd": round(is_mdd, 4),
            "sortino": round(is_sortino, 4),
            "calmar": round(is_calmar, 4),
            "pct_positive": round(is_pct_pos, 3),
            "realized_vol": round(float(np.std(is_arr) * np.sqrt(PERIODS_PER_YEAR)), 4),
        },
        "holdout_metrics": {
            "sharpe": round(ho_sharpe, 4),
            "cagr": round(ho_cagr, 4),
            "max_dd": round(ho_mdd, 4),
            "sortino": round(ho_sortino, 4),
            "calmar": round(ho_calmar, 4),
            "pct_positive": round(ho_pct_pos, 3),
            "realized_vol": round(ho_vol, 4),
            "total_return": round(ho_total_ret, 4),
            "starting_nav": round(float(holdout_nav_arr[0]), 2),
            "ending_nav": round(ho_ending_nav, 2),
        },
        "passthrough": {
            "sharpe_ratio": round(passthrough_sharpe, 3) if not np.isnan(passthrough_sharpe) else None,
            "calmar_ratio": round(passthrough_calmar, 3) if not np.isnan(passthrough_calmar) else None,
        },
        "per_book_holdout": {
            b: {
                "total_return_contrib": round(book_ho_contribs.get(b, 0.0), 4),
                "approx_sharpe": round(book_ho_sharpe.get(b, 0.0), 4),
            }
            for b in ["tfl", "tfs", "ctl", "cts"]
        },
        "holdout_regime_distribution": regime_dist,
        "verdict": verdict,
        "verdict_detail": verdict_detail,
        "decision_rules": {
            "paper_trading_sharpe_min": PAPER_TRADING_SHARPE_MIN,
            "paper_trading_dd_min": PAPER_TRADING_DD_MIN,
            "paper_trading_pct_pos_min": PAPER_TRADING_PCT_POS_MIN,
            "back_to_research_sharpe_max": BACK_TO_RESEARCH_SHARPE_MAX,
            "back_to_research_dd_max": BACK_TO_RESEARCH_DD_MAX,
        },
    }

    # Save JSON results
    json_path = OUTPUT_DIR / "holdout_results.json"
    json_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"Results saved to: {json_path}")

    # Save weekly returns CSV
    csv_path = OUTPUT_DIR / "holdout_weekly_returns.csv"
    holdout_rets.to_csv(csv_path)
    full_df = pd.DataFrame({
        "portfolio_return": weekly_returns,
        "is_holdout": ["IS" if d < holdout_start_str else "HOLDOUT"
                        for d in weekly_returns.index.astype(str)],
    })
    (OUTPUT_DIR / "full_weekly_returns.csv").write_text(full_df.to_csv())
    print(f"Weekly returns saved to: {csv_path}")

    # Save equity curve CSV
    equity_df = pd.DataFrame({
        "nav": equity_curve,
        "is_holdout": ["IS" if str(d)[:10] < holdout_start_str else "HOLDOUT"
                        for d in equity_curve.index],
    })
    (OUTPUT_DIR / "equity_curve.csv").write_text(equity_df.to_csv())

    # Log to the sacred holdout log (analysis/holdout_test/holdout_log.json)
    _log_result(
        {
            "holdout_sharpe": round(ho_sharpe, 4),
            "is_mean_sharpe": round(is_sharpe, 4),
            "sharpe_threshold": round(PAPER_TRADING_SHARPE_MIN, 4),
            "passed": paper_trading_condition,
            "n_obs": int(len(ho_arr)),
            "period": f"{holdout_start_str} to {full_end}",
            "evaluated_at": datetime.now().isoformat(),
            "verdict": verdict,
        },
        OUTPUT_DIR / "holdout_log.json",
    )

    return results


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
