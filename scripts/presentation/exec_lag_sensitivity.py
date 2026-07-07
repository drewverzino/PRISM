"""Execution-lag sensitivity — "what if we can't fill exactly at close_t?"

The canonical $1MM backtest marks and fills at the daily close: a weight decided from
the close-t forecast is assumed to transact instantly at close_t and then earns the
close_t -> close_{t+1} return (causal, no same-bar lookahead — see pipeline_v4.py:1208).
The cost model (fee + 1/2-spread + sqrt-impact) already estimates the *price deviation*
of the fill from that close. What it does NOT model is execution *timing*: in reality
you observe close_t, compute the signal, and fill over the following hours/day.

This script measures the robustness of the headline Sharpe to a pure execution *lag* of
k extra days, holding turnover/cost/funding fixed (a 1-2 day shift leaves total traded
notional ~unchanged, so cost is second-order; the first-order effect is that the new
position earns one day later while the OLD position is held through the lag window).

Method (returns-level, no canonical-code change):
  1. Run run_v4_pipeline at the canonical $1MM config -> daily_weights W[t] (weight held
     going forward from day t, earning simple_r[t+1]) and daily_returns d[t].
  2. Reconstruct the MTM component  mtm0[t] = sum_i W[t-1,i] * simple_r[i,t]
     where simple_r = expm1(log_ret_1d). RESIDUAL r[t] = d[t] - mtm0[t] is funding - cost.
  3. ADVERSARIAL CHECK: corr(mtm0, d) must be ~1 and the reconstructed baseline Sharpe
     must match the pipeline's. If not, the W/return alignment is wrong -> abort.
  4. Lag-k series: mtmk[t] = sum_i W[t-1-k,i] * simple_r[i,t]; daily_k = mtmk + residual.
     (Old weights are held through the lag window because W[t-1-k] is the pre-rebalance
     weight on transition days.) Report Sharpe(weekly, x sqrt(52)) and CAGR for k=0..3.

Convention: arithmetic Sharpe on simple weekly returns, weekly buckets = dates[::7]
compounded via prod(1+r)-1 — identical to pipeline_v4.py:1510-1521 and the deck's 0.80.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline, _compute_books_parallel  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("exec_lag")

START, END = "2019-11-01", "2026-06-26"

# Canonical $1MM headline config (mirrors dump_results.COMBINED_E2_BV26 exactly).
COMBINED_E2_BV26: dict = {
    "base_vol_target": 0.26,
    "regime_conditional_cusum": {"trending": 0.06, "choppy": 0.06, "stress": 0.08},
    "max_rebal_interval_days": 14,
    "enable_cusum_gating": True,
    "enable_daily_mode": True,
    "enable_risk_manager": False,
    "cost_model": "empirical", "cost_nav": 1_000_000, "participation_cap": 0.10,
}


def weekly_bucketed(daily: pd.Series) -> pd.Series:
    """Compound a daily simple-return series into weekly buckets, dates[::7] anchored —
    identical binning to pipeline_v4._run_daily_mode so the Sharpe matches the deck."""
    idx = pd.DatetimeIndex(pd.to_datetime(daily.index))
    daily = pd.Series(daily.values, index=idx)
    buckets = idx[::7]
    out_v, out_i = [], []
    for i in range(len(buckets) - 1):
        b0, b1 = buckets[i], buckets[i + 1]
        mask = (daily.index > b0) & (daily.index <= b1)
        out_v.append(float((1.0 + daily.loc[mask]).prod() - 1.0))
        out_i.append(b0)
    return pd.Series(out_v, index=pd.DatetimeIndex(out_i))


def ann_sharpe_weekly(daily: pd.Series) -> float:
    w = weekly_bucketed(daily).dropna()
    if len(w) < 2 or w.std() == 0:
        return float("nan")
    return float(w.mean() / w.std() * np.sqrt(52))


def ann_sharpe_wsun(daily: pd.Series) -> float:
    """Deck-headline convention: calendar W-SUN resample (the basis on which the
    published 0.80 is reported — see dump_results.metrics_block / f21_conditional)."""
    idx = pd.DatetimeIndex(pd.to_datetime(daily.index))
    d = pd.Series(daily.values, index=idx)
    w = (1.0 + d).resample("W-SUN").prod() - 1.0
    w = w.dropna()
    if len(w) < 2 or w.std() == 0:
        return float("nan")
    return float(w.mean() / w.std() * np.sqrt(52))


def cagr(daily: pd.Series) -> float:
    d = daily.dropna()
    total = float((1.0 + d).prod())
    years = len(d) / 365.0
    return total ** (1.0 / years) - 1.0 if years > 0 and total > 0 else float("nan")


def main() -> None:
    store = DataStore(DB_PATH)
    fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start=START, end=END)
    log.info("Universe (%d): %s", len(DEFAULT_SYMBOLS), DEFAULT_SYMBOLS)

    log.info("Computing book scores...")
    book_scores = _compute_books_parallel(fs)

    log.info("Running canonical $1MM pipeline (daily mode)...")
    res = run_v4_pipeline(fs, DEFAULT_SYMBOLS, book_scores_override=book_scores,
                          **COMBINED_E2_BV26)

    daily = res.daily_returns.copy()
    daily.index = pd.DatetimeIndex(pd.to_datetime(daily.index))
    W = res.daily_weights.copy()
    W.index = pd.DatetimeIndex(pd.to_datetime(W.index))
    trading = list(res.trading_symbols)

    # Per-asset SIMPLE daily returns, same conversion the pipeline's MTM uses (expm1 of
    # the 1-day log return), aligned to the portfolio return index.
    simple_r = pd.DataFrame(
        {s: np.expm1(fs.log_returns(s, 1)) for s in trading}
    )
    simple_r.index = pd.DatetimeIndex(pd.to_datetime(simple_r.index))
    simple_r = simple_r.reindex(daily.index).fillna(0.0)
    W = W.reindex(daily.index).fillna(0.0)[trading]

    def mtm_lag(k: int) -> pd.Series:
        """MTM series with an execution lag of k EXTRA days: today's return earned on the
        weight stored (k+1) days ago (k=0 = baseline, weight stored yesterday)."""
        Wl = W.shift(1 + k).fillna(0.0)
        return (Wl * simple_r).sum(axis=1)

    mtm0 = mtm_lag(0)
    residual = daily - mtm0  # funding - cost + any drift artifact (held fixed across lags)

    # --- ADVERSARIAL REPRODUCTION CHECK ---
    corr = float(np.corrcoef(mtm0.values, daily.values)[0, 1])
    resid_std_frac = float(residual.std() / daily.std())
    sh_reported = ann_sharpe_weekly(daily)
    sh_recon = ann_sharpe_weekly(mtm0 + residual)  # == daily by construction, sanity only
    sh_mtm_only = ann_sharpe_weekly(mtm0)
    log.info("\n=== REPRODUCTION CHECK ===")
    log.info("corr(reconstructed MTM, pipeline daily return) = %.5f  (want > 0.98)", corr)
    log.info("residual std / daily std                       = %.4f  (funding-cost share)", resid_std_frac)
    log.info("Sharpe pipeline daily_returns (weekly, x52)    = %.4f  (expect ~0.80)", sh_reported)
    log.info("Sharpe MTM-only (no funding/cost)              = %.4f", sh_mtm_only)
    if not (corr > 0.98):
        log.error("ABORT: weight/return alignment failed reproduction (corr=%.4f). "
                  "The lag experiment is invalid.", corr)
        store.close()
        sys.exit(1)

    # W-SUN baseline cross-check against the published headline.
    log.info("Sharpe pipeline daily_returns (W-SUN, deck)    = %.4f  (expect ~0.80)",
             ann_sharpe_wsun(daily))

    # --- LAG SWEEP (MTM shifted, funding+cost residual held fixed) ---
    log.info("\n=== EXECUTION-LAG SENSITIVITY (funding+cost held fixed) ===")
    log.info("Two weekly conventions: [::7] = pipeline-native buckets; W-SUN = deck headline basis.")
    log.info("%-26s  %10s  %10s  %8s  %8s", "fill assumption",
             "Sh[::7]", "Sh[W-SUN]", "dSh_WSUN", "CAGR")
    base7 = basew = None
    for k in (0, 1, 2, 3):
        dk = mtm_lag(k) + residual
        sh7 = ann_sharpe_weekly(dk)
        shw = ann_sharpe_wsun(dk)
        cak = cagr(dk)
        if k == 0:
            base7, basew = sh7, shw
        label = "close_t (baseline)" if k == 0 else f"close_t + {k}d lag"
        log.info("%-26s  %10.4f  %10.4f  %+8.4f  %7.2f%%",
                 label, sh7, shw, shw - basew, cak * 100)

    log.info("\nInterpretation: dSh_WSUN is the cost of a pure k-day execution delay on the "
             "deck's headline (W-SUN) basis; turnover/cost held fixed, so this isolates fill "
             "*timing*, not price deviation (the cost model already estimates price deviation).")
    store.close()


if __name__ == "__main__":
    main()
