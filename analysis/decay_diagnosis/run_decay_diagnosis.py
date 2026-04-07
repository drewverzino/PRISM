"""
PRISM Performance Decay Diagnosis
==================================
Separates strategy decay into three components:
  1. Signal decay -- are individual book ICs declining?
  2. Regime shift -- is the market spending more time in Choppy?
  3. Market decay -- is BTC itself less tradable?

Uses rolling 26-week windows across the full 6.2-year extended period.
"""
from __future__ import annotations

import sys
import os
import warnings
from pathlib import Path
from datetime import date
from itertools import combinations

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, linregress

from src.config import DEFAULT_SYMBOLS, DB_PATH
from src.data.store import DataStore
from src.data.features import FeatureStore
from src.signals.books.tfl import TFLBook
from src.signals.books.tfs import TFSBook
from src.signals.books.ctl import CTLBook
from src.signals.books.cts import CTSBook
from src.regime.rule_based import RuleBasedClassifier

OUTPUT_DIR = Path(__file__).parent
OUTPUT_DIR.mkdir(exist_ok=True)

SYMBOLS = list(DEFAULT_SYMBOLS)
EXTENDED_START = "2019-11-01"
END_DATE = date.today().isoformat()

# Book-specific IC horizons (from evaluate.py BOOK_IC_HORIZONS)
BOOK_HORIZONS = {"tfl": 7, "tfs": 3, "ctl": 7, "cts": 28}
WINDOW = 26 * 7  # 26 weeks in days (rolling window for IC computation)
STEP = 4 * 7     # 4-week step between windows


def ann_sharpe(r, ppy=52):
    if len(r) < 2: return 0.0
    s = np.std(r, ddof=1)
    return 0.0 if s < 1e-10 else float(np.mean(r) / s * ppy**0.5)


def compute_windowed_ic(book_scores, close_panel, horizon, dates, window, step):
    """Compute IC in rolling windows. Returns list of (center_date, ic)."""
    fwd_ret = close_panel.pct_change(horizon).shift(-horizon)
    results = []
    for start_idx in range(0, len(dates) - window, step):
        end_idx = start_idx + window
        window_dates = dates[start_idx:end_idx]
        center_date = window_dates[len(window_dates) // 2]

        ics = []
        for sym in book_scores.columns:
            if sym not in fwd_ret.columns:
                continue
            sig = book_scores[sym].reindex(window_dates).dropna()
            fwd = fwd_ret[sym].reindex(window_dates).dropna()
            common = sig.index.intersection(fwd.index)
            if len(common) < 20:
                continue
            rho, _ = spearmanr(sig.loc[common], fwd.loc[common])
            if not np.isnan(rho):
                ics.append(rho)

        mean_ic = float(np.mean(ics)) if ics else float("nan")
        results.append({"date": center_date, "ic": mean_ic, "n_syms": len(ics)})
    return results


def compute_windowed_book_corr(book_outputs, dates, window, step):
    """Compute mean abs pairwise book correlation in rolling windows."""
    names = list(book_outputs.keys())
    results = []
    for start_idx in range(0, len(dates) - window, step):
        end_idx = start_idx + window
        window_dates = dates[start_idx:end_idx]
        center_date = window_dates[len(window_dates) // 2]

        pair_corrs = []
        for n1, n2 in combinations(names, 2):
            df1, df2 = book_outputs[n1], book_outputs[n2]
            for sym in df1.columns:
                if sym not in df2.columns:
                    continue
                a = df1[sym].reindex(window_dates).dropna()
                b = df2[sym].reindex(window_dates).dropna()
                overlap = a.index.intersection(b.index)
                if len(overlap) < 20:
                    continue
                r, _ = spearmanr(a.loc[overlap], b.loc[overlap])
                if not np.isnan(r):
                    pair_corrs.append(abs(r))

        avg_corr = float(np.mean(pair_corrs)) if pair_corrs else float("nan")
        results.append({"date": center_date, "avg_corr": avg_corr})
    return results


def main():
    S = "=" * 72
    print(f"\n{S}")
    print("  PRISM PERFORMANCE DECAY DIAGNOSIS")
    print(f"  Extended period: {EXTENDED_START} -> {END_DATE}")
    print(f"{S}\n")

    store = DataStore(DB_PATH)
    fs = FeatureStore(store, SYMBOLS, EXTENDED_START, END_DATE)

    # ── Compute all 4 books ──────────────────────────────────────────────
    print("Computing signal books...")
    book_outputs = {
        "tfl": TFLBook().compute(fs),
        "tfs": TFSBook().compute(fs),
        "ctl": CTLBook().compute(fs),
        "cts": CTSBook().compute(fs),
    }

    # ── Build close price panel ──────────────────────────────────────────
    close_panel = pd.DataFrame({sym: fs.close(sym) for sym in SYMBOLS})
    all_dates = close_panel.dropna(how="all").index.tolist()
    print(f"  Data range: {all_dates[0]} -> {all_dates[-1]} ({len(all_dates)} days)")

    # ── Compute regime states ────────────────────────────────────────────
    print("Computing regime states...")
    rule_states = RuleBasedClassifier().compute(fs)

    # ── BTC daily log returns ────────────────────────────────────────────
    btc_lr = fs.log_returns("BTC", horizon=1).dropna()

    # =====================================================================
    # ANALYSIS 1: Rolling IC per book
    # =====================================================================
    print(f"\n{S}")
    print("  ANALYSIS 1: Rolling IC per Book (26-week windows)")
    print(f"{S}")

    book_ic_series = {}
    for book_name, horizon in BOOK_HORIZONS.items():
        scores = book_outputs[book_name]
        ic_results = compute_windowed_ic(scores, close_panel, horizon, all_dates, WINDOW, STEP)
        book_ic_series[book_name] = ic_results
        # Compute IC trend (linear regression)
        valid = [(i, r["ic"]) for i, r in enumerate(ic_results) if not np.isnan(r["ic"])]
        if len(valid) > 5:
            x = np.array([v[0] for v in valid])
            y = np.array([v[1] for v in valid])
            slope, _, r_val, p_val, _ = linregress(x, y)
            # Convert slope from per-step to per-year
            steps_per_year = 365 / (STEP)
            slope_yr = slope * steps_per_year
            first_ic = y[0]
            last_ic = y[-1]
            print(f"  {book_name.upper()} (h={horizon}d): IC {first_ic:+.4f} -> {last_ic:+.4f}  "
                  f"slope={slope_yr:+.4f}/yr  p={p_val:.3f}  R2={r_val**2:.3f}  "
                  f"{'DECAYING' if slope_yr < -0.005 and p_val < 0.1 else 'STABLE'}")
        else:
            print(f"  {book_name.upper()}: insufficient data for trend analysis")

    # =====================================================================
    # ANALYSIS 2: Regime distribution over time
    # =====================================================================
    print(f"\n{S}")
    print("  ANALYSIS 2: Regime Distribution Over Time")
    print(f"{S}")

    # Map regime states to labels
    regime_map = {0: "trending", 1: "choppy", 2: "stress"}
    regime_labels = rule_states.map(regime_map).dropna()

    # Split into yearly windows
    regime_dates = pd.to_datetime(regime_labels.index)
    for year in sorted(set(regime_dates.year)):
        yr_mask = regime_dates.year == year
        yr_regimes = regime_labels.iloc[yr_mask]
        if len(yr_regimes) < 30:
            continue
        counts = yr_regimes.value_counts(normalize=True)
        trending_pct = counts.get("trending", 0) * 100
        choppy_pct = counts.get("choppy", 0) * 100
        stress_pct = counts.get("stress", 0) * 100
        print(f"  {year}: Trending {trending_pct:4.0f}%  Choppy {choppy_pct:4.0f}%  "
              f"Stress {stress_pct:4.0f}%  (n={len(yr_regimes)} days)")

    # Overall trend in Trending %
    yearly_trending = []
    for year in sorted(set(regime_dates.year)):
        yr_mask2 = regime_dates.year == year
        yr_regimes2 = regime_labels.iloc[yr_mask2]
        if len(yr_regimes2) < 100:
            continue
        trending_frac = (yr_regimes2 == "trending").mean()
        yearly_trending.append((year, trending_frac))

    if len(yearly_trending) > 2:
        x = np.arange(len(yearly_trending))
        y = np.array([t[1] for t in yearly_trending])
        slope, _, r_val, p_val, _ = linregress(x, y)
        print(f"\n  Trending % trend: slope={slope*100:+.1f}%/yr, p={p_val:.3f}")
        if slope < -0.05 and p_val < 0.1:
            print(f"  --> REGIME SHIFT DETECTED: Trending frequency declining")
        else:
            print(f"  --> No significant regime shift in Trending frequency")

    # =====================================================================
    # ANALYSIS 3: BTC baseline Sharpe over time
    # =====================================================================
    print(f"\n{S}")
    print("  ANALYSIS 3: BTC Baseline Sharpe (rolling 26-week)")
    print(f"{S}")

    # Compute weekly BTC returns for rolling Sharpe
    btc_lr_dt = btc_lr.copy()
    btc_lr_dt.index = pd.to_datetime(btc_lr_dt.index)
    btc_weekly = btc_lr_dt.resample("W").sum()
    for year in sorted(set(btc_weekly.index.year)):
        yr_rets = btc_weekly[btc_weekly.index.year == year]
        if len(yr_rets) < 10:
            continue
        sr = ann_sharpe(yr_rets.values)
        print(f"  {year}: BTC Sharpe = {sr:+.2f}  (n={len(yr_rets)} weeks)")

    # =====================================================================
    # ANALYSIS 4: Cross-book correlation over time
    # =====================================================================
    print(f"\n{S}")
    print("  ANALYSIS 4: Cross-Book Correlation (rolling 26-week)")
    print(f"{S}")

    corr_results = compute_windowed_book_corr(book_outputs, all_dates, WINDOW, STEP)
    valid_corrs = [(r["date"], r["avg_corr"]) for r in corr_results if not np.isnan(r["avg_corr"])]
    if len(valid_corrs) > 5:
        first_corr = valid_corrs[0][1]
        last_corr = valid_corrs[-1][1]
        x = np.arange(len(valid_corrs))
        y = np.array([v[1] for v in valid_corrs])
        slope, _, r_val, p_val, _ = linregress(x, y)
        print(f"  avg_corr: {first_corr:.3f} -> {last_corr:.3f}  "
              f"slope={slope:.5f}/step  p={p_val:.3f}")
        if slope > 0.001 and p_val < 0.1:
            print(f"  --> DIVERSIFICATION DECLINING: books becoming more correlated")
        else:
            print(f"  --> Diversification stable")

    # =====================================================================
    # ANALYSIS 5: Regime-conditional Sharpe decomposition
    # =====================================================================
    print(f"\n{S}")
    print("  ANALYSIS 5: Regime-Conditional Strategy Sharpe")
    print(f"{S}")

    # Load the extended pipeline returns
    rets_path = OUTPUT_DIR.parent / "extended_validation" / "extended_weekly_returns.csv"
    if rets_path.exists():
        df = pd.read_csv(rets_path)
        rets = pd.Series(df["weekly_return"].values, index=pd.to_datetime(df["date"]))
    else:
        print("  WARNING: No cached returns found. Run extended validation first.")
        store.close()
        return

    # Align regime states to weekly rebalance dates
    regime_weekly = regime_labels.reindex(rets.index.strftime("%Y-%m-%d")).ffill()

    for regime_name in ["trending", "choppy", "stress"]:
        mask = regime_weekly == regime_name
        if mask.sum() < 5:
            print(f"  {regime_name:>10}: n={mask.sum()} (insufficient)")
            continue
        regime_rets = rets[mask.values]
        sr = ann_sharpe(regime_rets.values)
        mean_ret = regime_rets.mean() * 52  # annualized
        print(f"  {regime_name:>10}: SR={sr:+.2f}  ann_ret={mean_ret:+.1%}  "
              f"n={len(regime_rets)} weeks ({100*len(regime_rets)/len(rets):.0f}%)")

    # Per-year regime-conditional breakdown
    print(f"\n  Per-year Trending vs Choppy Sharpe:")
    for year in sorted(set(rets.index.year)):
        yr_rets = rets[rets.index.year == year]
        yr_regime = regime_weekly.reindex(yr_rets.index.strftime("%Y-%m-%d")).ffill()
        trending_rets = yr_rets[yr_regime.values == "trending"]
        choppy_rets = yr_rets[yr_regime.values == "choppy"]
        t_sr = ann_sharpe(trending_rets.values) if len(trending_rets) > 3 else float("nan")
        c_sr = ann_sharpe(choppy_rets.values) if len(choppy_rets) > 3 else float("nan")
        t_pct = 100 * len(trending_rets) / max(len(yr_rets), 1)
        print(f"    {year}: Trending SR={t_sr:+.2f} ({t_pct:.0f}% of year)  "
              f"Choppy SR={c_sr:+.2f}")

    # =====================================================================
    # VERDICT
    # =====================================================================
    print(f"\n{S}")
    print("  DECAY DIAGNOSIS VERDICT")
    print(f"{S}")

    # Collect evidence
    signal_decaying = False
    regime_shifting = False
    market_decaying = False

    # Check signal IC trends
    for book_name in BOOK_HORIZONS:
        ic_results = book_ic_series[book_name]
        valid = [(i, r["ic"]) for i, r in enumerate(ic_results) if not np.isnan(r["ic"])]
        if len(valid) > 5:
            x = np.array([v[0] for v in valid])
            y = np.array([v[1] for v in valid])
            slope, _, r_val, p_val, _ = linregress(x, y)
            if slope < 0 and p_val < 0.1:
                signal_decaying = True

    # Check regime shift
    if len(yearly_trending) > 2:
        x = np.arange(len(yearly_trending))
        y = np.array([t[1] for t in yearly_trending])
        slope, _, _, p_val, _ = linregress(x, y)
        if slope < -0.03 and p_val < 0.2:
            regime_shifting = True

    # Check BTC market Sharpe
    btc_early = btc_weekly[btc_weekly.index.year <= 2022]
    btc_late = btc_weekly[btc_weekly.index.year >= 2024]
    if len(btc_early) > 20 and len(btc_late) > 20:
        early_sr = ann_sharpe(btc_early.values)
        late_sr = ann_sharpe(btc_late.values)
        if late_sr < early_sr * 0.5:
            market_decaying = True

    causes = []
    if signal_decaying: causes.append("SIGNAL IC DECAY")
    if regime_shifting: causes.append("REGIME SHIFT (less Trending)")
    if market_decaying: causes.append("MARKET-LEVEL DECAY (BTC less tradable)")
    if not causes: causes.append("NO CLEAR SINGLE CAUSE (likely combination)")

    print(f"  Primary decay drivers: {', '.join(causes)}")
    print()
    if signal_decaying:
        print("  SIGNAL DECAY: Individual book ICs are declining over time.")
        print("  --> Autoresearch exhausted (session 7: 0 kept). Limited fix options.")
        print("  --> Accept lower Sharpe or explore new signal families.")
    if regime_shifting:
        print("  REGIME SHIFT: Market spending more time in Choppy regime.")
        print("  --> Consider reducing Choppy exposure scalar (0.80 -> 0.65)")
        print("  --> This preserves capital for Trending regime periods.")
    if market_decaying:
        print("  MARKET DECAY: BTC itself has lower risk-adjusted returns recently.")
        print("  --> Secular trend (ETFs, institutional participation, efficiency gains)")
        print("  --> Accept lower Sharpe as the cost of a maturing market.")

    store.close()

    # Save all IC data
    for book_name, ic_results in book_ic_series.items():
        df = pd.DataFrame(ic_results)
        df.to_csv(OUTPUT_DIR / f"rolling_ic_{book_name}.csv", index=False)
    print(f"\n  Rolling IC data saved to {OUTPUT_DIR}/")
    print(f"\n{S}")
    print(f"  DIAGNOSIS COMPLETE")
    print(f"{S}\n")


if __name__ == "__main__":
    main()
