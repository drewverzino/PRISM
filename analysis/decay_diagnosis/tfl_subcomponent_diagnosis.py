"""
TFL Sub-Component IC Decay Diagnosis
=====================================
Extracts each of TFL's 5 signal components + 4 scalers individually
and computes rolling IC against 7d forward returns to identify which
specific sub-signal lost predictive power.

Components:
  TFL-1 (35%): Multi-speed TSMOM (7d/14d/28d blend)
  TFL-2 (25%): Cross-sectional momentum, OI-growth-weighted
  TFL-3 (15%): OI delta confirmation
  TFL-4 (10%): CME basis carry (BTC) / volume-trend (others)
  TFL-5 (15%): Funding rate carry

Scalers:
  Autocorrelation scaling (on TSMOM)
  Vol dispersion scaling (on all)
  Breadth scaling (on all)
  BTC lead-lag (on non-BTC assets)
"""
from __future__ import annotations

import sys
import os
import warnings
from pathlib import Path
from datetime import date

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, linregress

from src.config import DEFAULT_SYMBOLS, DB_PATH
from src.data.store import DataStore
from src.data.features import FeatureStore, cross_sectional_rank, z_score_normalize

OUTPUT_DIR = Path(__file__).parent
SYMBOLS = list(DEFAULT_SYMBOLS)
EXTENDED_START = "2019-11-01"
END_DATE = date.today().isoformat()

HORIZON = 7      # 7d forward returns for TFL IC
WINDOW = 26 * 7  # 26 weeks in days
STEP = 4 * 7     # 4-week step


def rolling_ic(signal_panel, close_panel, horizon, dates, window, step):
    """Compute rolling IC for a panel signal vs forward returns."""
    fwd_ret = close_panel.pct_change(horizon).shift(-horizon)
    results = []
    for start_idx in range(0, len(dates) - window, step):
        end_idx = start_idx + window
        win_dates = dates[start_idx:end_idx]
        center = win_dates[len(win_dates) // 2]
        ics = []
        for sym in signal_panel.columns:
            if sym not in fwd_ret.columns:
                continue
            sig = signal_panel[sym].reindex(win_dates).dropna()
            fwd = fwd_ret[sym].reindex(win_dates).dropna()
            common = sig.index.intersection(fwd.index)
            if len(common) < 20:
                continue
            rho, _ = spearmanr(sig.loc[common], fwd.loc[common])
            if not np.isnan(rho):
                ics.append(rho)
        mean_ic = float(np.mean(ics)) if ics else float("nan")
        results.append({"date": center, "ic": mean_ic})
    return results


def ic_trend(ic_results):
    """Compute linear trend in IC series."""
    valid = [(i, r["ic"]) for i, r in enumerate(ic_results) if not np.isnan(r["ic"])]
    if len(valid) < 5:
        return {"start_ic": None, "end_ic": None, "slope_yr": None, "pval": None, "r2": None}
    x = np.array([v[0] for v in valid])
    y = np.array([v[1] for v in valid])
    slope, _, r_val, p_val, _ = linregress(x, y)
    steps_per_year = 365 / STEP
    return {
        "start_ic": float(y[0]),
        "end_ic": float(y[-1]),
        "slope_yr": float(slope * steps_per_year),
        "pval": float(p_val),
        "r2": float(r_val**2),
    }


def main():
    S = "=" * 72
    print(f"\n{S}")
    print("  TFL SUB-COMPONENT IC DECAY DIAGNOSIS")
    print(f"{S}\n")

    store = DataStore(DB_PATH)
    fs = FeatureStore(store, SYMBOLS, EXTENDED_START, END_DATE)

    close_panel = pd.DataFrame({sym: fs.close(sym) for sym in SYMBOLS})
    log_ret_panel = fs.log_returns_panel(horizon=1)
    all_dates = close_panel.dropna(how="all").index.tolist()
    price_panel = fs.price_panel()

    # ── Extract each TFL sub-component as a panel ────────────────────────
    print("Extracting TFL sub-components per asset...\n")

    # TFL-1: TSMOM (7/14/28d blend)
    tsmom_panels = {}
    for sym in SYMBOLS:
        lr = fs.log_returns(sym, horizon=1)
        r7 = lr.rolling(7, min_periods=4).sum()
        r14 = lr.rolling(14, min_periods=7).sum()
        r28 = lr.rolling(28, min_periods=14).sum()
        s7 = z_score_normalize(r7, window=63)
        s14 = z_score_normalize(r14, window=63)
        s28 = z_score_normalize(r28, window=63)
        tsmom_panels[sym] = 0.25 * s7 + 0.35 * s14 + 0.40 * s28
    tsmom_df = pd.DataFrame(tsmom_panels)

    # Individual TSMOM speeds
    tsmom_7d = pd.DataFrame({sym: z_score_normalize(fs.log_returns(sym, 1).rolling(7, min_periods=4).sum(), 63) for sym in SYMBOLS})
    tsmom_14d = pd.DataFrame({sym: z_score_normalize(fs.log_returns(sym, 1).rolling(14, min_periods=7).sum(), 63) for sym in SYMBOLS})
    tsmom_28d = pd.DataFrame({sym: z_score_normalize(fs.log_returns(sym, 1).rolling(28, min_periods=14).sum(), 63) for sym in SYMBOLS})

    # TFL-2: XSMOM (cross-sectional momentum)
    r21 = log_ret_panel.rolling(21, min_periods=11).sum()
    xsmom_df = cross_sectional_rank(r21)

    # TFL-3: OI delta confirmation
    oi_confirm_panels = {}
    for sym in SYMBOLS:
        oi = fs.open_interest(sym)
        close = fs.close(sym)
        if oi.empty or close.empty:
            oi_confirm_panels[sym] = pd.Series(dtype=float)
            continue
        oi_delta = z_score_normalize(oi.pct_change(7), window=30)
        price_dir = np.sign(close.pct_change(7))
        oi_confirm_panels[sym] = (oi_delta * price_dir).clip(-1, 1)
    oi_confirm_df = pd.DataFrame(oi_confirm_panels)

    # TFL-4: CME basis (BTC) / volume-trend (others)
    cme_basis = fs.cme_basis()
    trend_confirm_panels = {}
    for sym in SYMBOLS:
        close = fs.close(sym)
        if sym == "BTC" and not cme_basis.empty:
            basis_z = z_score_normalize(cme_basis, window=63)
            trend_confirm_panels[sym] = basis_z.reindex(close.index, method="ffill").clip(-1, 1)
        else:
            ohlcv = fs.ohlcv(sym)
            vol = ohlcv.get("volume", pd.Series(dtype=float))
            if vol.empty:
                trend_confirm_panels[sym] = pd.Series(dtype=float)
            else:
                vol_z = z_score_normalize(vol, window=50)
                price_dir = np.sign(close.pct_change(21))
                trend_confirm_panels[sym] = (vol_z * price_dir).clip(-1, 1)
    trend_confirm_df = pd.DataFrame(trend_confirm_panels)

    # TFL-5: Funding rate carry
    carry_panels = {}
    for sym in SYMBOLS:
        funding_ann = fs.funding_rate(sym) * 3 * 365
        if funding_ann.empty:
            carry_panels[sym] = pd.Series(dtype=float)
        else:
            carry_panels[sym] = z_score_normalize(funding_ann, window=63).clip(-1, 1)
    carry_df = pd.DataFrame(carry_panels)

    # ── Compute rolling IC for each component ────────────────────────────
    components = {
        "TFL-1 TSMOM (35%)": tsmom_df,
        "  TSMOM 7d only":   tsmom_7d,
        "  TSMOM 14d only":  tsmom_14d,
        "  TSMOM 28d only":  tsmom_28d,
        "TFL-2 XSMOM (25%)": xsmom_df,
        "TFL-3 OI Confirm (15%)": oi_confirm_df,
        "TFL-4 Trend Conf (10%)": trend_confirm_df,
        "TFL-5 Funding Carry (15%)": carry_df,
    }

    print(f"  {'Component':<30} {'IC Start':>9} {'IC End':>9} {'Slope/yr':>10} {'p-value':>9} {'R2':>7} {'Status':>10}")
    print("  " + "-" * 95)

    component_results = {}
    for name, panel in components.items():
        if panel.empty or panel.dropna(how="all").empty:
            print(f"  {name:<30} {'N/A':>9} {'N/A':>9} {'N/A':>10} {'N/A':>9} {'N/A':>7} {'NO DATA':>10}")
            continue
        ic_results = rolling_ic(panel, close_panel, HORIZON, all_dates, WINDOW, STEP)
        trend = ic_trend(ic_results)
        component_results[name] = {"ic_series": ic_results, "trend": trend}

        if trend["start_ic"] is None:
            print(f"  {name:<30} {'N/A':>9}")
            continue

        status = "DECAYING" if trend["slope_yr"] < -0.005 and trend["pval"] < 0.1 else "STABLE"
        if trend["slope_yr"] > 0.005 and trend["pval"] < 0.1:
            status = "IMPROVING"
        print(f"  {name:<30} {trend['start_ic']:>+9.4f} {trend['end_ic']:>+9.4f} "
              f"{trend['slope_yr']:>+10.4f} {trend['pval']:>9.3f} {trend['r2']:>7.3f} {status:>10}")

    # ── Full composite TFL for comparison ────────────────────────────────
    from src.signals.books.tfl import TFLBook
    tfl_full = TFLBook().compute(fs)
    full_ic = rolling_ic(tfl_full, close_panel, HORIZON, all_dates, WINDOW, STEP)
    full_trend = ic_trend(full_ic)
    print(f"\n  {'TFL COMPOSITE (full)':<30} {full_trend['start_ic']:>+9.4f} {full_trend['end_ic']:>+9.4f} "
          f"{full_trend['slope_yr']:>+10.4f} {full_trend['pval']:>9.3f} {full_trend['r2']:>7.3f}")

    # ── Latest-period IC snapshot (most recent 6 months) ─────────────────
    print(f"\n{S}")
    print("  LATEST 6-MONTH IC SNAPSHOT (what you'd paper trade with)")
    print(f"{S}")
    for name, data in component_results.items():
        if not data["ic_series"]:
            continue
        last_ic = data["ic_series"][-1]["ic"]
        print(f"  {name:<30} IC = {last_ic:>+.4f}  {'POSITIVE' if last_ic > 0.01 else 'NEAR ZERO' if abs(last_ic) < 0.01 else 'NEGATIVE'}")

    # ── Verdict ──────────────────────────────────────────────────────────
    print(f"\n{S}")
    print("  TFL DECAY VERDICT")
    print(f"{S}")

    decaying = []
    stable = []
    for name, data in component_results.items():
        if name.startswith("  "):
            continue  # skip sub-breakdowns
        trend = data["trend"]
        if trend["slope_yr"] is not None and trend["slope_yr"] < -0.005 and trend["pval"] < 0.1:
            decaying.append(name)
        else:
            stable.append(name)

    if decaying:
        print(f"  DECAYING components ({len(decaying)}):")
        for d in decaying:
            t = component_results[d]["trend"]
            print(f"    {d}: {t['start_ic']:+.4f} -> {t['end_ic']:+.4f} (slope {t['slope_yr']:+.4f}/yr)")
    if stable:
        print(f"  STABLE/IMPROVING components ({len(stable)}):")
        for s in stable:
            t = component_results[s]["trend"]
            print(f"    {s}: {t['start_ic']:+.4f} -> {t['end_ic']:+.4f}")

    store.close()

    # Save results
    for name, data in component_results.items():
        safe_name = name.strip().replace(" ", "_").replace("(", "").replace(")", "").replace("%", "pct").lower()
        df = pd.DataFrame(data["ic_series"])
        df.to_csv(OUTPUT_DIR / f"tfl_ic_{safe_name}.csv", index=False)

    print(f"\n  Component IC data saved to {OUTPUT_DIR}/")
    print(f"\n{S}\n  DONE\n{S}\n")


if __name__ == "__main__":
    main()
