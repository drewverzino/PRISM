"""Diagnostic: Measure TFS/CTS signal quality on SOL/LINK BEFORE code changes.

This script imports the signal component functions directly and computes them
for SOL and LINK, bypassing the book-level _TFS_SYMBOLS / _CTS_SYMBOLS gates.
It measures Spearman IC at multiple horizons and pairwise correlation with
existing BTC/ETH signals.

Veto gates (must ALL pass to proceed with expansion):
  1. TFS mean IC across SOL+LINK >= 0 at 3d horizon
  2. CTS mean IC across SOL+LINK >= 0 at 28d horizon
  3. avg_corr increase < 0.05 from adding alt signals
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH
from src.data.features import FeatureStore, z_score_normalize
from src.data.store import DataStore
from src.signals.books.tfs import (
    _tfs_tsmom,
    _tfs_funding_decline,
    _tfs_price_vs_ma,
    _tfs_dxy_momentum,
)
from src.signals.books.cts import (
    _cts_sustained_funding,
    _cts_oi_exhaustion,
    _cts_recession_momentum,
)

IS_FRACTION = 0.80
ALT_SYMBOLS = ["SOL", "LINK"]
MAJOR_SYMBOLS = ["BTC", "ETH"]
ALL_SYMBOLS = MAJOR_SYMBOLS + ALT_SYMBOLS
IC_HORIZONS = [3, 7, 14, 28]


def compute_ic(signal: pd.Series, fwd_ret: pd.Series, horizon: int) -> float:
    """Spearman rank IC of signal vs forward returns."""
    fwd = fwd_ret.shift(-horizon)
    common = signal.dropna().index.intersection(fwd.dropna().index)
    if len(common) < 30:
        return float("nan")
    rho, _ = spearmanr(signal.loc[common], fwd.loc[common])
    return float(rho) if not np.isnan(rho) else float("nan")


def main():
    store = DataStore(DB_PATH)
    fs = FeatureStore(store, symbols=ALL_SYMBOLS, start="2022-01-01", end="2026-01-01")

    # In-sample cutoff
    close_panel = fs.price_panel()
    n_rows = len(close_panel)
    is_end = int(n_rows * IS_FRACTION)
    is_dates = close_panel.index[:is_end]
    print(f"IS period: {is_dates[0]} to {is_dates[-1]} ({len(is_dates)} days)")

    # DXY and recession prob (market-wide)
    dxy = fs.dxy()
    recession_prob = fs.recession_prob()

    # ─── TFS Component IC ────────────────────────────────────
    print("\n" + "=" * 70)
    print("TFS COMPONENT IC BY ASSET AND HORIZON")
    print("=" * 70)

    tfs_results: dict[str, dict[str, dict[int, float]]] = {}
    tfs_blended: dict[str, pd.Series] = {}

    for sym in ALL_SYMBOLS:
        log_ret = fs.log_returns(sym, horizon=1)
        funding_ann = fs.funding_rate(sym) * 3 * 365
        close = fs.close(sym)
        fwd_ret = close.pct_change(1)  # daily returns for IC

        s1 = _tfs_tsmom(log_ret)
        s2 = _tfs_funding_decline(funding_ann)
        s3 = _tfs_price_vs_ma(close)
        s4 = _tfs_dxy_momentum(dxy, close)

        # Blend (same weights as book)
        blend = (
            0.35 * s1
            + 0.25 * s2
            + 0.25 * s3
            + 0.15 * s4.reindex(s1.index).fillna(0)
        ).clip(-1, 0)

        # Restrict to IS period
        blend_is = blend.reindex(is_dates).dropna()
        tfs_blended[sym] = blend_is

        components = {"s1_tsmom": s1, "s2_funding": s2, "s3_price_ma": s3, "s4_dxy": s4, "blend": blend}
        tfs_results[sym] = {}

        for cname, sig in components.items():
            sig_is = sig.reindex(is_dates).dropna()
            tfs_results[sym][cname] = {}
            for h in IC_HORIZONS:
                fwd_h = close.pct_change(h)
                ic = compute_ic(sig_is, fwd_h.reindex(is_dates), h)
                tfs_results[sym][cname][h] = ic

    # Print TFS results
    for sym in ALL_SYMBOLS:
        print(f"\n  {sym}:")
        for cname, ics in tfs_results[sym].items():
            ic_str = "  ".join(f"{h}d={ic:+.4f}" if not np.isnan(ic) else f"{h}d=  NaN" for h, ic in ics.items())
            print(f"    {cname:15s}  {ic_str}")

    # ─── CTS Component IC ────────────────────────────────────
    print("\n" + "=" * 70)
    print("CTS COMPONENT IC BY ASSET AND HORIZON (c1/MVRV skipped for alts)")
    print("=" * 70)

    cts_results: dict[str, dict[str, dict[int, float]]] = {}
    cts_blended: dict[str, pd.Series] = {}

    for sym in ALL_SYMBOLS:
        close = fs.close(sym)
        funding_ann = fs.funding_rate(sym) * 3 * 365
        oi = fs.open_interest(sym)

        c2 = _cts_sustained_funding(funding_ann)
        c3 = _cts_oi_exhaustion(oi, close)
        c4 = _cts_recession_momentum(recession_prob, close)

        # For BTC/ETH, also compute c1
        if sym in MAJOR_SYMBOLS:
            from src.signals.books.cts import _cts_cycle_top
            mvrv_fd = fs.mvrv_fd(sym)
            c1 = _cts_cycle_top(mvrv_fd)
            c1_r = c1.reindex(close.index).fillna(0).clip(upper=0)
        else:
            c1_r = pd.Series(0.0, index=close.index)

        c2_r = c2.reindex(close.index).fillna(0).clip(upper=0)
        c3_r = c3.reindex(close.index).fillna(0).clip(upper=0)
        c4_r = c4.reindex(close.index).fillna(0).clip(upper=0)

        # Min-of-components blend (same as book)
        blend = pd.concat([c1_r, c2_r, c3_r, c4_r], axis=1).min(axis=1).clip(-1, 0)
        blend_is = blend.reindex(is_dates).dropna()
        cts_blended[sym] = blend_is

        components = {"c2_funding": c2, "c3_oi_exhaust": c3, "c4_recession": c4, "blend": blend}
        if sym in MAJOR_SYMBOLS:
            components["c1_mvrv"] = c1

        cts_results[sym] = {}
        for cname, sig in components.items():
            sig_is = sig.reindex(is_dates).dropna()
            cts_results[sym][cname] = {}
            for h in IC_HORIZONS:
                fwd_h = close.pct_change(h)
                ic = compute_ic(sig_is, fwd_h.reindex(is_dates), h)
                cts_results[sym][cname][h] = ic

    # Print CTS results
    for sym in ALL_SYMBOLS:
        print(f"\n  {sym}:")
        for cname, ics in cts_results[sym].items():
            ic_str = "  ".join(f"{h}d={ic:+.4f}" if not np.isnan(ic) else f"{h}d=  NaN" for h, ic in ics.items())
            print(f"    {cname:15s}  {ic_str}")

    # ─── Pairwise Correlation (alt signals vs BTC/ETH) ─────────
    print("\n" + "=" * 70)
    print("PAIRWISE CORRELATION: ALT TFS/CTS vs BTC/ETH TFS/CTS")
    print("=" * 70)

    for book_name, blended in [("TFS", tfs_blended), ("CTS", cts_blended)]:
        print(f"\n  {book_name} blend correlations:")
        for alt in ALT_SYMBOLS:
            for major in MAJOR_SYMBOLS:
                common = blended[alt].index.intersection(blended[major].index)
                if len(common) < 30:
                    print(f"    {alt} vs {major}: insufficient overlap")
                    continue
                rho, _ = spearmanr(blended[alt].loc[common], blended[major].loc[common])
                print(f"    {alt} vs {major}: r={rho:+.3f}")

    # ─── Veto Gate Assessment ────────────────────────────────
    print("\n" + "=" * 70)
    print("VETO GATE ASSESSMENT")
    print("=" * 70)

    # Gate 1: TFS mean IC on alts at 3d >= 0
    tfs_alt_ics_3d = []
    for sym in ALT_SYMBOLS:
        ic = tfs_results[sym]["blend"][3]
        if not np.isnan(ic):
            tfs_alt_ics_3d.append(ic)
    tfs_alt_mean_3d = np.mean(tfs_alt_ics_3d) if tfs_alt_ics_3d else float("nan")
    gate1_pass = tfs_alt_mean_3d >= 0
    print(f"\n  Gate 1: TFS mean IC (SOL+LINK) at 3d = {tfs_alt_mean_3d:+.4f}  {'PASS' if gate1_pass else 'FAIL'}")

    # Gate 2: CTS mean IC on alts at 28d >= 0
    cts_alt_ics_28d = []
    for sym in ALT_SYMBOLS:
        ic = cts_results[sym]["blend"][28]
        if not np.isnan(ic):
            cts_alt_ics_28d.append(ic)
    cts_alt_mean_28d = np.mean(cts_alt_ics_28d) if cts_alt_ics_28d else float("nan")
    gate2_pass = cts_alt_mean_28d >= 0
    print(f"  Gate 2: CTS mean IC (SOL+LINK) at 28d = {cts_alt_mean_28d:+.4f}  {'PASS' if gate2_pass else 'FAIL'}")

    # Gate 3: avg_corr increase < 0.05
    # Compute current avg_corr (BTC/ETH only for TFS/CTS) vs with alts
    all_blends_current = {
        "tfs_BTC": tfs_blended["BTC"],
        "tfs_ETH": tfs_blended["ETH"],
        "cts_BTC": cts_blended["BTC"],
        "cts_ETH": cts_blended["ETH"],
    }
    all_blends_expanded = dict(all_blends_current)
    for sym in ALT_SYMBOLS:
        all_blends_expanded[f"tfs_{sym}"] = tfs_blended[sym]
        all_blends_expanded[f"cts_{sym}"] = cts_blended[sym]

    def avg_abs_corr(signals: dict[str, pd.Series]) -> float:
        names = list(signals.keys())
        corrs = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                common = signals[names[i]].index.intersection(signals[names[j]].index)
                if len(common) < 30:
                    continue
                rho, _ = spearmanr(signals[names[i]].loc[common], signals[names[j]].loc[common])
                if not np.isnan(rho):
                    corrs.append(abs(rho))
        return np.mean(corrs) if corrs else 0.0

    corr_current = avg_abs_corr(all_blends_current)
    corr_expanded = avg_abs_corr(all_blends_expanded)
    corr_increase = corr_expanded - corr_current
    gate3_pass = corr_increase < 0.05
    print(f"  Gate 3: avg_corr current={corr_current:.4f}, expanded={corr_expanded:.4f}, increase={corr_increase:+.4f}  {'PASS' if gate3_pass else 'FAIL'}")

    # Summary
    all_pass = gate1_pass and gate2_pass and gate3_pass
    print(f"\n  {'='*40}")
    print(f"  ALL GATES {'PASS' if all_pass else 'FAIL'} — {'proceed with expansion' if all_pass else 'STOP — investigate before proceeding'}")
    print(f"  {'='*40}")

    store.close()
    return all_pass


if __name__ == "__main__":
    passed = main()
    sys.exit(0 if passed else 1)
