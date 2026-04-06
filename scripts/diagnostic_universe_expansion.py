"""IC Diagnostics for New Altcoin Universe Candidates.

Measures per-book signal quality and cross-correlation for 10 candidates:
  ATOM, DOGE, DOT, FIL, LTC, NEAR, TRX, XRP, OP, UNI

Per-book IC horizons (from autoresearch IC decay analysis):
  TFL: 7d   TFS: 3d   CTL: 7d   CTS: 28d

Books and modes
---------------
TFL — full production mode (TFLBook.compute with combined 15-asset universe).
      Cross-sectional XSMOM computed over expanded universe (realistic).
TFS — component-level blend (bypasses _TFS_SYMBOLS gate; 4 components).
CTL — CTLBook.compute on combined universe. Alts get 2-component mode
      automatically: CTL-1 (MVRV) and CTL-4 (VIX) return zero for non-BTC/ETH.
      Flagged in output.
CTS — component-level blend: CTS-2 + CTS-3 + CTS-4 (3-component mode).
      Bypasses _CTS_SYMBOLS gate. No MVRV (CTS-1) for any candidate.

Veto gates (any single failure = HOLD — do not add to universe)
---------------------------------------------------------------
  G1: TFL mean IC across candidates >= 0 at 7d
  G2: TFS mean IC across candidates >= 0 at 3d
  G3: avg_corr increase vs existing reference signals < 0.05

Outputs
-------
  analysis/universe_expansion/ranking_table.csv
  analysis/universe_expansion/ranking_heatmap.png
  analysis/universe_expansion/ic_by_horizon.png
  analysis/universe_expansion/summary.txt

DB path: resolves to main PRISM project (4 levels above this worktree).
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# ── path setup ────────────────────────────────────────────────────────────
# Worktree layout:  PRISM/.claude/worktrees/practical-solomon/scripts/this.py
_SCRIPT_DIR    = Path(__file__).resolve().parent
_WORKTREE_ROOT = _SCRIPT_DIR.parent                  # practical-solomon/
_MAIN_PROJECT  = _WORKTREE_ROOT.parent.parent.parent # PRISM/
sys.path.insert(0, str(_WORKTREE_ROOT))

# Override DB_PATH before importing src.config (config resolves relative to
# its own __file__, which is in the worktree and has no data/ dir).
import src.config as _cfg
_DB_OVERRIDE = _MAIN_PROJECT / "data" / "prism.db"
_cfg.DB_PATH = _DB_OVERRIDE

from src.config import DB_PATH  # noqa: E402 (now points to main project)
from src.data.features import FeatureStore, z_score_normalize  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.signals.base import ACTIVATION_THRESHOLD  # noqa: E402
from src.signals.books.ctl import CTLBook  # noqa: E402
from src.signals.books.cts import (  # noqa: E402
    _cts_oi_exhaustion,
    _cts_recession_momentum,
    _cts_sustained_funding,
)
from src.signals.books.tfl import TFLBook  # noqa: E402
from src.signals.books.tfs import (  # noqa: E402
    _tfs_dxy_momentum,
    _tfs_funding_decline,
    _tfs_price_vs_ma,
    _tfs_tsmom,
)

# ── constants ─────────────────────────────────────────────────────────────
OUTPUT_DIR        = _WORKTREE_ROOT / "analysis" / "universe_expansion"
EXISTING_SYMBOLS  = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
REFERENCE_SYMS    = ["BTC", "ETH", "SOL"]  # correlation reference
CANDIDATE_SYMS    = ["ATOM", "DOGE", "DOT", "FIL", "LTC", "NEAR", "TRX", "XRP", "OP", "UNI"]
ALL_SYMBOLS       = EXISTING_SYMBOLS + CANDIDATE_SYMS

IS_FRACTION   = 0.80
IC_HORIZONS   = [3, 7, 14, 28]
BOOK_HORIZONS = {"tfl": 7, "tfs": 3, "ctl": 7, "cts": 28}

# Veto gates (same thresholds as perps expansion)
GATE_IC_MIN       = 0.00   # mean IC across candidates at natural horizon
GATE_CORR_MAX_INC = 0.05   # max allowed avg_corr increase


# ── helpers ───────────────────────────────────────────────────────────────

def compute_ic(signal: pd.Series, close: pd.Series, horizon: int) -> float:
    """Spearman rank IC of signal vs h-day forward returns."""
    fwd = close.pct_change(horizon).shift(-horizon)
    common = signal.dropna().index.intersection(fwd.dropna().index)
    if len(common) < 30:
        return float("nan")
    rho, _ = spearmanr(signal.loc[common], fwd.loc[common])
    return float(rho) if not np.isnan(rho) else float("nan")


def avg_abs_corr(signals: dict[str, pd.Series]) -> float:
    """Average absolute pairwise Spearman correlation across a dict of signals."""
    names = list(signals.keys())
    corrs: list[float] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            common = signals[names[i]].index.intersection(signals[names[j]].index)
            s_i = signals[names[i]].reindex(common).dropna()
            s_j = signals[names[j]].reindex(common).dropna()
            overlap = s_i.index.intersection(s_j.index)
            if len(overlap) < 30:
                continue
            rho, _ = spearmanr(s_i.loc[overlap], s_j.loc[overlap])
            if not np.isnan(rho):
                corrs.append(abs(rho))
    return float(np.mean(corrs)) if corrs else 0.0


def _data_quality_note(sym: str, close: pd.Series, is_start: str, is_end: str) -> str:
    """Return a short data-quality warning string, or '' if clean."""
    if close.empty:
        return "NO_DATA"
    def _idx_to_str(v) -> str:
        return v.date().isoformat() if hasattr(v, "date") else str(v)[:10]
    valid = close.dropna()
    first = _idx_to_str(valid.index[0])
    last  = _idx_to_str(valid.index[-1])
    notes = []
    if first > "2022-03-01":
        notes.append(f"starts {first}")
    # Only flag if data ends before IS period end (is_end is the IS cutoff)
    if last < is_end:
        notes.append(f"ends {last} (IS cutoff {is_end})")
    return "; ".join(notes) if notes else ""


# ── TFS blend (3-component + DXY) — bypass _TFS_SYMBOLS gate ─────────────

def _tfs_blend(sym: str, fs: FeatureStore, dxy: pd.Series) -> pd.Series:
    """TFS blend for any symbol, bypassing the production _TFS_SYMBOLS gate."""
    log_ret     = fs.log_returns(sym, horizon=1)
    funding_ann = fs.funding_rate(sym) * 3 * 365
    close       = fs.close(sym)

    s1 = _tfs_tsmom(log_ret)
    s2 = _tfs_funding_decline(funding_ann)
    s3 = _tfs_price_vs_ma(close)
    s4 = _tfs_dxy_momentum(dxy, close)

    return (
        0.35 * s1
        + 0.25 * s2
        + 0.25 * s3
        + 0.15 * s4.reindex(s1.index).fillna(0)
    ).clip(-1, 0)


# ── CTS 3-component blend — bypass _CTS_SYMBOLS gate ─────────────────────

def _cts_blend_3comp(sym: str, fs: FeatureStore, recession_prob: pd.Series) -> pd.Series:
    """CTS 3-component blend (no MVRV) for any symbol.

    Uses same activation logic as production CTS alts (>=1/3 for full strength).
    Components: CTS-2 (sustained funding) + CTS-3 (OI exhaustion) + CTS-4 (recession).
    """
    close       = fs.close(sym)
    funding_ann = fs.funding_rate(sym) * 3 * 365
    oi          = fs.open_interest(sym)
    log_ret     = fs.log_returns(sym, horizon=1)

    c2 = _cts_sustained_funding(funding_ann)
    c3 = _cts_oi_exhaustion(oi, close)
    c4 = _cts_recession_momentum(recession_prob, close)

    # Activation gate: 3 components, >=1 for full strength (session 6 relaxation)
    components = pd.DataFrame({
        "c2": c2.reindex(close.index).fillna(0),
        "c3": c3.reindex(close.index).fillna(0),
        "c4": c4.reindex(close.index).fillna(0),
    })
    n_active = (components.abs() > ACTIVATION_THRESHOLD).sum(axis=1)
    # n_available=3, full_threshold = n_available-2 = 1, partial_threshold = 0
    scale = n_active.apply(lambda n: 1.0 if n >= 1 else 0.30)

    # Mean-reversion autocorr scaling (same as production CTS)
    autocorr = log_ret.rolling(20, min_periods=10).apply(
        lambda x: x.autocorr(lag=1) if len(x) >= 10 else 0.0,
        raw=False,
    ).fillna(0)
    regime_scale = (1.0 - 0.5 * autocorr).clip(0.5, 1.5).reindex(close.index).fillna(1.0)

    c2_r = c2.reindex(close.index).fillna(0).clip(upper=0)
    c3_r = c3.reindex(close.index).fillna(0).clip(upper=0)
    c4_r = c4.reindex(close.index).fillna(0).clip(upper=0)
    blend = pd.concat([c2_r, c3_r, c4_r], axis=1).min(axis=1).clip(-1, 0)

    return (blend * scale * regime_scale).clip(-1, 0)


# ── main ──────────────────────────────────────────────────────────────────

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\nDB path : {DB_PATH}")
    print(f"Output  : {OUTPUT_DIR}")
    print(f"Symbols : existing={EXISTING_SYMBOLS}")
    print(f"          candidates={CANDIDATE_SYMS}\n")

    store = DataStore(DB_PATH)
    try:
        _run(store)
    finally:
        store.close()


def _run(store: DataStore) -> None:
    # ── IS period (anchor to BTC data, same as evaluate.py) ───────────────
    btc_ohlcv = store.query("ohlcv_spot", symbol="BTC", start="2022-01-01", end="2030-01-01")
    all_dates  = sorted(btc_ohlcv.index.unique())
    is_cut_idx = int(len(all_dates) * IS_FRACTION)
    def _to_date_str(d) -> str:
        return d.date().isoformat() if hasattr(d, "date") else str(d)[:10]
    is_start   = _to_date_str(all_dates[0])
    is_end     = _to_date_str(all_dates[is_cut_idx - 1])
    print(f"IS period: {is_start} to {is_end}  ({is_cut_idx} days / {len(all_dates)} total)")

    # ── FeatureStore over full combined universe ───────────────────────────
    fs = FeatureStore(store, ALL_SYMBOLS, is_start, is_end)

    # Market-wide series (loaded once)
    dxy           = fs.dxy()
    recession_prob = fs.recession_prob()

    # ── TFL: run production book over combined universe ────────────────────
    print("\nComputing TFL (production book, 15-asset combined universe)...")
    tfl_scores = TFLBook().compute(fs)

    # ── CTL: run production book over combined universe ────────────────────
    print("Computing CTL (production book, 2-component mode for alts)...")
    ctl_scores = CTLBook().compute(fs)

    # ── TFS + CTS: per-candidate component blends ─────────────────────────
    print("Computing TFS (component-level bypass)...")
    tfs_blends: dict[str, pd.Series] = {}
    for sym in ALL_SYMBOLS:
        tfs_blends[sym] = _tfs_blend(sym, fs, dxy)

    print("Computing CTS (3-component mode for all candidates)...")
    cts_blends: dict[str, pd.Series] = {}
    for sym in ALL_SYMBOLS:
        cts_blends[sym] = _cts_blend_3comp(sym, fs, recession_prob)

    # ── IC computation ─────────────────────────────────────────────────────
    print("\nComputing ICs...\n")

    # ic_table[sym][book][horizon] = float
    ic_table: dict[str, dict[str, dict[int, float]]] = {}

    for sym in ALL_SYMBOLS:
        close      = fs.close(sym)
        ic_table[sym] = {}

        # TFL
        tfl_sig = tfl_scores[sym] if sym in tfl_scores.columns else pd.Series(dtype=float)
        ic_table[sym]["tfl"] = {h: compute_ic(tfl_sig, close, h) for h in IC_HORIZONS}

        # TFS
        tfs_sig = tfs_blends[sym]
        ic_table[sym]["tfs"] = {h: compute_ic(tfs_sig, close, h) for h in IC_HORIZONS}

        # CTL
        ctl_sig = ctl_scores[sym] if sym in ctl_scores.columns else pd.Series(dtype=float)
        ic_table[sym]["ctl"] = {h: compute_ic(ctl_sig, close, h) for h in IC_HORIZONS}

        # CTS
        cts_sig = cts_blends[sym]
        ic_table[sym]["cts"] = {h: compute_ic(cts_sig, close, h) for h in IC_HORIZONS}

    # ── Cross-correlation vs BTC/ETH/SOL ───────────────────────────────────
    # For each candidate × book: pairwise Spearman |corr| with each reference asset.
    # Report max(|corr|) over the 3 reference assets as the "crowding" indicator.
    # Also compute avg_corr delta vs existing universe.

    book_blends: dict[str, dict[str, pd.Series]] = {
        "tfl": {sym: tfl_scores[sym] if sym in tfl_scores.columns else pd.Series(dtype=float)
                for sym in ALL_SYMBOLS},
        "tfs": tfs_blends,
        "ctl": {sym: ctl_scores[sym] if sym in ctl_scores.columns else pd.Series(dtype=float)
                for sym in ALL_SYMBOLS},
        "cts": cts_blends,
    }

    # avg_corr for existing universe (TFS+CTS reference signals, same as perps diagnostic)
    existing_ref_signals = {}
    for sym in EXISTING_SYMBOLS:
        existing_ref_signals[f"tfl_{sym}"] = book_blends["tfl"].get(sym, pd.Series(dtype=float))
        existing_ref_signals[f"tfs_{sym}"] = book_blends["tfs"].get(sym, pd.Series(dtype=float))
        existing_ref_signals[f"ctl_{sym}"] = book_blends["ctl"].get(sym, pd.Series(dtype=float))
        existing_ref_signals[f"cts_{sym}"] = book_blends["cts"].get(sym, pd.Series(dtype=float))
    corr_existing = avg_abs_corr(existing_ref_signals)

    # Pairwise max |corr| per candidate
    max_corr_vs_ref: dict[str, float] = {}
    for cand in CANDIDATE_SYMS:
        pairwise: list[float] = []
        for ref in REFERENCE_SYMS:
            for book in ("tfl", "tfs", "ctl", "cts"):
                s_c = book_blends[book].get(cand, pd.Series(dtype=float))
                s_r = book_blends[book].get(ref, pd.Series(dtype=float))
                common = s_c.dropna().index.intersection(s_r.dropna().index)
                if len(common) < 30:
                    continue
                rho, _ = spearmanr(s_c.loc[common], s_r.loc[common])
                if not np.isnan(rho):
                    pairwise.append(abs(rho))
        max_corr_vs_ref[cand] = float(np.mean(pairwise)) if pairwise else float("nan")

    # avg_corr with each candidate added
    corr_with_candidate: dict[str, float] = {}
    for cand in CANDIDATE_SYMS:
        expanded = dict(existing_ref_signals)
        for book in ("tfl", "tfs", "ctl", "cts"):
            expanded[f"{book}_{cand}"] = book_blends[book].get(cand, pd.Series(dtype=float))
        corr_with_candidate[cand] = avg_abs_corr(expanded)

    # ── Liquidity proxy: avg daily USD volume ─────────────────────────────
    print("Computing liquidity proxies...")
    avg_vol_usd: dict[str, float] = {}
    for sym in ALL_SYMBOLS:
        try:
            ohlcv  = fs.ohlcv(sym)
            if ohlcv.empty or "volume" not in ohlcv.columns:
                avg_vol_usd[sym] = float("nan")
                continue
            usd_vol = ohlcv["volume"] * ohlcv["close"]
            avg_vol_usd[sym] = float(usd_vol.dropna().mean())
        except Exception:
            avg_vol_usd[sym] = float("nan")

    # ── Data quality notes ─────────────────────────────────────────────────
    data_notes: dict[str, str] = {}
    for sym in ALL_SYMBOLS:
        close = fs.close(sym)
        data_notes[sym] = _data_quality_note(sym, close, is_start, is_end)

    # ── Build ranking table ────────────────────────────────────────────────
    rows = []
    for sym in CANDIDATE_SYMS:
        nat_tfl = ic_table[sym]["tfl"][BOOK_HORIZONS["tfl"]]
        nat_tfs = ic_table[sym]["tfs"][BOOK_HORIZONS["tfs"]]
        nat_ctl = ic_table[sym]["ctl"][BOOK_HORIZONS["ctl"]]
        nat_cts = ic_table[sym]["cts"][BOOK_HORIZONS["cts"]]
        valid_ics = [v for v in [nat_tfl, nat_tfs, nat_ctl, nat_cts] if not np.isnan(v)]
        mean_ic   = float(np.mean(valid_ics)) if valid_ics else float("nan")

        corr_inc = corr_with_candidate.get(sym, float("nan")) - corr_existing
        vol_b    = avg_vol_usd.get(sym, float("nan")) / 1e6  # report in $M

        tfl_pass = not np.isnan(nat_tfl) and nat_tfl >= GATE_IC_MIN
        tfs_pass = not np.isnan(nat_tfs) and nat_tfs >= GATE_IC_MIN
        ctl_pass = not np.isnan(nat_ctl) and nat_ctl >= GATE_IC_MIN
        cts_pass = not np.isnan(nat_cts) and nat_cts >= GATE_IC_MIN
        corr_pass = not np.isnan(corr_inc) and corr_inc < GATE_CORR_MAX_INC
        books_passing = sum([tfl_pass, tfs_pass, ctl_pass, cts_pass])
        overall_pass  = all([tfl_pass, tfs_pass, corr_pass])  # G1+G2+G3

        rows.append({
            "symbol":          sym,
            "tfl_ic_7d":       round(nat_tfl, 4) if not np.isnan(nat_tfl) else "NaN",
            "tfs_ic_3d":       round(nat_tfs, 4) if not np.isnan(nat_tfs) else "NaN",
            "ctl_ic_7d":       round(nat_ctl, 4) if not np.isnan(nat_ctl) else "NaN",
            "cts_ic_28d":      round(nat_cts, 4) if not np.isnan(nat_cts) else "NaN",
            "mean_ic":         round(mean_ic, 4) if not np.isnan(mean_ic) else "NaN",
            "avg_corr_vs_ref": round(max_corr_vs_ref.get(sym, float("nan")), 4),
            "corr_inc":        round(corr_inc, 4) if not np.isnan(corr_inc) else "NaN",
            "vol_usd_M":       round(vol_b, 1) if not np.isnan(vol_b) else "NaN",
            "books_pass":      books_passing,
            "gates_pass":      "PASS" if overall_pass else "HOLD",
            "data_note":       data_notes.get(sym, ""),
        })

    df_rank = pd.DataFrame(rows).set_index("symbol")
    df_rank.to_csv(OUTPUT_DIR / "ranking_table.csv")

    # ── Console summary ────────────────────────────────────────────────────
    _print_full_ic_table(ic_table)
    _print_ranking_table(df_rank, corr_existing)
    _print_gate_assessment(df_rank, corr_existing)
    _print_reference_ics(ic_table)

    # ── Save summary.txt ───────────────────────────────────────────────────
    _write_summary(df_rank, ic_table, is_start, is_end, corr_existing, data_notes)

    # ── Charts ─────────────────────────────────────────────────────────────
    _plot_ranking_heatmap(df_rank, OUTPUT_DIR)
    _plot_ic_by_horizon(ic_table, OUTPUT_DIR)

    print(f"\nAll outputs saved to: {OUTPUT_DIR}/")


# ── display helpers ───────────────────────────────────────────────────────

def _print_full_ic_table(ic_table: dict) -> None:
    print("\n" + "=" * 80)
    print("PER-SYMBOL IC BY BOOK AND HORIZON (all symbols)")
    print("=" * 80)
    header = f"{'Symbol':8s}  {'Book':4s}  " + "  ".join(f"{h}d" for h in IC_HORIZONS)
    print(header)
    print("-" * 60)
    for sym in ALL_SYMBOLS:
        for book in ("tfl", "tfs", "ctl", "cts"):
            ics = ic_table[sym][book]
            vals = "  ".join(
                f"{ics[h]:+.4f}" if not np.isnan(ics[h]) else "   NaN" for h in IC_HORIZONS
            )
            label = f"{sym:8s}  {book:4s}  {vals}"
            if sym in CANDIDATE_SYMS:
                print(f"* {label}")   # mark candidates with *
            else:
                print(f"  {label}")


def _print_ranking_table(df: pd.DataFrame, corr_existing: float) -> None:
    print("\n" + "=" * 80)
    print("RANKING TABLE — CANDIDATES (sorted by mean_ic desc)")
    print(f"  Reference avg_corr (existing universe): {corr_existing:.4f}")
    print("=" * 80)
    df_sorted = df.copy()
    mean_ic_numeric = pd.to_numeric(df_sorted["mean_ic"], errors="coerce")
    df_sorted = df_sorted.loc[mean_ic_numeric.sort_values(ascending=False).index]

    col_w = {"symbol": 6, "tfl_ic_7d": 10, "tfs_ic_3d": 10, "ctl_ic_7d": 10,
             "cts_ic_28d": 10, "mean_ic": 9, "avg_corr_vs_ref": 13,
             "corr_inc": 9, "vol_usd_M": 10, "books_pass": 11, "gates_pass": 10}

    hdr = (f"{'Symbol':6s}  {'TFL 7d':>10s}  {'TFS 3d':>10s}  {'CTL 7d':>10s}  "
           f"{'CTS 28d':>10s}  {'MeanIC':>9s}  {'AvgCorr':>13s}  "
           f"{'CorrInc':>9s}  {'Vol$M':>10s}  {'BooksPASS':>11s}  {'Gates':>10s}")
    print(hdr)
    print("-" * len(hdr))
    for sym, row in df_sorted.iterrows():
        flag = ">>HOLD<<" if row["gates_pass"] == "HOLD" else "  PASS  "
        print(f"{sym:6s}  {str(row['tfl_ic_7d']):>10s}  {str(row['tfs_ic_3d']):>10s}  "
              f"{str(row['ctl_ic_7d']):>10s}  {str(row['cts_ic_28d']):>10s}  "
              f"{str(row['mean_ic']):>9s}  {str(row['avg_corr_vs_ref']):>13s}  "
              f"{str(row['corr_inc']):>9s}  {str(row['vol_usd_M']):>10s}  "
              f"{str(row['books_pass'])}/4{' ':>8s}  {flag}")
        if row["data_note"]:
            print(f"        *** DATA NOTE: {row['data_note']}")


def _print_gate_assessment(df: pd.DataFrame, corr_existing: float) -> None:
    print("\n" + "=" * 80)
    print("VETO GATE ASSESSMENT")
    print("=" * 80)

    # G1: TFL mean IC >= 0
    tfl_ics = pd.to_numeric(df["tfl_ic_7d"], errors="coerce").dropna()
    g1_val  = tfl_ics.mean()
    g1_pass = g1_val >= GATE_IC_MIN
    print(f"\n  G1 (TFL mean IC at 7d >= 0) : {g1_val:+.4f}  {'PASS' if g1_pass else 'FAIL'}")

    # G2: TFS mean IC >= 0
    tfs_ics = pd.to_numeric(df["tfs_ic_3d"], errors="coerce").dropna()
    g2_val  = tfs_ics.mean()
    g2_pass = g2_val >= GATE_IC_MIN
    print(f"  G2 (TFS mean IC at 3d >= 0) : {g2_val:+.4f}  {'PASS' if g2_pass else 'FAIL'}")

    # G3: avg_corr increase < 0.05 (worst-case single candidate addition)
    corr_incs = pd.to_numeric(df["corr_inc"], errors="coerce").dropna()
    g3_max = corr_incs.max()
    g3_pass = g3_max < GATE_CORR_MAX_INC
    print(f"  G3 (max corr_inc < {GATE_CORR_MAX_INC:.2f})   : "
          f"max={g3_max:+.4f}  {'PASS' if g3_pass else 'FAIL'}")

    pass_str = "PASS" if (g1_pass and g2_pass and g3_pass) else "FAIL"
    print(f"\n  Overall: {pass_str}")

    # Per-candidate recommendation
    print("\n  Per-candidate gates (G1+G2+G3):")
    passes  = df[df["gates_pass"] == "PASS"].index.tolist()
    holds   = df[df["gates_pass"] == "HOLD"].index.tolist()
    print(f"    PASS ({len(passes)}): {passes}")
    print(f"    HOLD ({len(holds)}): {holds}")

    print("\n  CTL DATA LIMITATION (flagged per user instructions):")
    print("    CTL-1 (MVRV/NUPL): BTC/ETH only — unavailable for all candidates.")
    print("    CTL-4 (VIX fear): BTC/ETH only — unavailable for all candidates.")
    print("    CTL IC reflects 2-component blend only (C2 extreme funding + C3 liquidation).")
    print("    CTL IC for candidates will be lower than BTC/ETH CTL IC by construction.")
    print("    Do NOT use CTL IC as a veto gate for candidates (insufficient components).")


def _print_reference_ics(ic_table: dict) -> None:
    print("\n" + "=" * 80)
    print("REFERENCE: EXISTING UNIVERSE IC (for comparison)")
    print("=" * 80)
    for sym in EXISTING_SYMBOLS:
        for book in ("tfl", "tfs", "ctl", "cts"):
            h = BOOK_HORIZONS[book]
            ic = ic_table[sym][book][h]
            val = f"{ic:+.4f}" if not np.isnan(ic) else "   NaN"
            print(f"  {sym:5s}  {book:4s}  {h}d IC = {val}")


# ── charts ────────────────────────────────────────────────────────────────

def _plot_ranking_heatmap(df: pd.DataFrame, out_dir: Path) -> None:
    """Colour-coded heatmap: rows=candidates, cols=IC metrics."""
    cols_to_plot = ["tfl_ic_7d", "tfs_ic_3d", "ctl_ic_7d", "cts_ic_28d",
                    "mean_ic", "avg_corr_vs_ref", "corr_inc"]
    col_labels   = ["TFL 7d IC", "TFS 3d IC", "CTL 7d IC*", "CTS 28d IC",
                    "Mean IC", "AvgCorr vs Ref", "Corr Inc"]

    # Sort by mean_ic descending
    mean_ic_num = pd.to_numeric(df["mean_ic"], errors="coerce")
    df_sorted   = df.loc[mean_ic_num.sort_values(ascending=False).index]

    data = np.zeros((len(df_sorted), len(cols_to_plot)))
    for ci, col in enumerate(cols_to_plot):
        data[:, ci] = pd.to_numeric(df_sorted[col], errors="coerce").values

    fig, ax = plt.subplots(figsize=(12, 6))
    # Diverging colormap centred on 0 for IC columns; sequential for corr
    im = ax.imshow(data, aspect="auto", cmap="RdYlGn", vmin=-0.05, vmax=0.05)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(df_sorted)))
    row_labels = [
        f"{sym} {'✓' if df_sorted.loc[sym,'gates_pass']=='PASS' else '✗'}"
        for sym in df_sorted.index
    ]
    ax.set_yticklabels(row_labels, fontsize=10)

    # Annotate cells
    for ri in range(len(df_sorted)):
        for ci in range(len(cols_to_plot)):
            val = data[ri, ci]
            if not np.isnan(val):
                ax.text(ci, ri, f"{val:+.3f}", ha="center", va="center",
                        fontsize=7.5, color="black")

    plt.colorbar(im, ax=ax, shrink=0.6, label="IC value")
    ax.set_title("Altcoin Candidate IC Diagnostic — Ranking Heatmap\n"
                 "* CTL in 2-component mode (C2+C3 only; C1/C4 BTC/ETH only)",
                 fontsize=11)
    plt.tight_layout()
    path = out_dir / "ranking_heatmap.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def _plot_ic_by_horizon(ic_table: dict, out_dir: Path) -> None:
    """Bar chart: per-candidate IC across all horizons, one subplot per book."""
    n_books = 4
    books   = ["tfl", "tfs", "ctl", "cts"]
    n_syms  = len(CANDIDATE_SYMS)
    x       = np.arange(n_syms)
    width   = 0.2
    h_offsets = {3: -1.5, 7: -0.5, 14: 0.5, 28: 1.5}
    colors  = {3: "#2196F3", 7: "#4CAF50", 14: "#FF9800", 28: "#9C27B0"}

    fig, axes = plt.subplots(1, n_books, figsize=(18, 5), sharey=False)
    for ai, book in enumerate(books):
        ax  = axes[ai]
        nat = BOOK_HORIZONS[book]
        for hi, h in enumerate(IC_HORIZONS):
            vals = [ic_table[sym][book][h] for sym in CANDIDATE_SYMS]
            vals = [v if not np.isnan(v) else 0.0 for v in vals]
            ax.bar(x + h_offsets[h] * width, vals, width,
                   label=f"{h}d", color=colors[h],
                   alpha=1.0 if h == nat else 0.45)
        ax.axhline(0, color="black", linewidth=0.7, linestyle="--")
        ax.set_title(f"{book.upper()} (natural: {nat}d)", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(CANDIDATE_SYMS, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Spearman IC")
        if book in ("tfl", "ctl"):
            note = "*CTL in 2-comp mode" if book == "ctl" else ""
            ax.set_xlabel(note, fontsize=7, color="gray")
        if ai == 0:
            ax.legend(title="Horizon", fontsize=7)

    fig.suptitle("IC by Horizon — New Altcoin Candidates  (solid = natural horizon)",
                 fontsize=12)
    plt.tight_layout()
    path = out_dir / "ic_by_horizon.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


# ── text summary ──────────────────────────────────────────────────────────

def _write_summary(
    df: pd.DataFrame,
    ic_table: dict,
    is_start: str,
    is_end: str,
    corr_existing: float,
    data_notes: dict[str, str],
) -> None:
    passes = df[df["gates_pass"] == "PASS"].index.tolist()
    holds  = df[df["gates_pass"] == "HOLD"].index.tolist()

    lines = [
        "=" * 70,
        "PRISM UNIVERSE EXPANSION IC DIAGNOSTIC — SUMMARY",
        "=" * 70,
        f"IS period  : {is_start} to {is_end}",
        f"Candidates : {CANDIDATE_SYMS}",
        f"Veto gates : TFL IC@7d >= 0 / TFS IC@3d >= 0 / corr_inc < 0.05",
        "",
        "GATE RESULTS",
        "-" * 40,
    ]

    # Gate values
    tfl_ics = pd.to_numeric(df["tfl_ic_7d"], errors="coerce").dropna()
    tfs_ics = pd.to_numeric(df["tfs_ic_3d"], errors="coerce").dropna()
    corr_incs = pd.to_numeric(df["corr_inc"], errors="coerce").dropna()
    lines += [
        f"  G1 TFL mean IC @7d  : {tfl_ics.mean():+.4f}  {'PASS' if tfl_ics.mean() >= 0 else 'FAIL'}",
        f"  G2 TFS mean IC @3d  : {tfs_ics.mean():+.4f}  {'PASS' if tfs_ics.mean() >= 0 else 'FAIL'}",
        f"  G3 max corr_inc     : {corr_incs.max():+.4f}  {'PASS' if corr_incs.max() < GATE_CORR_MAX_INC else 'FAIL'}",
        f"  Existing avg_corr   : {corr_existing:.4f}",
        "",
        f"  PASS ({len(passes)}): {passes}",
        f"  HOLD ({len(holds)}): {holds}",
        "",
        "PER-CANDIDATE TABLE (sorted by mean_ic desc)",
        "-" * 40,
    ]

    mean_ic_num = pd.to_numeric(df["mean_ic"], errors="coerce")
    df_s = df.loc[mean_ic_num.sort_values(ascending=False).index]
    for sym, row in df_s.iterrows():
        def _fmt(v) -> str:
            try:
                return f"{float(v):+.4f}"
            except (TypeError, ValueError):
                return str(v)
        lines.append(
            f"  {sym:5s}  TFL={_fmt(row['tfl_ic_7d']):>9s}  TFS={_fmt(row['tfs_ic_3d']):>9s}  "
            f"CTL={_fmt(row['ctl_ic_7d']):>9s}  CTS={_fmt(row['cts_ic_28d']):>9s}  "
            f"corr_inc={_fmt(row['corr_inc']):>8s}  vol=${_fmt(row['vol_usd_M']):>8s}M  "
            f"{row['gates_pass']}"
        )
        if data_notes.get(sym):
            lines.append(f"        DATA: {data_notes[sym]}")

    lines += [
        "",
        "CTL LIMITATION NOTE",
        "-" * 40,
        "  CTL-1 (MVRV) and CTL-4 (VIX): BTC/ETH only.",
        "  All candidates use 2-component CTL (C2 extreme funding + C3 liquidation).",
        "  CTL IC column is informational only — NOT used as a veto gate.",
        "",
        "METHODOLOGY",
        "-" * 40,
        "  IC = Spearman rank correlation of signal vs h-day forward return.",
        "  IS period = first 80% of BTC data (matches evaluate.py).",
        "  TFL: production TFLBook over 15-asset combined universe.",
        "  TFS: component blend bypassing _TFS_SYMBOLS gate.",
        "  CTL: production CTLBook; alts auto-degrade to 2-component.",
        "  CTS: 3-component blend (C2+C3+C4) bypassing _CTS_SYMBOLS gate.",
        "  avg_corr_vs_ref: mean pairwise |corr| between candidate signal and",
        "                   BTC/ETH/SOL book blends.",
        "  corr_inc: avg_corr(existing + candidate) - avg_corr(existing).",
        "=" * 70,
    ]

    path = OUTPUT_DIR / "summary.txt"
    path.write_text("\n".join(lines))
    print(f"  Saved: {path}")


if __name__ == "__main__":
    main()
