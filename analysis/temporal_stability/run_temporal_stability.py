#!/usr/bin/env python3
"""
PRISM Temporal Stability & Walk-Forward Validation
===================================================
Seven adversarial tests of strategy temporal fragility.

    uv run python analysis/temporal_stability/run_temporal_stability.py [--force]

    --force   Re-run the full pipeline even if a cached return series exists.

Outputs (all saved to analysis/temporal_stability/):
    charts/01_rolling_sharpe.png
    charts/02_subsample_stability.png
    charts/03_walkforward_oos.png
    charts/04_structural_breaks.png
    charts/05_performance_decay.png
    charts/06_drawdown_duration.png
    charts/07_seasonality.png
    data/subsample_stats.csv
    data/walkforward_folds.csv
    data/structural_breaks_chow.csv
    data/drawdown_table.csv
    data/seasonality_monthly_stats.csv
    data/seasonality_quarterly_stats.csv
    data/_weekly_returns_cache.parquet
    temporal_stability_report.txt
"""

from __future__ import annotations

import sys
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

# ── Project root on path ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_SYMBOLS                                  # noqa: E402
from src.data.features import FeatureStore                              # noqa: E402
from src.data.store import DataStore                                    # noqa: E402
from autoresearch.evaluate_portfolio import _run_pipeline, IS_FRACTION  # noqa: E402

# The worktree does not contain a copy of the database; resolve to the main
# PRISM repository's data directory instead.
_MAIN_PRISM = PROJECT_ROOT.parent.parent.parent  # worktrees/tender-moore -> PRISM/
DB_PATH     = _MAIN_PRISM / "data" / "prism.db"
if not DB_PATH.exists():
    # Fallback: try the worktree's own data dir (in case it does exist)
    from src.config import DB_PATH as _fallback_db  # noqa: E402
    DB_PATH = _fallback_db

# ── Output directories ────────────────────────────────────────────────────────
OUT_DIR    = Path(__file__).resolve().parent
CHARTS_DIR = OUT_DIR / "charts"
DATA_DIR   = OUT_DIR / "data"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

PERIODS_PER_YEAR = 52.0
DPI = 200

# ── Matplotlib style ──────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "#f8f9fa",
    "axes.grid":        True,
    "grid.color":       "#dddddd",
    "grid.linewidth":   0.7,
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "font.size":        10,
    "axes.titlesize":   11,
    "axes.labelsize":   10,
    "legend.fontsize":  9,
    "figure.titlesize": 14,
})

C = dict(
    primary   = "#2E86AB",
    secondary = "#A23B72",
    neutral   = "#888888",
    pos       = "#27AE60",
    neg       = "#E74C3C",
    orange    = "#F39C12",
)

CACHE_PATH = DATA_DIR / "_weekly_returns_cache.parquet"

# ══════════════════════════════════════════════════════════════════════════════
# Metric helpers
# ══════════════════════════════════════════════════════════════════════════════

def _sharpe(r: np.ndarray) -> float:
    if len(r) < 2 or np.std(r) < 1e-12:
        return 0.0
    return float(np.mean(r) / np.std(r, ddof=1) * np.sqrt(PERIODS_PER_YEAR))


def _cagr(r: np.ndarray) -> float:
    if len(r) == 0:
        return 0.0
    n_years = len(r) / PERIODS_PER_YEAR
    cum = float(np.exp(np.sum(r)))
    return float(cum ** (1.0 / n_years) - 1.0) if (cum > 0 and n_years > 0) else 0.0


def _maxdd(r: np.ndarray) -> float:
    nav = np.exp(np.cumsum(r))
    return float(np.min(nav / np.maximum.accumulate(nav) - 1.0))


def _calmar(cagr_: float, mdd_: float) -> float:
    return float(cagr_ / abs(mdd_)) if abs(mdd_) > 1e-8 else 0.0


def _sharpe_se(sr_ann: float, n: int) -> float:
    """Asymptotic SE of annualized Sharpe (Mertens 2002 / Lo 2002)."""
    sr_wk = sr_ann / np.sqrt(PERIODS_PER_YEAR)
    return float(np.sqrt((1.0 + 0.5 * sr_wk**2) / n) * np.sqrt(PERIODS_PER_YEAR))


def _bootstrap_sharpe_ci(r: np.ndarray, n_boot: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(42)
    boots = [_sharpe(rng.choice(r, size=len(r), replace=True)) for _ in range(n_boot)]
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _equity(r: np.ndarray, start: float = 1.0) -> np.ndarray:
    return start * np.exp(np.cumsum(r))


# ══════════════════════════════════════════════════════════════════════════════
# 0. Load returns (cached)
# ══════════════════════════════════════════════════════════════════════════════

def load_returns(force: bool = False) -> pd.Series:
    if not force and CACHE_PATH.exists():
        print("  [cache] Loading returns from cache...")
        s = pd.read_parquet(CACHE_PATH).squeeze()
        if not isinstance(s.index, pd.DatetimeIndex):
            s.index = pd.to_datetime(s.index)
        return s

    print("  [pipeline] Running full PRISM pipeline (~2-4 min)...")
    store = DataStore(DB_PATH)
    try:
        ohlcv = store.query("ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01")
        all_dates      = sorted(ohlcv.index.unique())
        cutoff_i       = int(len(all_dates) * IS_FRACTION)
        is_start       = str(all_dates[0].date() if hasattr(all_dates[0], "date") else all_dates[0])
        is_end         = str(all_dates[cutoff_i].date() if hasattr(all_dates[cutoff_i], "date") else all_dates[cutoff_i])
        fs             = FeatureStore(store, DEFAULT_SYMBOLS, is_start, is_end)
        weekly_rets    = _run_pipeline(fs, list(DEFAULT_SYMBOLS))
    finally:
        store.close()

    weekly_rets.to_frame("portfolio_return").to_parquet(CACHE_PATH)
    print(f"  [cache] Saved -> {CACHE_PATH.name}")
    return weekly_rets


# ══════════════════════════════════════════════════════════════════════════════
# 1. Rolling Sharpe Analysis
# ══════════════════════════════════════════════════════════════════════════════

def rolling_sharpe_analysis(rets: pd.Series) -> dict:
    r   = rets.values
    idx = rets.index
    n   = len(r)

    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    fig.suptitle("Rolling Annualized Sharpe Ratio (with 95% CI)", fontweight="bold")

    results = {}
    for ax, window, label in zip(axes, [26, 52], ["26-Week", "52-Week"]):
        sr_arr = np.array([_sharpe(r[i - window: i]) for i in range(window, n + 1)])
        se_arr = np.array([_sharpe_se(sr_arr[i], window) for i in range(len(sr_arr))])
        roll_idx = idx[window - 1:]    # final date of each window
        lo, hi   = sr_arr - 1.96 * se_arr, sr_arr + 1.96 * se_arr

        ax.axhline(0, color="black", lw=0.9, ls="--", alpha=0.5)
        ax.fill_between(roll_idx, lo, hi, alpha=0.18, color=C["primary"], label="95% CI (Mertens SE)")
        ax.plot(roll_idx, sr_arr, color=C["primary"], lw=1.6, label=f"{label} Rolling Sharpe")

        neg_mask = sr_arr < 0
        if np.any(neg_mask):
            ax.fill_between(roll_idx, sr_arr, 0, where=neg_mask,
                            color=C["neg"], alpha=0.35, label="SR < 0")

        pct_pos  = float(np.mean(sr_arr > 0)   * 100)
        pct_gt1  = float(np.mean(sr_arr > 1.0) * 100)
        worst_sr = float(np.min(sr_arr))
        best_sr  = float(np.max(sr_arr))
        worst_dt = roll_idx[int(np.argmin(sr_arr))]

        ax.set_title(
            f"{label} — {pct_pos:.0f}% SR>0 | {pct_gt1:.0f}% SR>1 | "
            f"Worst: {worst_sr:.2f} ({worst_dt.strftime('%Y-%m-%d')}) | "
            f"Best: {best_sr:.2f}"
        )
        ax.set_ylabel("Annualized Sharpe")
        ax.legend(loc="upper left")

        results[f"w{window}"] = dict(
            pct_positive=pct_pos,
            pct_above_1=pct_gt1,
            mean_sr=float(np.mean(sr_arr)),
            worst_sr=worst_sr,
            worst_date=str(worst_dt.date()),
            best_sr=best_sr,
            sr_series=sr_arr,
            idx=roll_idx,
        )

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    plt.xticks(rotation=30)
    plt.tight_layout()
    path = CHARTS_DIR / "01_rolling_sharpe.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    results["chart"] = str(path)
    print(f"  [OK] {path.name}")
    return results


# ══════════════════════════════════════════════════════════════════════════════
# 2. Subsample Stability
# ══════════════════════════════════════════════════════════════════════════════

def subsample_stability(rets: pd.Series) -> dict:
    r   = rets.values
    idx = rets.index
    n   = len(r)

    rows = []

    def _record(label, lo, hi):
        chunk = r[lo:hi]
        sr    = _sharpe(chunk)
        ci_lo, ci_hi = _bootstrap_sharpe_ci(chunk)
        cagr_ = _cagr(chunk)
        mdd_  = _maxdd(chunk)
        rows.append(dict(
            label=label, start=str(idx[lo].date()), end=str(idx[hi-1].date()),
            n_weeks=hi-lo, sharpe=sr, ci_lo=ci_lo, ci_hi=ci_hi,
            cagr=cagr_, max_dd=mdd_, calmar=_calmar(cagr_, mdd_),
        ))

    halves   = [(0, n//2), (n//2, n)]
    thirds   = [(0, n//3), (n//3, 2*n//3), (2*n//3, n)]
    quarters = [(0, n//4), (n//4, n//2), (n//2, 3*n//4), (3*n//4, n)]

    for i, (lo, hi) in enumerate(halves,   1): _record(f"H{i}/2", lo, hi)
    for i, (lo, hi) in enumerate(thirds,   1): _record(f"T{i}/3", lo, hi)
    for i, (lo, hi) in enumerate(quarters, 1): _record(f"Q{i}/4", lo, hi)

    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "subsample_stats.csv", index=False)

    h1, h2 = rows[0], rows[1]
    halves_overlap = not (h1["ci_hi"] < h2["ci_lo"] or h2["ci_hi"] < h1["ci_lo"])

    # ── Plot ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Subsample Stability Analysis (Halves / Thirds / Quarters)", fontweight="bold")

    palette = [C["primary"]]*2 + [C["secondary"]]*3 + [C["orange"]]*4
    xs = range(len(rows))
    metrics = ["sharpe", "cagr", "max_dd", "calmar"]
    mlabels = ["Annualized Sharpe (±95% bootstrap CI)", "CAGR", "Max Drawdown", "Calmar Ratio"]
    xlabels = [rw["label"] for rw in rows]

    for ax, metric, mlabel in zip(axes.flat, metrics, mlabels):
        vals = [rw[metric] for rw in rows]
        ax.bar(xs, vals, color=palette, alpha=0.82, edgecolor="white")
        if metric == "sharpe":
            ci_lo = np.array([rw["ci_lo"] for rw in rows])
            ci_hi = np.array([rw["ci_hi"] for rw in rows])
            vals_a = np.array(vals)
            ax.errorbar(xs, vals_a, yerr=[vals_a - ci_lo, ci_hi - vals_a],
                        fmt="none", color="black", capsize=4, lw=1.2)
        ax.axhline(0, color="black", lw=0.8, ls="--", alpha=0.6)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(xlabels, rotation=45, ha="right", fontsize=8)
        ax.set_title(mlabel, fontsize=10)

    fig.legend(handles=[
        Patch(facecolor=C["primary"],   label="Halves"),
        Patch(facecolor=C["secondary"], label="Thirds"),
        Patch(facecolor=C["orange"],    label="Quarters"),
    ], loc="lower center", ncol=3)
    plt.tight_layout(rect=[0, 0.04, 1, 1])

    path = CHARTS_DIR / "02_subsample_stability.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {path.name}")

    return dict(
        rows=rows, df=df, halves_overlap=halves_overlap,
        h1_sharpe=h1["sharpe"], h2_sharpe=h2["sharpe"],
        h1_ci=(h1["ci_lo"], h1["ci_hi"]), h2_ci=(h2["ci_lo"], h2["ci_hi"]),
        chart=str(path),
    )


# ══════════════════════════════════════════════════════════════════════════════
# 3. Walk-Forward OOS
# ══════════════════════════════════════════════════════════════════════════════

def walk_forward_oos(rets: pd.Series) -> dict:
    r   = rets.values
    idx = rets.index
    n   = len(r)

    MIN_TRAIN = 52
    FOLD_SIZE = 13

    folds = []
    train_end = MIN_TRAIN
    while train_end + FOLD_SIZE <= n:
        oos_s = train_end
        oos_e = min(train_end + FOLD_SIZE, n)
        oos_r = r[oos_s: oos_e]
        folds.append(dict(
            fold=len(folds) + 1,
            train_weeks=train_end,
            oos_start=str(idx[oos_s].date()),
            oos_end=str(idx[oos_e - 1].date()),
            oos_n=len(oos_r),
            is_sharpe=_sharpe(r[:train_end]),
            oos_sharpe=_sharpe(oos_r),
            oos_cagr=_cagr(oos_r),
            oos_ret_total=float(np.sum(oos_r)),
        ))
        train_end += FOLD_SIZE

    df_folds = pd.DataFrame(folds)
    df_folds.to_csv(DATA_DIR / "walkforward_folds.csv", index=False)

    # Sequential OOS equity curve (concatenated OOS periods)
    oos_rets_list, oos_idx_list = [], []
    train_end = MIN_TRAIN
    while train_end + FOLD_SIZE <= n:
        s, e = train_end, min(train_end + FOLD_SIZE, n)
        oos_rets_list.extend(r[s:e])
        oos_idx_list.extend(idx[s:e])
        train_end += FOLD_SIZE

    oos_r_arr  = np.array(oos_rets_list)
    oos_eq     = _equity(oos_r_arr)
    full_eq    = _equity(r)
    pct_pos    = float(np.mean(df_folds["oos_sharpe"] > 0) * 100)
    mean_sr    = float(df_folds["oos_sharpe"].mean())
    cum_oos_sr = _sharpe(oos_r_arr)

    # ── Plot ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.suptitle("Walk-Forward Out-of-Sample Validation (Expanding Window)", fontweight="bold")

    ax = axes[0]
    ax.plot(idx, full_eq, color=C["neutral"], lw=1.2, alpha=0.55, label="Full IS Equity Curve")
    if oos_idx_list:
        ax.plot(oos_idx_list, oos_eq, color=C["secondary"], lw=2.0,
                label=f"Sequential OOS Equity (SR={cum_oos_sr:.2f})")
    ax.set_ylabel("NAV (normalized to 1.0)")
    ax.set_title("Full IS vs Sequential OOS Equity Curves")
    ax.legend()

    ax = axes[1]
    fold_colors = [C["pos"] if s > 0 else C["neg"] for s in df_folds["oos_sharpe"]]
    ax.bar(df_folds["fold"], df_folds["oos_sharpe"], color=fold_colors, alpha=0.85, edgecolor="white")
    ax.axhline(0,       color="black", lw=0.8, ls="--")
    ax.axhline(mean_sr, color=C["primary"], lw=1.5, ls=":", label=f"Mean OOS SR = {mean_sr:.2f}")
    ax.set_xlabel("Walk-Forward Fold")
    ax.set_ylabel("Annualized Sharpe (OOS fold)")
    ax.set_title(
        f"Per-Fold OOS Sharpe — {pct_pos:.0f}% positive | "
        f"13-wk folds | min 52-wk training | n_folds={len(folds)}"
    )
    ax.legend()
    ax.set_xticks(df_folds["fold"].tolist())
    ax.set_xticklabels([f"F{i}\n{row.oos_start}" for i, row in df_folds.iterrows()],
                       fontsize=7, rotation=30)

    plt.tight_layout()
    path = CHARTS_DIR / "03_walkforward_oos.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {path.name}")

    return dict(
        n_folds=len(folds),
        pct_positive_folds=pct_pos,
        mean_oos_sharpe=mean_sr,
        cumulative_oos_sharpe=cum_oos_sr,
        oos_total_weeks=len(oos_r_arr),
        df=df_folds,
        chart=str(path),
    )


# ══════════════════════════════════════════════════════════════════════════════
# 4. Structural Break Detection
# ══════════════════════════════════════════════════════════════════════════════

def structural_break_detection(rets: pd.Series) -> dict:
    r   = rets.values
    idx = rets.index
    n   = len(r)

    # ── CUSUM (Brown-Durbin-Evans scaled version) ─────────────────────────────
    # CS_t = (1 / (σ√n)) × Σ_{i=1}^t (r_i − r̄)
    # Under H0 (no break) -> Brownian bridge; 5% critical value = 1.36 (KS)
    sigma       = float(np.std(r, ddof=1))
    cusum_raw   = np.cumsum(r - np.mean(r))
    cusum_sc    = cusum_raw / (sigma * np.sqrt(n))
    CRIT_5PCT   = 1.36
    CRIT_1PCT   = 1.63
    max_cusum   = float(np.max(np.abs(cusum_sc)))
    breach_5    = bool(max_cusum > CRIT_5PCT)
    breach_1    = bool(max_cusum > CRIT_1PCT)
    # Date of maximum deviation
    cusum_peak_i = int(np.argmax(np.abs(cusum_sc)))
    cusum_peak_date = idx[cusum_peak_i]

    # ── Chow / Quandt-Andrews Sup-F test ─────────────────────────────────────
    # F(k) = ((RSS_full − RSS1 − RSS2)/1) / ((RSS1 + RSS2)/(n−2))  [mean model]
    # We take sup F over k in [15%, 85%] of the sample (Andrews 1993 trimming).
    # Note: the p-value from F(1,n-2) is anti-conservative (multiple comparisons);
    # Andrews (1993) 5% critical value for sup-F with 15% trimming = 8.68.
    trim   = int(0.15 * n)
    rss_full = float(np.sum((r - np.mean(r)) ** 2))
    f_stats = []
    for k in range(trim, n - trim):
        r1, r2  = r[:k], r[k:]
        rss_sub = float(np.sum((r1 - np.mean(r1))**2) + np.sum((r2 - np.mean(r2))**2))
        f_stats.append((rss_full - rss_sub) / (rss_sub / (n - 2)))

    f_arr     = np.array(f_stats)
    argmax_f  = int(np.argmax(f_arr))
    k_star    = trim + argmax_f
    f_max     = float(f_arr[argmax_f])
    p_chow_f  = float(1 - stats.f.cdf(f_max, 1, n - 2))   # anti-conservative
    break_dt  = idx[k_star]
    ANDREWS_5PCT = 8.68  # Andrews (1993) Table 1, q=1, trimming 0.15
    sig_andrews  = bool(f_max > ANDREWS_5PCT)
    crit_f_5pct  = float(stats.f.ppf(0.95, 1, n - 2))

    top3_idx = np.argsort(f_arr)[-3:][::-1]
    top3_breaks = [
        {"date": str(idx[trim + int(i)].date()), "f_stat": float(f_arr[i])}
        for i in top3_idx
    ]

    pd.DataFrame({
        "date":   [str(idx[trim + i].date()) for i in range(len(f_stats))],
        "chow_f": f_stats,
    }).to_csv(DATA_DIR / "structural_breaks_chow.csv", index=False)

    # ── Plot ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.suptitle("Structural Break Detection", fontweight="bold")

    ax = axes[0]
    ax.plot(idx, cusum_sc, color=C["primary"], lw=1.5, label="Scaled CUSUM")
    ax.axhline( CRIT_5PCT, color=C["neg"], lw=1.2, ls="--", alpha=0.8, label=f"±5% critical (1.36)")
    ax.axhline(-CRIT_5PCT, color=C["neg"], lw=1.2, ls="--", alpha=0.8)
    ax.axhline( CRIT_1PCT, color=C["neg"], lw=1.0, ls=":",  alpha=0.55, label=f"±1% critical (1.63)")
    ax.axhline(-CRIT_1PCT, color=C["neg"], lw=1.0, ls=":",  alpha=0.55)
    ax.axhline(0,          color="black",  lw=0.6, alpha=0.4)
    ax.fill_between(idx, -CRIT_5PCT, CRIT_5PCT, alpha=0.07, color=C["pos"])
    ax.axvline(cusum_peak_date, color=C["orange"], lw=1.2, ls="--", alpha=0.7,
               label=f"Max deviation {cusum_peak_date.strftime('%Y-%m-%d')} ({cusum_sc[cusum_peak_i]:.3f})")
    ax.set_ylabel("Scaled CUSUM")
    ax.set_title(
        f"CUSUM of Demeaned Returns — Max={max_cusum:.3f} | "
        f"5% breach: {breach_5} | 1% breach: {breach_1}"
    )
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[1]
    cand_dates = [idx[trim + i] for i in range(len(f_stats))]
    ax.plot(cand_dates, f_arr, color=C["primary"], lw=1.2, label="Chow F-statistic")
    ax.axvline(break_dt, color=C["neg"], lw=1.5, ls="--",
               label=f"SupF at {break_dt.strftime('%Y-%m-%d')} (F={f_max:.2f}, F-dist p={p_chow_f:.3f})")
    ax.axhline(ANDREWS_5PCT, color=C["orange"], lw=1.0, ls="--",
               label=f"Andrews (1993) 5% crit = {ANDREWS_5PCT}")
    ax.axhline(crit_f_5pct,  color=C["neutral"], lw=0.8, ls=":",
               label=f"F(1,n-2) 5% crit = {crit_f_5pct:.2f} [anti-conservative]")
    ax.set_ylabel("Chow F-Statistic")
    ax.set_xlabel("Candidate Breakpoint Date")
    ax.set_title(
        f"Quandt-Andrews SupF Test — Max breakpoint: {break_dt.strftime('%Y-%m-%d')} | "
        f"Significant (Andrews): {sig_andrews}"
    )
    ax.legend(loc="upper left", fontsize=8)

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    plt.xticks(rotation=30)
    plt.tight_layout()
    path = CHARTS_DIR / "04_structural_breaks.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {path.name}")

    return dict(
        cusum_max=max_cusum,
        cusum_breach_5pct=breach_5,
        cusum_breach_1pct=breach_1,
        cusum_peak_date=str(cusum_peak_date.date()),
        chow_break_date=str(break_dt.date()),
        chow_f_max=f_max,
        chow_p_f_dist=p_chow_f,
        sig_andrews_5pct=sig_andrews,
        andrews_crit_5pct=ANDREWS_5PCT,
        top_breaks=top3_breaks,
        chart=str(path),
    )


# ══════════════════════════════════════════════════════════════════════════════
# 5. Performance Decay Analysis
# ══════════════════════════════════════════════════════════════════════════════

def performance_decay_analysis(rets: pd.Series,
                                sr26: np.ndarray,
                                idx26: pd.DatetimeIndex) -> dict:
    t = np.arange(len(sr26), dtype=float)
    slope, intercept, r_val, p_val, _ = stats.linregress(t, sr26)
    r2         = r_val ** 2
    trend_sig  = bool(p_val < 0.05)
    decay_sig  = bool(slope < 0 and p_val < 0.05)
    half_life  = float(-intercept / slope) if (slope < 0 and intercept > 0) else None

    # EWMA return (λ=0.97)
    lam   = 0.97
    r_raw = rets.values
    ewma  = np.zeros(len(r_raw))
    ewma[0] = r_raw[0]
    for i in range(1, len(r_raw)):
        ewma[i] = lam * ewma[i-1] + (1 - lam) * r_raw[i]

    # EWMA Sharpe: rolling 52-week estimate
    ewma_sr_52 = np.array([
        _sharpe(ewma[max(0, i-52):i]) for i in range(1, len(ewma)+1)
    ])

    # ── Plot ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.suptitle("Performance Decay Analysis", fontweight="bold")

    ax = axes[0]
    ax.plot(idx26, sr26, color=C["primary"], lw=1.4, alpha=0.8, label="26-Week Rolling Sharpe")
    trend_col = C["neg"] if slope < 0 else C["pos"]
    ax.plot(idx26, slope * t + intercept, color=trend_col, lw=2.0, ls="--",
            label=f"OLS Trend: slope={slope:.4f}/wk, p={p_val:.3f}, R²={r2:.3f}")
    ax.axhline(0, color="black", lw=0.7, ls="--", alpha=0.5)
    ax.set_ylabel("Annualized Sharpe")
    ax.set_title(
        f"Decay Test — slope={slope:.4f}/wk ({slope*52:.3f}/yr) | "
        f"p={p_val:.3f} | {'SIGNIFICANT' if trend_sig else 'not significant'} | R²={r2:.3f}"
        + (f" | half-life={half_life:.0f}wks" if half_life else "")
    )
    ax.legend()

    ax = axes[1]
    ax.plot(rets.index, ewma * 100, color=C["secondary"], lw=1.4,
            label=f"EWMA Weekly Return (λ={lam})")
    ax.axhline(0, color="black", lw=0.8, ls="--", alpha=0.5)
    ax.set_ylabel("EWMA Weekly Log-Return (%)")
    ax.set_title("Exponentially-Weighted Return — Visual Signal Persistence Check")
    ax.legend()

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    plt.xticks(rotation=30)
    plt.tight_layout()
    path = CHARTS_DIR / "05_performance_decay.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {path.name}")

    return dict(
        slope_per_week=float(slope),
        slope_per_year=float(slope * 52),
        intercept=float(intercept),
        p_value=float(p_val),
        r_squared=float(r2),
        trend_significant=trend_sig,
        decay_significant=decay_sig,
        half_life_weeks=half_life,
        chart=str(path),
    )


# ══════════════════════════════════════════════════════════════════════════════
# 6. Drawdown Duration Analysis
# ══════════════════════════════════════════════════════════════════════════════

def drawdown_duration_analysis(rets: pd.Series) -> dict:
    r      = rets.values
    idx    = rets.index
    n      = len(r)
    equity = _equity(r)
    hwm    = np.maximum.accumulate(equity)
    dd_s   = equity / hwm - 1.0

    # State-machine drawdown event extraction (threshold: >0.5% depth to qualify)
    MIN_DEPTH = 0.005
    events    = []
    in_dd     = False
    last_hwm  = 0    # index of last time equity was at HWM
    trough_i  = 0
    peak_i    = 0

    for i in range(1, n):
        # Track last HWM index
        if dd_s[i] >= -0.0001:
            if in_dd:
                # Recovery
                events.append(dict(
                    peak_date=str(idx[peak_i].date()),
                    trough_date=str(idx[trough_i].date()),
                    recovery_date=str(idx[i].date()),
                    peak_to_trough_weeks=int(trough_i - peak_i),
                    trough_to_recovery_weeks=int(i - trough_i),
                    total_duration_weeks=int(i - peak_i),
                    depth=float(dd_s[trough_i]),
                    recovered=True,
                ))
                in_dd = False
            last_hwm = i
        else:
            if not in_dd and dd_s[i] < -MIN_DEPTH:
                in_dd   = True
                peak_i  = last_hwm
                trough_i = i
            elif in_dd and equity[i] < equity[trough_i]:
                trough_i = i

    # Still in drawdown at end
    if in_dd:
        events.append(dict(
            peak_date=str(idx[peak_i].date()),
            trough_date=str(idx[trough_i].date()),
            recovery_date=None,
            peak_to_trough_weeks=int(trough_i - peak_i),
            trough_to_recovery_weeks=None,
            total_duration_weeks=int(n - 1 - peak_i),
            depth=float(dd_s[trough_i]),
            recovered=False,
        ))

    df_dd = pd.DataFrame(events) if events else pd.DataFrame()
    if not df_dd.empty:
        df_dd.to_csv(DATA_DIR / "drawdown_table.csv", index=False)

    depths     = [e["depth"] for e in events]
    durations  = [e["peak_to_trough_weeks"] for e in events]
    rec_times  = [e["trough_to_recovery_weeks"] for e in events if e["trough_to_recovery_weeks"] is not None]
    worst_e    = min(events, key=lambda e: e["depth"]) if events else None
    longest_e  = max(events, key=lambda e: e["peak_to_trough_weeks"]) if events else None
    longest_rec = max([e for e in events if e["trough_to_recovery_weeks"] is not None],
                      key=lambda e: e["trough_to_recovery_weeks"]) if rec_times else None

    # ── Plot ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(3, 1, figsize=(14, 14))
    fig.suptitle("Drawdown Duration Analysis", fontweight="bold")

    ax = axes[0]
    ax.plot(idx, equity, color=C["primary"], lw=1.5, label="Equity Curve")
    ax.plot(idx, hwm,    color=C["neutral"], lw=0.9, ls="--", alpha=0.6, label="High-Water Mark")
    ax.set_ylabel("NAV (norm.)")
    ax.set_title("Equity Curve vs High-Water Mark")
    ax.legend()

    ax = axes[1]
    ax.fill_between(idx, dd_s * 100, 0, where=dd_s < 0,
                    color=C["neg"], alpha=0.6, label="Drawdown %")
    ax.axhline(0, color="black", lw=0.6)
    if worst_e:
        worst_dt = pd.Timestamp(worst_e["trough_date"])
        worst_lvl = float(dd_s[list(idx).index(worst_dt) if worst_dt in idx
                               else np.argmin(dd_s)]) * 100
        ax.annotate(
            f"Worst: {worst_e['depth']*100:.1f}%\n{worst_e['trough_date']}",
            xy=(pd.Timestamp(worst_e["trough_date"]), worst_lvl),
            xytext=(pd.Timestamp(worst_e["trough_date"]), worst_lvl * 0.6),
            fontsize=8, color=C["neg"],
            arrowprops=dict(arrowstyle="->", color=C["neg"], lw=0.8),
        )
    ax.set_ylabel("Drawdown (%)")
    ax.set_title(f"Underwater Chart — Max DD: {np.min(dd_s)*100:.1f}% | "
                 f"n events (>0.5%): {len(events)}")
    ax.legend()

    ax = axes[2]
    if events:
        d_pct = [abs(e["depth"]) * 100 for e in events]
        colors_e = [C["neg"] if not e["recovered"] else C["primary"] for e in events]
        ax.scatter(durations, d_pct, color=colors_e, s=70, alpha=0.85,
                   edgecolors="white", lw=0.5)
        for i_e, e in enumerate(events):
            ax.annotate(f"{e['peak_date'][:7]}",
                        xy=(durations[i_e], d_pct[i_e]),
                        xytext=(durations[i_e] + 0.1, d_pct[i_e] + 0.05),
                        fontsize=6, alpha=0.7)
    ax.set_xlabel("Peak-to-Trough Duration (weeks)")
    ax.set_ylabel("Drawdown Depth (%)")
    ax.set_title("Drawdown Events: Depth vs. Duration  (red = unrecovered)")

    for ax in axes[:2]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    plt.xticks(rotation=30)
    plt.tight_layout()
    path = CHARTS_DIR / "06_drawdown_duration.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {path.name}")

    return dict(
        n_drawdowns=len(events),
        unrecovered=sum(1 for e in events if not e["recovered"]),
        worst_depth=float(min(depths)) if depths else 0.0,
        avg_depth=float(np.mean(depths)) if depths else 0.0,
        max_duration_weeks=int(max(durations)) if durations else 0,
        avg_duration_weeks=float(np.mean(durations)) if durations else 0.0,
        max_recovery_weeks=int(max(rec_times)) if rec_times else 0,
        avg_recovery_weeks=float(np.mean(rec_times)) if rec_times else 0.0,
        worst_event=worst_e,
        longest_dd_event=longest_e,
        longest_rec_event=longest_rec,
        df=df_dd,
        chart=str(path),
    )


# ══════════════════════════════════════════════════════════════════════════════
# 7. Seasonality Analysis
# ══════════════════════════════════════════════════════════════════════════════

def seasonality_analysis(rets: pd.Series) -> dict:
    monthly   = rets.resample("ME").sum()
    quarterly = rets.resample("QE").sum()

    mdf = monthly.to_frame("ret")
    mdf["month"]   = mdf.index.month
    mdf["quarter"] = mdf.index.quarter
    mdf["year"]    = mdf.index.year

    month_stats = (mdf.groupby("month")["ret"]
                   .agg(["mean", "std", "count"])
                   .reset_index())
    month_stats["sharpe"]      = month_stats["mean"] / month_stats["std"] * np.sqrt(12)
    month_stats["pct_positive"] = (mdf.groupby("month")["ret"]
                                   .apply(lambda x: (x > 0).mean())
                                   .values)

    q_stats = (mdf.groupby("quarter")["ret"]
               .agg(["mean", "std", "count"])
               .reset_index())
    q_stats["sharpe"] = q_stats["mean"] / q_stats["std"] * np.sqrt(4)

    # Kruskal-Wallis across 12 months and 4 quarters
    m_groups = [mdf[mdf["month"]   == m]["ret"].values for m in range(1, 13)]
    m_groups = [g for g in m_groups if len(g) > 1]
    q_groups = [mdf[mdf["quarter"] == q]["ret"].values for q in range(1, 5)]
    q_groups = [g for g in q_groups if len(g) > 1]

    kw_m_stat, kw_m_p = stats.kruskal(*m_groups) if len(m_groups) >= 3 else (float("nan"), float("nan"))
    kw_q_stat, kw_q_p = stats.kruskal(*q_groups) if len(q_groups) >= 3 else (float("nan"), float("nan"))

    # Year × Month pivot for heatmap
    pivot = mdf.pivot(index="year", columns="month", values="ret") * 100

    month_stats.to_csv(DATA_DIR / "seasonality_monthly_stats.csv", index=False)
    q_stats.to_csv(    DATA_DIR / "seasonality_quarterly_stats.csv", index=False)

    MNAMES = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    best_m  = int(month_stats.loc[month_stats["mean"].idxmax(), "month"])
    worst_m = int(month_stats.loc[month_stats["mean"].idxmin(), "month"])
    best_q  = int(q_stats.loc[q_stats["mean"].idxmax(), "quarter"])
    worst_q = int(q_stats.loc[q_stats["mean"].idxmin(), "quarter"])

    # ── Plot ─────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 14))
    gs  = GridSpec(3, 2, figure=fig, hspace=0.50, wspace=0.35)
    fig.suptitle("Seasonality Analysis", fontweight="bold")

    # Monthly mean return
    ax1 = fig.add_subplot(gs[0, 0])
    col_m = [C["pos"] if v > 0 else C["neg"] for v in month_stats["mean"]]
    ax1.bar(MNAMES, month_stats["mean"] * 100, color=col_m, alpha=0.82, edgecolor="white")
    ax1.axhline(0, color="black", lw=0.7, ls="--")
    ax1.set_title(f"Mean Monthly Return (KW H={kw_m_stat:.2f}, p={kw_m_p:.3f})", fontsize=10)
    ax1.set_ylabel("Mean Return (%)")

    # Monthly % positive
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.bar(MNAMES, month_stats["pct_positive"] * 100, color=C["primary"], alpha=0.82, edgecolor="white")
    ax2.axhline(50, color="black", lw=0.7, ls="--", alpha=0.5)
    ax2.set_title("% Positive Months", fontsize=10)
    ax2.set_ylabel("% Positive")

    # Quarterly mean return
    ax3 = fig.add_subplot(gs[1, 0])
    col_q = [C["pos"] if v > 0 else C["neg"] for v in q_stats["mean"]]
    ax3.bar(["Q1","Q2","Q3","Q4"], q_stats["mean"] * 100, color=col_q, alpha=0.82, edgecolor="white")
    ax3.axhline(0, color="black", lw=0.7, ls="--")
    ax3.set_title(f"Mean Quarterly Return (KW H={kw_q_stat:.2f}, p={kw_q_p:.3f})", fontsize=10)
    ax3.set_ylabel("Mean Return (%)")

    # Year × Month heatmap
    ax4 = fig.add_subplot(gs[1:, 1])
    if not pivot.empty:
        vmax = float(np.nanpercentile(np.abs(pivot.values), 95))
        im   = ax4.imshow(pivot.values, aspect="auto", cmap="RdYlGn", vmin=-vmax, vmax=vmax)
        ax4.set_xticks(range(len(pivot.columns)))
        ax4.set_xticklabels([MNAMES[m-1] for m in pivot.columns], fontsize=8)
        ax4.set_yticks(range(len(pivot.index)))
        ax4.set_yticklabels([str(y) for y in pivot.index], fontsize=8)
        for yi, year in enumerate(pivot.index):
            for xi, month in enumerate(pivot.columns):
                val = pivot.loc[year, month]
                if not np.isnan(val):
                    ax4.text(xi, yi, f"{val:.1f}", ha="center", va="center",
                             fontsize=6, color="black" if abs(val) < vmax*0.6 else "white")
        plt.colorbar(im, ax=ax4, label="Monthly Return (%)")
        ax4.set_title("Year × Month Return Heatmap", fontsize=10)

    # Quarterly return distribution
    ax5 = fig.add_subplot(gs[2, 0])
    for qg, ql in zip(q_groups, ["Q1","Q2","Q3","Q4"]):
        ax5.hist(qg * 100, bins=8, alpha=0.55, label=ql)
    ax5.axvline(0, color="black", lw=0.8, ls="--")
    ax5.set_title("Monthly Return Distribution by Quarter", fontsize=10)
    ax5.set_xlabel("Monthly Return (%)")
    ax5.legend(fontsize=8)

    path = CHARTS_DIR / "07_seasonality.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {path.name}")

    return dict(
        kw_monthly_stat=float(kw_m_stat),
        kw_monthly_p=float(kw_m_p),
        kw_quarterly_stat=float(kw_q_stat),
        kw_quarterly_p=float(kw_q_p),
        monthly_seasonal=bool(kw_m_p < 0.05),
        quarterly_seasonal=bool(kw_q_p < 0.05),
        best_month=best_m, worst_month=worst_m,
        best_quarter=best_q, worst_quarter=worst_q,
        month_stats=month_stats,
        q_stats=q_stats,
        chart=str(path),
    )


# ══════════════════════════════════════════════════════════════════════════════
# Master report
# ══════════════════════════════════════════════════════════════════════════════

def _write_report(rets, rs, ss, wf, sb, pd_, dd, sea) -> str:  # noqa: PD002
    r   = rets.values
    n   = len(r)
    MNAMES = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

    lines = [
        "=" * 72,
        "PRISM TEMPORAL STABILITY & WALK-FORWARD REPORT",
        f"Generated : {datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%S')} UTC",
        f"IS Period : {rets.index[0].date()} -> {rets.index[-1].date()}",
        f"N obs     : {n} weekly periods",
        f"Full-period: Sharpe {_sharpe(r):.3f} | CAGR {_cagr(r)*100:.1f}% | "
        f"MaxDD {_maxdd(r)*100:.1f}%",
        "=" * 72,
        "",
        "─" * 72,
        "1. ROLLING SHARPE",
        "─" * 72,
    ]
    for wk, key in [(26, "w26"), (52, "w52")]:
        d = rs[key]
        lines += [
            f"  {wk}-week window:",
            f"    % periods SR > 0 : {d['pct_positive']:.1f}%",
            f"    % periods SR > 1 : {d['pct_above_1']:.1f}%",
            f"    Mean rolling SR  : {d['mean_sr']:.3f}",
            f"    Worst rolling SR : {d['worst_sr']:.3f}  ({d['worst_date']})",
            f"    Best rolling SR  : {d['best_sr']:.3f}",
            "",
        ]

    lines += [
        "─" * 72,
        "2. SUBSAMPLE STABILITY",
        "─" * 72,
        f"  H1 Sharpe: {ss['h1_sharpe']:+.3f}  95%CI [{ss['h1_ci'][0]:+.2f}, {ss['h1_ci'][1]:+.2f}]",
        f"  H2 Sharpe: {ss['h2_sharpe']:+.3f}  95%CI [{ss['h2_ci'][0]:+.2f}, {ss['h2_ci'][1]:+.2f}]",
        f"  CI overlap: {ss['halves_overlap']}  "
        f"({'NOT statistically different at 95%' if ss['halves_overlap'] else '*** STATISTICALLY DIFFERENT ***'})",
        "",
    ]
    for row in ss["rows"]:
        lines.append(
            f"  {row['label']:8s}  SR={row['sharpe']:+.3f} [{row['ci_lo']:+.2f},{row['ci_hi']:+.2f}]  "
            f"CAGR={row['cagr']*100:+.1f}%  MaxDD={row['max_dd']*100:.1f}%  "
            f"Calmar={row['calmar']:.2f}  n={row['n_weeks']}wks"
        )

    lines += [
        "",
        "─" * 72,
        "3. WALK-FORWARD OOS  (return-series splits, fixed parameters)",
        "─" * 72,
        f"  N folds              : {wf['n_folds']}  (13-wk folds, min 52-wk training)",
        f"  Total OOS weeks      : {wf['oos_total_weeks']}",
        f"  % folds SR > 0       : {wf['pct_positive_folds']:.0f}%",
        f"  Mean per-fold SR     : {wf['mean_oos_sharpe']:.3f}",
        f"  Cumulative OOS SR    : {wf['cumulative_oos_sharpe']:.3f}",
        "",
        "  Per-fold detail (note: 13-obs SR has SE≈2 — individual folds are very noisy):",
    ]
    for _, row in wf["df"].iterrows():
        lines.append(
            f"    Fold {int(row['fold']):2d}: {row['oos_start']}->{row['oos_end']}  "
            f"IS_SR={row['is_sharpe']:+.2f}  OOS_SR={row['oos_sharpe']:+.2f}  "
            f"OOS_CAGR={row['oos_cagr']*100:+.1f}%"
        )

    lines += [
        "",
        "─" * 72,
        "4. STRUCTURAL BREAKS",
        "─" * 72,
        f"  CUSUM max scaled stat : {sb['cusum_max']:.3f}  "
        f"(5% critical=1.36, 1% critical=1.63)",
        f"  Peak CUSUM at         : {sb['cusum_peak_date']}",
        f"  5% breach             : {sb['cusum_breach_5pct']}",
        f"  1% breach             : {sb['cusum_breach_1pct']}",
        f"  Chow SupF max         : {sb['chow_f_max']:.3f}  at {sb['chow_break_date']}",
        f"  F-dist p-value        : {sb['chow_p_f_dist']:.4f}  [anti-conservative; use Andrews]",
        f"  Andrews (1993) crit   : {sb['andrews_crit_5pct']}  (5%, trimming 15%)",
        f"  Significant (Andrews) : {sb['sig_andrews_5pct']}",
        "  Top-3 candidate breakpoints:",
    ]
    for b in sb["top_breaks"]:
        lines.append(f"    {b['date']}  F={b['f_stat']:.3f}")

    lines += [
        "",
        "─" * 72,
        "5. PERFORMANCE DECAY",
        "─" * 72,
        f"  OLS slope (per week) : {pd_['slope_per_week']:.5f}",
        f"  OLS slope (per year) : {pd_['slope_per_year']:.3f} Sharpe units/yr",
        f"  p-value              : {pd_['p_value']:.4f}",
        f"  R²                   : {pd_['r_squared']:.4f}",
        f"  Trend significant    : {pd_['trend_significant']}  (p<0.05)",
        f"  Negative decay sig.  : {pd_['decay_significant']}",
    ]
    if pd_["half_life_weeks"]:
        lines.append(
            f"  Half-life to SR=0    : {pd_['half_life_weeks']:.0f} weeks "
            f"({pd_['half_life_weeks']/52:.1f} years)"
        )

    lines += [
        "",
        "─" * 72,
        "6. DRAWDOWN DURATION",
        "─" * 72,
        f"  Total events (>0.5%) : {dd['n_drawdowns']}",
        f"  Unrecovered at end   : {dd['unrecovered']}",
        f"  Worst depth          : {dd['worst_depth']*100:.1f}%",
        f"  Avg depth            : {dd['avg_depth']*100:.1f}%",
        f"  Max peak->trough      : {dd['max_duration_weeks']} weeks",
        f"  Avg peak->trough      : {dd['avg_duration_weeks']:.1f} weeks",
        f"  Max trough->recovery  : {dd['max_recovery_weeks']} weeks",
        f"  Avg trough->recovery  : {dd['avg_recovery_weeks']:.1f} weeks",
    ]
    if dd["worst_event"]:
        e = dd["worst_event"]
        lines.append(
            f"  Worst event          : peak {e['peak_date']} -> trough {e['trough_date']} "
            f"({e['depth']*100:.1f}%) -> "
            + (f"recovery {e['recovery_date']}" if e["recovery_date"] else "NOT YET RECOVERED")
        )
    if dd["longest_dd_event"]:
        e = dd["longest_dd_event"]
        lines.append(
            f"  Longest DD event     : {e['peak_to_trough_weeks']} weeks peak->trough "
            f"({e['peak_date']} -> {e['trough_date']})"
        )

    lines += [
        "",
        "─" * 72,
        "7. SEASONALITY",
        "─" * 72,
        f"  Kruskal-Wallis (months)   : H={sea['kw_monthly_stat']:.3f}  "
        f"p={sea['kw_monthly_p']:.4f}  "
        f"{'*** SIGNIFICANT ***' if sea['monthly_seasonal'] else 'not significant'}",
        f"  Kruskal-Wallis (quarters) : H={sea['kw_quarterly_stat']:.3f}  "
        f"p={sea['kw_quarterly_p']:.4f}  "
        f"{'*** SIGNIFICANT ***' if sea['quarterly_seasonal'] else 'not significant'}",
        f"  Best month  : {MNAMES[sea['best_month']-1]}",
        f"  Worst month : {MNAMES[sea['worst_month']-1]}",
        f"  Best quarter: Q{sea['best_quarter']}   "
        f"Worst quarter: Q{sea['worst_quarter']}",
        "",
        "  Monthly stats (mean ret%, SR_ann, % positive):",
    ]
    for _, row in sea["month_stats"].iterrows():
        lines.append(
            f"    {MNAMES[int(row['month'])-1]:4s} "
            f"mean={row['mean']*100:+.2f}%  "
            f"SR={row['sharpe']:+.2f}  "
            f"pos={row['pct_positive']*100:.0f}%  "
            f"n={int(row['count'])}"
        )

    files_generated = [
        f"  charts/{CHARTS_DIR.name}/01_rolling_sharpe.png",
        f"  charts/{CHARTS_DIR.name}/02_subsample_stability.png",
        f"  charts/{CHARTS_DIR.name}/03_walkforward_oos.png",
        f"  charts/{CHARTS_DIR.name}/04_structural_breaks.png",
        f"  charts/{CHARTS_DIR.name}/05_performance_decay.png",
        f"  charts/{CHARTS_DIR.name}/06_drawdown_duration.png",
        f"  charts/{CHARTS_DIR.name}/07_seasonality.png",
        f"  data/subsample_stats.csv",
        f"  data/walkforward_folds.csv",
        f"  data/structural_breaks_chow.csv",
        f"  data/drawdown_table.csv",
        f"  data/seasonality_monthly_stats.csv",
        f"  data/seasonality_quarterly_stats.csv",
        f"  data/_weekly_returns_cache.parquet",
        f"  temporal_stability_report.txt",
    ]
    lines += [
        "",
        "=" * 72,
        "FILES GENERATED",
        "=" * 72,
        f"  Root: {OUT_DIR}",
    ] + files_generated + ["=" * 72]

    report = "\n".join(lines)
    (OUT_DIR / "temporal_stability_report.txt").write_text(report, encoding="utf-8")
    return report


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    force = "--force" in sys.argv
    print("\n" + "=" * 60)
    print("PRISM Temporal Stability Analysis")
    print("=" * 60)

    print("\n[0] Loading returns...")
    rets = load_returns(force=force)
    r    = rets.values
    print(f"    {len(rets)} weekly returns: {rets.index[0].date()} -> {rets.index[-1].date()}")
    print(f"    Sharpe {_sharpe(r):.3f} | CAGR {_cagr(r)*100:.1f}% | MaxDD {_maxdd(r)*100:.1f}%")

    print("\n[1] Rolling Sharpe Analysis...")
    rs_res = rolling_sharpe_analysis(rets)
    sr26   = rs_res["w26"]["sr_series"]
    idx26  = rs_res["w26"]["idx"]

    print("\n[2] Subsample Stability...")
    ss_res = subsample_stability(rets)

    print("\n[3] Walk-Forward OOS...")
    wf_res = walk_forward_oos(rets)

    print("\n[4] Structural Break Detection...")
    sb_res = structural_break_detection(rets)

    print("\n[5] Performance Decay Analysis...")
    pd_res = performance_decay_analysis(rets, sr26, idx26)

    print("\n[6] Drawdown Duration Analysis...")
    dd_res = drawdown_duration_analysis(rets)

    print("\n[7] Seasonality Analysis...")
    sea_res = seasonality_analysis(rets)

    print("\n[8] Writing report...")
    report = _write_report(rets, rs_res, ss_res, wf_res,
                           sb_res, pd_res, dd_res, sea_res)

    # Write to stdout safely (Windows terminal may be cp1252)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    try:
        print("\n" + report)
    except UnicodeEncodeError:
        sys.stdout.buffer.write(("\n" + report).encode("utf-8", errors="replace") + b"\n")
    print(f"\n[OK] All outputs saved to: {OUT_DIR}")

    # Wiki ingest
    try:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
        from src.wiki.ingest import ingest
        ingest(source="analysis", module="temporal_stability")
    except Exception as _e:
        print(f"[wiki] ingest skipped: {_e}", file=sys.stderr)


if __name__ == "__main__":
    main()
