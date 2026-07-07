"""F21 — weekly Sharpe by macro regime, on the deck's canonical $1MM return series.

Reproducible replacement for the orphaned f21_conditional_performance.png (which was on a
stale flat-cost basis, overall SR 0.951). Reads the canonical weekly returns from is_backtest.json
(combined_e2_bv26, empirical $1MM — same series as the headline, Sharpe 0.80), buckets them by the
same macro conditioning as analysis/seminar/conditional_performance.py (VIX terciles, DXY weekly
direction, recession-prob median split, 10y real-yield weekly-diff sign, own regime), and plots the
per-bucket annualised Sharpe. Convention: arithmetic Sharpe on simple weekly returns (deck default).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import dataload  # noqa: E402
import style  # noqa: E402
from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402

RULE = "W-SUN"
MIN_N = 25  # minimum weeks for a reported bucket


def _ann_sharpe(simple: pd.Series) -> float:
    s = simple.dropna()
    if len(s) < 2 or s.std() == 0:
        return float("nan")
    return float(s.mean() / s.std() * np.sqrt(52))


def _macro_to_weekly(daily: pd.Series, widx: pd.DatetimeIndex) -> pd.Series:
    daily = daily.copy()
    daily.index = pd.to_datetime(daily.index)
    ff = daily.sort_index().ffill(limit=5)
    return ff.resample(RULE).last().reindex(widx, method="ffill")


def _bucket(simple: pd.Series, mask: pd.Series) -> tuple[float, int]:
    sub = simple.loc[simple.index.intersection(mask[mask.fillna(False)].index)]
    n = len(sub)
    return (_ann_sharpe(sub) if n >= MIN_N else float("nan")), n


def main() -> None:
    style.apply_style()
    isb = dataload.load("is_backtest")
    wlog = pd.Series(isb["weekly_returns"]); wlog.index = pd.to_datetime(wlog.index)
    # rf = 0 convention
    weekly = np.expm1(wlog.sort_index()).dropna()   # simple weekly returns
    widx = weekly.index
    overall = _ann_sharpe(weekly)

    store = DataStore(str(DB_PATH))
    fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start="2019-11-01", end="2026-06-26")

    vix = _macro_to_weekly(fs.vix(), widx)
    t33, t67 = vix.quantile(1 / 3), vix.quantile(2 / 3)
    dxy_ret = _macro_to_weekly(fs.dxy(), widx).pct_change()
    rec = _macro_to_weekly(fs.recession_prob(), widx); rec_med = rec.median()
    tips_diff = _macro_to_weekly(fs.tips_10y(), widx).diff()

    # one color per macro-factor group — distinguishes the four groups at a glance
    # (previously all-ACCENT with only alternating background shading to divide them).
    # Stays within the blue/black/white/gray brand palette; avoids red (loss) reading
    # on positive recession buckets.
    groups = [
        ("VIX", style.ACCENT, [("low", vix < t33), ("mid", (vix >= t33) & (vix < t67)), ("high", vix >= t67)]),
        ("Dollar", style.BTC, [("DXY up", dxy_ret > 0), ("DXY down", dxy_ret <= 0)]),
        ("Recession", style.AMBER, [("low", rec <= rec_med), ("high", rec > rec_med)]),
        ("Real yield", style.SPY, [("rising", tips_diff > 0), ("falling", tips_diff <= 0)]),
    ]

    group_spans = []
    labels, vals, ns, colors, seps = [], [], [], [], []
    x = 0
    for gi, (gname, gcol, buckets) in enumerate(groups):
        gstart = x
        if gi: seps.append(x - 0.5)
        for blabel, mask in buckets:
            sh, n = _bucket(weekly, mask)
            labels.append(blabel); vals.append(sh); ns.append(n); colors.append(gcol); x += 1
        group_spans.append((gstart - 0.5, x - 0.5, gi))

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10.5, 7.0))   # taller aspect to fill the macro-regimes slide half-column
    xs = np.arange(len(vals))
    # alternating background bands visually segment the macro-factor groups
    for gx0, gx1, gi in group_spans:
        if gi % 2 == 1:
            ax.axvspan(gx0, gx1, color=style.GRID, alpha=0.6, lw=0, zorder=0)
    ax.bar(xs, vals, 0.72, color=colors, zorder=3)
    ax.axhline(0.0, color=style.MUTED, lw=1.0, zorder=2)
    ax.axhline(overall, color=style.INK, lw=1.2, ls="--", zorder=2)
    ax.annotate(f"Overall Sharpe {overall:.2f}", (len(vals) - 0.5, overall), ha="right", va="bottom",
                fontsize=9, color=style.INK, xytext=(0, 3), textcoords="offset points")
    for sx in seps:
        ax.axvline(sx, color=style.MUTED, lw=0.9, ls=(0, (2, 2.5)), alpha=0.7, zorder=1)
    for i, (v, n) in enumerate(zip(vals, ns)):
        if np.isfinite(v):
            # opaque background + high zorder: prevents the dashed "Overall Sharpe" reference
            # line from visually striking through the label when a bar's value sits close to it
            ax.annotate(f"{v:.2f}\n(n={n})", (i, v), ha="center", va="bottom" if v >= 0 else "top",
                        fontsize=7.5, color=style.INK, xytext=(0, 2 if v >= 0 else -2), textcoords="offset points",
                        zorder=6, bbox=dict(facecolor=style.PAPER, edgecolor="none", pad=1.2))
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Annualised Sharpe (weekly)")
    # group headers
    gi_x = 0
    for gname, _, buckets in groups:
        cx = gi_x + (len(buckets) - 1) / 2
        ax.annotate(gname, (cx, ax.get_ylim()[0]), ha="center", va="top", fontsize=9,
                    color=style.MUTED, xytext=(0, -22), textcoords="offset points", annotation_clip=False)
        gi_x += len(buckets)
    ax.grid(axis="y", color=style.GRID, lw=0.6, zorder=0)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    fig.subplots_adjust(bottom=0.18)
    style.save(fig, "f21_conditional_performance")
    store.close()
    print(f"overall Sharpe={overall:.3f} (expect ~0.80); buckets: {list(zip(labels, [round(v,2) for v in vals]))}")


if __name__ == "__main__":
    main()
