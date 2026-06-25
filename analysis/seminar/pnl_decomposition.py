"""WS4 / Session-3 PNL decomposition.

Five read-only, descriptive analyses of the cached `combined_e2_bv26` pipeline:

1. PER-BOOK CONTRIBUTION via leave-one-out ablation. Zero each book's scores,
   re-run the full pipeline, measure contribution_b = full_weekly - no_b_weekly.
   Reports mean annualised contribution, leave-one-out Sharpe, and the full 3-book
   Sharpe vs each LOO Sharpe.  Non-additivity note: regime routing makes the sum of
   contributions != 0 — we report LOO deltas, the honest framing.

2. PER-ASSET PNL. Daily per-asset contribution = daily_weights × simple_asset_returns
   (causal: weight on day t, return on day t).  Cumulative per-asset PNL.  Top-5 and
   bottom-5 assets by cumulative contribution.  P&L concentration via
   book_diagnostics.pnl_concentration (top-1 ≤50%, top-3 ≤70%).

3. LONG vs SHORT sleeve. Split daily portfolio PNL by sign of each position's
   weight. Long sleeve = Σ(w>0, w×ret). Short sleeve = Σ(w<0, w×ret).  Report
   cumulative long/short PNL and each sleeve's annualised Sharpe.

4. BY REGIME. PRISM weekly return mean and Sharpe within trending / choppy / stress.
   Regime for each week = dominant regime on the week's last (Friday) day.

5. BY YEAR. PRISM weekly return mean and Sharpe per calendar year.

DISCIPLINE: causal only (no lookahead); descriptive (no Sharpe-maximising sweeps);
report honestly. Leave-one-out ablations re-use the cached book_scores — no new
book computation, only 3 pipeline re-runs.

References: PRISM `src/portfolio/`, `src/validation/book_diagnostics.py`.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.seminar._common import (  # noqa: E402
    BASE, OUT, ann_sharpe, dominant_regime, get_store_fs, load_state, run_pipeline,
)
from src.config import DEFAULT_SYMBOLS  # noqa: E402
from src.validation.book_diagnostics import pnl_concentration  # noqa: E402

logging.basicConfig(level=logging.ERROR)

PPY = 52.0  # periods per year for weekly Sharpe


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _loo_weekly(state, book_to_zero: str) -> pd.Series:
    """Re-run pipeline with `book_to_zero` scores zeroed; return weekly SIMPLE returns."""
    from src.portfolio.pipeline_v4 import _compute_books_parallel
    store, fs = get_store_fs()
    try:
        # Build books FRESH so their index matches the pipeline's internal
        # returns_panel. (The cached State.book_scores carry a DatetimeIndex for the
        # WS3 carry-sleeve resampling, which would mismatch the pipeline's string
        # returns index — analysis-layer fix, no production change.)
        bs = _compute_books_parallel(fs)
        zeroed = {**bs, book_to_zero: bs[book_to_zero] * 0.0}
        res = run_pipeline(fs, book_scores=zeroed)
    finally:
        store.close()
    wlog = res.weekly_returns.dropna()
    wlog.index = pd.to_datetime(wlog.index)
    return (np.exp(wlog) - 1.0).rename(f"no_{book_to_zero}")


def _weekly_to_regime(weekly: pd.Series, dominant: pd.Series) -> pd.Series:
    """Map each weekly observation to the dominant regime on its last day (Friday)."""
    # weekly.index contains the week-end Sunday dates; find the nearest preceding
    # weekday that has a regime label by taking the last regime label ≤ week-end.
    dom = dominant.sort_index()
    regimes = []
    for week_end in weekly.index:
        mask = dom.index <= week_end
        if mask.any():
            regimes.append(dom[mask].iloc[-1])
        else:
            regimes.append(np.nan)
    return pd.Series(regimes, index=weekly.index)


def _regime_stats(weekly: pd.Series, regime_label: pd.Series) -> dict:
    """Mean, Sharpe, and count per regime."""
    out: dict[str, dict] = {}
    for reg in ["trending", "choppy", "stress"]:
        mask = regime_label == reg
        sub = weekly[mask].dropna()
        out[reg] = {
            "n_weeks": int(mask.sum()),
            "mean_weekly": round(float(sub.mean()), 6) if len(sub) else float("nan"),
            "ann_sharpe": round(ann_sharpe(sub, PPY), 4) if len(sub) >= 5 else float("nan"),
        }
    return out


def _year_stats(weekly: pd.Series) -> dict:
    """Mean and Sharpe per calendar year."""
    out: dict[str, dict] = {}
    for yr, grp in weekly.groupby(weekly.index.year):
        sub = grp.dropna()
        out[str(yr)] = {
            "n_weeks": len(sub),
            "mean_weekly": round(float(sub.mean()), 6),
            "ann_sharpe": round(ann_sharpe(sub, PPY), 4) if len(sub) >= 5 else float("nan"),
        }
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    state = load_state()

    full_weekly = state.weekly
    full_sharpe = ann_sharpe(full_weekly, PPY)

    # ------------------------------------------------------------------
    # 1. Per-book contribution (leave-one-out ablation)
    # ------------------------------------------------------------------
    print("Running LOO ablations (3 pipeline re-runs)…", flush=True)
    books = ["tf", "ct", "fc"]
    loo_weekly: dict[str, pd.Series] = {}
    for b in books:
        print(f"  zeroing {b}…", flush=True)
        loo_weekly[b] = _loo_weekly(state, b)

    # Align all LOO series with the full series on the common index.
    per_book: dict[str, dict] = {}
    for b in books:
        # align on overlapping dates
        common = full_weekly.index.intersection(loo_weekly[b].index)
        fw = full_weekly.loc[common]
        lw = loo_weekly[b].loc[common]
        contrib = fw - lw          # marginal contribution of book b
        loo_sh = ann_sharpe(lw, PPY)
        per_book[b] = {
            "mean_ann_contrib": round(float(contrib.mean() * PPY), 6),
            "loo_sharpe": round(loo_sh, 4),
            "delta_vs_full": round(full_sharpe - loo_sh, 4),
        }

    print(f"\n  Full 3-book Sharpe (simple, ×52): {full_sharpe:.4f}")
    for b, v in per_book.items():
        print(f"  no-{b.upper()} Sharpe: {v['loo_sharpe']:.4f}  "
              f"delta (full - LOO): {v['delta_vs_full']:+.4f}  "
              f"mean ann contrib: {v['mean_ann_contrib']:+.6f}")

    # ------------------------------------------------------------------
    # 2. Per-asset PNL
    # ------------------------------------------------------------------
    # daily_weights (dates×assets) × simple daily asset returns
    dw = state.daily_weights.copy()
    rp = state.returns_panel.copy()   # LOG returns
    # Convert LOG returns to SIMPLE
    simp_panel = np.exp(rp) - 1.0

    # Align weights and returns on common dates × assets
    common_idx = dw.index.intersection(simp_panel.index)
    common_cols = dw.columns.intersection(simp_panel.columns)
    w_aligned = dw.loc[common_idx, common_cols].fillna(0.0)
    r_aligned = simp_panel.loc[common_idx, common_cols].fillna(0.0)

    # Per-asset daily contribution (w × ret, same day — weights are set at start of day)
    # The pipeline carries weights forward from the previous rebalance, so weight[t] was
    # decided at t-1 (or earlier). Using same-day close to mark is standard for daily NAV.
    asset_daily_contrib = w_aligned * r_aligned  # (dates × assets)

    # Cumulative PNL per asset
    cum_pnl = asset_daily_contrib.sum(axis=0).sort_values(ascending=False)

    top5 = [(str(a), round(float(v), 6)) for a, v in cum_pnl.head(5).items()]
    bot5 = [(str(a), round(float(v), 6)) for a, v in cum_pnl.tail(5).items()]

    conc = pnl_concentration(asset_daily_contrib)

    print(f"\nPer-asset PNL concentration: top-1 {conc['individual_ratio']:.1%}  "
          f"top-3 {conc['concentration_ratio']:.1%}  "
          f"passed: {conc['passed']}")
    print("  Top-5:", top5)
    print("  Bot-5:", bot5)

    # ------------------------------------------------------------------
    # 3. Long vs short sleeve
    # ------------------------------------------------------------------
    # Long sleeve: positions with w > 0 on each day
    long_contrib = (w_aligned.clip(lower=0.0) * r_aligned).sum(axis=1)
    short_contrib = (w_aligned.clip(upper=0.0) * r_aligned).sum(axis=1)

    # Aggregate to weekly (sum daily log-approx; use simple sum of daily simples for accuracy)
    from analysis.seminar._common import RULE  # noqa: E402
    long_weekly = long_contrib.resample(RULE).sum()
    short_weekly = short_contrib.resample(RULE).sum()

    long_sh = ann_sharpe(long_weekly.dropna(), PPY)
    short_sh = ann_sharpe(short_weekly.dropna(), PPY)
    long_cum = float(long_contrib.sum())
    short_cum = float(short_contrib.sum())

    print(f"\nLong sleeve  Sharpe {long_sh:.4f}  cumulative {long_cum:+.4f}")
    print(f"Short sleeve Sharpe {short_sh:.4f}  cumulative {short_cum:+.4f}")

    # ------------------------------------------------------------------
    # 4. By regime
    # ------------------------------------------------------------------
    dom = dominant_regime(state.blended_posterior)
    weekly_regime = _weekly_to_regime(full_weekly, dom)
    by_regime = _regime_stats(full_weekly, weekly_regime)

    print("\nBy regime:")
    for reg, v in by_regime.items():
        print(f"  {reg:10s}: n={v['n_weeks']:3d}  "
              f"mean_wk={v['mean_weekly']:+.5f}  Sharpe={v['ann_sharpe']:.3f}")

    # ------------------------------------------------------------------
    # 5. By year
    # ------------------------------------------------------------------
    by_year = _year_stats(full_weekly)

    print("\nBy year:")
    for yr, v in by_year.items():
        print(f"  {yr}: n={v['n_weeks']:3d}  "
              f"mean_wk={v['mean_weekly']:+.5f}  Sharpe={v['ann_sharpe']:.3f}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    summary = (
        f"Full 3-book Sharpe {full_sharpe:.3f}. "
        f"Strongest finding: removing FC gives LOO Sharpe {per_book['fc']['loo_sharpe']:.3f} "
        f"(delta {per_book['fc']['delta_vs_full']:+.3f}). "
        f"PNL concentration: top-1 {conc['individual_ratio']:.1%}, "
        f"top-3 {conc['concentration_ratio']:.1%} ({'PASS' if conc['passed'] else 'FAIL'}). "
        f"Long Sharpe {long_sh:.3f}, short Sharpe {short_sh:.3f}."
    )
    print(f"\nSummary: {summary}")

    # ------------------------------------------------------------------
    # Write JSON
    # ------------------------------------------------------------------
    result = {
        "per_book": {
            b: v for b, v in per_book.items()
        },
        "full_sharpe": round(full_sharpe, 4),
        "per_asset": {
            "top5": top5,
            "bottom5": bot5,
            "concentration": {
                "top1_ratio": round(conc["individual_ratio"], 4),
                "top3_ratio": round(conc["concentration_ratio"], 4),
                "passed": conc["passed"],
                "top_assets": [(a, round(v, 6)) for a, v in conc["top_assets"]],
            },
            "cumulative_pnl": {
                str(a): round(float(v), 6)
                for a, v in cum_pnl.items()
            },
        },
        "long_short": {
            "long_sharpe": round(long_sh, 4),
            "short_sharpe": round(short_sh, 4),
            "long_cum": round(long_cum, 6),
            "short_cum": round(short_cum, 6),
        },
        "by_regime": by_regime,
        "by_year": by_year,
        "summary": summary,
    }

    out_path = OUT / "pnl_decomposition.json"
    out_path.write_text(json.dumps(result, indent=2, default=str))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
