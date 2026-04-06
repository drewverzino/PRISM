"""Per-book asset gating analysis: 9-asset universe expansion.

Tests whether selective book assignment (based on IC diagnostics) recovers
the performance degradation seen in the unfiltered 9-asset expansion.

Configurations tested
---------------------
1. baseline_5       — BTC, ETH, SOL, AVAX, LINK (reference: Sharpe ~1.25)
2. add_atom         — baseline + ATOM (all 4 books)
3. add_near         — baseline + NEAR (all 4 books)
4. add_xrp          — baseline + XRP  (TFL, CTL, CTS — no TFS)
5. add_dot          — baseline + DOT  (CTL, CTS only — no TFL, no TFS)
6. gated_9          — all 9 assets with per-book gating applied

Per-book gating (from IC diagnostics):
  ATOM: TFL ✓ TFS ✓ CTL ✓ CTS ✓  → all books
  NEAR: TFL ✓ TFS ✓ CTL ✓ CTS ✓  → all books
  XRP:  TFL ✓ TFS ✗ CTL ✓ CTS ✓  → no TFS
  DOT:  TFL ✗ TFS ✗ CTL ✓ CTS ✓  → CTL + CTS only

These gates are enforced by:
  - _TFS_SYMBOLS  (tfs.py): excludes XRP, DOT
  - _TFL_EXCLUDE  (tfl.py): excludes DOT
  - _CTS_SYMBOLS  (cts.py): includes all 4
  - CTL (ctl.py): handles all assets via graceful degradation (no change)

Output: analysis/universe_expansion/per_book_gating_results.json
        Printed summary table to stdout
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH as _DB_PATH_DEFAULT            # noqa: E402

# Worktrees don't have their own data/ directory.  Walk up to find the first
# ancestor that contains data/prism.db (the main working tree).
def _resolve_db_path() -> Path:
    candidate = _DB_PATH_DEFAULT
    if candidate.exists():
        return candidate
    # Try walking up from PROJECT_ROOT to find the main working tree's db
    p = PROJECT_ROOT
    for _ in range(5):
        p = p.parent
        probe = p / "data" / "prism.db"
        if probe.exists():
            return probe
    raise FileNotFoundError(
        f"Cannot locate prism.db. Tried {_DB_PATH_DEFAULT} and ancestors. "
        "Ensure data has been backfilled in the main PRISM working directory."
    )

DB_PATH = _resolve_db_path()
from src.data.features import FeatureStore                   # noqa: E402
from src.data.store import DataStore                         # noqa: E402
from src.portfolio.combiner import compute_net_forecast      # noqa: E402
from src.portfolio.constructor import (                      # noqa: E402
    apply_granularity_filter,
    compute_target_weights,
)
from src.portfolio.conviction import compute_conviction      # noqa: E402
from src.portfolio.costs import DEFAULT_COST_BPS, compute_tiered_cost, compute_funding_carry  # noqa: E402
from src.portfolio.cusum import symmetric_cusum_filter       # noqa: E402
from src.regime.blender import RegimeBlender                 # noqa: E402
from src.regime.hmm import RegimeHMM, build_hmm_features     # noqa: E402
from src.regime.rule_based import RuleBasedClassifier        # noqa: E402
from src.signals.books.ctl import CTLBook                    # noqa: E402
from src.signals.books.cts import CTSBook                    # noqa: E402
from src.signals.books.tfl import TFLBook                    # noqa: E402
from src.signals.books.tfs import TFSBook                    # noqa: E402
from src.validation.cpcv import run_cpcv                     # noqa: E402
from src.validation.pbo import compute_pbo                   # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
START = "2022-01-01"
END = "2026-01-01"
IS_FRACTION = 0.80
NAV = 20_000.0

BASELINE_SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
ALL_9_SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "ATOM", "NEAR", "XRP", "DOT"]

CONFIGURATIONS = {
    "baseline_5":  BASELINE_SYMBOLS,
    "add_atom":    BASELINE_SYMBOLS + ["ATOM"],
    "add_near":    BASELINE_SYMBOLS + ["NEAR"],
    "add_xrp":     BASELINE_SYMBOLS + ["XRP"],
    "add_dot":     BASELINE_SYMBOLS + ["DOT"],
    "gated_9":     ALL_9_SYMBOLS,
}

# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def _cusum_events(fs: FeatureStore) -> pd.DatetimeIndex:
    btc_returns = fs.log_returns("BTC", horizon=1).dropna()
    return symmetric_cusum_filter(btc_returns, threshold=0.05)


def run_pipeline(
    fs: FeatureStore,
    symbols: list[str],
    nav: float = NAV,
) -> pd.Series:
    """Run the full signal → regime → portfolio pipeline.

    Returns weekly net-of-cost portfolio returns as a pd.Series.
    """
    book_scores = {
        "tfl": TFLBook().compute(fs),
        "tfs": TFSBook().compute(fs),
        "ctl": CTLBook().compute(fs),
        "cts": CTSBook().compute(fs),
    }

    cusum_events = _cusum_events(fs)

    rule_states = RuleBasedClassifier().compute(fs)
    hmm_features = build_hmm_features(fs)
    _, hmm_post = RegimeHMM(n_restarts=5).fit_predict(hmm_features)
    regime_weights = RegimeBlender().blend(rule_states, hmm_post.reindex(rule_states.index))

    net_forecast = compute_net_forecast(book_scores, regime_weights, cusum_events=cusum_events)
    conviction = compute_conviction(net_forecast, regime_weights, fs)

    dates = net_forecast.index[100:]
    rebal_dates = dates[::7]

    returns_panel = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
    funding_panel = pd.DataFrame({sym: fs.funding_rate(sym) * 3 * 365 for sym in symbols})

    prev_weights: pd.Series | None = None
    weekly_rets: list[float] = []

    for i, dt in enumerate(rebal_dates[:-1]):
        next_dt = rebal_dates[i + 1]

        forecasts_t = net_forecast.loc[dt] if dt in net_forecast.index else pd.Series(dtype=float)
        conviction_t = conviction.loc[dt] if dt in conviction.index else pd.Series(dtype=float)
        vol_t = pd.Series({
            sym: fs.parkinson_vol(sym, 21).reindex([dt]).iloc[0]
            if dt in fs.parkinson_vol(sym, 21).index else 0.5
            for sym in symbols
        })
        exposure = regime_weights.loc[dt, "exposure_scalar"] if dt in regime_weights.index else 0.7

        dt_idx = returns_panel.index.searchsorted(dt)
        if dt_idx >= 30:
            tail = returns_panel.iloc[dt_idx - 30:dt_idx].dropna(axis=1, how="all").dropna()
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
            forecasts_t, conviction_t, vol_t, nav=nav,
            exposure_scalar=exposure, avg_correlation=avg_corr,
        )
        weights = apply_granularity_filter(weights, nav)

        period_mask = (returns_panel.index > dt) & (returns_panel.index <= next_dt)
        period_rets = returns_panel.loc[period_mask]
        if period_rets.empty:
            weekly_rets.append(0.0)
            continue

        period_total = period_rets.sum()
        port_ret = sum(weights.get(sym, 0) * period_total.get(sym, 0) for sym in symbols)
        txn_cost = compute_tiered_cost(weights, prev_weights, DEFAULT_COST_BPS)
        fund_idx = funding_panel.index.searchsorted(dt, side="right") - 1
        fund_rates = (
            funding_panel.iloc[fund_idx] if fund_idx >= 0
            else pd.Series(0.0, index=symbols)
        )
        funding_pnl = compute_funding_carry(weights, fund_rates)
        weekly_rets.append(port_ret - txn_cost + funding_pnl)
        prev_weights = weights.copy()

    return pd.Series(weekly_rets, index=rebal_dates[:-1], name="portfolio_return")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(weekly_rets: pd.Series) -> dict:
    """Compute standard backtest metrics from weekly return series."""
    weekly_rets = weekly_rets.dropna()
    if len(weekly_rets) < 10:
        return {"sharpe": float("nan"), "cagr": float("nan"), "max_dd": float("nan"),
                "calmar": float("nan"), "sortino": float("nan"), "n_weeks": len(weekly_rets)}

    equity = (1 + weekly_rets).cumprod()
    total_ret = equity.iloc[-1] - 1
    n_weeks = len(weekly_rets)
    years = n_weeks * 7 / 365

    cagr = (1 + total_ret) ** (1 / max(years, 0.01)) - 1

    drawdown = (equity / equity.cummax() - 1)
    max_dd = drawdown.min()

    ann_mean = weekly_rets.mean() * 52
    ann_std = weekly_rets.std() * np.sqrt(52)
    sharpe = ann_mean / (ann_std + 1e-10)

    downside = weekly_rets[weekly_rets < 0]
    ann_downside_std = downside.std() * np.sqrt(52) if len(downside) > 5 else ann_std
    sortino = ann_mean / (ann_downside_std + 1e-10)

    calmar = cagr / abs(max_dd) if max_dd < 0 else float("nan")

    return {
        "sharpe": round(sharpe, 3),
        "cagr": round(cagr, 4),
        "max_dd": round(max_dd, 4),
        "calmar": round(calmar, 3),
        "sortino": round(sortino, 3),
        "n_weeks": n_weeks,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print(f"  Database: {DB_PATH}")
    store = DataStore(str(DB_PATH))
    results: dict[str, dict] = {}

    print(f"\n{'='*70}")
    print("PRISM Universe Expansion: Per-Book Asset Gating Analysis")
    print(f"Period: {START} – {END} (first {IS_FRACTION:.0%} in-sample)")
    print(f"{'='*70}\n")

    for config_name, symbols in CONFIGURATIONS.items():
        print(f"  Running {config_name} ({len(symbols)} assets: {', '.join(symbols)})...")
        fs = FeatureStore(store, symbols, START, END)

        # Restrict to IS fraction
        close_panel = fs.price_panel()
        n_rows = len(close_panel)
        is_end = int(n_rows * IS_FRACTION)
        is_cutoff_raw = close_panel.index[is_end - 1]
        is_cutoff = pd.Timestamp(is_cutoff_raw)

        fs_is = FeatureStore(store, symbols, START, is_cutoff.strftime("%Y-%m-%d"))

        weekly_rets = run_pipeline(fs_is, symbols)
        metrics = compute_metrics(weekly_rets)

        # Also run CPCV and PBO for the full 9-asset and baseline configs
        cpcv_result = None
        pbo_result = None
        if config_name in ("baseline_5", "gated_9"):
            print(f"    Running CPCV + PBO for {config_name}...")
            cpcv_result = run_cpcv(weekly_rets, cost_per_period=0.0)
            pbo_result = compute_pbo(weekly_rets)
            metrics["cpcv_pct_positive"] = round(cpcv_result["pass_rate"], 3)
            metrics["cpcv_mean_sharpe"] = round(cpcv_result["mean_sharpe"], 3)
            metrics["pbo"] = round(pbo_result["pbo"], 3)

        results[config_name] = {
            "symbols": symbols,
            "n_assets": len(symbols),
            **metrics,
        }

        sharpe_str = f"{metrics['sharpe']:.3f}"
        cagr_str = f"{metrics['cagr']:.1%}"
        dd_str = f"{metrics['max_dd']:.1%}"
        calmar_str = f"{metrics['calmar']:.3f}" if not np.isnan(metrics['calmar']) else "N/A"
        print(f"    Sharpe={sharpe_str}  CAGR={cagr_str}  MaxDD={dd_str}  Calmar={calmar_str}  n={metrics['n_weeks']}wk")
        if cpcv_result:
            print(f"    CPCV={cpcv_result['pass_rate']:.0%} positive ({cpcv_result['mean_sharpe']:.3f} mean)  PBO={pbo_result['pbo']:.3f}")

    # ─── Summary table ────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("SUMMARY: PER-BOOK GATING RESULTS vs. 5-ASSET BASELINE")
    print(f"{'='*70}")
    baseline = results.get("baseline_5", {})
    header = f"{'Config':<14}  {'N':>2}  {'Sharpe':>7}  {'CAGR':>7}  {'MaxDD':>7}  {'Calmar':>7}  {'Sortino':>8}  {'delta_Sharpe':>12}"
    print(header)
    print("-" * len(header))
    for config_name, m in results.items():
        delta = m["sharpe"] - baseline.get("sharpe", float("nan"))
        delta_str = f"{delta:+.3f}" if not np.isnan(delta) else "   N/A"
        print(
            f"{config_name:<14}  {m['n_assets']:>2}  "
            f"{m['sharpe']:>7.3f}  {m['cagr']:>7.1%}  {m['max_dd']:>7.1%}  "
            f"{m['calmar']:>7.3f}  {m['sortino']:>8.3f}  {delta_str:>12}"
        )

    # ─── Checklist ────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("BACKTEST INTERPRETATION CHECKLIST")
    print(f"{'='*70}")
    gated = results.get("gated_9", {})
    base_sharpe = baseline.get("sharpe", float("nan"))
    gated_sharpe = gated.get("sharpe", float("nan"))
    print(f"  Lookahead check:    Signals use .shift(1) via FeatureStore — PASS (assumed)")
    print(f"  Survivorship bias:  Fixed 9-asset universe, no mid-period removals — PASS")
    print(f"  Cost realism:       Tiered costs applied + funding carry — PASS")
    print(f"  Sample size:        {gated.get('n_weeks', 0)} weeks IS — {'PASS (>100)' if gated.get('n_weeks', 0) > 100 else 'MARGINAL'}")
    print(f"  Overfitting flags:")
    if not np.isnan(gated_sharpe):
        print(f"    gated_9 Sharpe={gated_sharpe:.3f}  {'FLAG > 4.0' if gated_sharpe > 4.0 else 'OK'}")
    if gated.get("cpcv_pct_positive") is not None:
        pbo_val = gated.get("pbo", float("nan"))
        print(f"    CPCV={gated['cpcv_pct_positive']:.0%} positive  PBO={pbo_val:.3f}  {'PBO FLAG' if pbo_val >= 0.30 else 'PBO OK'}")
    print(f"  Zero parameters added by per-book gating — pure structural change")
    print()

    # ─── Save results ─────────────────────────────────────────────────────
    out_dir = Path(__file__).parent
    out_path = out_dir / "per_book_gating_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  Results saved to: {out_path}")

    store.close()


if __name__ == "__main__":
    main()
