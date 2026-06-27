"""WS4 / Session-3 cost-in-Sharpe analysis (Carver "speed limit").

Three read-only, descriptive analyses of the cached `combined_e2_bv26` pipeline:

1. GROSS vs NET SHARPE. Re-run the canonical pipeline frictionless
   (cost_bps_overrides zeroed) to isolate the transaction-cost drag on the
   annualised Sharpe.  Reports:
     - gross_sharpe (frictionless, cost_bps = 0 for all assets)
     - net_sharpe   (canonical, default cost_bps from src.config)
     - cost_drag_sr = gross - net
     - pct_of_gross = cost_drag_sr / gross_sharpe
     - Carver "speed limit": costs should consume ≲ 1/3–1/2 of pre-cost SR
       (Carver, *Systematic Trading*, Ch. 4).  Report where PRISM sits.
     - Log-convention reconciliation: gross/net Sharpe from weekly LOG returns
       (matches deck S32 headline of ~1.39 gross / ~0.85 net before the audit).

2. PER-INSTRUMENT COST vs EDGE. For each asset, estimate:
     - Annualised trading cost: Σ_t |Δw_t| × cost_bps from daily_weights,
       expressed as fraction of NAV per year.
     - Gross PNL contribution: per-asset daily weight × simple return (from
       the frictionless run's weights, which approximate gross positions).
     - Flag assets whose cumulative cost exceeds their gross cumulative PNL
       ("don't pay for themselves").

3. COST MULTIPLIER BREAKEVEN.  Re-run the pipeline at cost multipliers
   {0×, 1×, 2×, 3×} of the DEFAULT_COST_BPS table.  Report net Sharpe at
   each multiplier and identify the breakeven where net Sharpe → 0.

DISCIPLINE: causal only (weights are set before the return they earn);
descriptive (no Sharpe-maximising sweeps); report honestly.
The 4 pipeline re-runs (~8 min total) are bounded and principled.

References: Carver, *Systematic Trading* (2015), Ch. 4 ("Speed Limits");
PRISM `src/portfolio/costs.py`, `src/portfolio/pipeline_v4.py`.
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
    OUT, RULE, ann_sharpe, get_store_fs, load_state, run_pipeline,
)
from src.config import DEFAULT_SYMBOLS  # noqa: E402
from src.portfolio.costs import DEFAULT_COST_BPS, _FALLBACK_COST  # noqa: E402
from src.portfolio.pipeline_v4 import _compute_books_parallel  # noqa: E402
from src.validation.cpcv import _annualized_sharpe  # noqa: E402

logging.basicConfig(level=logging.ERROR)

PPY = 52.0  # periods per year for weekly Sharpe


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_at_cost_mult(fs, bs, mult: float) -> pd.Series:
    """Re-run pipeline with all costs scaled by ``mult``; return weekly SIMPLE returns.

    ``bs`` are FRESH books (matching the pipeline's internal returns index) — not the
    cached State.book_scores, which carry a DatetimeIndex for WS3 and would mismatch.
    """
    overrides = {s: mult * DEFAULT_COST_BPS.get(s, _FALLBACK_COST) for s in DEFAULT_SYMBOLS}
    res = run_pipeline(fs, book_scores=bs, cost_bps_overrides=overrides)
    wlog = res.weekly_returns.dropna()
    wlog.index = pd.to_datetime(wlog.index)
    return (np.exp(wlog) - 1.0).rename(f"mult_{mult:.0f}x")


def _weekly_log_sharpe(daily_log: pd.Series, rule: str = RULE) -> float:
    """Annualised Sharpe from daily LOG returns, resampled to weekly LOG sums."""
    d = daily_log.dropna()
    d.index = pd.to_datetime(d.index)
    wlog = d.resample(rule).sum().dropna()
    return float(_annualized_sharpe(wlog.values))


def _per_asset_cost(cost_per_rebal_by_asset: pd.DataFrame, n_years: float) -> pd.Series:
    """Annualised round-trip cost per asset as fraction of NAV.

    Reads the pipeline's authoritative per-asset charged cost
    (``cost_per_rebal_by_asset`` — the actual cost the strategy paid under the
    run's cost model), summed over rebalances and annualised. No re-derivation
    from daily_weights, no flat-bps assumption.
    """
    if cost_per_rebal_by_asset is None or cost_per_rebal_by_asset.empty:
        return pd.Series(dtype=float, name="ann_cost")
    total = cost_per_rebal_by_asset.sum(axis=0)
    return (total / n_years if n_years > 0 else total * float("nan")).rename("ann_cost")


def _per_asset_gross_pnl(daily_weights: pd.DataFrame, simp_panel: pd.DataFrame) -> pd.Series:
    """Cumulative gross PNL per asset: Σ_t w_t × ret_t."""
    common_idx = daily_weights.index.intersection(simp_panel.index)
    common_cols = daily_weights.columns.intersection(simp_panel.columns)
    w = daily_weights.loc[common_idx, common_cols].fillna(0.0)
    r = simp_panel.loc[common_idx, common_cols].fillna(0.0)
    return (w * r).sum(axis=0).rename("cum_gross_pnl")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    state = load_state()

    weekly_net = state.weekly     # canonical net (default costs)
    net_sharpe = ann_sharpe(weekly_net, PPY)

    # log-convention Sharpe (for deck reconciliation)
    log_net_sharpe = _weekly_log_sharpe(state.daily_log)

    n_years = len(weekly_net) / PPY

    store, fs = get_store_fs()
    try:
        bs = _compute_books_parallel(fs)  # fresh books (index matches pipeline returns)
        # ------------------------------------------------------------------
        # 1. Gross vs net (frictionless run)
        # ------------------------------------------------------------------
        print("Running frictionless (gross) pipeline…", flush=True)
        gross_weekly = _run_at_cost_mult(fs, bs, mult=0.0)
        gross_sharpe = ann_sharpe(gross_weekly, PPY)
        log_gross_sharpe = _weekly_log_sharpe(
            run_pipeline(fs, book_scores=bs,
                         cost_bps_overrides={s: 0.0 for s in DEFAULT_SYMBOLS}
                         ).daily_returns.dropna()
        )

        cost_drag_sr = gross_sharpe - net_sharpe
        pct_of_gross = cost_drag_sr / gross_sharpe if abs(gross_sharpe) > 1e-6 else float("nan")

        # Carver speed limit: cost ≲ 1/3 to 1/2 of gross SR
        carver_ratio = pct_of_gross
        if carver_ratio <= 0.33:
            carver_note = f"WELL WITHIN speed limit ({carver_ratio:.1%} of gross SR < 33% limit)"
        elif carver_ratio <= 0.50:
            carver_note = f"WITHIN speed limit ({carver_ratio:.1%} of gross SR, between 33–50% Carver range)"
        else:
            carver_note = f"EXCEEDS Carver speed limit ({carver_ratio:.1%} of gross SR > 50%)"

        print(f"\nGross vs Net Sharpe:")
        print(f"  gross (frictionless): {gross_sharpe:.4f}")
        print(f"  net   (canonical):    {net_sharpe:.4f}")
        print(f"  cost drag SR:         {cost_drag_sr:+.4f}")
        print(f"  % of gross SR:        {pct_of_gross:.1%}")
        print(f"  Carver speed limit:   {carver_note}")
        print(f"  [LOG convention] gross: {log_gross_sharpe:.4f}  net: {log_net_sharpe:.4f}")

        # ------------------------------------------------------------------
        # 2. Per-instrument cost vs gross PNL
        # ------------------------------------------------------------------
        simp_panel = np.exp(state.returns_panel) - 1.0

        ann_cost = _per_asset_cost(state.cost_per_rebal_by_asset, n_years)

        # Gross PNL from the frictionless run weights; approximate with the
        # canonical weights (same positions, cost zeroed just removes the drag
        # from the NAV path — positions are unchanged since costs don't feed
        # back into the weight computation).
        cum_pnl = _per_asset_gross_pnl(state.daily_weights, simp_panel)

        # Net annual contribution (cumulative PNL / n_years)
        ann_gross_pnl = cum_pnl / n_years

        pnl_vs_cost = pd.DataFrame({
            "ann_gross_pnl": ann_gross_pnl,
            "ann_cost": ann_cost,
            "net_ann_pnl": ann_gross_pnl - ann_cost,
        }).dropna()

        dont_pay = pnl_vs_cost[pnl_vs_cost["ann_gross_pnl"] < pnl_vs_cost["ann_cost"]].index.tolist()

        print(f"\nPer-instrument cost vs edge:")
        print(f"  {'Asset':8s} {'AnnGrossPNL':>12s} {'AnnCost':>10s} {'NetPNL':>10s}  {'Pays?':>8s}")
        for asset in sorted(pnl_vs_cost.index):
            row = pnl_vs_cost.loc[asset]
            pays = "YES" if row["ann_gross_pnl"] >= row["ann_cost"] else "NO"
            print(f"  {asset:8s} {row['ann_gross_pnl']:+12.5f} {row['ann_cost']:10.5f} "
                  f"{row['net_ann_pnl']:+10.5f}  {pays:>8s}")
        print(f"\n  Assets that don't pay for themselves: {dont_pay if dont_pay else 'none'}")

        # ------------------------------------------------------------------
        # 3. Cost multiplier breakeven
        # ------------------------------------------------------------------
        mults = [1.0, 2.0, 3.0]  # 0× already done above (gross)
        print("\nRunning cost multiplier sensitivity (3 pipeline re-runs)…", flush=True)
        mult_sharpes: dict[str, float] = {"0x": round(gross_sharpe, 4)}
        mult_sharpes["1x"] = round(net_sharpe, 4)   # canonical = 1× costs
        for m in mults[1:]:  # 2× and 3×
            print(f"  cost mult {m:.0f}x…", flush=True)
            ws = _run_at_cost_mult(fs, bs, mult=m)
            mult_sharpes[f"{m:.0f}x"] = round(ann_sharpe(ws, PPY), 4)

        # Find approximate breakeven (linear interpolation between last positive and first negative)
        mult_vals = [0.0, 1.0, 2.0, 3.0]
        sh_vals = [mult_sharpes["0x"], mult_sharpes["1x"],
                   mult_sharpes["2x"], mult_sharpes["3x"]]
        breakeven_note = "not reached within 3× range"
        for i in range(len(sh_vals) - 1):
            if sh_vals[i] > 0 and sh_vals[i + 1] <= 0:
                # Linear interpolation
                slope = (sh_vals[i + 1] - sh_vals[i]) / (mult_vals[i + 1] - mult_vals[i])
                be = mult_vals[i] - sh_vals[i] / slope
                breakeven_note = f"~{be:.2f}× cost multiple (linear interpolation)"
                break

        print(f"\nCost multiplier Sharpe sensitivity:")
        for k, v in mult_sharpes.items():
            print(f"  {k}: Sharpe = {v:.4f}")
        print(f"  Breakeven: {breakeven_note}")

    finally:
        store.close()

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    summary = (
        f"Gross SR {gross_sharpe:.3f} vs net SR {net_sharpe:.3f}; "
        f"cost drag {cost_drag_sr:+.3f} SR ({pct_of_gross:.1%} of gross). "
        f"{carver_note}. "
        f"Assets not paying their costs: {dont_pay if dont_pay else 'none'}. "
        f"Breakeven: {breakeven_note}. "
        f"LOG convention: gross {log_gross_sharpe:.3f} / net {log_net_sharpe:.3f}."
    )
    print(f"\nSummary: {summary}")

    # ------------------------------------------------------------------
    # Write JSON
    # ------------------------------------------------------------------
    per_instrument_table = {
        asset: {
            "ann_gross_pnl": round(float(pnl_vs_cost.loc[asset, "ann_gross_pnl"]), 6),
            "ann_cost": round(float(pnl_vs_cost.loc[asset, "ann_cost"]), 6),
            "net_ann_pnl": round(float(pnl_vs_cost.loc[asset, "net_ann_pnl"]), 6),
            "pays_for_itself": asset not in dont_pay,
        }
        for asset in sorted(pnl_vs_cost.index)
    }

    result = {
        "gross_net": {
            "gross_sharpe": round(gross_sharpe, 4),
            "net_sharpe": round(net_sharpe, 4),
            "cost_drag_sr": round(cost_drag_sr, 4),
            "cost_pct_of_gross": round(pct_of_gross, 4),
            "carver_limit_note": carver_note,
            "log_convention": {
                "gross": round(log_gross_sharpe, 4),
                "net": round(log_net_sharpe, 4),
            },
        },
        "per_instrument": {
            "assets_not_paying": dont_pay,
            "table": per_instrument_table,
        },
        "cost_multiplier": {
            **{k: v for k, v in mult_sharpes.items()},
            "breakeven": breakeven_note,
        },
        "summary": summary,
    }

    out_path = OUT / "cost_in_sharpe.json"
    out_path.write_text(json.dumps(result, indent=2, default=str))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
