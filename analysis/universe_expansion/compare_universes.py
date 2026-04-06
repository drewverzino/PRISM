#!/usr/bin/env python
"""Universe expansion comparison: 5-asset baseline vs 9-asset expanded universe.

Runs the full IS pipeline backtest for both universes and produces a
side-by-side metrics comparison.

WARNING: In-sample results only. OOS validation not run.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.data.store import DataStore
from src.data.features import FeatureStore
from src.config import DB_PATH


# ---------------------------------------------------------------------------
# CUSUM helper (mirrors _compute_cusum_events in cli.py)
# ---------------------------------------------------------------------------

def _compute_cusum_events(fs: FeatureStore):
    from src.portfolio.cusum import symmetric_cusum_filter
    btc_returns = fs.log_returns("BTC", horizon=1).dropna()
    return symmetric_cusum_filter(btc_returns, threshold=0.05)


# ---------------------------------------------------------------------------
# Full pipeline backtest
# ---------------------------------------------------------------------------

def run_backtest(
    symbols: list[str],
    nav: float = 20_000,
    start: str = "2022-01-01",
    end: str = "2026-01-01",
) -> pd.Series:
    """Run full IS pipeline backtest and return an equity Series indexed by date.

    Mirrors _handle_portfolio_backtest in src/cli.py exactly, including:
      - All 4 signal books
      - CUSUM gating
      - Rule-based + HMM regime blending
      - Net forecast with signal-agreement modulation
      - Conviction scoring
      - Vol-targeting with correlation-adjusted divisor
      - Granularity filter ($50 min)
      - Risk manager (drawdown scaling, correlation cap)
      - Tiered transaction costs
      - Funding carry on short legs
    """
    from src.signals.books.tfl import TFLBook
    from src.signals.books.tfs import TFSBook
    from src.signals.books.ctl import CTLBook
    from src.signals.books.cts import CTSBook
    from src.regime.rule_based import RuleBasedClassifier
    from src.regime.hmm import RegimeHMM, build_hmm_features
    from src.regime.blender import RegimeBlender
    from src.portfolio.combiner import compute_net_forecast
    from src.portfolio.conviction import compute_conviction
    from src.portfolio.constructor import compute_target_weights, apply_granularity_filter
    from src.portfolio.risk import RiskManager
    from src.portfolio.costs import DEFAULT_COST_BPS, compute_tiered_cost, compute_funding_carry

    store = DataStore(DB_PATH)
    try:
        fs = FeatureStore(store, symbols, start=start, end=end)

        print(f"  Computing signal books for {symbols}...")
        book_scores = {
            "tfl": TFLBook().compute(fs),
            "tfs": TFSBook().compute(fs),
            "ctl": CTLBook().compute(fs),
            "cts": CTSBook().compute(fs),
        }

        print("  Computing CUSUM events...")
        cusum_events = _compute_cusum_events(fs)

        print("  Fitting regime model (rule-based + HMM)...")
        rule_states = RuleBasedClassifier().compute(fs)
        features = build_hmm_features(fs)
        _, hmm_post = RegimeHMM(n_restarts=5).fit_predict(features)
        regime_weights = RegimeBlender().blend(
            rule_states, hmm_post.reindex(rule_states.index)
        )

        print("  Computing net forecast and conviction...")
        net_forecast = compute_net_forecast(
            book_scores, regime_weights, cusum_events=cusum_events
        )
        conviction = compute_conviction(net_forecast, regime_weights, fs)

        # Weekly rebalance dates — skip 100-bar burn-in
        dates = net_forecast.index[100:]
        rebal_dates = dates[::7]

        rm = RiskManager(nav)
        current_nav = nav
        equity = [nav]
        equity_dates = [rebal_dates[0]]
        prev_weights: pd.Series | None = None

        returns_panel = pd.DataFrame(
            {sym: fs.log_returns(sym, 1) for sym in symbols}
        )
        funding_panel = pd.DataFrame(
            {sym: fs.funding_rate(sym) * 3 * 365 for sym in symbols}
        )

        print(f"  Running {len(rebal_dates)} weekly rebalances...")
        for i, dt in enumerate(rebal_dates[:-1]):
            next_dt = rebal_dates[i + 1]
            forecasts_t = net_forecast.loc[dt]
            conviction_t = conviction.loc[dt]

            vol_t = pd.Series({
                sym: (
                    fs.parkinson_vol(sym, 21).reindex([dt]).iloc[0]
                    if dt in fs.parkinson_vol(sym, 21).index
                    else 0.5
                )
                for sym in symbols
            })

            exposure = (
                regime_weights.loc[dt, "exposure_scalar"]
                if dt in regime_weights.index
                else 0.7
            )

            # Rolling 30-day avg pairwise correlation for diversification divisor
            dt_idx = returns_panel.index.searchsorted(dt)
            if dt_idx >= 30:
                tail = returns_panel.iloc[dt_idx - 30 : dt_idx].dropna(
                    axis=1, how="all"
                ).dropna()
                if tail.shape[1] >= 2:
                    corr_matrix = tail.corr().values.copy()
                    np.fill_diagonal(corr_matrix, 0)
                    nn = corr_matrix.shape[0]
                    avg_corr = (
                        corr_matrix.sum() / (nn * (nn - 1)) if nn > 1 else 0.5
                    )
                else:
                    avg_corr = 0.5
            else:
                avg_corr = 0.5

            weights = compute_target_weights(
                forecasts_t,
                conviction_t,
                vol_t,
                nav=current_nav,
                exposure_scalar=exposure,
                avg_correlation=avg_corr,
            )
            weights = apply_granularity_filter(weights, current_nav)
            weights = rm.apply(weights, current_nav)

            # Forward returns for the period
            period_mask = (returns_panel.index > dt) & (returns_panel.index <= next_dt)
            period_rets = returns_panel.loc[period_mask]
            if period_rets.empty:
                equity.append(current_nav)
                equity_dates.append(next_dt)
                continue

            period_total = period_rets.sum()
            port_ret = sum(
                weights.get(sym, 0) * period_total.get(sym, 0) for sym in symbols
            )

            # Tiered transaction costs
            txn_cost = compute_tiered_cost(weights, prev_weights, DEFAULT_COST_BPS)

            # Funding carry on short perp legs
            fund_idx = funding_panel.index.searchsorted(dt, side="right") - 1
            fund_rates = (
                funding_panel.iloc[fund_idx]
                if fund_idx >= 0
                else pd.Series(0.0, index=symbols)
            )
            funding_pnl = compute_funding_carry(weights, fund_rates)

            current_nav = current_nav * (1 + port_ret - txn_cost + funding_pnl)
            prev_weights = weights.copy()
            equity.append(current_nav)
            equity_dates.append(next_dt)

    finally:
        store.close()

    equity_s = pd.Series(equity, index=equity_dates)
    print(f"  Done. Final NAV: ${current_nav:,.0f}")
    return equity_s


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(equity_s: pd.Series) -> dict:
    """Compute standard performance metrics from an equity Series."""
    total_ret = (equity_s.iloc[-1] / equity_s.iloc[0]) - 1
    n_periods = len(equity_s) - 1
    years = n_periods * 7 / 365

    cagr = (1 + total_ret) ** (1 / max(years, 0.01)) - 1
    dd = (equity_s / equity_s.cummax() - 1).min()  # MaxDD (negative)
    weekly_rets = equity_s.pct_change().dropna()
    sharpe = weekly_rets.mean() / (weekly_rets.std() + 1e-10) * np.sqrt(52)
    calmar = cagr / abs(dd + 1e-10)
    downside_rets = weekly_rets[weekly_rets < 0]
    sortino = (weekly_rets.mean() * 52) / (downside_rets.std() * np.sqrt(52) + 1e-10)
    realized_vol = weekly_rets.std() * np.sqrt(52)

    return {
        "sharpe": sharpe,
        "cagr": cagr,
        "maxdd": dd,
        "calmar": calmar,
        "sortino": sortino,
        "realized_vol": realized_vol,
        "ending_nav": equity_s.iloc[-1],
        "starting_nav": equity_s.iloc[0],
        "n_weeks": n_periods,
        "start_date": equity_s.index[0],
        "end_date": equity_s.index[-1],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    symbols_5 = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
    symbols_9 = ["BTC", "ETH", "SOL", "AVAX", "LINK", "ATOM", "NEAR", "XRP", "DOT"]

    out_dir = Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- 5-asset baseline ---
    print("\n" + "=" * 60)
    print("Running 5-asset baseline backtest...")
    print("=" * 60)
    eq5 = run_backtest(symbols_5)
    m5 = compute_metrics(eq5)

    eq5.to_csv(out_dir / "equity_5asset.csv", header=["nav"])
    print(f"Saved equity_5asset.csv ({len(eq5)} rows)")

    # --- 9-asset expanded universe ---
    print("\n" + "=" * 60)
    print("Running 9-asset expanded universe backtest...")
    print("=" * 60)
    eq9 = run_backtest(symbols_9)
    m9 = compute_metrics(eq9)

    eq9.to_csv(out_dir / "equity_9asset.csv", header=["nav"])
    print(f"Saved equity_9asset.csv ({len(eq9)} rows)")

    # --- Build comparison table ---
    new_assets = [s for s in symbols_9 if s not in symbols_5]

    lines = []
    lines.append(
        "=== Universe Expansion Comparison (IS Backtest, 2022-01-01 to 2026-01-01) ==="
    )
    lines.append(
        "WARNING: In-sample results only. OOS validation not run.\n"
    )
    lines.append(
        f"{'':30s}{'5-Asset (Baseline)':>22s}{'9-Asset (Expanded)':>22s}{'Delta':>12s}"
    )
    lines.append("-" * 86)

    def row(label, key, fmt_val, fmt_delta=None):
        v5 = m5[key]
        v9 = m9[key]
        delta = v9 - v5
        fv5 = fmt_val(v5)
        fv9 = fmt_val(v9)
        if fmt_delta is None:
            fd = fmt_val(delta)
            if delta >= 0:
                fd = "+" + fd
        else:
            fd = fmt_delta(delta)
            if delta >= 0:
                fd = "+" + fd
        return f"{label:30s}{fv5:>22s}{fv9:>22s}{fd:>12s}"

    def pct(v):
        return f"{v:.1%}"

    def f2(v):
        return f"{v:.2f}"

    def dollar(v):
        return f"${v:,.0f}"

    lines.append(row("Sharpe (ann.)", "sharpe", f2))
    lines.append(row("CAGR", "cagr", pct))
    lines.append(row("Max Drawdown", "maxdd", pct))
    lines.append(row("Calmar Ratio", "calmar", f2))
    lines.append(row("Sortino Ratio", "sortino", f2))
    lines.append(row("Realized Vol", "realized_vol", pct))

    lines.append("-" * 86)
    lines.append(
        f"{'Starting NAV':30s}{dollar(m5['starting_nav']):>22s}"
        f"{dollar(m9['starting_nav']):>22s}{'—':>12s}"
    )
    lines.append(
        f"{'Ending NAV':30s}{dollar(m5['ending_nav']):>22s}"
        f"{dollar(m9['ending_nav']):>22s}"
        f"{'${:+,.0f}'.format(m9['ending_nav'] - m5['ending_nav']):>12s}"
    )
    lines.append(
        f"{'Weeks':30s}{m5['n_weeks']:>22d}{m9['n_weeks']:>22d}{'':>12s}"
    )
    lines.append(
        f"{'Period':30s}"
        f"{str(m5['start_date'])[:10] + ' to ' + str(m5['end_date'])[:10]:>22s}"
        f"{str(m9['start_date'])[:10] + ' to ' + str(m9['end_date'])[:10]:>22s}"
        f"{'':>12s}"
    )
    lines.append("")
    lines.append(
        f"New assets added (long-only via TFL+CTL): {', '.join(new_assets)}"
    )
    lines.append(
        "TFS/CTS books: new assets receive NaN forecasts "
        "(no CFM nano perps available for ATOM/NEAR/XRP/DOT)"
    )
    lines.append(
        "\nNote: Sharpe improvement from universe expansion is in-sample only. "
        "PBO and CPCV re-validation required before drawing conclusions."
    )

    result_text = "\n".join(lines)

    # Print to stdout (encode safely for Windows console)
    print("\n")
    safe_text = result_text.encode("ascii", errors="replace").decode("ascii")
    print(safe_text)

    # Save to file
    results_path = out_dir / "results.txt"
    results_path.write_text(result_text, encoding="utf-8")
    print(f"\nSaved results to: {results_path}")


if __name__ == "__main__":
    main()
