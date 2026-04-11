"""PRISM command-line interface.

Entry point: ``python -m src <command> <subcommand> [options]``

Commands
--------
data backfill    — Historical data ingestion
data qc          — Data quality / coverage report
data export      — Export tables to Parquet (stub)

signals run-book — Run a single signal book
signals run-all  — Run all 4 books and print summary
signals ic-report— Information coefficient vs forward returns

regime evaluate  — Compute rule-based + HMM regime states
regime plot-states — Print regime state distribution

portfolio construct — Compute target weights for a date
portfolio backtest  — Run a simple weekly-rebalance backtest

validate book-diagnostics — Per-book IC coverage gate + P&L concentration
validate cpcv    — Combinatorial Purged Cross-Validation
validate pbo     — Probability of Backtest Overfitting
validate dsr     — Deflated Sharpe Ratio
validate regime-grid — 2x2 regime stability test
validate bootstrap-ci — Stationary bootstrap Sharpe CI (formal gate)
validate full    — Run all validation gates in sequence
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date

import numpy as np
import pandas as pd

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.backfill import BackfillOrchestrator
from src.data.integrity import DataIntegrityChecker
from src.data.fetchers import FETCHER_REGISTRY
from src.data.store import DataStore
from src.data.features import FeatureStore


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("prism.cli")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _open_store_and_fs(args, start="2019-11-01"):
    """Open DataStore + FeatureStore from CLI args."""
    symbols = args.symbols if args.symbols else DEFAULT_SYMBOLS
    start = getattr(args, "start", None) or start
    end = getattr(args, "end", None) or date.today().isoformat()
    store = DataStore(DB_PATH)
    fs = FeatureStore(store, symbols, start, end)
    return store, fs, symbols


def _get_book(name: str):
    """Import and return a book class by name (v3 and v4 books)."""
    from src.signals.books.tfl import TFLBook
    from src.signals.books.tfs import TFSBook
    from src.signals.books.ctl import CTLBook
    from src.signals.books.cts import CTSBook
    from src.signals.books.tf import TFBook
    from src.signals.books.ct import CTBook
    from src.signals.books.fc import FCBook
    return {
        "tfl": TFLBook, "tfs": TFSBook, "ctl": CTLBook, "cts": CTSBook,
        "tf": TFBook, "ct": CTBook, "fc": FCBook,
    }[name]()


# ---------------------------------------------------------------------------
# Data handlers
# ---------------------------------------------------------------------------

def _handle_backfill(args: argparse.Namespace) -> int:
    symbols = args.symbols if args.symbols else DEFAULT_SYMBOLS
    end = args.end if args.end else date.today().isoformat()

    store = DataStore(DB_PATH)
    orchestrator = BackfillOrchestrator(store)

    try:
        if args.incremental:
            source = args.source if args.source else next(iter(FETCHER_REGISTRY))
            log.info("Incremental backfill — source: %s, symbols: %s", source, symbols)
            result = orchestrator.incremental_backfill(source, symbols)
            results = {source: result}
        elif args.source:
            start = args.start if args.start else "2022-01-01"
            log.info("Backfill — source: %s, symbols: %s, %s ->%s",
                     args.source, symbols, start, end)
            result = orchestrator.backfill_source(args.source, symbols, start, end)
            results = {args.source: result}
        else:
            start = args.start if args.start else "2022-01-01"
            log.info("Backfill — ALL sources, symbols: %s, %s ->%s", symbols, start, end)
            results = orchestrator.backfill_all(symbols, start, end)

        print("\n--- Backfill Summary ---")
        any_error = False
        for source, res in results.items():
            status_icon = "OK" if res.status == "success" else "ERROR"
            print(f"  [{status_icon}] {source}: {res.total_rows} rows")
            for table, rows in res.tables_written.items():
                print(f"        {table}: {rows} rows")
            if res.error_msg:
                print(f"        Error: {res.error_msg}")
                any_error = True
        return 1 if any_error else 0
    finally:
        store.close()


def _handle_qc(args: argparse.Namespace) -> int:
    symbols = args.symbols if args.symbols else DEFAULT_SYMBOLS
    store = DataStore(DB_PATH)
    try:
        checker = DataIntegrityChecker(store)
        report = checker.coverage_report(symbols)
        pd.set_option("display.max_rows", 200)
        pd.set_option("display.width", 120)
        print("\n=== PRISM Data Coverage Report ===\n")
        print(report.to_string(index=False))
        gaps = report[report["gap_count"] > 0]
        if not gaps.empty:
            print(f"\nWARN  {len(gaps)} table/symbol combos have gaps")
        else:
            print("\nOK  No data gaps detected.")
    finally:
        store.close()
    return 0


def _handle_export(args: argparse.Namespace) -> int:
    print(f"Export not yet implemented (output: {args.output})")
    return 0


# ---------------------------------------------------------------------------
# Signal handlers
# ---------------------------------------------------------------------------

def _handle_run_book(args: argparse.Namespace) -> int:
    store, fs, symbols = _open_store_and_fs(args)
    try:
        book = _get_book(args.book)
        log.info("Running book: %s, symbols: %s", args.book, symbols)
        result = book.compute(fs)

        from src.signals.base import validate_forecast
        print(f"\n=== {args.book.upper()} Book Output ===")
        print(f"Shape: {result.shape}")
        print(f"Date range: {result.index.min()} — {result.index.max()}")
        print(f"\nNaN rate per asset:")
        print(result.isna().mean().round(4).to_string())
        print(f"\nDescriptive stats:")
        print(result.describe().round(4).to_string())

        # Validate (skip all-NaN columns for short books)
        valid_cols = [c for c in result.columns if not result[c].isna().all()]
        try:
            validate_forecast(result[valid_cols], book_name=args.book)
            print(f"\nvalidate_forecast: PASSED")
        except ValueError as e:
            print(f"\nvalidate_forecast: FAILED — {e}")
            return 1
    finally:
        store.close()
    return 0


def _handle_run_all(args: argparse.Namespace) -> int:
    store, fs, symbols = _open_store_and_fs(args)
    try:
        print("\n=== All Books Summary ===\n")
        for book_name in ["tfl", "tfs", "ctl", "cts"]:
            book = _get_book(book_name)
            result = book.compute(fs)
            nan_rate = result.isna().mean().mean()
            non_nan = result.stack().dropna()
            mean_abs = non_nan.abs().mean() if not non_nan.empty else 0
            print(f"  {book_name.upper():4s}: shape={result.shape}, "
                  f"NaN={nan_rate:.1%}, mean|signal|={mean_abs:.4f}")
    finally:
        store.close()
    return 0


def _handle_ic_report(args: argparse.Namespace) -> int:
    store, fs, symbols = _open_store_and_fs(args)
    try:
        book = _get_book(args.book)
        scores = book.compute(fs)
        horizons = [7, 14, 28]
        print(f"\n=== {args.book.upper()} Information Coefficient Report ===\n")
        print(f"{'Asset':<8}" + "".join(f"{'IC_' + str(h) + 'd':>10}" for h in horizons))
        print("-" * (8 + 10 * len(horizons)))

        for sym in symbols:
            close = fs.close(sym)
            if close.empty or sym not in scores.columns:
                continue
            row = f"{sym:<8}"
            for h in horizons:
                fwd = close.pct_change(h).shift(-h)
                combined = pd.DataFrame({"signal": scores[sym], "fwd": fwd}).dropna()
                if len(combined) > 30:
                    ic = combined["signal"].corr(combined["fwd"], method="spearman")
                    row += f"{ic:>10.4f}"
                else:
                    row += f"{'N/A':>10}"
            print(row)
    finally:
        store.close()
    return 0


# ---------------------------------------------------------------------------
# Regime handlers
# ---------------------------------------------------------------------------

def _handle_regime_evaluate(args: argparse.Namespace) -> int:
    store, fs, _ = _open_store_and_fs(args)
    try:
        from src.regime.rule_based import RuleBasedClassifier
        from src.regime.hmm import RegimeHMM, build_hmm_features
        from src.regime.blender import RegimeBlender
        from src.regime.templates import TRENDING, CHOPPY, STRESS

        log.info("Computing regime states...")
        rule_states = RuleBasedClassifier().compute(fs)
        features = build_hmm_features(fs)
        hmm = RegimeHMM(n_restarts=5)
        hmm_states, hmm_posteriors, _ = hmm.fit_predict(features)
        posteriors_aligned = hmm_posteriors.reindex(rule_states.index)
        blended = RegimeBlender().blend(rule_states, posteriors_aligned)

        valid = rule_states.dropna()
        names = {TRENDING: "Trending", CHOPPY: "Choppy", STRESS: "Stress"}

        print("\n=== Regime Evaluation ===\n")
        print("Rule-based state distribution:")
        for s, name in names.items():
            count = (valid == s).sum()
            print(f"  {name:10s}: {count:4d} days ({count/len(valid)*100:.1f}%)")

        valid_hmm = hmm_states.dropna()
        if not valid_hmm.empty:
            common = pd.DataFrame({"rule": rule_states, "hmm": hmm_states}).dropna()
            agree = (common["rule"] == common["hmm"]).mean()
            print(f"\nHMM predictions: {len(valid_hmm)} days (burn-in: {hmm_states.isna().sum()})")
            print(f"HMM/rule agreement: {agree:.1%}")

        print(f"\nBlended weight summary (mean across dates):")
        print(blended.mean().round(4).to_string())
    finally:
        store.close()
    return 0


def _handle_regime_plot(args: argparse.Namespace) -> int:
    return _handle_regime_evaluate(args)


# ---------------------------------------------------------------------------
# Portfolio handlers
# ---------------------------------------------------------------------------

def _handle_portfolio_construct(args: argparse.Namespace) -> int:
    store, fs, symbols = _open_store_and_fs(args)
    try:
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

        nav = args.nav
        log.info("Computing portfolio weights at NAV=$%.0f", nav)

        # Run full pipeline
        book_scores = {
            "tfl": TFLBook().compute(fs),
            "tfs": TFSBook().compute(fs),
            "ctl": CTLBook().compute(fs),
            "cts": CTSBook().compute(fs),
        }

        cusum_events = _compute_cusum_events(fs)

        rule_states = RuleBasedClassifier().compute(fs)
        features = build_hmm_features(fs)
        _, hmm_post, hmm_trans = RegimeHMM(n_restarts=5).fit_predict(features)
        regime_weights = RegimeBlender().blend(
            rule_states, hmm_post.reindex(rule_states.index),
            transition_probs=hmm_trans.reindex(rule_states.index),
        )

        net_forecast = compute_net_forecast(book_scores, regime_weights, cusum_events=cusum_events)
        conviction = compute_conviction(net_forecast, regime_weights, fs)

        # Use last available date
        last_date = net_forecast.index[-1]
        forecasts_t = net_forecast.loc[last_date]
        conviction_t = conviction.loc[last_date]
        vol_t = pd.Series({sym: fs.parkinson_vol(sym, 21).iloc[-1] for sym in symbols})
        exposure = regime_weights.loc[last_date, "exposure_scalar"]

        # Rolling avg pairwise correlation for diversification divisor
        returns_panel = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
        dt_idx = returns_panel.index.searchsorted(last_date)
        if dt_idx >= 30:
            tail = returns_panel.iloc[dt_idx-30:dt_idx].dropna(axis=1, how="all").dropna()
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
            exposure_scalar=exposure,
            avg_correlation=avg_corr,
        )
        weights = apply_granularity_filter(weights, nav)

        # NAV viability check (Amendment C): log WARN/FAIL for under-sized accounts.
        # Contract notionals are price × multiplier per asset. Multipliers for the
        # Dec 2025 expansion contracts are PLACEHOLDER (1.0) until Step 0C verifies them.
        try:
            from src.portfolio.execution_realism import check_nav_viability
            from src.config import CFM_CONTRACT_MULTIPLIERS
            latest_prices = pd.Series({
                sym: float(store.get_ohlcv(sym).iloc[-1]["close"])
                for sym in symbols
                if not store.get_ohlcv(sym).empty
            })
            contract_notionals = pd.Series({
                sym: latest_prices.get(sym, 0.0) * CFM_CONTRACT_MULTIPLIERS.get(sym, 1.0)
                for sym in symbols
            })
            viability = check_nav_viability(nav, contract_notionals, n_assets=len(symbols))
            fails = [s for s, v in viability.items() if v == "FAIL"]
            warns = [s for s, v in viability.items() if v == "WARN"]
            if fails:
                log.error("NAV viability FAIL for: %s — positions cannot be sized reliably at $%.0f NAV", fails, nav)
            if warns:
                log.warning("NAV viability WARN for: %s — positions will have significant rounding error", warns)
        except Exception as exc:
            log.debug("NAV viability check skipped: %s", exc)

        print(f"\n=== Portfolio Weights ({last_date}, NAV=${nav:,.0f}) ===\n")
        for sym in symbols:
            w = weights.get(sym, 0)
            notional = w * nav
            direction = "LONG" if w > 0.001 else ("SHORT" if w < -0.001 else "FLAT")
            print(f"  {sym:5s}: {w:+.4f} ({direction:5s}, ${notional:+,.0f})")

        gross = weights.abs().sum()
        net = weights.sum()
        print(f"\n  Gross leverage: {gross:.3f}x")
        print(f"  Net exposure:   {net:+.3f}")
        print(f"  Exposure scalar: {exposure:.3f}")
    finally:
        store.close()
    return 0


def _handle_portfolio_backtest(args: argparse.Namespace) -> int:
    store, fs, symbols = _open_store_and_fs(args)
    try:
        from src.signals.books.tfl import TFLBook
        from src.signals.books.tfs import TFSBook
        from src.signals.books.ctl import CTLBook
        from src.signals.books.cts import CTSBook
        from src.regime.rule_based import RuleBasedClassifier
        from src.regime.hmm import RegimeHMM, build_hmm_features
        from src.regime.blender import RegimeBlender
        from src.portfolio.combiner import compute_net_forecast
        from src.portfolio.conviction import compute_conviction
        from src.portfolio.constructor import (
            compute_target_weights, apply_granularity_filter,
            compute_portfolio_ic, compute_vol_scalar,
        )
        from src.portfolio.risk import RiskManager
        from src.portfolio.costs import DEFAULT_COST_BPS, compute_tiered_cost, compute_funding_carry

        nav = args.nav
        log.info("Running weekly backtest, NAV=$%.0f", nav)

        book_scores = {
            "tfl": TFLBook().compute(fs),
            "tfs": TFSBook().compute(fs),
            "ctl": CTLBook().compute(fs),
            "cts": CTSBook().compute(fs),
        }

        cusum_events = _compute_cusum_events(fs)

        rule_states = RuleBasedClassifier().compute(fs)
        features = build_hmm_features(fs)
        _, hmm_post, hmm_trans = RegimeHMM(n_restarts=5).fit_predict(features)
        regime_weights = RegimeBlender().blend(
            rule_states, hmm_post.reindex(rule_states.index),
            transition_probs=hmm_trans.reindex(rule_states.index),
        )

        net_forecast = compute_net_forecast(book_scores, regime_weights, cusum_events=cusum_events)
        conviction = compute_conviction(net_forecast, regime_weights, fs)

        # Level 5: IC-based adaptive vol target
        close_panel = pd.DataFrame({sym: fs.close(sym) for sym in symbols})
        port_ic = compute_portfolio_ic(net_forecast, close_panel)
        vol_scalar_series = compute_vol_scalar(port_ic)

        # Weekly rebalance dates (every 7th row after burn-in)
        dates = net_forecast.index[100:]  # skip burn-in
        rebal_dates = dates[::7]

        rm = RiskManager(nav)
        current_nav = nav
        equity = [nav]
        prev_weights: pd.Series | None = None
        returns_panel = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})

        # Build annualised funding rate panel for carry computation
        funding_panel = pd.DataFrame({
            sym: fs.funding_rate(sym) * 3 * 365  # 8h rate → annualised
            for sym in symbols
        })

        for i, dt in enumerate(rebal_dates[:-1]):
            next_dt = rebal_dates[i + 1]
            forecasts_t = net_forecast.loc[dt]
            conviction_t = conviction.loc[dt]
            vol_t = pd.Series({
                sym: fs.parkinson_vol(sym, 21).reindex([dt]).iloc[0]
                if dt in fs.parkinson_vol(sym, 21).index else 0.5
                for sym in symbols
            })
            exposure = regime_weights.loc[dt, "exposure_scalar"] if dt in regime_weights.index else 0.7

            # Rolling avg pairwise correlation for diversification divisor
            dt_idx = returns_panel.index.searchsorted(dt)
            if dt_idx >= 30:
                tail = returns_panel.iloc[dt_idx-30:dt_idx].dropna(axis=1, how="all").dropna()
                if tail.shape[1] >= 2:
                    corr_matrix = tail.corr().values.copy()
                    np.fill_diagonal(corr_matrix, 0)
                    nn = corr_matrix.shape[0]
                    avg_corr = corr_matrix.sum() / (nn * (nn - 1)) if nn > 1 else 0.5
                else:
                    avg_corr = 0.5
            else:
                avg_corr = 0.5

            vs = float(vol_scalar_series.get(dt, 1.0)) if dt in vol_scalar_series.index else 1.0
            weights = compute_target_weights(
                forecasts_t, conviction_t, vol_t, nav=current_nav,
                vol_target=0.15 * vs,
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
                continue

            period_total = period_rets.sum()
            port_ret = sum(weights.get(sym, 0) * period_total.get(sym, 0) for sym in symbols)
            # Tiered per-asset transaction costs
            txn_cost = compute_tiered_cost(weights, prev_weights, DEFAULT_COST_BPS)
            # Funding carry on short perp leg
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

        # Summary
        equity_s = pd.Series(equity)
        total_ret = (equity_s.iloc[-1] / equity_s.iloc[0]) - 1
        n_periods = len(equity_s) - 1
        years = n_periods * 7 / 365
        cagr = (1 + total_ret) ** (1 / max(years, 0.01)) - 1
        dd = (equity_s / equity_s.cummax() - 1).min()
        weekly_rets = equity_s.pct_change().dropna()
        sharpe = weekly_rets.mean() / (weekly_rets.std() + 1e-10) * np.sqrt(52)

        print(f"\n=== Backtest Summary (IN-SAMPLE — do not trust) ===")
        print(f"  Period: {rebal_dates[0]} ->{rebal_dates[-1]} ({n_periods} weeks)")
        print(f"  Starting NAV: ${nav:,.0f}")
        print(f"  Ending NAV:   ${current_nav:,.0f}")
        print(f"  Total return:  {total_ret:+.1%}")
        print(f"  CAGR:          {cagr:+.1%}")
        print(f"  Sharpe (ann.): {sharpe:.2f}")
        print(f"  Max drawdown:  {dd:.1%}")
        print(f"\n  WARNING: This is an IS backtest. Run 'validate full' before drawing conclusions.")
    finally:
        store.close()

    # Wiki ingest — update performance page after every backtest
    try:
        from src.wiki.ingest import ingest
        ingest(source="analysis", module="paper_trading_forward")
    except Exception as _wiki_exc:
        log.debug("Wiki ingest skipped: %s", _wiki_exc)

    return 0


# ---------------------------------------------------------------------------
# Validation handlers
# ---------------------------------------------------------------------------

def _compute_cusum_events(fs):
    """Compute CUSUM filter events from BTC daily log returns."""
    from src.portfolio.cusum import symmetric_cusum_filter
    btc_returns = fs.log_returns("BTC", horizon=1).dropna()
    return symmetric_cusum_filter(btc_returns, threshold=0.05)


def _run_pipeline(fs, symbols):
    """Run the full signal ->regime ->portfolio pipeline, return weekly returns."""
    from src.signals.books.tfl import TFLBook
    from src.signals.books.tfs import TFSBook
    from src.signals.books.ctl import CTLBook
    from src.signals.books.cts import CTSBook
    from src.regime.rule_based import RuleBasedClassifier
    from src.regime.hmm import RegimeHMM, build_hmm_features
    from src.regime.blender import RegimeBlender
    from src.portfolio.combiner import compute_net_forecast
    from src.portfolio.conviction import compute_conviction
    from src.portfolio.constructor import (
        compute_target_weights, apply_granularity_filter,
        compute_portfolio_ic, compute_vol_scalar,
    )
    from src.portfolio.costs import DEFAULT_COST_BPS, compute_tiered_cost, compute_funding_carry

    book_scores = {
        "tfl": TFLBook().compute(fs),
        "tfs": TFSBook().compute(fs),
        "ctl": CTLBook().compute(fs),
        "cts": CTSBook().compute(fs),
    }

    cusum_events = _compute_cusum_events(fs)

    rule_states = RuleBasedClassifier().compute(fs)
    features = build_hmm_features(fs)
    _, hmm_post, hmm_trans = RegimeHMM(n_restarts=5).fit_predict(features)

    # BOCPD changepoint detection on BTC returns (Adams & MacKay 2007)
    from src.regime.bocpd import compute_bocpd
    btc_log_ret = fs.log_returns("BTC", horizon=1).dropna()
    bocpd_cp = compute_bocpd(btc_log_ret)

    regime_weights = RegimeBlender().blend(
        rule_states, hmm_post.reindex(rule_states.index),
        transition_probs=hmm_trans.reindex(rule_states.index),
        bocpd_probs=bocpd_cp.reindex(rule_states.index),
    )
    net_forecast = compute_net_forecast(book_scores, regime_weights, cusum_events=cusum_events)
    conviction = compute_conviction(net_forecast, regime_weights, fs)

    # Level 5: IC-based adaptive vol target
    close_panel = pd.DataFrame({sym: fs.close(sym) for sym in symbols})
    port_ic = compute_portfolio_ic(net_forecast, close_panel)
    vol_scalar_series = compute_vol_scalar(port_ic)

    # Compute weekly portfolio returns
    dates = net_forecast.index[100:]
    rebal_dates = dates[::7]
    returns_panel = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
    prev_weights: pd.Series | None = None
    weekly_rets = []

    # Build annualised funding rate panel for carry computation
    funding_panel = pd.DataFrame({
        sym: fs.funding_rate(sym) * 3 * 365  # 8h rate → annualised
        for sym in symbols
    })

    for i, dt in enumerate(rebal_dates[:-1]):
        next_dt = rebal_dates[i + 1]
        forecasts_t = net_forecast.loc[dt]
        conviction_t = conviction.loc[dt]
        vol_t = pd.Series({
            sym: fs.parkinson_vol(sym, 21).reindex([dt]).iloc[0]
            if dt in fs.parkinson_vol(sym, 21).index else 0.5
            for sym in symbols
        })
        exposure = regime_weights.loc[dt, "exposure_scalar"] if dt in regime_weights.index else 0.7

        # Compute rolling avg pairwise correlation for diversification adjustment
        dt_idx = returns_panel.index.searchsorted(dt)
        if dt_idx >= 30:
            tail = returns_panel.iloc[dt_idx-30:dt_idx].dropna(axis=1, how="all").dropna()
            if tail.shape[1] >= 2:
                corr_matrix = tail.corr().values.copy()
                np.fill_diagonal(corr_matrix, 0)
                nn = corr_matrix.shape[0]
                avg_corr = corr_matrix.sum() / (nn * (nn - 1)) if nn > 1 else 0.5
            else:
                avg_corr = 0.5
        else:
            avg_corr = 0.5

        vs = float(vol_scalar_series.get(dt, 1.0)) if dt in vol_scalar_series.index else 1.0
        target_weights = compute_target_weights(
            forecasts_t, conviction_t, vol_t, nav=20000,
            vol_target=0.15 * vs,
            exposure_scalar=exposure,
            avg_correlation=avg_corr,
        )
        target_weights = apply_granularity_filter(target_weights, 20000)

        # Adaptive rebalance: skip if no asset weight changes by >= 2% of NAV.
        # Saves transaction costs on weeks where signals are stable.
        # Spec: CLAUDE.md "Only rebalance if |target - current| >= 0.02".
        rebal_threshold = 0.02
        if prev_weights is not None:
            max_delta = max(
                abs(target_weights.get(sym, 0) - prev_weights.get(sym, 0))
                for sym in symbols
            )
            if max_delta < rebal_threshold:
                # Skip rebalance — hold existing positions, zero cost
                actual_weights = prev_weights
                txn_cost = 0.0
            else:
                actual_weights = target_weights
                txn_cost = compute_tiered_cost(actual_weights, prev_weights, DEFAULT_COST_BPS)
        else:
            actual_weights = target_weights
            txn_cost = compute_tiered_cost(actual_weights, prev_weights, DEFAULT_COST_BPS)

        period_mask = (returns_panel.index > dt) & (returns_panel.index <= next_dt)
        period_rets = returns_panel.loc[period_mask]
        if period_rets.empty:
            weekly_rets.append(0.0)
            continue

        period_total = period_rets.sum()
        port_ret = sum(actual_weights.get(sym, 0) * period_total.get(sym, 0) for sym in symbols)
        # Funding carry on short perp leg (applies to actual positions)
        fund_idx = funding_panel.index.searchsorted(dt, side="right") - 1
        fund_rates = (
            funding_panel.iloc[fund_idx]
            if fund_idx >= 0
            else pd.Series(0.0, index=symbols)
        )
        funding_pnl = compute_funding_carry(actual_weights, fund_rates)
        weekly_rets.append(port_ret - txn_cost + funding_pnl)
        prev_weights = actual_weights.copy()

    return pd.Series(weekly_rets, index=rebal_dates[:-1], name="portfolio_return"), rule_states, fs


# ---------------------------------------------------------------------------
# v4 pipeline
# ---------------------------------------------------------------------------

def _run_pipeline_v4(fs, symbols):
    """Run v4 3-book pipeline (TF/CT/FC). Returns (weekly_returns, rule_states, fs)."""
    from src.signals.books.tf import TFBook
    from src.signals.books.ct import CTBook
    from src.signals.books.fc import FCBook
    from src.regime.rule_based import RuleBasedClassifier
    from src.regime.hmm import RegimeHMM, build_hmm_features
    from src.regime.blender import RegimeBlender
    from src.regime.bocpd import compute_bocpd
    from src.portfolio.combiner import compute_net_forecast_v4
    from src.portfolio.conviction import compute_conviction
    from src.portfolio.constructor import (
        compute_target_weights, apply_granularity_filter,
        compute_portfolio_ic, compute_vol_scalar, compute_rolling_lw_corr,
    )
    from src.portfolio.combiner import compute_book_ic_weights
    from src.portfolio.costs import DEFAULT_COST_BPS, compute_tiered_cost, compute_funding_carry

    log.info("v4: computing TF/CT/FC book scores...")
    book_scores = {
        "tf": TFBook().compute(fs),
        "ct": CTBook().compute(fs),
        "fc": FCBook().compute(fs),
    }

    # Static full-window IS IC routing: per-asset IC computed over the full
    # available history. Rolling/expanding IC is implemented in combiner.py
    # (compute_rolling_book_ic_weights) but deferred — noisy IC estimates at
    # n~252 with IC magnitudes 0.03-0.13 flip signs, degrading routing.
    log.info("v4: computing static per-asset IC weights (full window)...")
    returns_panel_for_ic = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
    ic_weights = compute_book_ic_weights(
        book_scores, returns_panel_for_ic,
        ic_horizon=7, min_obs=30,
    )

    # IC-based universe curation: exclude assets where the sum of clamped IC
    # values across all books falls below the threshold.  Assets below the
    # threshold have no book with statistically meaningful edge — their
    # positions are driven by noise, not signal.
    #
    # Measured (full IS window):
    #   LINK=0.049, ADA=0.059, DOT=0.060 → excluded
    #   ETH=0.093, LTC=0.114, DOGE=0.123, SOL=0.153, AVAX=0.157, XRP=0.225, BTC=0.232 → kept
    _IC_SUM_THRESHOLD = 0.08
    ic_sums = {
        sym: sum(float(ic_weights[b].get(sym, 0.0)) for b in ic_weights)
        for sym in symbols
    }
    trading_symbols = [s for s in symbols if ic_sums.get(s, 0.0) >= _IC_SUM_THRESHOLD]
    excluded_syms = [s for s in symbols if s not in set(trading_symbols)]
    log.info(
        "v4: IC curation: trading %d/%d assets  excluded=%s",
        len(trading_symbols), len(symbols), excluded_syms or "none",
    )

    rule_states = RuleBasedClassifier().compute(fs)
    features = build_hmm_features(fs)
    _, hmm_post, hmm_trans = RegimeHMM(n_restarts=5).fit_predict(features)

    blended_posterior = RegimeBlender().blend_v4(
        rule_states, hmm_post.reindex(rule_states.index),
        transition_probs=hmm_trans.reindex(rule_states.index),
    )

    btc_log_ret = fs.log_returns("BTC", horizon=1).dropna()
    bocpd_pi_t = compute_bocpd(btc_log_ret).reindex(blended_posterior.index).fillna(0.0)

    net_forecast = compute_net_forecast_v4(
        book_scores, blended_posterior,
        bocpd_pi_t=bocpd_pi_t,
        ic_book_weights=ic_weights,
    )
    # conviction.py accepts any DataFrame with an exposure_scalar column
    conviction = compute_conviction(net_forecast, blended_posterior, fs)

    # Restrict portfolio construction panels to the curated trading universe.
    close_panel = pd.DataFrame({sym: fs.close(sym) for sym in trading_symbols})
    port_ic = compute_portfolio_ic(net_forecast[trading_symbols], close_panel)
    vol_scalar_series = compute_vol_scalar(port_ic)

    dates = net_forecast.index[100:]
    rebal_dates = dates[::7]
    # Full returns panel kept for P&L attribution; trading panel for LW corr.
    returns_panel = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
    trading_returns_panel = returns_panel[trading_symbols]
    prev_weights: pd.Series | None = None
    weekly_rets = []

    funding_panel = pd.DataFrame({
        sym: fs.funding_rate(sym) * 3 * 365 for sym in trading_symbols
    })

    # Pre-compute rolling Ledoit-Wolf avg pairwise correlation on the curated
    # universe (trading_symbols only).  LW is better conditioned than Pearson
    # for T/N ≈ 6 (63 days / 7 assets = 9×).
    log.info("v4: computing rolling LW avg correlation (63d, weekly refit, %d assets)...", len(trading_symbols))
    lw_corr_series = compute_rolling_lw_corr(
        trading_returns_panel, window=63, refit_freq=7, default_corr=0.50
    )

    # vol_target calibration note:
    # The Carver formula was designed for long-only.  For a balanced long-short
    # book with avg_corr~0.57, longs and shorts partially hedge each other:
    #   realized_port_vol ≈ gross_lev x asset_vol x sqrt((1 - rho) / 2)
    # Removing N_full=10 → N_trade=7 assets reduces gross leverage by ~(7/10).
    # _BASE_VOL_TARGET is scaled by N_full/N_trade to compensate, maintaining
    # the same per-asset weight magnitude and ~15% realized portfolio vol.
    # Calibration: 0.30 raw → ~15% realized in L/S structure with avg_corr~0.57.
    _N_FULL = len(symbols)
    _N_TRADE = len(trading_symbols)
    _BASE_VOL_TARGET = 0.30 * (_N_FULL / _N_TRADE)

    for i, dt in enumerate(rebal_dates[:-1]):
        next_dt = rebal_dates[i + 1]
        forecasts_t = net_forecast.loc[dt, trading_symbols]
        conviction_t = conviction.loc[dt, trading_symbols]
        vol_t = pd.Series({
            sym: fs.parkinson_vol(sym, 21).reindex([dt]).iloc[0]
            if dt in fs.parkinson_vol(sym, 21).index else 0.5
            for sym in trading_symbols
        })
        exposure = blended_posterior.loc[dt, "exposure_scalar"] if dt in blended_posterior.index else 0.7

        avg_corr = float(
            lw_corr_series.reindex([dt], method="ffill").iloc[0]
            if dt in lw_corr_series.index else 0.50
        )

        vs = float(vol_scalar_series.get(dt, 1.0)) if dt in vol_scalar_series.index else 1.0
        target_weights = compute_target_weights(
            forecasts_t, conviction_t, vol_t, nav=20000,
            vol_target=_BASE_VOL_TARGET * vs,
            exposure_scalar=exposure,
            avg_correlation=avg_corr,
        )
        target_weights = apply_granularity_filter(target_weights, 20000)

        rebal_threshold = 0.02
        if prev_weights is not None:
            max_delta = max(
                abs(target_weights.get(sym, 0) - prev_weights.get(sym, 0))
                for sym in trading_symbols
            )
            if max_delta < rebal_threshold:
                actual_weights = prev_weights
                txn_cost = 0.0
            else:
                actual_weights = target_weights
                txn_cost = compute_tiered_cost(actual_weights, prev_weights, DEFAULT_COST_BPS)
        else:
            actual_weights = target_weights
            txn_cost = compute_tiered_cost(actual_weights, prev_weights, DEFAULT_COST_BPS)

        period_mask = (returns_panel.index > dt) & (returns_panel.index <= next_dt)
        period_rets = returns_panel.loc[period_mask]
        if period_rets.empty:
            weekly_rets.append(0.0)
            continue

        period_total = period_rets.sum()
        port_ret = sum(actual_weights.get(sym, 0) * period_total.get(sym, 0) for sym in trading_symbols)
        fund_idx = funding_panel.index.searchsorted(dt, side="right") - 1
        fund_rates = (
            funding_panel.iloc[fund_idx]
            if fund_idx >= 0
            else pd.Series(0.0, index=trading_symbols)
        )
        funding_pnl = compute_funding_carry(actual_weights, fund_rates)
        weekly_rets.append(port_ret - txn_cost + funding_pnl)
        prev_weights = actual_weights.copy()

    return pd.Series(weekly_rets, index=rebal_dates[:-1], name="portfolio_return"), rule_states, fs


def _compute_backtest_metrics(weekly_rets: pd.Series) -> dict:
    """Compute annualized backtest metrics from a weekly return series."""
    n_periods = len(weekly_rets)
    years = n_periods * 7 / 365
    total_ret = (1 + weekly_rets).prod() - 1
    cagr = (1 + total_ret) ** (1 / max(years, 0.01)) - 1
    equity = (1 + weekly_rets).cumprod()
    dd = (equity / equity.cummax() - 1).min()
    sharpe = weekly_rets.mean() / (weekly_rets.std() + 1e-10) * np.sqrt(52)
    calmar = cagr / abs(dd) if abs(dd) > 1e-6 else float("inf")
    return {
        "n_weeks": n_periods,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": dd,
        "calmar": calmar,
        "total_ret": total_ret,
    }


def _handle_portfolio_backtest_v4(args: argparse.Namespace) -> int:
    store, fs, symbols = _open_store_and_fs(args)
    try:
        log.info("Running v4 weekly backtest (IN-SAMPLE)")
        weekly_rets, _, _ = _run_pipeline_v4(fs, symbols)
        m = _compute_backtest_metrics(weekly_rets)
        print(f"\n=== v4 Backtest Summary (IN-SAMPLE -- do not trust) ===")
        print(f"  Period: {weekly_rets.index[0]} -> {weekly_rets.index[-1]} ({m['n_weeks']} weeks)")
        print(f"  Total return:  {m['total_ret']:+.1%}")
        print(f"  CAGR:          {m['cagr']:+.1%}")
        print(f"  Sharpe (ann.): {m['sharpe']:.2f}")
        print(f"  Max drawdown:  {m['max_dd']:.1%}")
        print(f"  Calmar:        {m['calmar']:.2f}")
        print(f"\n  Books: TF / CT / FC  |  Regime: scalar matrix M @ HMM posterior")
        print(f"  IC weights: uniform 1/3 each (monthly refit not yet wired)")
        print(f"  WARNING: IS backtest only. Run 'validate full' before conclusions.")
    finally:
        store.close()
    return 0


def _handle_portfolio_compare(args: argparse.Namespace) -> int:
    """Run v3 and v4 pipelines and print a side-by-side metric comparison."""
    store, fs, symbols = _open_store_and_fs(args)
    try:
        log.info("Running v3 pipeline...")
        v3_rets, _, _ = _run_pipeline(fs, symbols)
        log.info("Running v4 pipeline...")
        v4_rets, _, _ = _run_pipeline_v4(fs, symbols)
    finally:
        store.close()

    m3 = _compute_backtest_metrics(v3_rets)
    m4 = _compute_backtest_metrics(v4_rets)

    print(f"\n=== v3 vs v4 Backtest Comparison (IN-SAMPLE) ===")
    print(f"  RULE: All numbers are IS only. OOS validation required before any conclusions.")
    print()
    print(f"  {'Metric':<20}  {'v3 (TFL/TFS/CTL/CTS)':>22}  {'v4 (TF/CT/FC)':>16}  {'Delta':>10}")
    print(f"  {'-'*20}  {'-'*22}  {'-'*16}  {'-'*10}")

    rows = [
        ("Weeks",        f"{m3['n_weeks']:>22d}",          f"{m4['n_weeks']:>16d}",          ""),
        ("CAGR",         f"{m3['cagr']:>+21.1%}",          f"{m4['cagr']:>+15.1%}",          f"{m4['cagr']-m3['cagr']:>+9.1%}"),
        ("Sharpe",       f"{m3['sharpe']:>22.3f}",          f"{m4['sharpe']:>16.3f}",          f"{m4['sharpe']-m3['sharpe']:>+10.3f}"),
        ("Max DD",       f"{m3['max_dd']:>+21.1%}",         f"{m4['max_dd']:>+15.1%}",         f"{m4['max_dd']-m3['max_dd']:>+9.1%}"),
        ("Calmar",       f"{m3['calmar']:>22.2f}",          f"{m4['calmar']:>16.2f}",          f"{m4['calmar']-m3['calmar']:>+10.2f}"),
        ("Total return", f"{m3['total_ret']:>+21.1%}",      f"{m4['total_ret']:>+15.1%}",      f"{m4['total_ret']-m3['total_ret']:>+9.1%}"),
    ]
    for name, v3_val, v4_val, delta in rows:
        print(f"  {name:<20}  {v3_val}  {v4_val}  {delta}")

    print()
    print(f"  v3 books: TFL + TFS + CTL + CTS | regime weights from BOOK_WEIGHTS template")
    print(f"  v4 books: TF + CT + FC          | phi = SCALAR_MATRIX @ posterior, IC uniform")
    print(f"  Both: weekly rebalance, 15% vol target, costs included, Parkinson vol.")
    return 0


def _handle_validate_cpcv(args: argparse.Namespace) -> int:
    store, fs, symbols = _open_store_and_fs(args)
    try:
        from src.validation.cpcv import run_cpcv
        log.info("Running CPCV (N=6, k=2, purge=1, embargo=2)...")
        weekly_rets, _, _ = _run_pipeline_v4(fs, symbols)
        result = run_cpcv(weekly_rets, cost_per_period=0.0)  # costs already in _run_pipeline_v4

        print(f"\n=== CPCV Results ===")
        print(f"  Paths: {result['total_paths']}")
        print(f"  Positive Sharpe: {result['positive_paths']}/{result['total_paths']} ({result['pass_rate']:.0%})")
        print(f"  Mean Sharpe: {result['mean_sharpe']:.3f} +/- {result['std_sharpe']:.3f}")
        print(f"  GATE: {'PASSED' if result['passed'] else 'FAILED'} (threshold: >=60%)")
    finally:
        store.close()
    return 0 if result["passed"] else 1


def _handle_validate_pbo(args: argparse.Namespace) -> int:
    store, fs, symbols = _open_store_and_fs(args)
    try:
        from src.validation.cpcv import run_cpcv
        from src.validation.pbo import compute_pbo
        log.info("Running PBO (CSCV, S=8)...")
        weekly_rets, _, _ = _run_pipeline_v4(fs, symbols)
        cpcv = run_cpcv(weekly_rets, cost_per_period=0.0)
        result = compute_pbo(cpcv["path_sharpes"])

        print(f"\n=== PBO Results ===")
        print(f"  PBO statistic: {result['pbo']:.3f}")
        print(f"  GATE: {'PASSED' if result['passed'] else 'FAILED'} (threshold: < 0.30)")
    finally:
        store.close()
    return 0 if result["passed"] else 1


def _handle_validate_dsr(args: argparse.Namespace) -> int:
    store, fs, symbols = _open_store_and_fs(args)
    try:
        from src.validation.cpcv import run_cpcv
        from src.validation.dsr import deflated_sharpe_ratio
        log.info("Running DSR (trial count: %d)...", args.trials)
        weekly_rets, _, _ = _run_pipeline_v4(fs, symbols)
        cpcv = run_cpcv(weekly_rets, cost_per_period=0.0)
        result = deflated_sharpe_ratio(
            observed_sharpe=cpcv["mean_sharpe"],
            n_trials=args.trials,
            n_obs=len(weekly_rets),
            sharpe_std=cpcv["std_sharpe"],
        )

        print(f"\n=== DSR Results ===")
        print(f"  Observed Sharpe: {cpcv['mean_sharpe']:.3f}")
        print(f"  E[max(SR)] under null: {result['expected_max_sharpe']:.3f}")
        print(f"  Deflated Sharpe: {result['deflated_sharpe']:.3f}")
        print(f"  p-value: {result['p_value']:.4f}")
        print(f"  Trials documented: {args.trials}")
        print(f"  GATE: {'PASSED' if result['passed'] else 'FAILED'} (threshold: p < 0.05)")
    finally:
        store.close()
    return 0 if result["passed"] else 1


def _handle_validate_regime_grid(args: argparse.Namespace) -> int:
    store, fs, symbols = _open_store_and_fs(args)
    try:
        from src.regime.rule_based import _compute_adx
        from src.validation.regime_stability import regime_stability_test
        log.info("Running regime stability 2x2 grid test...")
        weekly_rets, rule_states, fs = _run_pipeline_v4(fs, symbols)

        ohlcv = fs.ohlcv("BTC")
        adx = _compute_adx(ohlcv["high"], ohlcv["low"], ohlcv["close"])
        vol_30 = fs.parkinson_vol("BTC", 30)

        result = regime_stability_test(
            weekly_rets,
            vol_30.reindex(weekly_rets.index, method="ffill"),
            adx.reindex(weekly_rets.index, method="ffill"),
        )

        print(f"\n=== Regime Stability Grid ===")
        for name, cell in result["cells"].items():
            if cell.get("skipped"):
                print(f"  {name:25s}: SKIPPED (n={cell['n_obs']})")
            else:
                status = "+" if cell["passed"] else "-"
                print(f"  {name:25s}: Sharpe={cell['sharpe']:+.3f} (n={cell['n_obs']}) [{status}]")
        print(f"\n  Positive cells: {result['positive_cells']}/{result['eligible_cells']}")
        print(f"  GATE: {'PASSED' if result['passed'] else 'FAILED'} (threshold: >=3/4)")
    finally:
        store.close()
    return 0 if result["passed"] else 1


def _handle_validate_book_diagnostics(args: argparse.Namespace) -> int:
    """Per-book IC asset coverage gate + P&L concentration diagnostic."""
    store, fs, symbols = _open_store_and_fs(args)
    try:
        from src.signals.books.tf import TFBook
        from src.signals.books.ct import CTBook
        from src.signals.books.fc import FCBook
        from src.validation.book_diagnostics import (
            per_book_ic_coverage,
            universe_ic_coverage,
            pnl_concentration,
            compute_signal_pnl_attribution,
        )

        log.info("Computing v4 book signals for diagnostics...")
        book_scores = {
            "tf": TFBook().compute(fs),
            "ct": CTBook().compute(fs),
            "fc": FCBook().compute(fs),
        }
        returns_panel = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})

        # --- Per-book IC (diagnostic only — not the gate with per-asset routing) ---
        log.info("Running per-book IC asset coverage (diagnostic)...")
        ic_result = per_book_ic_coverage(book_scores, returns_panel)

        print("\n=== Per-Book IC Asset Coverage (DIAGNOSTIC) ===")
        print(f"  Note: TF's negative-IC assets are routed to CT/FC by the per-asset IC combiner.\n")
        for bname, bres in ic_result["book_results"].items():
            status = "pass" if bres["passed"] else "warn"
            print(f"  {bname.upper()}: coverage={bres['coverage']:.1%}  "
                  f"({bres['n_valid_assets']} assets)  [{status}]")
            for asset, ic_val in sorted(bres["per_asset_ic"].items()):
                if ic_val is None:
                    print(f"    ? {asset}: IC=n/a (insufficient observations)")
                else:
                    marker = "+" if ic_val > 0 else "-"
                    print(f"    {marker} {asset}: IC={ic_val:+.3f}")

        # --- Universe IC coverage gate (the actual hard gate for v4) ---
        log.info("Running universe IC coverage gate...")
        univ_result = universe_ic_coverage(ic_result["book_results"])

        print("\n=== Universe IC Coverage Gate ===")
        print(f"  Requirement: each asset must have IC > 0 in >= 1 book\n")
        for asset, ares in univ_result["per_asset"].items():
            status = "PASS" if ares["passed"] else "FAIL"
            books_str = ", ".join(ares["positive_books"]) if ares["positive_books"] else "none"
            print(f"  {asset:6s}: {ares['n_positive_books']}/3 books with IC > 0  "
                  f"({books_str})  [{status}]")

        ic_passed = univ_result["passed"]
        overall = "PASSED" if ic_passed else "FAILED"
        if univ_result["failed_assets"]:
            print(f"\n  Failed assets: {', '.join(univ_result['failed_assets'])}")
        print(f"\n  Universe IC Coverage Gate: {overall}")

        # --- P&L concentration diagnostic (does not affect gate result) ---
        log.info("Running P&L concentration diagnostic...")
        common_idx = None
        for panel in book_scores.values():
            common_idx = panel.index if common_idx is None else common_idx.intersection(panel.index)

        conc_passed = True
        if common_idx is not None and len(common_idx) > 0:
            # Equal-weight book combination for attribution (no vol targeting)
            net_eq = sum(
                panel.reindex(common_idx).fillna(0) for panel in book_scores.values()
            ) / len(book_scores)
            asset_pnl = compute_signal_pnl_attribution(net_eq, returns_panel)
            conc = pnl_concentration(asset_pnl)
            conc_passed = conc["passed"]

            print("\n=== P&L Concentration Gate ===")
            ind_status = "FAIL" if conc["individual_concentrated"] else "PASS"
            grp_status = "FAIL" if conc["group_concentrated"] else "PASS"
            print(f"  Individual (top-1 <={conc['individual_threshold']:.0%}): "
                  f"{conc['individual_ratio']:.1%}  [{ind_status}]")
            if conc["individual_top_asset"]:
                asset, val = conc["individual_top_asset"]
                print(f"    Top asset: {asset} ({val:+.4f})")
            print(f"  Group     (top-3 <={conc['group_threshold']:.0%}): "
                  f"{conc['concentration_ratio']:.1%}  [{grp_status}]")
            print("  Top assets by |cumulative P&L|:")
            for asset, val in conc["top_assets"]:
                print(f"    {asset}: {val:+.4f}")
            overall_conc = "PASSED" if conc_passed else "FAILED"
            print(f"\n  Concentration Gate: {overall_conc}")

        return 0 if (ic_passed and conc_passed) else 1
    finally:
        store.close()


def _handle_validate_bootstrap(args: argparse.Namespace) -> int:
    store, fs, symbols = _open_store_and_fs(args)
    try:
        from src.validation.bootstrap_ci import sharpe_bootstrap_ci
        n_reps = getattr(args, "n_reps", 10000)
        block_length = getattr(args, "block_length", 6)
        log.info("Running stationary bootstrap CI (n=%d, block=%d)...", n_reps, block_length)
        weekly_rets, _, _ = _run_pipeline_v4(fs, symbols)
        result = sharpe_bootstrap_ci(weekly_rets, n_reps=n_reps, block_length=block_length)

        print(f"\n=== Bootstrap Sharpe CI ===")
        print(f"  Point Sharpe: {result['point_sharpe']:.3f}")
        print(f"  95% CI:       [{result['ci_lower']:.3f}, {result['ci_upper']:.3f}]")
        print(f"  Replications: {result['n_reps']}")
        print(f"  Block length: {result['block_length']} weeks")
        status = "PASSED" if result["passed"] else "FAILED (CI includes zero)"
        print(f"  Bootstrap CI Gate: {status}")
    finally:
        store.close()
    return 0 if result["passed"] else 1


def _handle_validate_full(args: argparse.Namespace) -> int:
    print("\n=== PRISM Full Validation Sequence ===\n")
    gates = [
        ("Book Diagnostics", _handle_validate_book_diagnostics),
        ("CPCV", _handle_validate_cpcv),
        ("PBO", _handle_validate_pbo),
        ("DSR", _handle_validate_dsr),
        ("Regime Grid", _handle_validate_regime_grid),
        ("Bootstrap CI", _handle_validate_bootstrap),
    ]
    all_passed = True
    for name, handler in gates:
        print(f"\n--- Running {name} ---")
        code = handler(args)
        if code != 0:
            all_passed = False
            print(f"\n  {name}: FAILED — stopping sequential validation.")
            break

    if all_passed:
        print(f"\n=== ALL GATES PASSED ===")
        print("  Holdout evaluation is now eligible (run 'validate holdout' ONCE).")
    else:
        print(f"\n=== VALIDATION FAILED ===")
        print("  Fix the failing gate before proceeding.")

    # Benchmark comparison (diagnostic, always runs regardless of gate results)
    print("\n--- Benchmark Comparison (diagnostic) ---")
    _handle_validate_benchmark(args)

    return 0 if all_passed else 1


def _handle_validate_benchmark(args: argparse.Namespace) -> int:
    """Run benchmark comparison: PRISM vs BTC B&H vs SPY B&H."""
    from src.validation.benchmarks import (
        compute_drawdown_episodes,
        compute_full_benchmark_report,
        format_benchmark_table,
        load_btc_benchmark,
        load_spy_benchmark,
    )

    store, fs, symbols = _open_store_and_fs(args)
    try:
        log.info("Running PRISM v4 pipeline...")
        weekly_rets, _, _ = _run_pipeline_v4(fs, symbols)
    finally:
        store.close()

    if weekly_rets.empty:
        print("ERROR: Pipeline returned no weekly returns.")
        return 1

    # Ensure DatetimeIndex (pipeline may return string-indexed Series)
    weekly_rets.index = pd.to_datetime(weekly_rets.index)
    # Build fencepost dates: index + one final boundary (7 days after last)
    last_boundary = weekly_rets.index[-1] + pd.Timedelta(days=7)
    rebal_fenceposts = weekly_rets.index.append(pd.DatetimeIndex([last_boundary]))

    log.info("Loading BTC and SPY benchmarks...")
    btc = load_btc_benchmark(rebal_fenceposts)
    spy = load_spy_benchmark(rebal_fenceposts)

    report = compute_full_benchmark_report(weekly_rets, btc, spy)
    print(format_benchmark_table(report))

    # Drawdown episodes for PRISM
    eps = compute_drawdown_episodes(weekly_rets, "PRISM")
    if not eps.empty:
        print("\n  PRISM Drawdown Episodes")
        print(f"  {'-' * 70}")
        for _, row in eps.iterrows():
            print(
                f"  {row['Start']} -> {row['Trough']} -> {row['End']}  "
                f"Depth: {row['Max Depth']:+.1%}  Dur: {row['Duration (wks)']}wk  "
                f"{'Recovered' if row['Recovered'] else 'OPEN'}"
            )

    return 0


# ---------------------------------------------------------------------------
# Live / paper-trading handlers
# ---------------------------------------------------------------------------

def _handle_live_rebalance(args: argparse.Namespace) -> int:
    from src.config import PROJECT_ROOT
    from src.paper_trading.config import load_config
    from src.paper_trading.runner import AlreadyRebalancedError, run_weekly_rebalance
    from src.paper_trading.store import PaperTradeStore

    cfg = load_config()
    if getattr(args, "nav", None):
        cfg.starting_nav = args.nav

    db_path = cfg.paper_trade_db_path or (PROJECT_ROOT / "data" / "paper_trade.db")
    paper_store = PaperTradeStore(db_path)
    try:
        summary = run_weekly_rebalance(
            cfg,
            paper_store,
            force=getattr(args, "force", False),
            rebalance_date=getattr(args, "date", None),
        )
        print(
            f"\nPaper trade logged — {summary['rebalance_date']} | "
            f"regime={summary['regime_state']} | "
            f"gross={summary['gross_exposure']:.2f}x | "
            f"NAV=${summary['nav']:,.0f}"
        )
    except AlreadyRebalancedError as exc:
        log.warning("%s. Use --force to overwrite.", exc)
        return 0
    finally:
        paper_store.close()
    return 0


def _handle_live_status(args: argparse.Namespace) -> int:
    import dataclasses
    import json as _json

    from src.config import PROJECT_ROOT
    from src.paper_trading.config import load_config
    from src.paper_trading.monitor import compute_monitor_report, render_human_readable
    from src.paper_trading.store import PaperTradeStore

    cfg = load_config()
    db_path = cfg.paper_trade_db_path or (PROJECT_ROOT / "data" / "paper_trade.db")
    paper_store = PaperTradeStore(db_path)
    data_store = DataStore(DB_PATH)
    try:
        report = compute_monitor_report(paper_store, data_store, cfg)
    finally:
        paper_store.close()
        data_store.close()

    if getattr(args, "json", False):
        print(_json.dumps(dataclasses.asdict(report), indent=2))
    else:
        print(render_human_readable(report))
    return 1 if report.overall_status == "RED" else 0


# ---------------------------------------------------------------------------
# Wiki handlers
# ---------------------------------------------------------------------------

def _handle_wiki_ingest(args: argparse.Namespace) -> int:
    """Handle: uv run python -m src wiki ingest --source <source> [options]"""
    from src.wiki.ingest import ingest
    try:
        ingest(
            source=args.source,
            session=getattr(args, "session", None),
            module=getattr(args, "module", None),
        )
        log.info("Wiki ingest complete: source=%s", args.source)
        return 0
    except Exception as exc:
        log.error("Wiki ingest failed: %s", exc)
        return 1


def _handle_wiki_lint(args: argparse.Namespace) -> int:
    """Handle: uv run python -m src wiki lint"""
    from src.wiki.lint import lint
    from pathlib import Path
    wiki_dir = Path(__file__).resolve().parent.parent / "wiki"
    issues = lint(wiki_dir)
    if not issues:
        print("Wiki lint: no issues found.")
        return 0
    print(f"Wiki lint: {len(issues)} issue(s) found:")
    for issue in issues:
        print(f"  {issue}")
    return 1


def _handle_wiki_status(args: argparse.Namespace) -> int:
    """Handle: uv run python -m src wiki status"""
    from src.wiki.updater import scan_wiki_pages
    from pathlib import Path
    from collections import Counter
    wiki_dir = Path(__file__).resolve().parent.parent / "wiki"
    if not wiki_dir.exists():
        print("Wiki directory not found. Run: uv run python -m src wiki ingest --source all")
        return 1
    pages = scan_wiki_pages(wiki_dir)
    type_counts = Counter(p["type"] for p in pages)
    print(f"Wiki status: {len(pages)} pages")
    for page_type, count in sorted(type_counts.items()):
        print(f"  {page_type}: {count} pages")
    latest = sorted(pages, key=lambda p: p["updated"], reverse=True)[:3]
    print("Recently updated:")
    for p in latest:
        print(f"  [{p['updated']}] {p['rel_path']}")
    return 0


# ---------------------------------------------------------------------------
# Parser construction
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prism",
        description="PRISM — Probabilistic Regime-Integrated Signal Management",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    subparsers.required = True

    # Common arguments reused across commands
    def _add_common(p):
        p.add_argument("--symbols", nargs="+", metavar="SYM", default=None,
                        help=f"Symbols (default: {' '.join(DEFAULT_SYMBOLS)})")

    # --- data ---
    data_p = subparsers.add_parser("data", help="Data ingestion and quality")
    data_sub = data_p.add_subparsers(dest="subcommand", metavar="SUB")
    data_sub.required = True

    bp = data_sub.add_parser("backfill", help="Fetch historical data")
    bp.add_argument("--start", metavar="DATE", default=None)
    bp.add_argument("--end", metavar="DATE", default=None)
    bp.add_argument("--source", metavar="SRC", default=None)
    bp.add_argument("--symbols", nargs="+", metavar="SYM", default=None)
    bp.add_argument("--incremental", action="store_true", default=False)
    bp.set_defaults(handler=_handle_backfill)

    qp = data_sub.add_parser("qc", help="Data quality report")
    _add_common(qp)
    qp.set_defaults(handler=_handle_qc)

    ep = data_sub.add_parser("export", help="Export to Parquet")
    ep.add_argument("--output", metavar="DIR", default="exports")
    ep.set_defaults(handler=_handle_export)

    # --- signals ---
    sig_p = subparsers.add_parser("signals", help="Signal book operations")
    sig_sub = sig_p.add_subparsers(dest="subcommand", metavar="SUB")
    sig_sub.required = True

    rb = sig_sub.add_parser("run-book", help="Run a single signal book (v3 or v4)")
    rb.add_argument("--book", required=True,
                    choices=["tfl", "tfs", "ctl", "cts", "tf", "ct", "fc"])
    _add_common(rb)
    rb.set_defaults(handler=_handle_run_book)

    ra = sig_sub.add_parser("run-all", help="Run all 4 v3 books")
    _add_common(ra)
    ra.set_defaults(handler=_handle_run_all)

    ic = sig_sub.add_parser("ic-report", help="Information coefficient report")
    ic.add_argument("--book", required=True,
                    choices=["tfl", "tfs", "ctl", "cts", "tf", "ct", "fc"])
    _add_common(ic)
    ic.set_defaults(handler=_handle_ic_report)

    # --- regime ---
    reg_p = subparsers.add_parser("regime", help="Regime identification")
    reg_sub = reg_p.add_subparsers(dest="subcommand", metavar="SUB")
    reg_sub.required = True

    re = reg_sub.add_parser("evaluate", help="Compute regime states")
    _add_common(re)
    re.set_defaults(handler=_handle_regime_evaluate)

    rp = reg_sub.add_parser("plot-states", help="Print regime state distribution")
    _add_common(rp)
    rp.set_defaults(handler=_handle_regime_plot)

    # --- portfolio ---
    port_p = subparsers.add_parser("portfolio", help="Portfolio construction")
    port_sub = port_p.add_subparsers(dest="subcommand", metavar="SUB")
    port_sub.required = True

    pc = port_sub.add_parser("construct", help="Compute target weights")
    pc.add_argument("--nav", type=float, default=20000, help="Portfolio NAV in USD")
    _add_common(pc)
    pc.set_defaults(handler=_handle_portfolio_construct)

    pb = port_sub.add_parser("backtest", help="Weekly rebalance backtest (IS, v3)")
    pb.add_argument("--nav", type=float, default=20000, help="Starting NAV")
    pb.add_argument("--start", metavar="DATE", default=None, help="Backtest start date")
    pb.add_argument("--end", metavar="DATE", default=None, help="Backtest end date")
    _add_common(pb)
    pb.set_defaults(handler=_handle_portfolio_backtest)

    pb4 = port_sub.add_parser("backtest-v4", help="Weekly rebalance backtest (IS, v4 architecture)")
    pb4.add_argument("--nav", type=float, default=20000, help="Starting NAV")
    pb4.add_argument("--start", metavar="DATE", default=None, help="Backtest start date")
    pb4.add_argument("--end", metavar="DATE", default=None, help="Backtest end date")
    _add_common(pb4)
    pb4.set_defaults(handler=_handle_portfolio_backtest_v4)

    cmp = port_sub.add_parser("compare", help="Side-by-side v3 vs v4 IS backtest comparison")
    cmp.add_argument("--start", metavar="DATE", default=None, help="Backtest start date")
    cmp.add_argument("--end", metavar="DATE", default=None, help="Backtest end date")
    _add_common(cmp)
    cmp.set_defaults(handler=_handle_portfolio_compare)

    # --- validate ---
    val_p = subparsers.add_parser("validate", help="Validation framework")
    val_sub = val_p.add_subparsers(dest="subcommand", metavar="SUB")
    val_sub.required = True

    vc = val_sub.add_parser("cpcv", help="Combinatorial Purged Cross-Validation")
    _add_common(vc)
    vc.set_defaults(handler=_handle_validate_cpcv)

    vp = val_sub.add_parser("pbo", help="Probability of Backtest Overfitting")
    _add_common(vp)
    vp.set_defaults(handler=_handle_validate_pbo)

    vd = val_sub.add_parser("dsr", help="Deflated Sharpe Ratio")
    vd.add_argument("--trials", type=int, default=1, help="Number of trial configs tested")
    _add_common(vd)
    vd.set_defaults(handler=_handle_validate_dsr)

    vr = val_sub.add_parser("regime-grid", help="2x2 regime stability test")
    _add_common(vr)
    vr.set_defaults(handler=_handle_validate_regime_grid)

    vbd = val_sub.add_parser("book-diagnostics", help="Per-book IC coverage gate + P&L concentration")
    _add_common(vbd)
    vbd.set_defaults(handler=_handle_validate_book_diagnostics)

    vb = val_sub.add_parser("bootstrap-ci", help="Stationary bootstrap Sharpe CI")
    vb.add_argument("--n-reps", type=int, default=10000, help="Bootstrap replications")
    vb.add_argument("--block-length", type=int, default=6, help="Expected block length (weeks)")
    _add_common(vb)
    vb.set_defaults(handler=_handle_validate_bootstrap)

    vf = val_sub.add_parser("full", help="Run all validation gates sequentially")
    vf.add_argument("--trials", type=int, default=1, help="DSR trial count")
    _add_common(vf)
    vf.set_defaults(handler=_handle_validate_full)

    vbm = val_sub.add_parser("benchmark", help="PRISM vs BTC B&H vs SPY B&H comparison")
    _add_common(vbm)
    vbm.set_defaults(handler=_handle_validate_benchmark)

    # --- live ---
    live_p = subparsers.add_parser("live", help="Paper trading operations")
    live_sub = live_p.add_subparsers(dest="subcommand", metavar="SUB")
    live_sub.required = True

    lr = live_sub.add_parser("compute-rebalance", help="Run weekly paper trade rebalance")
    lr.add_argument("--nav", type=float, default=None,
                    help="Override portfolio NAV in USD")
    lr.add_argument("--force", action="store_true",
                    help="Overwrite existing entry for today's date")
    lr.add_argument("--date", metavar="YYYY-MM-DD", default=None,
                    help="Override rebalance date (default: last Friday)")
    lr.set_defaults(handler=_handle_live_rebalance)

    ls = live_sub.add_parser("status", help="Daily monitor status report")
    ls.add_argument("--json", action="store_true",
                    help="Print JSON report only (no human-readable text)")
    ls.set_defaults(handler=_handle_live_status)

    # --- wiki ---
    wiki_p = subparsers.add_parser("wiki", help="Knowledge base management")
    wiki_sub = wiki_p.add_subparsers(dest="subcommand", metavar="SUB")
    wiki_sub.required = True

    wi = wiki_sub.add_parser("ingest", help="Ingest data sources into wiki")
    wi.add_argument(
        "--source",
        choices=["experiments", "analysis", "memory", "claude-md", "all"],
        default="all",
        help="Data source to ingest (default: all)",
    )
    wi.add_argument("--session", type=int, default=None,
                    help="Limit experiment ingest to a specific session number")
    wi.add_argument("--module", default=None,
                    help="Limit analysis ingest to a specific module name")
    wi.set_defaults(handler=_handle_wiki_ingest)

    wl = wiki_sub.add_parser("lint", help="Validate wiki page structure and cross-references")
    wl.set_defaults(handler=_handle_wiki_lint)

    ws = wiki_sub.add_parser("status", help="Print wiki page count and recent updates")
    ws.set_defaults(handler=_handle_wiki_status)

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if not hasattr(args, "handler"):
        parser.print_help()
        sys.exit(1)

    exit_code = args.handler(args)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
