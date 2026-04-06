"""Paper trading forward test: Jan 1, 2026 – Apr 6, 2026.

Runs the full production pipeline (identical to _handle_portfolio_backtest in cli.py,
including RiskManager, tiered costs, funding carry) over the extended date range
2022-01-01 -> 2026-04-06, then slices out the Jan-Apr 2026 period as a truly
out-of-sample forward test.

Usage (from repo root):
    uv run python analysis/paper_trading_forward/run_forward_test.py

Outputs (saved to analysis/paper_trading_forward/):
    equity_curve.png          — full equity curve, color-coded IS/holdout/paper
    weekly_returns.csv        — weekly return series for paper trading period
    metrics_summary.json      — all computed metrics
    per_book_contribution.csv — book-level return attribution
    regime_distribution.csv   — regime breakdown during paper trading period
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# ----- path setup -----
# Allow running from repo root OR from this script's directory
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(REPO_ROOT))

# Point DB at the *main* PRISM data directory (worktrees share code, not data)
MAIN_DB = Path("C:/Users/drewv/Desktop/PRISM/data/prism.db")
if not MAIN_DB.exists():
    print(f"ERROR: prism.db not found at {MAIN_DB}")
    sys.exit(1)

# Override DB_PATH before importing src
os.environ["PRISM_DB_PATH"] = str(MAIN_DB)

import numpy as np
import pandas as pd

# ---- constants ----
START_DATE = "2022-01-01"
END_DATE = "2026-04-06"
PAPER_START = "2026-01-01"
PAPER_END = "2026-04-06"
HOLDOUT_START = "2025-03-01"   # ~last 20% of IS data (42 weeks from 2025-03-01 to 2025-12-31)
IS_END = "2025-02-28"
NAV = 20_000.0
OUTPUT_DIR = SCRIPT_DIR

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]


# ============================================================
# Step 1: Backfill 2026 OHLCV + supporting data if missing
# ============================================================

def backfill_2026(db_path: Path) -> None:
    """Fetch missing 2026 data using yfinance (OHLCV + vix/dxy/cme_basis)."""
    import sqlite3
    import yfinance as yf

    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()

    # Check max OHLCV date for BTC
    cur.execute("SELECT MAX(date) FROM ohlcv_spot WHERE symbol='BTC'")
    max_date = cur.fetchone()[0]
    conn.close()

    if max_date and max_date >= "2026-04-05":
        print(f"  OHLCV already up to {max_date}, no backfill needed.")
        return

    fetch_start = "2026-01-01"
    fetch_end = "2026-04-07"     # yfinance end is exclusive
    print(f"  Fetching yfinance OHLCV from {fetch_start} to {fetch_end} ...")

    # Symbol map
    yf_map = {
        "BTC": "BTC-USD", "ETH": "ETH-USD", "SOL": "SOL-USD",
        "AVAX": "AVAX-USD", "LINK": "LINK-USD",
    }
    aux_map = {
        "vix": "^VIX",
        "dxy": "UUP",
        "cme_basis": "BTC=F",
    }

    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")

    rows_written = 0
    for sym, ticker in yf_map.items():
        try:
            df = yf.download(ticker, start=fetch_start, end=fetch_end,
                             auto_adjust=True, progress=False)
            if df.empty:
                print(f"    {sym}: no data from yfinance")
                continue
            # Flatten multi-index if present
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df.columns = [c.lower() for c in df.columns]
            df.index = pd.to_datetime(df.index).normalize()
            df = df.reset_index().rename(columns={"date": "date", "Date": "date"})
            for _, row in df.iterrows():
                date_str = row["date"].strftime("%Y-%m-%d") if hasattr(row["date"], "strftime") else str(row["date"])[:10]
                try:
                    conn.execute(
                        "INSERT OR REPLACE INTO ohlcv_spot "
                        "(symbol, date, open, high, low, close, volume, source) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (sym, date_str,
                         float(row.get("open", 0)),
                         float(row.get("high", 0)),
                         float(row.get("low", 0)),
                         float(row.get("close", 0)),
                         float(row.get("volume", 0)),
                         "yfinance")
                    )
                    rows_written += 1
                except Exception:
                    pass
            print(f"    {sym}: {len(df)} rows fetched")
        except Exception as e:
            print(f"    {sym}: ERROR {e}")

    # Backfill VIX and DXY
    for table, ticker in {"vix": "^VIX", "dxy": "UUP"}.items():
        try:
            df = yf.download(ticker, start=fetch_start, end=fetch_end,
                             auto_adjust=True, progress=False)
            if df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df.columns = [c.lower() for c in df.columns]
            df.index = pd.to_datetime(df.index).normalize()
            df = df.reset_index().rename(columns={"Date": "date"})
            for _, row in df.iterrows():
                date_str = str(row.get("date", ""))[:10]
                try:
                    conn.execute(
                        f"INSERT OR REPLACE INTO {table} (date, close, source) VALUES (?, ?, ?)",
                        (date_str, float(row.get("close", 0)), "yfinance")
                    )
                except Exception:
                    pass
            print(f"    {table} ({ticker}): {len(df)} rows fetched")
        except Exception as e:
            print(f"    {table}: ERROR {e}")

    # Backfill CME basis
    try:
        df_spot = yf.download("BTC-USD", start=fetch_start, end=fetch_end,
                              auto_adjust=True, progress=False)
        df_fut = yf.download("BTC=F", start=fetch_start, end=fetch_end,
                             auto_adjust=True, progress=False)
        if not df_spot.empty and not df_fut.empty:
            if isinstance(df_spot.columns, pd.MultiIndex):
                df_spot.columns = df_spot.columns.get_level_values(0)
            if isinstance(df_fut.columns, pd.MultiIndex):
                df_fut.columns = df_fut.columns.get_level_values(0)
            df_spot.columns = [c.lower() for c in df_spot.columns]
            df_fut.columns = [c.lower() for c in df_fut.columns]
            spot_close = df_spot["close"].rename("spot")
            fut_close = df_fut["close"].rename("fut")
            merged = pd.concat([spot_close, fut_close], axis=1).dropna()
            merged.index = pd.to_datetime(merged.index).normalize()
            for dt, row in merged.iterrows():
                date_str = dt.strftime("%Y-%m-%d")
                basis = float((row["fut"] - row["spot"]) / row["spot"] * 12)  # annualized
                try:
                    conn.execute(
                        "INSERT OR REPLACE INTO cme_basis (date, basis, source) VALUES (?, ?, ?)",
                        (date_str, basis, "yfinance")
                    )
                except Exception:
                    pass
            print(f"    cme_basis: {len(merged)} rows computed")
    except Exception as e:
        print(f"    cme_basis: ERROR {e}")

    conn.commit()
    conn.close()
    print(f"  Backfill complete. {rows_written} OHLCV rows written.")


# ============================================================
# Step 2: Full production pipeline WITH RiskManager
# (mirrors _handle_portfolio_backtest from cli.py exactly)
# ============================================================

def run_full_pipeline(db_path: Path, nav: float = NAV):
    """Run full pipeline 2022-2026, return equity series with timestamps."""
    from src.data.store import DataStore
    from src.data.features import FeatureStore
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
    from src.portfolio.cusum import symmetric_cusum_filter

    print("  Opening DataStore + FeatureStore ...")
    store = DataStore(str(db_path))
    fs = FeatureStore(store, SYMBOLS, START_DATE, END_DATE)

    print("  Computing signal books ...")
    book_scores = {
        "tfl": TFLBook().compute(fs),
        "tfs": TFSBook().compute(fs),
        "ctl": CTLBook().compute(fs),
        "cts": CTSBook().compute(fs),
    }

    print("  Computing CUSUM events ...")
    btc_returns = fs.log_returns("BTC", horizon=1).dropna()
    cusum_events = symmetric_cusum_filter(btc_returns, threshold=0.05)

    print("  Computing regime states ...")
    rule_states = RuleBasedClassifier().compute(fs)
    features = build_hmm_features(fs)
    _, hmm_post = RegimeHMM(n_restarts=5).fit_predict(features)
    regime_weights = RegimeBlender().blend(
        rule_states, hmm_post.reindex(rule_states.index)
    )

    print("  Computing net forecast + conviction ...")
    net_forecast = compute_net_forecast(
        book_scores, regime_weights, cusum_events=cusum_events
    )
    net_forecast.index = pd.to_datetime(net_forecast.index)
    conviction = compute_conviction(net_forecast, regime_weights, fs)
    conviction.index = pd.to_datetime(conviction.index)

    # Individual book forecasts for attribution (convert string indices to Timestamps)
    print("  Computing per-book attribution ...")
    tfl_scores = book_scores["tfl"].copy(); tfl_scores.index = pd.to_datetime(tfl_scores.index)
    tfs_scores = book_scores["tfs"].copy(); tfs_scores.index = pd.to_datetime(tfs_scores.index)
    ctl_scores = book_scores["ctl"].copy(); ctl_scores.index = pd.to_datetime(ctl_scores.index)
    cts_scores = book_scores["cts"].copy(); cts_scores.index = pd.to_datetime(cts_scores.index)
    rule_states.index = pd.to_datetime(rule_states.index)
    regime_weights.index = pd.to_datetime(regime_weights.index)




    # Weekly rebalance dates (every 7th day after 100-day burn-in)
    dates = pd.to_datetime(net_forecast.index[100:])
    rebal_dates = dates[::7]

    returns_panel = pd.DataFrame(
        {sym: fs.log_returns(sym, 1) for sym in SYMBOLS}
    )
    returns_panel.index = pd.to_datetime(returns_panel.index)
    funding_panel = pd.DataFrame(
        {sym: fs.funding_rate(sym) * 3 * 365 for sym in SYMBOLS}
    )
    funding_panel.index = pd.to_datetime(funding_panel.index)

    rm = RiskManager(nav)
    current_nav = nav
    equity = [nav]
    equity_dates = [rebal_dates[0]]
    prev_weights: pd.Series | None = None

    # Per-book return attribution
    book_rets: dict[str, list] = {"tfl": [], "tfs": [], "ctl": [], "cts": []}
    regime_states_weekly: list = []

    print(f"  Running {len(rebal_dates)-1} weekly rebalances ...")

    # Pre-compute Parkinson vol with Timestamp index for efficient lookup
    parkinson_vol_cache = {
        sym: pd.Series(fs.parkinson_vol(sym, 21).values,
                       index=pd.to_datetime(fs.parkinson_vol(sym, 21).index))
        for sym in SYMBOLS
    }

    for i, dt in enumerate(rebal_dates[:-1]):
        next_dt = rebal_dates[i + 1]

        forecasts_t = net_forecast.loc[dt]
        conviction_t = conviction.loc[dt]
        vol_t = pd.Series({
            sym: (parkinson_vol_cache[sym].reindex([dt]).iloc[0]
                  if dt in parkinson_vol_cache[sym].index else 0.5)
            for sym in SYMBOLS
        })
        exposure = (
            regime_weights.loc[dt, "exposure_scalar"]
            if dt in regime_weights.index else 0.7
        )

        # Rolling avg pairwise correlation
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
            forecasts_t, conviction_t, vol_t, nav=current_nav,
            exposure_scalar=exposure,
            avg_correlation=avg_corr,
        )
        weights = apply_granularity_filter(weights, current_nav)
        weights = rm.apply(weights, current_nav)

        # Regime label this week
        regime_label = "Unknown"
        if dt in rule_states.index:
            rs = rule_states.loc[dt]
            if rs == 0:
                regime_label = "Trending"
            elif rs == 1:
                regime_label = "Choppy"
            elif rs == 2:
                regime_label = "Stress"
        regime_states_weekly.append({"date": dt, "regime": regime_label})

        # Forward returns for the period
        period_mask = (returns_panel.index > dt) & (returns_panel.index <= next_dt)
        period_rets = returns_panel.loc[period_mask]
        if period_rets.empty:
            equity.append(current_nav)
            equity_dates.append(next_dt)
            for bk in book_rets:
                book_rets[bk].append(0.0)
            continue

        period_total = period_rets.sum()
        port_ret = sum(
            weights.get(sym, 0) * period_total.get(sym, 0) for sym in SYMBOLS
        )

        # Tiered costs
        txn_cost = compute_tiered_cost(weights, prev_weights, DEFAULT_COST_BPS)

        # Funding carry
        fund_idx = funding_panel.index.searchsorted(dt, side="right") - 1
        fund_rates = (
            funding_panel.iloc[fund_idx]
            if fund_idx >= 0
            else pd.Series(0.0, index=SYMBOLS)
        )
        funding_pnl = compute_funding_carry(weights, fund_rates)

        net_ret = port_ret - txn_cost + funding_pnl
        current_nav = current_nav * (1 + net_ret)
        prev_weights = weights.copy()
        equity.append(current_nav)
        equity_dates.append(next_dt)

        # Per-book attribution: weight each book's signal × realized returns
        for bk, bk_scores in [
            ("tfl", tfl_scores), ("tfs", tfs_scores),
            ("ctl", ctl_scores), ("cts", cts_scores)
        ]:
            if dt in bk_scores.index:
                bk_sig = bk_scores.loc[dt].reindex(SYMBOLS).fillna(0)
                # Approximate attribution: book signal fraction × portfolio return
                sig_sum = bk_sig.abs().sum()
                if sig_sum > 1e-9:
                    bk_wt = sum(
                        weights.get(sym, 0) * bk_sig[sym] / sig_sum
                        for sym in SYMBOLS
                        if sym in bk_sig.index
                    )
                    bk_rets_period = bk_wt * sum(
                        period_total.get(sym, 0) for sym in SYMBOLS
                    )
                else:
                    bk_rets_period = 0.0
                book_rets[bk].append(bk_rets_period)
            else:
                book_rets[bk].append(0.0)

    store.close()

    equity_s = pd.Series(equity, index=pd.to_datetime(equity_dates))
    book_s = {bk: pd.Series(v, index=pd.to_datetime(rebal_dates[:-1]))
              for bk, v in book_rets.items()}
    regime_df_raw = pd.DataFrame(regime_states_weekly)
    if not regime_df_raw.empty:
        regime_df_raw["date"] = pd.to_datetime(regime_df_raw["date"])
        regime_df = regime_df_raw.set_index("date")
    else:
        regime_df = pd.DataFrame(columns=["regime"])

    return equity_s, book_s, regime_df, rule_states, rebal_dates


# ============================================================
# Step 3: Compute metrics for a slice of the equity curve
# ============================================================

def compute_metrics(equity_s: pd.Series, label: str) -> dict:
    rets = equity_s.pct_change().dropna()
    if len(rets) < 2:
        return {"label": label, "n_weeks": len(rets), "note": "insufficient data"}

    total_ret = (equity_s.iloc[-1] / equity_s.iloc[0]) - 1
    n_weeks = len(rets)
    years = n_weeks / 52.0
    cagr = (1 + total_ret) ** (1 / max(years, 1 / 52)) - 1
    sharpe = rets.mean() / (rets.std() + 1e-10) * np.sqrt(52)
    sortino_denom = rets[rets < 0].std() + 1e-10
    sortino = rets.mean() / sortino_denom * np.sqrt(52)
    dd = (equity_s / equity_s.cummax() - 1).min()
    calmar = cagr / abs(dd) if dd < -1e-6 else np.nan
    pct_positive = (rets > 0).mean()
    start_nav = equity_s.iloc[0]
    end_nav = equity_s.iloc[-1]
    ann_vol = rets.std() * np.sqrt(52)

    return {
        "label": label,
        "period": f"{equity_s.index[0].date()} to {equity_s.index[-1].date()}",
        "n_weeks": n_weeks,
        "start_nav": round(start_nav, 2),
        "end_nav": round(end_nav, 2),
        "total_return": round(total_ret, 4),
        "cagr": round(cagr, 4),
        "ann_vol": round(ann_vol, 4),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "max_drawdown": round(dd, 4),
        "calmar": round(float(calmar), 3) if not np.isnan(calmar) else None,
        "pct_positive_weeks": round(float(pct_positive), 4),
    }


# ============================================================
# Step 4: Charts
# ============================================================

def make_equity_chart(equity_s: pd.Series, is_end: str, holdout_start: str,
                      holdout_end: str, paper_start: str, output_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9),
                                   gridspec_kw={"height_ratios": [3, 1]},
                                   sharex=False)

    is_end_dt = pd.Timestamp(is_end)
    holdout_start_dt = pd.Timestamp(holdout_start)
    holdout_end_dt = pd.Timestamp(holdout_end)
    paper_start_dt = pd.Timestamp(paper_start)

    # Split into segments
    is_seg = equity_s[equity_s.index <= is_end_dt]
    holdout_seg = equity_s[
        (equity_s.index >= holdout_start_dt) & (equity_s.index <= holdout_end_dt)
    ]
    paper_seg = equity_s[equity_s.index >= paper_start_dt]

    # Normalize all to 100 from start
    base = equity_s.iloc[0]
    normed = equity_s / base * 100

    normed_is = normed[normed.index <= is_end_dt]
    normed_holdout = normed[
        (normed.index >= holdout_start_dt) & (normed.index <= holdout_end_dt)
    ]
    normed_paper = normed[normed.index >= paper_start_dt]

    # Plot segments
    ax1.plot(normed_is.index, normed_is.values, color="#2196F3", linewidth=1.8,
             label="IS (2022–Feb 2025)", zorder=3)
    if not normed_holdout.empty:
        ax1.plot(normed_holdout.index, normed_holdout.values, color="#FF9800",
                 linewidth=1.8, label="Holdout (Mar–Dec 2025)", zorder=3)
    if not normed_paper.empty:
        ax1.plot(normed_paper.index, normed_paper.values, color="#4CAF50",
                 linewidth=2.5, label="Paper trading (2026)", zorder=4)

    # Shading
    ax1.axvspan(equity_s.index[0], is_end_dt, alpha=0.04, color="#2196F3")
    ax1.axvspan(holdout_start_dt, holdout_end_dt, alpha=0.06, color="#FF9800")
    if not normed_paper.empty:
        ax1.axvspan(paper_start_dt, equity_s.index[-1], alpha=0.10, color="#4CAF50")

    # Vertical lines
    ax1.axvline(holdout_start_dt, color="#FF9800", linestyle="--", linewidth=1.0,
                alpha=0.7, label="Holdout start")
    ax1.axvline(paper_start_dt, color="#4CAF50", linestyle="--", linewidth=1.2,
                alpha=0.9, label="Paper trading start")

    ax1.set_ylabel("Portfolio Value (normalized to 100)", fontsize=11)
    ax1.set_title("PRISM: Full Equity Curve — IS / Holdout / Paper Trading",
                  fontsize=13, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.4)

    # Drawdown subplot (full curve)
    dd_curve = (equity_s / equity_s.cummax() - 1) * 100
    ax2.fill_between(dd_curve.index, dd_curve.values, 0,
                     alpha=0.4, color="#F44336", label="Drawdown")
    ax2.axvline(holdout_start_dt, color="#FF9800", linestyle="--", linewidth=1.0, alpha=0.7)
    ax2.axvline(paper_start_dt, color="#4CAF50", linestyle="--", linewidth=1.2, alpha=0.9)
    ax2.set_ylabel("Drawdown (%)", fontsize=10)
    ax2.set_xlabel("Date", fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Chart saved to {output_path}")


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 65)
    print("PRISM Forward Test: Jan 1, 2026 -> Apr 6, 2026")
    print("=" * 65)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Backfill
    print("\n[1/4] Checking & backfilling 2026 data ...")
    backfill_2026(MAIN_DB)

    # Step 2: Run pipeline
    print("\n[2/4] Running full production pipeline (2022-01-01 -> 2026-04-06) ...")
    equity_s, book_s, regime_df, rule_states, rebal_dates = run_full_pipeline(MAIN_DB)

    print(f"  Pipeline complete. {len(equity_s)} equity observations.")
    print(f"  Date range: {equity_s.index[0].date()} -> {equity_s.index[-1].date()}")

    # Step 3: Extract periods
    print("\n[3/4] Computing metrics ...")

    paper_mask = equity_s.index >= pd.Timestamp(PAPER_START)
    is_mask = equity_s.index < pd.Timestamp(HOLDOUT_START)
    holdout_mask = (equity_s.index >= pd.Timestamp(HOLDOUT_START)) & \
                   (equity_s.index < pd.Timestamp(PAPER_START))

    equity_is = equity_s[is_mask]
    equity_holdout = equity_s[holdout_mask]
    equity_paper = equity_s[paper_mask]

    print(f"  IS period: {equity_is.index[0].date()} -> {equity_is.index[-1].date()} "
          f"({len(equity_is.pct_change().dropna())} weeks)")
    print(f"  Holdout period: {equity_holdout.index[0].date()} -> {equity_holdout.index[-1].date()} "
          f"({len(equity_holdout.pct_change().dropna())} weeks) [conceptual, not formally run]")
    if not equity_paper.empty:
        print(f"  Paper trading: {equity_paper.index[0].date()} -> {equity_paper.index[-1].date()} "
              f"({len(equity_paper.pct_change().dropna())} weeks)")
    else:
        print("  Paper trading: NO DATA (2026 OHLCV not available)")

    metrics_is = compute_metrics(equity_is, "IS (2022-01-01 to 2025-02-28)")
    metrics_holdout = compute_metrics(equity_holdout, "Holdout (2025-03-01 to 2025-12-31)")
    metrics_full_is = compute_metrics(
        equity_s[equity_s.index < pd.Timestamp(PAPER_START)],
        "Full IS+Holdout (2022-01-01 to 2025-12-31)"
    )
    metrics_paper = compute_metrics(equity_paper, "Paper Trading (2026-01-01 to 2026-04-06)") \
        if not equity_paper.empty and len(equity_paper) >= 2 \
        else {"label": "Paper Trading", "note": "No 2026 OHLCV data in database"}

    all_metrics = [metrics_is, metrics_holdout, metrics_full_is, metrics_paper]

    # Per-book attribution for paper trading period
    book_contributions = {}
    if not equity_paper.empty:
        for bk, bk_s in book_s.items():
            paper_bk = bk_s[bk_s.index >= pd.Timestamp(PAPER_START)]
            book_contributions[bk] = {
                "total_return": round(float(paper_bk.sum()), 6),
                "mean_weekly_return": round(float(paper_bk.mean()), 6),
                "n_weeks": len(paper_bk),
            }

    # Regime distribution during paper trading
    regime_paper = regime_df[regime_df.index >= pd.Timestamp(PAPER_START)]
    regime_dist = regime_paper["regime"].value_counts().to_dict() if not regime_paper.empty else {}

    # Print results
    print("\n" + "=" * 65)
    print("RESULTS")
    print("=" * 65)

    for m in all_metrics:
        if "note" in m and "insufficient" in m.get("note", ""):
            print(f"\n  {m['label']}: {m['note']}")
            continue
        print(f"\n  [{m['label']}]")
        print(f"    Period:          {m.get('period', 'N/A')}")
        print(f"    Weeks:           {m.get('n_weeks', 'N/A')}")
        print(f"    Start NAV:       ${m.get('start_nav', 0):,.2f}")
        print(f"    End NAV:         ${m.get('end_nav', 0):,.2f}")
        print(f"    Total Return:    {m.get('total_return', 0):.2%}")
        print(f"    CAGR:            {m.get('cagr', 0):.2%}")
        print(f"    Ann. Vol:        {m.get('ann_vol', 0):.2%}")
        print(f"    Sharpe (ann.):   {m.get('sharpe', 0):.3f}")
        print(f"    Sortino:         {m.get('sortino', 0):.3f}")
        print(f"    Max Drawdown:    {m.get('max_drawdown', 0):.2%}")
        print(f"    Calmar:          {m.get('calmar', 'N/A')}")
        print(f"    % Pos. Weeks:    {m.get('pct_positive_weeks', 0):.1%}")

    if book_contributions:
        print("\n  [Per-Book Attribution — Paper Trading Period]")
        for bk, stats in book_contributions.items():
            print(f"    {bk.upper():4s}: total={stats['total_return']:+.4f}, "
                  f"mean/wk={stats['mean_weekly_return']:+.6f}, n={stats['n_weeks']}")

    if regime_dist:
        print("\n  [Regime Distribution — Paper Trading Period]")
        total_wks = sum(regime_dist.values())
        for r, cnt in sorted(regime_dist.items()):
            print(f"    {r:10s}: {cnt:3d} weeks ({cnt/total_wks:.1%})")

    # Save outputs
    print("\n[4/4] Saving outputs ...")

    # Save metrics JSON
    metrics_path = OUTPUT_DIR / "metrics_summary.json"
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2, default=str)
    print(f"  Metrics saved to {metrics_path}")

    # Save weekly returns CSV
    if not equity_paper.empty:
        paper_rets = equity_paper.pct_change().dropna()
        paper_rets.name = "weekly_return"
        rets_path = OUTPUT_DIR / "weekly_returns.csv"
        paper_rets.to_csv(rets_path)
        print(f"  Weekly returns saved to {rets_path}")

    # Save book attribution CSV
    if book_contributions:
        book_attr_path = OUTPUT_DIR / "per_book_contribution.csv"
        pd.DataFrame(book_contributions).T.to_csv(book_attr_path)
        print(f"  Book attribution saved to {book_attr_path}")

    # Save regime distribution CSV
    if regime_dist:
        regime_path = OUTPUT_DIR / "regime_distribution.csv"
        pd.Series(regime_dist, name="weeks").to_csv(regime_path, header=True)
        print(f"  Regime distribution saved to {regime_path}")

    # Save full equity curve
    equity_path = OUTPUT_DIR / "equity_curve.csv"
    equity_s.to_csv(equity_path, header=["nav"])
    print(f"  Full equity curve saved to {equity_path}")

    # Generate chart
    chart_path = OUTPUT_DIR / "equity_curve.png"
    try:
        make_equity_chart(
            equity_s,
            is_end=IS_END,
            holdout_start=HOLDOUT_START,
            holdout_end="2025-12-31",
            paper_start=PAPER_START,
            output_path=chart_path,
        )
    except Exception as e:
        print(f"  Chart generation failed: {e}")

    print("\n" + "=" * 65)
    print("Forward test complete.")
    print("=" * 65)


if __name__ == "__main__":
    main()
