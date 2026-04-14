"""Backfill paper_trade_log with full pipeline history.

Runs the v4 pipeline over the full data range and populates the
paper_trade_log table with weekly Friday rebalance entries, simulating
what paper trading would have looked like from the start date.

Usage:
    uv run python scripts/backfill_paper_trade.py [--start 2020-01-01] [--nav 10000]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_SYMBOLS, PROJECT_ROOT as PROJ_ROOT
from src.data.store import DataStore
from src.data.features import FeatureStore
from src.paper_trading.store import PaperTradeStore
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.regime.templates import SCALAR_MATRIX

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

LEGACY_SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]


def _compute_phi(posterior_row: pd.Series) -> dict[str, float | None]:
    """Compute tf_phi, ct_phi, fc_phi from regime posterior."""
    try:
        p = np.array([
            posterior_row["p_trending"],
            posterior_row["p_choppy"],
            posterior_row["p_stress"],
        ])
        if np.isnan(p).any():
            return {"tf_phi": None, "ct_phi": None, "fc_phi": None}
        phi = SCALAR_MATRIX @ p
        return {"tf_phi": float(phi[0]), "ct_phi": float(phi[1]), "fc_phi": float(phi[2])}
    except (KeyError, TypeError):
        return {"tf_phi": None, "ct_phi": None, "fc_phi": None}


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill paper_trade_log")
    parser.add_argument("--start", default="2020-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2026-04-06", help="End date (YYYY-MM-DD)")
    parser.add_argument("--nav", type=float, default=10_000, help="Starting NAV")
    args = parser.parse_args()

    symbols = DEFAULT_SYMBOLS
    db_path = PROJ_ROOT / "data" / "prism.db"
    paper_db = PROJ_ROOT / "data" / "paper_trade.db"

    log.info("Loading FeatureStore: %s to %s, %d symbols", args.start, args.end, len(symbols))
    data_store = DataStore(db_path)
    fs = FeatureStore(data_store, symbols, args.start, args.end)

    log.info("Running v4 pipeline with nav_start=%.0f ...", args.nav)
    result = run_v4_pipeline(fs, symbols, nav_start=args.nav)
    log.info("Pipeline complete. daily_nav has %d entries.", len(result.daily_nav))

    # ---- Sample at weekly Friday intervals ----
    daily_nav = result.daily_nav
    daily_weights = result.daily_weights  # DataFrame: dates x symbols
    net_forecast = result.net_forecast    # DataFrame: dates x symbols
    blended_posterior = result.blended_posterior  # DataFrame: dates x [p_trending, ...]

    # Normalize all indexes to DatetimeIndex for consistent lookup
    if daily_nav is not None and not isinstance(daily_nav.index, pd.DatetimeIndex):
        daily_nav.index = pd.to_datetime(daily_nav.index)
    if daily_weights is not None and not isinstance(daily_weights.index, pd.DatetimeIndex):
        daily_weights.index = pd.to_datetime(daily_weights.index)
    if net_forecast is not None and not isinstance(net_forecast.index, pd.DatetimeIndex):
        net_forecast.index = pd.to_datetime(net_forecast.index)
    if blended_posterior is not None and not isinstance(blended_posterior.index, pd.DatetimeIndex):
        blended_posterior.index = pd.to_datetime(blended_posterior.index)

    # Resample NAV to weekly Fridays
    friday_nav = daily_nav.resample("W-FRI").last().dropna()
    friday_dates = friday_nav.index
    log.info("Found %d Friday rebalance dates", len(friday_dates))

    # Weekly returns
    weekly_returns = friday_nav.pct_change()

    # Rolling 13-week Sharpe
    rolling_mean = weekly_returns.rolling(13).mean()
    rolling_std = weekly_returns.rolling(13).std()
    rolling_sharpe = (rolling_mean / rolling_std) * np.sqrt(52)

    # High-water mark and drawdown
    hwm = friday_nav.cummax()
    drawdown = (friday_nav / hwm) - 1.0

    # Cumulative return
    cumulative_return = (friday_nav / args.nav) - 1.0

    # ---- Open store and clear existing entries ----
    store = PaperTradeStore(paper_db)
    log.info("Clearing existing paper_trade_log entries ...")
    store._conn.execute("DELETE FROM paper_trade_log")
    store._conn.commit()

    # ---- Build entries ----
    prev_weights_dict: dict[str, float] = {}
    inserted = 0

    for i, dt in enumerate(friday_dates):
        date_str = dt.strftime("%Y-%m-%d")

        # Get weights at this Friday (use nearest available date)
        if daily_weights is not None and dt in daily_weights.index:
            weights_row = daily_weights.loc[dt]
        elif daily_weights is not None:
            # Find nearest preceding date
            mask = daily_weights.index <= dt
            if mask.any():
                nearest = daily_weights.index[mask][-1]
                weights_row = daily_weights.loc[nearest]
            else:
                weights_row = pd.Series(0.0, index=symbols)
        else:
            weights_row = pd.Series(0.0, index=symbols)

        weights_dict = {sym: float(weights_row.get(sym, 0.0)) for sym in symbols}

        # Forecasts
        if net_forecast is not None and dt in net_forecast.index:
            forecast_row = net_forecast.loc[dt]
        elif net_forecast is not None:
            mask = net_forecast.index <= dt
            if mask.any():
                nearest = net_forecast.index[mask][-1]
                forecast_row = net_forecast.loc[nearest]
            else:
                forecast_row = pd.Series(0.0, index=symbols)
        else:
            forecast_row = pd.Series(0.0, index=symbols)

        forecasts_dict = {sym: float(forecast_row.get(sym, 0.0)) for sym in symbols}

        # Trades (weight delta from previous week)
        trades_dict = {}
        for sym in symbols:
            trades_dict[sym] = weights_dict.get(sym, 0.0) - prev_weights_dict.get(sym, 0.0)
        prev_weights_dict = weights_dict.copy()

        # Regime posterior
        if blended_posterior is not None and dt in blended_posterior.index:
            post_row = blended_posterior.loc[dt]
        elif blended_posterior is not None:
            mask = blended_posterior.index <= dt
            if mask.any():
                nearest = blended_posterior.index[mask][-1]
                post_row = blended_posterior.loc[nearest]
            else:
                post_row = pd.Series(dtype=float)
        else:
            post_row = pd.Series(dtype=float)

        p_trending = float(post_row.get("p_trending", 0.0)) if "p_trending" in post_row.index else None
        p_choppy = float(post_row.get("p_choppy", 0.0)) if "p_choppy" in post_row.index else None
        p_stress = float(post_row.get("p_stress", 0.0)) if "p_stress" in post_row.index else None
        exposure_scalar = float(post_row.get("exposure_scalar", 1.0)) if "exposure_scalar" in post_row.index else None

        # Dominant regime
        if p_trending is not None and p_choppy is not None and p_stress is not None:
            probs = {"trending": p_trending, "choppy": p_choppy, "stress": p_stress}
            dominant_regime = max(probs, key=probs.get)
        else:
            dominant_regime = None

        # Phi values
        phi = _compute_phi(post_row) if len(post_row) > 0 else {"tf_phi": None, "ct_phi": None, "fc_phi": None}

        # Exposure metrics
        gross_exposure = sum(abs(v) for v in weights_dict.values())
        net_exposure = sum(v for v in weights_dict.values())

        # Build entry dict
        entry = {
            "rebalance_date": date_str,
            "nav": float(friday_nav.loc[dt]),
            "hwm": float(hwm.loc[dt]),
            "drawdown": float(drawdown.loc[dt]),
            "cumulative_return": float(cumulative_return.loc[dt]),
            "realized_return": float(weekly_returns.loc[dt]) if not np.isnan(weekly_returns.loc[dt]) else None,
            "rolling_13w_sharpe": float(rolling_sharpe.loc[dt]) if not np.isnan(rolling_sharpe.loc[dt]) else None,
            "gross_exposure": gross_exposure,
            "net_exposure": net_exposure,
            "dominant_regime": dominant_regime,
            "regime_state": dominant_regime,
            "p_trending": p_trending,
            "p_choppy": p_choppy,
            "p_stress": p_stress,
            "tf_phi": phi["tf_phi"],
            "ct_phi": phi["ct_phi"],
            "fc_phi": phi["fc_phi"],
            "bocpd_pi_t": None,  # Not directly stored in blended_posterior
            "exposure_scalar": exposure_scalar,
            "weights_json": json.dumps(weights_dict),
            "forecasts_json": json.dumps(forecasts_dict),
            "trades_json": json.dumps(trades_dict),
            "per_asset_ic_json": None,
        }

        # Legacy 5-asset columns
        for sym in LEGACY_SYMBOLS:
            key = sym.lower()
            entry[f"{key}_w"] = weights_dict.get(sym, 0.0)
            entry[f"{key}_forecast"] = forecasts_dict.get(sym, 0.0)
            entry[f"{key}_trade"] = trades_dict.get(sym, 0.0)

        store.insert_entry(entry)
        inserted += 1

    log.info(
        "Backfill complete: %d entries inserted. Date range: %s to %s",
        inserted,
        friday_dates[0].strftime("%Y-%m-%d"),
        friday_dates[-1].strftime("%Y-%m-%d"),
    )

    # ---- Quick verification ----
    df = store.get_all()
    log.info("Verification: %d rows in paper_trade_log", len(df))
    log.info("  First date: %s, NAV: %.2f", df["rebalance_date"].iloc[0], df["nav"].iloc[0])
    log.info("  Last date:  %s, NAV: %.2f", df["rebalance_date"].iloc[-1], df["nav"].iloc[-1])
    log.info("  Final cumulative return: %.2f%%", df["cumulative_return"].iloc[-1] * 100)
    sharpe_valid = df["rolling_13w_sharpe"].notna().sum()
    log.info("  Rows with valid 13w Sharpe: %d", sharpe_valid)

    store.close()


if __name__ == "__main__":
    main()
