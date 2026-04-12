"""Seed paper_trade.db and monitor.db with v4-architecture demo data.

Usage: uv run python scripts/seed_dashboard.py [--force]

Generates 14 weeks of paper trading entries with v4 fields:
- 3-book phi scalars (TF/CT/FC from SCALAR_MATRIX)
- Blended posterior (p_trending, p_choppy, p_stress)
- BOCPD pi_t values
- Per-asset IC routing weights
"""
from __future__ import annotations

import json
import random
import sys
from datetime import date, timedelta

import numpy as np

from src.paper_trading.store import PaperTradeStore
from src.paper_trading.monitor import MonitorFlag, MonitorReport
from src.monitoring.store import MonitorStore
from src.regime.templates import SCALAR_MATRIX, compute_regime_scalar

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]

# Posterior sequences — realistic soft posteriors per week
POSTERIOR_SEQUENCE = [
    {"p_trending": 0.75, "p_choppy": 0.20, "p_stress": 0.05},
    {"p_trending": 0.80, "p_choppy": 0.15, "p_stress": 0.05},
    {"p_trending": 0.65, "p_choppy": 0.30, "p_stress": 0.05},
    {"p_trending": 0.30, "p_choppy": 0.55, "p_stress": 0.15},
    {"p_trending": 0.20, "p_choppy": 0.50, "p_stress": 0.30},
    {"p_trending": 0.45, "p_choppy": 0.40, "p_stress": 0.15},
    {"p_trending": 0.10, "p_choppy": 0.25, "p_stress": 0.65},
    {"p_trending": 0.15, "p_choppy": 0.20, "p_stress": 0.65},
    {"p_trending": 0.25, "p_choppy": 0.50, "p_stress": 0.25},
    {"p_trending": 0.55, "p_choppy": 0.35, "p_stress": 0.10},
    {"p_trending": 0.70, "p_choppy": 0.25, "p_stress": 0.05},
    {"p_trending": 0.72, "p_choppy": 0.22, "p_stress": 0.06},
    {"p_trending": 0.40, "p_choppy": 0.45, "p_stress": 0.15},
    {"p_trending": 0.60, "p_choppy": 0.30, "p_stress": 0.10},
]

# Realistic per-asset IC values (from autoresearch findings)
BASE_IC = {
    "tf": {"BTC": 0.085, "ETH": 0.072, "SOL": 0.110, "AVAX": 0.045, "LINK": 0.068},
    "ct": {"BTC": 0.097, "ETH": 0.065, "SOL": 0.030, "AVAX": 0.020, "LINK": 0.040},
    "fc": {"BTC": 0.060, "ETH": 0.055, "SOL": 0.075, "AVAX": 0.035, "LINK": 0.050},
}


def seed_paper_trades(force: bool = False):
    ps = PaperTradeStore()
    if not ps.get_all().empty and not force:
        print("paper_trade.db already has data, use --force to overwrite.")
        ps.close()
        return

    random.seed(42)
    np.random.seed(42)
    start = date(2026, 1, 10)
    nav = 20000.0
    hwm = nav
    cum_rets: list[float] = []

    for week_idx in range(len(POSTERIOR_SEQUENCE)):
        rebal_date = start + timedelta(weeks=week_idx)
        while rebal_date.weekday() != 4:
            rebal_date += timedelta(days=1)

        post = POSTERIOR_SEQUENCE[week_idx]
        posterior_arr = np.array([post["p_trending"], post["p_choppy"], post["p_stress"]])

        # phi = SCALAR_MATRIX @ posterior (actual computation)
        phi_arr = compute_regime_scalar(posterior_arr)
        phi = {"tf": float(phi_arr[0]), "ct": float(phi_arr[1]), "fc": float(phi_arr[2])}

        # Dominant regime
        regime_names = ["Trending", "Choppy", "Stress"]
        dominant = regime_names[int(np.argmax(posterior_arr))]

        # Exposure scalar from templates
        exposure_map = {"Trending": 1.0, "Choppy": 0.6, "Stress": 0.4}
        exposure = float(posterior_arr @ np.array([1.0, 0.6, 0.4]))

        # BOCPD pi_t — low normally, spikes near stress periods
        bocpd = random.gauss(0.05, 0.03)
        if post["p_stress"] > 0.5:
            bocpd = random.gauss(0.6, 0.15)
        bocpd = max(0.0, min(1.0, bocpd))

        # Per-asset IC with noise
        per_asset_ic = {}
        for book, base in BASE_IC.items():
            per_asset_ic[book] = {
                sym: round(max(0.0, v + random.gauss(0, 0.01)), 4)
                for sym, v in base.items()
            }

        # Generate forecasts from phi-scaled IC (matching real pipeline flow)
        forecasts = {}
        for sym in SYMBOLS:
            # Net forecast = sum(phi[b] * ic[b][sym] * book_signal)
            # Book signals are random but regime-sensitive
            book_signals = {
                "tf": random.gauss(0.3 if dominant == "Trending" else -0.1, 0.3),
                "ct": random.gauss(0.3 if dominant == "Stress" else 0.0, 0.3),
                "fc": random.gauss(0.15, 0.2),
            }
            raw = sum(
                phi[b] * per_asset_ic[b][sym] * book_signals[b]
                for b in ["tf", "ct", "fc"]
            )
            forecasts[sym] = max(-1.0, min(1.0, raw * 5))  # scale to [-1, +1]

        # Weights derived FROM forecasts (positive forecast → long, negative → short)
        base_weights = {}
        for sym in SYMBOLS:
            # Simple vol-target sizing: forecast * conviction_proxy / vol_proxy
            conviction = abs(forecasts[sym]) ** 0.5
            base_weights[sym] = forecasts[sym] * conviction * 0.15

        weekly_ret = random.gauss(0.003, 0.025)
        if dominant == "Stress":
            weekly_ret = random.gauss(-0.01, 0.03)

        nav *= (1 + weekly_ret)
        hwm = max(hwm, nav)
        dd = (nav / hwm) - 1.0
        cum_rets.append(weekly_ret)
        cum_ret = (nav / 20000) - 1.0

        rolling_sharpe = None
        if len(cum_rets) >= 13:
            tail = np.array(cum_rets[-13:])
            rolling_sharpe = float(tail.mean() / (tail.std() + 1e-10) * (52 ** 0.5))

        gross = sum(abs(v) for v in base_weights.values())

        entry = {
            "rebalance_date": rebal_date.isoformat(),
            "regime_state": dominant,
            "exposure_scalar": round(exposure, 3),
            # v4 posterior
            "p_trending": round(post["p_trending"], 4),
            "p_choppy": round(post["p_choppy"], 4),
            "p_stress": round(post["p_stress"], 4),
            "dominant_regime": dominant,
            # v4 phi
            "tf_phi": round(phi["tf"], 4),
            "ct_phi": round(phi["ct"], 4),
            "fc_phi": round(phi["fc"], 4),
            # v4 BOCPD + IC
            "bocpd_pi_t": round(bocpd, 4),
            "per_asset_ic_json": json.dumps(per_asset_ic),
            # Positions
            "gross_exposure": round(gross, 3),
            "net_exposure": round(sum(base_weights.values()), 3),
            "dd_scale": round(max(0.1, 1 - (abs(dd) / 0.35) ** 1.5), 3),
            "realized_return": round(weekly_ret, 6),
            "nav": round(nav, 2),
            "hwm": round(hwm, 2),
            "drawdown": round(dd, 6),
            "cumulative_return": round(cum_ret, 6),
            "rolling_13w_sharpe": round(rolling_sharpe, 4) if rolling_sharpe else None,
        }

        for sym in SYMBOLS:
            sl = sym.lower()
            entry[f"{sl}_w"] = round(base_weights[sym], 4)
            entry[f"{sl}_forecast"] = round(forecasts[sym], 4)
            entry[f"{sl}_trade"] = round(random.gauss(0, 0.02), 4)

        ps.insert_entry(entry)

    ps.close()
    print(f"Seeded {len(POSTERIOR_SEQUENCE)} v4 paper trade entries (NAV: $20,000 -> ${nav:,.0f})")


def seed_monitor():
    # Read actual NAV/DD from paper_trade.db so the two tabs match
    ps = PaperTradeStore()
    df = ps.get_all()
    if df.empty:
        actual_nav = 20000.0
        actual_dd = 0.0
        actual_sharpe = None
        dominant = "Trending"
        n_weeks = 0
    else:
        last = df.iloc[-1]
        actual_nav = float(last.get("nav") or 20000)
        actual_dd = float(last.get("drawdown") or 0)
        actual_sharpe = last.get("rolling_13w_sharpe")
        if actual_sharpe is not None:
            actual_sharpe = float(actual_sharpe)
        dominant = str(last.get("dominant_regime") or last.get("regime_state") or "Trending")
        n_weeks = len(df)
    ps.close()

    ms = MonitorStore()
    dd_pct = f"{actual_dd:.1%}"
    sharpe_str = f"{actual_sharpe:.3f}" if actual_sharpe is not None else "N/A"

    report = MonitorReport(
        generated_at="2026-04-12T14:00:00+00:00",
        overall_status="YELLOW" if actual_dd <= -0.15 else "GREEN",
        flags=[
            MonitorFlag("drawdown", "GREEN", dd_pct, f"Drawdown within normal range: {dd_pct}"),
            MonitorFlag("rolling_13w_sharpe", "GREEN", sharpe_str, f"Rolling 13-week Sharpe: {sharpe_str}"),
            MonitorFlag("es99_breach", "GREEN", "-2.1%", "Worst weekly return -2.1% - within ES99 bound"),
            MonitorFlag("regime_state", "GREEN", dominant, f"Current regime: {dominant}"),
            MonitorFlag("data_ohlcv_spot_BTC", "GREEN", "2026-04-12", "ohlcv_spot/BTC: fresh (2026-04-12)"),
            MonitorFlag("data_ohlcv_spot_ETH", "GREEN", "2026-04-12", "ohlcv_spot/ETH: fresh (2026-04-12)"),
            MonitorFlag("data_funding_rate_BTC", "GREEN", "2026-04-11", "funding_rate/BTC: fresh (2026-04-11)"),
            MonitorFlag("data_fear_greed__market", "YELLOW", "2026-04-09", "fear_greed/_market: 2026-04-09 (3d ago - warn)"),
        ],
        rolling_13w_sharpe=actual_sharpe,
        current_drawdown=actual_dd,
        current_nav=actual_nav,
        regime_state=dominant,
        weeks_logged=n_weeks,
        data_freshness={
            "ohlcv_spot": {"BTC": "2026-04-12", "ETH": "2026-04-12", "SOL": "2026-04-12"},
            "funding_rate": {"BTC": "2026-04-11", "ETH": "2026-04-11"},
            "fear_greed": {"_market": "2026-04-09"},
            "mvrv": {"BTC": "2026-04-10"},
        },
        kill_switch_active=False,
    )
    ms.insert_snapshot(report)
    ms.log_alert("regime_change", "regime_change_2026-03-28_12",
                 {"old_regime": "Stress", "new_regime": "Choppy"})
    ms.log_alert("regime_change", "regime_change_2026-04-04_12",
                 {"old_regime": "Choppy", "new_regime": "Trending"})
    ms.close()
    print("Seeded monitor snapshot + 2 alerts")


if __name__ == "__main__":
    force = "--force" in sys.argv
    seed_paper_trades(force=force)
    seed_monitor()
    print("Done! Restart the API server to see data.")
