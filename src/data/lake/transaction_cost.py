"""Total transaction-cost estimator: fees + half-spread + market impact + funding.

Decomposes the all-in cost of a trade, time-varying and size-aware:

    cost_bps(asset, date, notional) =
        fee_bps[venue(asset)]                                   # deterministic floor
      + 0.5 * eff_spread_bps(asset, date)                       # spread_estimate (AR)
      + eta * sigma_daily(date) * sqrt(notional / dollarADV(date)) * 1e4   # Almgren sqrt-impact
    funding carry (perp legs) is reported separately per day.

Key facts (validated 2026-06-27):
* For a $10-25K account, trade sizes (~$1-3K) are tiny vs crypto ADV, so the impact
  term is ~0; total cost is fee-dominated. The model still earns its keep by being
  (a) correct per-venue on fees, (b) time-varying so cost SPIKES in stress (sigma up,
  ADV down, spread up), and (c) size-aware so it scales if the account grows.
* The impact coefficient eta is calibrated against real Binance book_depth via a
  book-walk (how far a given notional pushes through the +/-1..5% depth bands).

Inputs come from tables built earlier: realized_vol (sigma), order_flow.quote_volume
(dollar ADV), spread_estimate (eff spread), funding_rate (carry).
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

from src import config
from src.config import DB_PATH, DEFAULT_SYMBOLS, FEE_BPS_BY_VENUE, IMPACT_ETA, VENUE_ROUTING
from src.data.store import DataStore

log = logging.getLogger(__name__)

ANNUALIZATION_DAYS = 365


def fee_bps(symbol: str) -> float:
    """Per-side taker fee for the symbol's execution venue."""
    venue = VENUE_ROUTING.get(symbol, "CFM")
    return FEE_BPS_BY_VENUE.get(venue, FEE_BPS_BY_VENUE["CFM"])


def sqrt_impact_bps(notional: float, sigma_daily: float, dollar_adv: float,
                    eta: float = IMPACT_ETA) -> float:
    """Almgren square-root temporary impact in bps: eta * sigma * sqrt(Q/ADV) * 1e4."""
    if dollar_adv <= 0 or notional <= 0 or not math.isfinite(sigma_daily):
        return 0.0
    return float(eta * sigma_daily * math.sqrt(notional / dollar_adv) * 1e4)


def book_walk_impact_frac(bands: dict[float, float], notional: float) -> float:
    """Fraction price impact to fill *notional* by walking cumulative depth *bands*.

    *bands* maps percentage level (1..5) -> cumulative notional within that % of mid.
    Returns the (interpolated) % level at which cumulative depth reaches *notional*,
    as a fraction (e.g. 0.02 for 2%). Beyond the deepest band, extrapolates linearly.
    """
    levels = sorted(bands)  # e.g. [1,2,3,4,5]
    prev_pct, prev_depth = 0.0, 0.0
    for pct in levels:
        depth = bands[pct]
        if notional <= depth:
            # linear interpolation within (prev_pct, pct]
            if depth == prev_depth:
                return pct / 100.0
            frac_in = (notional - prev_depth) / (depth - prev_depth)
            return (prev_pct + frac_in * (pct - prev_pct)) / 100.0
        prev_pct, prev_depth = pct, depth
    # beyond deepest band: extrapolate at the marginal rate of the last band
    if prev_depth > 0:
        extra = (notional - prev_depth) / prev_depth
        return (prev_pct * (1.0 + extra)) / 100.0
    return prev_pct / 100.0


# ---------------------------------------------------------------------------
# eta calibration against real Binance bookDepth (book-walk)
# ---------------------------------------------------------------------------

def calibrate_eta(symbols: list[str], dates: list[str], db_path=None,
                  notionals=(1e5, 1e6, 1e7)) -> dict:
    """Calibrate the sqrt-impact eta against real bookDepth book-walk.

    Re-fetches a small bookDepth sample (per-band depth, ~480KB/day), computes the
    observed book-walk impact at several notionals, and solves for the eta that makes
    the sqrt law match: eta = observed_impact / (sigma * sqrt(Q/ADV)). Returns the
    median eta plus the per-(symbol,date,notional) detail.
    """
    from src.config import BINANCE_VISION_BASE
    from src.data.lake import flatfile_client as fc

    db_path = db_path or DB_PATH
    store = DataStore(db_path)
    rows: list[dict] = []
    try:
        for sym in symbols:
            # sigma (daily) and dollar ADV from our tables
            rv = store.query("realized_vol", symbol=sym)
            of = store.query("order_flow", symbol=sym)
            for ymd in dates:
                url = (f"{BINANCE_VISION_BASE}/futures/um/daily/bookDepth/"
                       f"{sym}USDT/{sym}USDT-bookDepth-{ymd}.zip")
                try:
                    csv = fc.download_verified_csv(url, verify=False)
                except Exception as e:
                    log.warning("bookDepth %s %s: %s", sym, ymd, e)
                    csv = None
                if csv is None:
                    continue
                bd = fc.parse_bookdepth_csv(csv)
                # mean cumulative depth (USD) per absolute % band, both sides averaged
                bd["abs_pct"] = bd["percentage"].abs()
                bands = bd[bd["abs_pct"] > 0].groupby("abs_pct")["notional"].mean().to_dict()
                if not bands:
                    continue
                sig = rv["rv_5m"].get(ymd) if ymd in rv.index else None
                adv = None
                if not of.empty:
                    qv = pd.to_numeric(of["quote_volume"], errors="coerce")
                    adv = qv.loc[:ymd].tail(30).mean() if ymd in of.index else qv.tail(30).mean()
                if sig is None or adv is None or not np.isfinite(adv) or adv <= 0:
                    continue
                sigma_daily = float(sig) / math.sqrt(ANNUALIZATION_DAYS)
                for Q in notionals:
                    obs = book_walk_impact_frac(bands, Q)
                    model_base = sigma_daily * math.sqrt(Q / adv)
                    if model_base > 0:
                        rows.append({"symbol": sym, "date": ymd, "notional": Q,
                                     "obs_impact": obs, "implied_eta": obs / model_base})
    finally:
        store.close()
    detail = pd.DataFrame(rows)
    eta = float(detail["implied_eta"].median()) if not detail.empty else IMPACT_ETA
    return {"eta": eta, "n": len(detail), "detail": detail}


# ---------------------------------------------------------------------------
# Per-trade cost estimate + daily table build
# ---------------------------------------------------------------------------

def build_transaction_cost_table(db_path=None, reference_notional: float = 2500.0,
                                 eta: float = IMPACT_ETA, adv_window: int = 30,
                                 symbols: list[str] | None = None) -> int:
    """Build the daily per-symbol transaction_cost table at *reference_notional*.

    total_bps = fee (one-way taker) + half-spread + sqrt-impact(ref_notional).
    funding_bps_day is reported alongside (per-day carry magnitude).
    """
    db_path = db_path or DB_PATH
    symbols = symbols or DEFAULT_SYMBOLS
    store = DataStore(db_path)
    total_rows = 0
    try:
        for sym in symbols:
            rv = store.query("realized_vol", symbol=sym)[["rv_5m"]] if True else None
            of = store.query("order_flow", symbol=sym)
            sp = store.query("spread_estimate", symbol=sym)
            fr = store.query("funding_rate", symbol=sym)
            if rv.empty or of.empty:
                continue
            df = pd.DataFrame(index=rv.index)
            df["sigma_daily"] = pd.to_numeric(rv["rv_5m"], errors="coerce") / math.sqrt(ANNUALIZATION_DAYS)
            qv = pd.to_numeric(of["quote_volume"], errors="coerce").reindex(df.index)
            df["adv"] = qv.rolling(adv_window, min_periods=5).mean()
            df["spread_bps"] = 0.5 * pd.to_numeric(
                sp["ar_spread_bps"], errors="coerce").reindex(df.index) if not sp.empty else 0.0
            df["fee_bps"] = fee_bps(sym)
            df["impact_bps"] = [
                sqrt_impact_bps(reference_notional, s, a, eta)
                for s, a in zip(df["sigma_daily"], df["adv"].fillna(0))
            ]
            if not fr.empty:
                df["funding_bps_day"] = (pd.to_numeric(fr["rate"], errors="coerce")
                                         .reindex(df.index).abs() * 1e4)
            else:
                df["funding_bps_day"] = np.nan
            df["spread_bps"] = df["spread_bps"].fillna(0.0)
            df["total_bps"] = df["fee_bps"] + df["spread_bps"] + df["impact_bps"]
            df = df.dropna(subset=["total_bps"])
            out = pd.DataFrame({
                "symbol": sym, "date": df.index,
                "fee_bps": df["fee_bps"].round(4), "spread_bps": df["spread_bps"].round(4),
                "impact_bps": df["impact_bps"].round(6), "funding_bps_day": df["funding_bps_day"].round(4),
                "total_bps": df["total_bps"].round(4), "ref_notional_usd": reference_notional,
                "source": "model",
            })
            total_rows += store.upsert("transaction_cost", out)
    finally:
        store.close()
    log.info("transaction_cost: %d rows (ref_notional=$%.0f, eta=%.3f)", total_rows, reference_notional, eta)
    return total_rows
