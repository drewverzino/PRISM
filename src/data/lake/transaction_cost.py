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


def estimate_cost(
    symbol: str,
    date: str | pd.Timestamp,
    trade_notional: float,
    *,
    store: DataStore | None = None,
    db_path=None,
    holding_days: float = 7.0,
    adv_window: int = 30,
    eta: float = IMPACT_ETA,
) -> dict[str, float]:
    """Causal, size-aware one-way cost breakdown for a single trade.

    All inputs use ONLY data with index ``<= date`` (causal). Returns the
    component breakdown in basis points:

        total_bps = fee_bps + half_spread_bps + impact_bps        (turnover cost)
        funding_bps                                               (holding cost, reported)

    ``impact_bps`` is the Almgren square-root law evaluated at the ACTUAL
    ``trade_notional`` (NOT the $2,500 reference baked into the
    ``transaction_cost`` table). ``funding_bps`` is reported for transparency
    but is a holding cost — the backtest accrues it separately via
    ``compute_funding_carry`` and must NOT add it to the turnover charge.

    Pass either an open ``store`` (preferred, reused) or a ``db_path``.
    """
    ts = pd.Timestamp(date)
    own = False
    if store is None:
        store = DataStore(db_path or DB_PATH)
        own = True
    try:
        rv = store.query("realized_vol", symbol=symbol)
        of = store.query("order_flow", symbol=symbol)
        sp = store.query("spread_estimate", symbol=symbol)
        fr = store.query("funding_rate", symbol=symbol)
    finally:
        if own:
            store.close()

    def _causal_series(df: pd.DataFrame, col: str) -> pd.Series:
        """Return ``df[col]`` as a numeric series restricted to index ``<= ts``.

        ``DataStore.query`` returns a *string* ``date`` index, so we coerce the
        index to a ``DatetimeIndex`` before the ``.loc[:ts]`` causal slice —
        slicing a string index with a ``Timestamp`` would raise ``TypeError``.
        """
        if df is None or df.empty or col not in df.columns:
            return pd.Series(dtype=float)
        s = pd.to_numeric(df[col], errors="coerce")
        s.index = pd.to_datetime(df.index)
        return s.loc[:ts].dropna()

    def _causal_last(df: pd.DataFrame, col: str) -> float:
        s = _causal_series(df, col)
        return float(s.iloc[-1]) if len(s) else float("nan")

    rv_ann = _causal_last(rv, "rv_5m")
    sigma_daily = rv_ann / math.sqrt(ANNUALIZATION_DAYS) if math.isfinite(rv_ann) else float("nan")

    qv = _causal_series(of, "quote_volume")
    adv = float(qv.tail(adv_window).mean()) if len(qv) else float("nan")

    half_spread = 0.0
    ar = _causal_last(sp, "ar_spread_bps")
    if math.isfinite(ar):
        half_spread = 0.5 * ar

    fee = fee_bps(symbol)
    impact = sqrt_impact_bps(trade_notional, sigma_daily, adv if math.isfinite(adv) else 0.0, eta)

    funding = 0.0
    rate = _causal_last(fr, "rate")
    if math.isfinite(rate):
        funding = abs(rate) * holding_days * 1e4

    total = fee + half_spread + impact
    return {
        "fee_bps": float(fee),
        "half_spread_bps": float(half_spread),
        "impact_bps": float(impact),
        "funding_bps": float(funding),
        "total_bps": float(total),
        "sigma_daily": float(sigma_daily) if math.isfinite(sigma_daily) else float("nan"),
        "adv": float(adv) if math.isfinite(adv) else float("nan"),
    }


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


# Presentation baseline AUM for the size-aware impact term (task §4). The
# empirical cost path defaults cost_nav to this when not given. Retail is
# recovered by passing a small cost_nav explicitly.
DEFAULT_COST_NAV: float = 10_000_000.0


class EmpiricalCostModel:
    """Vectorized, causal empirical cost charger for the backtest.

    Preloads per-(symbol, date) causal panels — daily sigma, trailing dollar
    ADV, half-spread (bps), and the per-venue fee (bps) — and charges a
    one-way turnover cost ``Σ_i |Δw_i| · bps_i(date, Q_i)/1e4`` where the
    impact term is recomputed at the actual trade notional
    ``Q_i = cost_nav · |Δw_i|``. Mechanism matches
    ``costs.compute_tiered_cost`` (charge on |Δw|), but bps is now
    time-varying and size-aware.

    Causality: ADV is a trailing rolling mean (window ``adv_window``); sigma
    and spread panels are the raw daily series reindexed forward-fill to the
    backtest dates, so a lookup at date ``d`` never sees ``> d`` data.

    Funding is NOT included here — it is a holding cost accrued separately by
    ``costs.compute_funding_carry``.
    """

    def __init__(self, store: DataStore, symbols: list[str], start: str, end: str,
                 *, cost_nav: float, adv_window: int = 30, eta: float = IMPACT_ETA) -> None:
        self.symbols = list(symbols)
        self.cost_nav = float(cost_nav)
        self.eta = float(eta)
        idx = pd.date_range(start, end, freq="D")
        sigma, adv, half_spread, fee = {}, {}, {}, {}

        def _num_dt(df, col):
            """df[col] as numeric with a DatetimeIndex (DataStore.query yields a
            STRING date index — must coerce or .reindex onto a date_range NaNs out)."""
            if df is None or df.empty or col not in df.columns:
                return None
            s = pd.to_numeric(df[col], errors="coerce")
            s.index = pd.to_datetime(df.index)
            return s

        for sym in self.symbols:
            rv = _num_dt(store.query("realized_vol", symbol=sym), "rv_5m")
            of = _num_dt(store.query("order_flow", symbol=sym), "quote_volume")
            sp = _num_dt(store.query("spread_estimate", symbol=sym), "ar_spread_bps")
            if rv is not None:
                sigma[sym] = (rv / math.sqrt(ANNUALIZATION_DAYS)).reindex(idx, method="ffill")
            else:
                sigma[sym] = pd.Series(float("nan"), index=idx)
            if of is not None:
                adv[sym] = of.rolling(adv_window, min_periods=5).mean().reindex(idx, method="ffill")
            else:
                adv[sym] = pd.Series(float("nan"), index=idx)
            if sp is not None:
                half_spread[sym] = (0.5 * sp).reindex(idx, method="ffill").fillna(0.0)
            else:
                half_spread[sym] = pd.Series(0.0, index=idx)
            fee[sym] = fee_bps(sym)
        self._sigma = pd.DataFrame(sigma)
        self._adv = pd.DataFrame(adv)
        self._half_spread = pd.DataFrame(half_spread)
        self._fee = pd.Series(fee)

    def adv_at(self, date: pd.Timestamp) -> pd.Series:
        return self._adv.reindex([date], method="ffill").iloc[0]

    def turnover_cost(self, date: pd.Timestamp, abs_delta_w: pd.Series) -> float:
        """Total one-way turnover cost (fraction of NAV) for this rebalance.

        ``abs_delta_w`` is |Δw| per symbol (can be signed; abs() is taken).
        Q_i = cost_nav · |Δw_i|; impact_i = eta·σ_i·sqrt(Q_i/ADV_i)·1e4.
        """
        dw = abs_delta_w.abs()
        sig = self._sigma.reindex([date], method="ffill").iloc[0]
        adv = self._adv.reindex([date], method="ffill").iloc[0]
        hs = self._half_spread.reindex([date], method="ffill").iloc[0]
        total = 0.0
        for sym, w in dw.items():
            if w <= 0:
                continue
            q = self.cost_nav * float(w)
            impact = sqrt_impact_bps(q, float(sig.get(sym, float("nan"))),
                                     float(adv.get(sym, 0.0) or 0.0), self.eta)
            one_way_bps = float(self._fee.get(sym, FEE_BPS_BY_VENUE["CFM"])) \
                + float(hs.get(sym, 0.0) or 0.0) + impact
            total += float(w) * one_way_bps / 1e4
        return float(total)

    def turnover_cost_breakdown(self, date: pd.Timestamp, abs_delta_w: pd.Series) -> pd.Series:
        """Per-asset one-way turnover cost (fraction of NAV) for this rebalance.

        Sums to :meth:`turnover_cost`. Used for emission/attribution; the
        scalar charge stays computed by ``turnover_cost`` to remain bit-exact.
        """
        dw = abs_delta_w.abs()
        sig = self._sigma.reindex([date], method="ffill").iloc[0]
        adv = self._adv.reindex([date], method="ffill").iloc[0]
        hs = self._half_spread.reindex([date], method="ffill").iloc[0]
        out: dict[str, float] = {}
        for sym, w in dw.items():
            if w <= 0:
                continue
            q = self.cost_nav * float(w)
            impact = sqrt_impact_bps(q, float(sig.get(sym, float("nan"))),
                                     float(adv.get(sym, 0.0) or 0.0), self.eta)
            one_way_bps = float(self._fee.get(sym, FEE_BPS_BY_VENUE["CFM"])) \
                + float(hs.get(sym, 0.0) or 0.0) + impact
            out[sym] = float(w) * one_way_bps / 1e4
        return pd.Series(out, dtype=float, name="cost")

    def max_weight_for_participation(self, date: pd.Timestamp, cap_frac: float) -> pd.Series:
        """Max |weight| per symbol so that |w|·cost_nav <= cap_frac · ADV."""
        adv = self._adv.reindex([date], method="ffill").iloc[0]
        return (cap_frac * adv / self.cost_nav).reindex(self.symbols)
