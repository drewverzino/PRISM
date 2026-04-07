"""Weekly paper trade rebalance runner.

Core function: run_weekly_rebalance()
  1. Determine the rebalance date (last Friday by default).
  2. Idempotency check: raise AlreadyRebalancedError if entry exists (unless force=True).
  3. Back-fill last week's realized return from actual price data.
  4. Run full signal→regime→portfolio pipeline to get target weights.
  5. Compute implied trades (weight delta vs. previous rebalance).
  6. Log the entry to PaperTradeStore.
  7. Return a human-readable summary dict.

Dependency injection
--------------------
The ``_pipeline_fn`` parameter accepts a callable with signature::

    (symbols: list[str], nav: float) -> (
        weights: pd.Series,         # {symbol: weight}
        forecasts: pd.Series,       # {symbol: net_forecast}
        regime_weights_row: pd.Series,  # {tfl, tfs, ctl, cts, exposure_scalar}
        regime_state_str: str,      # "Trending" | "Choppy" | "Stress"
        exposure_scalar: float,
        close_prices: pd.Series,    # {symbol: latest_close}
    )

In tests, pass a lightweight fake function; in production it defaults to
``_real_pipeline`` which imports all heavy dependencies lazily.
"""
from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Callable, Optional

import numpy as np
import pandas as pd

from src.paper_trading.config import PaperTradingConfig
from src.paper_trading.store import PaperTradeStore

log = logging.getLogger(__name__)


class AlreadyRebalancedError(Exception):
    """Raised when a rebalance entry already exists for the requested date."""


# ---------------------------------------------------------------------------
# Date helpers
# ---------------------------------------------------------------------------

def _most_recent_friday(ref: Optional[date] = None) -> date:
    """Return the most recent Friday on or before *ref* (default: today)."""
    if ref is None:
        ref = date.today()
    offset = (ref.weekday() - 4) % 7  # 4 = Friday; offset=0 when ref IS Friday
    return ref - timedelta(days=offset)


# ---------------------------------------------------------------------------
# Realized return helper
# ---------------------------------------------------------------------------

def _compute_realized_return(
    weights_dict: dict,
    period_returns: dict[str, float],
    symbols: list[str],
) -> float:
    """Dot-product of held weights and per-asset period log returns.

    Parameters
    ----------
    weights_dict:
        A row dict from PaperTradeStore with keys ``btc_w``, ``eth_w``, etc.
    period_returns:
        Total log return per asset for the period: ``{symbol: float}``.
    symbols:
        Universe symbols (controls iteration order; extra keys are ignored).
    """
    total = 0.0
    for sym in symbols:
        w = weights_dict.get(f"{sym.lower()}_w") or 0.0
        ret = period_returns.get(sym, 0.0)
        total += float(w) * float(ret)
    return total


# ---------------------------------------------------------------------------
# Real pipeline (only imported in production, never in tests)
# ---------------------------------------------------------------------------

def _real_pipeline(symbols: list[str], nav: float):
    """Run the full PRISM pipeline and return structured results.

    Imports are lazy so that unit-testing runner.py does not require the
    entire signal/regime/portfolio stack.

    Returns
    -------
    tuple of (weights, forecasts, regime_weights_row, regime_state_str,
              exposure_scalar, close_prices)
    """
    from src.config import DB_PATH
    from src.data.store import DataStore
    from src.data.features import FeatureStore
    from src.signals.books.tfl import TFLBook
    from src.signals.books.tfs import TFSBook
    from src.signals.books.ctl import CTLBook
    from src.signals.books.cts import CTSBook
    from src.regime.rule_based import RuleBasedClassifier
    from src.regime.hmm import RegimeHMM, build_hmm_features
    from src.regime.blender import RegimeBlender
    from src.regime.templates import TRENDING, CHOPPY, STRESS
    from src.portfolio.combiner import compute_net_forecast
    from src.portfolio.conviction import compute_conviction
    from src.portfolio.constructor import compute_target_weights, apply_granularity_filter
    from src.portfolio.cusum import symmetric_cusum_filter
    from src.portfolio.risk import RiskManager, drawdown_scale_factor

    store = DataStore(DB_PATH)
    try:
        fs = FeatureStore(store, symbols, "2022-01-01", date.today().isoformat())

        book_scores = {
            "tfl": TFLBook().compute(fs),
            "tfs": TFSBook().compute(fs),
            "ctl": CTLBook().compute(fs),
            "cts": CTSBook().compute(fs),
        }

        btc_rets = fs.log_returns("BTC", horizon=1).dropna()
        cusum_events = symmetric_cusum_filter(btc_rets, threshold=0.05)

        rule_states = RuleBasedClassifier().compute(fs)
        features = build_hmm_features(fs)
        _, hmm_post, _ = RegimeHMM(n_restarts=5).fit_predict(features)
        regime_weights_df = RegimeBlender().blend(
            rule_states, hmm_post.reindex(rule_states.index)
        )

        net_forecast = compute_net_forecast(
            book_scores, regime_weights_df, cusum_events=cusum_events
        )
        conviction = compute_conviction(net_forecast, regime_weights_df, fs)

        last_date = net_forecast.index[-1]
        forecasts_t = net_forecast.loc[last_date]
        conviction_t = conviction.loc[last_date]
        vol_t = pd.Series({
            sym: float(fs.parkinson_vol(sym, 21).iloc[-1]) for sym in symbols
        })
        exposure = float(regime_weights_df.loc[last_date, "exposure_scalar"])

        # Rolling 30-day avg pairwise correlation for diversification divisor
        returns_panel = pd.DataFrame({s: fs.log_returns(s, 1) for s in symbols})
        dt_idx = returns_panel.index.searchsorted(last_date)
        avg_corr = 0.5
        if dt_idx >= 30:
            tail = returns_panel.iloc[dt_idx - 30:dt_idx].dropna(axis=1, how="all").dropna()
            if tail.shape[1] >= 2:
                cm = tail.corr().values.copy()
                np.fill_diagonal(cm, 0)
                nn = cm.shape[0]
                avg_corr = cm.sum() / (nn * (nn - 1)) if nn > 1 else 0.5

        rm = RiskManager(nav)
        weights = compute_target_weights(
            forecasts_t, conviction_t, vol_t, nav=nav,
            exposure_scalar=exposure, avg_correlation=avg_corr,
        )
        weights = apply_granularity_filter(weights, nav)
        weights = rm.apply(weights, nav)

        _REGIME_MAP = {TRENDING: "Trending", CHOPPY: "Choppy", STRESS: "Stress"}
        regime_state_str = _REGIME_MAP.get(int(rule_states.iloc[-1]), "Choppy")

        regime_weights_row = regime_weights_df.iloc[-1]
        close_prices = pd.Series(
            {sym: float(fs.ohlcv(sym)["close"].iloc[-1]) for sym in symbols}
        )

        return weights, forecasts_t, regime_weights_row, regime_state_str, exposure, close_prices
    finally:
        store.close()


def _fetch_period_returns(
    from_date: str,
    to_date: str,
    symbols: list[str],
) -> dict[str, float]:
    """Fetch actual per-asset log returns between two rebalance dates."""
    from src.config import DB_PATH
    from src.data.store import DataStore
    from src.data.features import FeatureStore

    store = DataStore(DB_PATH)
    try:
        fs = FeatureStore(store, symbols, from_date, to_date)
        result = {}
        for sym in symbols:
            rets = fs.log_returns(sym, 1)
            mask = (rets.index > from_date) & (rets.index <= to_date)
            result[sym] = float(rets[mask].sum()) if mask.any() else 0.0
        return result
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Main public function
# ---------------------------------------------------------------------------

def run_weekly_rebalance(
    config: PaperTradingConfig,
    paper_store: PaperTradeStore,
    *,
    force: bool = False,
    rebalance_date: Optional[str] = None,
    _pipeline_fn: Optional[Callable] = None,
    _fake_period_returns: Optional[dict[str, float]] = None,
) -> dict:
    """Run one weekly paper trading rebalance cycle.

    Parameters
    ----------
    config:
        PaperTradingConfig with NAV, symbols, risk thresholds.
    paper_store:
        Open PaperTradeStore to log results into.
    force:
        If True, overwrite an existing entry for today's date.
    rebalance_date:
        Override the rebalance date (ISO-8601 string).
        Defaults to the most recent Friday.
    _pipeline_fn:
        Injectable pipeline for testing. Signature:
        ``(symbols, nav) -> (weights, forecasts, regime_weights_row,
        regime_state_str, exposure_scalar, close_prices)``.
        Defaults to ``_real_pipeline``.
    _fake_period_returns:
        Override actual price data for the realized return calculation.
        For testing only — pass ``{symbol: period_log_return}``.

    Returns
    -------
    dict
        Summary with rebalance_date, regime, weights, trades, exposure.

    Raises
    ------
    AlreadyRebalancedError
        If today's entry already exists and ``force=False``.
    """
    if _pipeline_fn is None:
        _pipeline_fn = _real_pipeline

    # 1. Rebalance date
    if rebalance_date is None:
        rebalance_date = _most_recent_friday().isoformat()

    # 2. Idempotency
    if paper_store.has_entry(rebalance_date) and not force:
        raise AlreadyRebalancedError(
            f"Rebalance for {rebalance_date} already logged. Use force=True to overwrite."
        )

    symbols = config.symbols

    # Current NAV: use most recent logged value, else config starting_nav
    last_entry = paper_store.get_last_entry()
    nav = float(last_entry["nav"]) if last_entry and last_entry.get("nav") else config.starting_nav

    # 3. Back-fill last week's realized return if not yet recorded
    if (
        last_entry
        and last_entry.get("realized_return") is None
        and last_entry["rebalance_date"] != rebalance_date
    ):
        prev_date = last_entry["rebalance_date"]
        if _fake_period_returns is not None:
            period_rets = _fake_period_returns
        else:
            period_rets = _fetch_period_returns(prev_date, rebalance_date, symbols)

        realized_ret = _compute_realized_return(last_entry, period_rets, symbols)
        prev_nav = float(last_entry.get("nav") or config.starting_nav)
        prev_hwm = float(last_entry.get("hwm") or config.starting_nav)

        new_nav = prev_nav * (1.0 + realized_ret)
        new_hwm = max(prev_hwm, new_nav)
        new_dd = (new_nav / new_hwm) - 1.0
        new_cum = (new_nav / config.starting_nav) - 1.0

        # Rolling 13-week Sharpe from completed entries
        completed = paper_store.get_all()
        existing_rets = [r for r in completed["realized_return"].tolist() if r is not None]
        existing_rets.append(realized_ret)
        rolling_sharpe: Optional[float] = None
        if len(existing_rets) >= 13:
            tail = pd.Series(existing_rets[-13:])
            rolling_sharpe = float(tail.mean() / (tail.std() + 1e-10) * (52 ** 0.5))

        paper_store.update_realized(
            prev_date,
            realized_return=realized_ret,
            nav=new_nav,
            hwm=new_hwm,
            drawdown=new_dd,
            cumulative_return=new_cum,
            rolling_13w_sharpe=rolling_sharpe,
        )
        nav = new_nav
        log.info(
            "Back-filled %s: realized=%.2f%% nav=%.0f dd=%.1f%%",
            prev_date, realized_ret * 100, new_nav, new_dd * 100,
        )

    # 4. Run pipeline
    log.info("Running pipeline for %s (NAV=%.0f)...", rebalance_date, nav)
    weights, forecasts, regime_weights_row, regime_state_str, exposure, close_prices = (
        _pipeline_fn(symbols, nav)
    )

    # 5. Implied trades vs. previous weights
    prev_weights: dict[str, float] = {}
    if last_entry and last_entry["rebalance_date"] != rebalance_date:
        prev_weights = {
            sym: float(last_entry.get(f"{sym.lower()}_w") or 0.0) for sym in symbols
        }
    trades = {
        sym: float(weights.get(sym, 0.0)) - prev_weights.get(sym, 0.0)
        for sym in symbols
    }

    # 6. Risk/exposure metrics
    gross = float(weights.abs().sum())
    net = float(weights.sum())
    hwm_for_entry = float(last_entry.get("hwm") or nav) if last_entry else nav
    current_dd = (nav / hwm_for_entry) - 1.0 if hwm_for_entry > 0 else 0.0

    # Use proper convex drawdown scale factor formula
    from src.portfolio.risk import drawdown_scale_factor
    dd_scale = drawdown_scale_factor(nav, hwm_for_entry)

    # 7. Build and log entry
    entry = {
        "rebalance_date": rebalance_date,
        "regime_state": regime_state_str,
        "exposure_scalar": float(exposure),
        "tfl_w": float(regime_weights_row.get("tfl", 0.0)),
        "tfs_w": float(regime_weights_row.get("tfs", 0.0)),
        "ctl_w": float(regime_weights_row.get("ctl", 0.0)),
        "cts_w": float(regime_weights_row.get("cts", 0.0)),
        "btc_w": float(weights.get("BTC", 0.0)),
        "eth_w": float(weights.get("ETH", 0.0)),
        "sol_w": float(weights.get("SOL", 0.0)),
        "avax_w": float(weights.get("AVAX", 0.0)),
        "link_w": float(weights.get("LINK", 0.0)),
        "btc_forecast": float(forecasts.get("BTC", 0.0)),
        "eth_forecast": float(forecasts.get("ETH", 0.0)),
        "sol_forecast": float(forecasts.get("SOL", 0.0)),
        "avax_forecast": float(forecasts.get("AVAX", 0.0)),
        "link_forecast": float(forecasts.get("LINK", 0.0)),
        "gross_exposure": gross,
        "net_exposure": net,
        "dd_scale": dd_scale,
        "btc_trade": trades["BTC"],
        "eth_trade": trades["ETH"],
        "sol_trade": trades["SOL"],
        "avax_trade": trades["AVAX"],
        "link_trade": trades["LINK"],
        "realized_return": None,
        "nav": nav,
        "hwm": max(hwm_for_entry, nav),
        "drawdown": current_dd,
        "cumulative_return": (nav / config.starting_nav) - 1.0,
        "rolling_13w_sharpe": None,
        "regime_attribution": {regime_state_str: 1.0},
    }
    paper_store.insert_entry(entry)
    log.info(
        "Logged %s: regime=%s gross=%.2fx NAV=%.0f",
        rebalance_date, regime_state_str, gross, nav,
    )

    summary = {
        "rebalance_date": rebalance_date,
        "regime_state": regime_state_str,
        "exposure_scalar": float(exposure),
        "gross_exposure": gross,
        "net_exposure": net,
        "nav": nav,
        "drawdown": current_dd,
        "dd_scale": dd_scale,
        "weights": {sym: float(weights.get(sym, 0.0)) for sym in symbols},
        "forecasts": {sym: float(forecasts.get(sym, 0.0)) for sym in symbols},
        "trades": trades,
    }
    # Convenience top-level trade keys (one per symbol, lower-cased)
    for sym in symbols:
        summary[f"{sym.lower()}_trade"] = trades[sym]

    # Wiki ingest — update paper trading forward test page weekly
    try:
        from src.wiki.ingest import ingest
        ingest(source="analysis", module="paper_trading_forward")
    except Exception as _wiki_exc:
        pass  # never block rebalance on wiki failure

    return summary
