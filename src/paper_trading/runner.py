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
        or ``weights_json`` (JSON string of {symbol: weight}).
    period_returns:
        Total log return per asset for the period: ``{symbol: float}``.
    symbols:
        Universe symbols (controls iteration order; extra keys are ignored).
    """
    import json as _json

    # Try JSON column first (18-asset)
    wj_raw = weights_dict.get("weights_json")
    if wj_raw:
        wj = _json.loads(wj_raw) if isinstance(wj_raw, str) else wj_raw
        total = 0.0
        for sym in wj:
            w = float(wj.get(sym, 0.0))
            ret = float(period_returns.get(sym, 0.0))
            total += w * ret
        return total

    # Fallback: legacy 5-asset columns
    total = 0.0
    for sym in symbols:
        w = weights_dict.get(f"{sym.lower()}_w") or 0.0
        ret = period_returns.get(sym, 0.0)
        total += float(w) * float(ret)
    return total


def _period_idle_return(entry: dict, prev_date: str, cur_date: str, symbols: list[str], config) -> float:
    """Idle-cash yield earned on idle perp collateral over the holding period (spec §8.3).

    A cash-accounting overlay ADDED to the strategy period return. Returns 0.0 unless
    ``config.model_idle_cash`` is enabled (default off => bit-exact accounting parity).
    Uses the real FRED DFF series if backfilled, else the documented annual-average fallback.
    """
    if not getattr(config, "model_idle_cash", False):
        return 0.0
    import datetime as _dt
    import json as _json

    from src.portfolio.idle_cash import annual_rf_on, period_idle_yield

    wj_raw = entry.get("weights_json")
    if wj_raw:
        wj = _json.loads(wj_raw) if isinstance(wj_raw, str) else wj_raw
        gross = sum(abs(float(v)) for v in wj.values())
    else:
        gross = sum(abs(float(entry.get(f"{s.lower()}_w") or 0.0)) for s in symbols)
    try:
        days = max(0, (_dt.date.fromisoformat(cur_date) - _dt.date.fromisoformat(prev_date)).days)
    except Exception:
        days = 7
    rf_series = None
    try:  # real daily DFF if backfilled; otherwise annual_rf_on falls back
        from src.config import PROJECT_ROOT
        from src.data.store import DataStore
        dbp = config.db_path or (PROJECT_ROOT / "data" / "prism.db")
        df = DataStore(str(dbp)).query("risk_free_rate", start="2018-01-01", end=cur_date)
        if df is not None and not df.empty:
            rf_series = df["rate"].astype(float) / 100.0
    except Exception:
        rf_series = None
    return period_idle_yield(gross, annual_rf_on(prev_date, rf_series), days,
                             margin_rate=getattr(config, "margin_rate", 0.10))


# ---------------------------------------------------------------------------
# Real pipeline (only imported in production, never in tests)
# ---------------------------------------------------------------------------

def _real_pipeline(symbols: list[str], nav: float):
    """Run the full v4 PRISM pipeline and return structured results.

    Uses the v4 3-book architecture (TF/CT/FC) with SCALAR_MATRIX,
    IC-proportional routing, BOCPD, and 5-feature HMM.

    Imports are lazy so that unit-testing runner.py does not require the
    entire signal/regime/portfolio stack.

    Returns
    -------
    dict with keys:
        weights: pd.Series — target weights per asset
        forecasts: pd.Series — net forecast per asset
        regime_state_str: str — dominant regime ("Trending"/"Choppy"/"Stress")
        exposure_scalar: float
        close_prices: pd.Series
        # v4-specific:
        posterior: dict — {p_trending, p_choppy, p_stress}
        phi: dict — {tf, ct, fc} amplitude scalars
        bocpd_pi_t: float — changepoint posterior at last date
        per_asset_ic: dict — {book: {symbol: IC}} routing weights
    """
    import json
    from src.config import DB_PATH
    from src.data.store import DataStore
    from src.data.features import FeatureStore
    from src.signals.books.tf import TFBook
    from src.signals.books.ct import CTBook
    from src.signals.books.fc import FCBook
    from src.regime.rule_based import RuleBasedClassifier
    from src.regime.hmm import RegimeHMM, build_hmm_features
    from src.regime.blender import RegimeBlender
    from src.regime.bocpd import compute_bocpd
    from src.regime.templates import TRENDING, CHOPPY, STRESS, compute_regime_scalar
    from src.portfolio.combiner import (
        compute_net_forecast_v4, compute_book_ic_weights,
    )
    from src.portfolio.conviction import compute_conviction
    from src.portfolio.constructor import (
        compute_target_weights, apply_granularity_filter,
        compute_rolling_lw_corr,
    )
    from src.portfolio.risk import RiskManager, drawdown_scale_factor

    store = DataStore(DB_PATH)
    try:
        fs = FeatureStore(store, symbols, "2022-01-01", date.today().isoformat())

        # v4 books
        book_scores = {
            "tf": TFBook().compute(fs),
            "ct": CTBook().compute(fs),
            "fc": FCBook().compute(fs),
        }

        # Per-asset IC weights (static, full-window)
        returns_panel = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
        ic_weights = compute_book_ic_weights(
            book_scores, returns_panel, ic_horizon=7, min_obs=30,
        )

        # Regime: 5-feature HMM + rule-based blender (v4 soft posterior)
        rule_states = RuleBasedClassifier().compute(fs)
        features = build_hmm_features(fs)
        _, hmm_post, hmm_trans = RegimeHMM(n_restarts=5).fit_predict(features)
        blended_posterior = RegimeBlender().blend_v4(
            rule_states, hmm_post.reindex(rule_states.index),
            transition_probs=hmm_trans.reindex(rule_states.index),
        )

        # BOCPD changepoint posterior
        btc_rets = fs.log_returns("BTC", horizon=1).dropna()
        bocpd_pi_t_series = compute_bocpd(btc_rets)

        # Net forecast (v4: phi × IC-scaled book combination)
        net_forecast = compute_net_forecast_v4(
            book_scores, blended_posterior,
            bocpd_pi_t=bocpd_pi_t_series.reindex(blended_posterior.index).fillna(0.0),
            ic_book_weights=ic_weights,
        )
        conviction = compute_conviction(net_forecast, blended_posterior, fs)

        last_date = net_forecast.index[-1]
        forecasts_t = net_forecast.loc[last_date]
        conviction_t = conviction.loc[last_date]
        vol_t = pd.Series({
            sym: float(fs.parkinson_vol(sym, 21).iloc[-1]) for sym in symbols
        })

        # Extract regime info at last date
        post_t = blended_posterior.loc[last_date]
        exposure = float(post_t["exposure_scalar"])
        posterior = {
            "p_trending": float(post_t["p_trending"]),
            "p_choppy": float(post_t["p_choppy"]),
            "p_stress": float(post_t["p_stress"]),
        }

        # phi = SCALAR_MATRIX @ posterior
        phi_arr = compute_regime_scalar(np.array([
            posterior["p_trending"], posterior["p_choppy"], posterior["p_stress"],
        ]))
        phi = {"tf": float(phi_arr[0]), "ct": float(phi_arr[1]), "fc": float(phi_arr[2])}

        # BOCPD pi_t at last date
        bocpd_val = float(bocpd_pi_t_series.get(last_date, 0.0))

        # Per-asset IC dict for storage
        per_asset_ic = {}
        for book_name, ic_series in ic_weights.items():
            per_asset_ic[book_name] = {
                sym: round(float(ic_series.get(sym, 0.0)), 4) for sym in symbols
            }

        # Dominant regime
        _REGIME_MAP = {0: "Trending", 1: "Choppy", 2: "Stress"}
        dominant_idx = np.argmax([posterior["p_trending"], posterior["p_choppy"], posterior["p_stress"]])
        regime_state_str = _REGIME_MAP[dominant_idx]

        # Ledoit-Wolf rolling correlation
        lw_corr_series = compute_rolling_lw_corr(
            returns_panel, window=63, refit_freq=7, default_corr=0.50,
        )
        avg_corr = float(
            lw_corr_series.reindex([last_date], method="ffill").iloc[0]
            if last_date in lw_corr_series.index else 0.50
        )

        # Position sizing
        weights = compute_target_weights(
            forecasts_t, conviction_t, vol_t, nav=nav,
            exposure_scalar=exposure, avg_correlation=avg_corr,
        )
        weights = apply_granularity_filter(weights, nav)

        close_prices = pd.Series(
            {sym: float(fs.ohlcv(sym)["close"].iloc[-1]) for sym in symbols}
        )

        return {
            "weights": weights,
            "forecasts": forecasts_t,
            "regime_state_str": regime_state_str,
            "exposure_scalar": exposure,
            "close_prices": close_prices,
            "posterior": posterior,
            "phi": phi,
            "bocpd_pi_t": bocpd_val,
            "per_asset_ic": per_asset_ic,
        }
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
        # Idle-cash yield overlay (spec §8.3) — adds interest on idle collateral; no-op unless enabled.
        realized_ret += _period_idle_return(last_entry, prev_date, rebalance_date, symbols, config)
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
    pipeline_result = _pipeline_fn(symbols, nav)

    # Support both v4 dict return and legacy tuple return (for test fakes)
    if isinstance(pipeline_result, dict):
        weights = pipeline_result["weights"]
        forecasts = pipeline_result["forecasts"]
        regime_state_str = pipeline_result["regime_state_str"]
        exposure = pipeline_result["exposure_scalar"]
        close_prices = pipeline_result["close_prices"]
        posterior = pipeline_result.get("posterior", {})
        phi = pipeline_result.get("phi", {})
        bocpd_pi_t = pipeline_result.get("bocpd_pi_t", 0.0)
        per_asset_ic = pipeline_result.get("per_asset_ic", {})
    else:
        # Legacy tuple for backward compat with test fakes
        weights, forecasts, regime_weights_row, regime_state_str, exposure, close_prices = pipeline_result
        posterior = {}
        phi = {}
        bocpd_pi_t = 0.0
        per_asset_ic = {}

    # 5. Implied trades vs. previous weights
    import json as _json2
    prev_weights: dict[str, float] = {}
    if last_entry and last_entry["rebalance_date"] != rebalance_date:
        # Try JSON column first (18-asset), fall back to legacy columns
        pwj_raw = last_entry.get("weights_json")
        if pwj_raw:
            pwj = _json2.loads(pwj_raw) if isinstance(pwj_raw, str) else pwj_raw
            prev_weights = {sym: float(pwj.get(sym, 0.0)) for sym in symbols}
        else:
            prev_weights = {
                sym: float(last_entry.get(f"{sym.lower()}_w") or 0.0) for sym in symbols
            }
    # Weekly no-trade band: keep the prior weight on any asset whose target change is below
    # the threshold, to cut turnover/cost. Off by default (0.0 = trade to target every week).
    _band = getattr(config, "rebal_threshold", 0.0)
    if _band > 0.0 and prev_weights:
        for sym in symbols:
            if abs(float(weights.get(sym, 0.0)) - prev_weights.get(sym, 0.0)) < _band:
                weights[sym] = prev_weights.get(sym, 0.0)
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
    import json as _json
    entry = {
        "rebalance_date": rebalance_date,
        "regime_state": regime_state_str,
        "exposure_scalar": float(exposure),
        # v4 posterior and phi
        "p_trending": posterior.get("p_trending"),
        "p_choppy": posterior.get("p_choppy"),
        "p_stress": posterior.get("p_stress"),
        "dominant_regime": regime_state_str,
        "tf_phi": phi.get("tf"),
        "ct_phi": phi.get("ct"),
        "fc_phi": phi.get("fc"),
        "bocpd_pi_t": bocpd_pi_t,
        "per_asset_ic_json": _json.dumps(per_asset_ic) if per_asset_ic else None,
        # Asset weights and forecasts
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
        "btc_trade": trades.get("BTC", 0.0),
        "eth_trade": trades.get("ETH", 0.0),
        "sol_trade": trades.get("SOL", 0.0),
        "avax_trade": trades.get("AVAX", 0.0),
        "link_trade": trades.get("LINK", 0.0),
        # Full-universe JSON columns (18-asset)
        "weights_json": _json.dumps({sym: float(weights.get(sym, 0.0)) for sym in symbols}),
        "forecasts_json": _json.dumps({sym: float(forecasts.get(sym, 0.0)) for sym in symbols}),
        "trades_json": _json.dumps({sym: float(trades.get(sym, 0.0)) for sym in symbols}),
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

    # Discord rebalance summary (non-blocking)
    try:
        import os
        webhook_url = os.getenv("DISCORD_WEBHOOK_URL")
        if webhook_url:
            from src.monitoring.discord import DiscordClient
            DiscordClient(webhook_url).send_rebalance_summary(summary)
    except Exception as _discord_exc:
        log.debug("Discord rebalance alert failed: %s", _discord_exc)

    return summary
