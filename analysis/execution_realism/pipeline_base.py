# analysis/execution_realism/pipeline_base.py
"""Full PRISM pipeline that also returns per-rebalance weight/trade history.

Mirrors _run_pipeline() in src/cli.py but captures weights_hist so that
post-hoc cost substitution (slippage sweep, delay sensitivity) is possible
without re-running signal/regime computation.
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import pandas as pd
from datetime import date as _date

from pathlib import Path
from src.config import DEFAULT_SYMBOLS
from src.data.store import DataStore
from src.data.features import FeatureStore

# The worktree has no data/ dir — point directly at the main repo DB.
_MAIN_REPO = Path(__file__).resolve().parents[5]  # …/PRISM (worktree is 5 levels deep)
_DEFAULT_DB = _MAIN_REPO / "data" / "prism.db"


def run_pipeline_with_history(
    start: str = "2022-01-01",
    end: str | None = None,
    nav: float = 20_000.0,
    symbols: list[str] | None = None,
    db_path: Path | str | None = None,
) -> dict:
    """Run the full PRISM pipeline and return returns + per-period data.

    Returns
    -------
    dict with keys:
        weekly_rets       : pd.Series  — net weekly returns (costs + funding included)
        weights_hist      : list[dict] — per-rebalance record (see below)
        returns_panel     : pd.DataFrame — daily log returns per asset
        funding_panel     : pd.DataFrame — annualised funding rates per asset
        regime_weights    : pd.DataFrame — blended regime weights (tfl/tfs/ctl/cts/exposure)
        rule_states       : pd.Series   — rule-based regime state per date
        net_forecast      : pd.DataFrame — net signed forecast per asset
        conviction        : pd.DataFrame — conviction multiplier per asset
        rebal_dates       : pd.DatetimeIndex
        fs                : FeatureStore
        symbols           : list[str]

    Each weights_hist record contains:
        date, weights, prev_weights, trade_usd (per asset in USD),
        port_ret_gross, txn_cost, funding_pnl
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
    from src.portfolio.costs import DEFAULT_COST_BPS, compute_tiered_cost, compute_funding_carry
    from src.portfolio.cusum import symmetric_cusum_filter

    if symbols is None:
        symbols = list(DEFAULT_SYMBOLS)
    if end is None:
        end = _date.today().isoformat()
    if db_path is None:
        db_path = _DEFAULT_DB

    store = DataStore(str(db_path))
    fs = FeatureStore(store, symbols, start, end)

    book_scores = {
        "tfl": TFLBook().compute(fs),
        "tfs": TFSBook().compute(fs),
        "ctl": CTLBook().compute(fs),
        "cts": CTSBook().compute(fs),
    }
    cusum_events = symmetric_cusum_filter(fs.log_returns("BTC", horizon=1).dropna(), threshold=0.05)

    rule_states = RuleBasedClassifier().compute(fs)
    features = build_hmm_features(fs)
    _, hmm_post = RegimeHMM(n_restarts=5).fit_predict(features)
    regime_weights = RegimeBlender().blend(rule_states, hmm_post.reindex(rule_states.index))
    net_forecast = compute_net_forecast(book_scores, regime_weights, cusum_events=cusum_events)
    conviction = compute_conviction(net_forecast, regime_weights, fs)

    dates = net_forecast.index[100:]
    rebal_dates = dates[::7]
    returns_panel = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
    funding_panel = pd.DataFrame({sym: fs.funding_rate(sym) * 3 * 365 for sym in symbols})

    prev_weights: pd.Series | None = None
    weekly_rets: list[float] = []
    weights_hist: list[dict] = []

    for i, dt in enumerate(rebal_dates[:-1]):
        next_dt = rebal_dates[i + 1]
        forecasts_t = net_forecast.loc[dt]
        conviction_t = conviction.loc[dt]
        vol_t = pd.Series({
            sym: (fs.parkinson_vol(sym, 21).reindex([dt]).iloc[0]
                  if dt in fs.parkinson_vol(sym, 21).index else 0.5)
            for sym in symbols
        })
        exposure = regime_weights.loc[dt, "exposure_scalar"] if dt in regime_weights.index else 0.7

        dt_idx = returns_panel.index.searchsorted(dt)
        avg_corr = 0.5
        if dt_idx >= 30:
            tail = returns_panel.iloc[dt_idx - 30:dt_idx].dropna(axis=1, how="all").dropna()
            if tail.shape[1] >= 2:
                cm = tail.corr().values.copy()
                np.fill_diagonal(cm, 0)
                nn = cm.shape[0]
                avg_corr = cm.sum() / (nn * (nn - 1)) if nn > 1 else 0.5

        weights = compute_target_weights(
            forecasts_t, conviction_t, vol_t, nav=nav,
            exposure_scalar=exposure, avg_correlation=avg_corr,
        )
        weights = apply_granularity_filter(weights, nav)

        prev_w = prev_weights if prev_weights is not None else pd.Series(0.0, index=weights.index)
        trade_usd = {sym: abs(weights.get(sym, 0.0) - prev_w.get(sym, 0.0)) * nav for sym in symbols}

        period_mask = (returns_panel.index > dt) & (returns_panel.index <= next_dt)
        period_rets = returns_panel.loc[period_mask]

        if period_rets.empty:
            weekly_rets.append(0.0)
            weights_hist.append({
                "date": dt, "weights": weights.copy(), "prev_weights": prev_w.copy(),
                "trade_usd": trade_usd, "port_ret_gross": 0.0,
                "txn_cost": 0.0, "funding_pnl": 0.0,
            })
            prev_weights = weights.copy()
            continue

        period_total = period_rets.sum()
        port_ret = sum(weights.get(sym, 0) * period_total.get(sym, 0) for sym in symbols)
        txn_cost = compute_tiered_cost(weights, prev_weights, DEFAULT_COST_BPS)
        fund_idx = funding_panel.index.searchsorted(dt, side="right") - 1
        fund_rates = (funding_panel.iloc[fund_idx] if fund_idx >= 0
                      else pd.Series(0.0, index=symbols))
        funding_pnl = compute_funding_carry(weights, fund_rates)

        weekly_rets.append(port_ret - txn_cost + funding_pnl)
        weights_hist.append({
            "date": dt, "weights": weights.copy(), "prev_weights": prev_w.copy(),
            "trade_usd": trade_usd, "port_ret_gross": port_ret,
            "txn_cost": txn_cost, "funding_pnl": funding_pnl,
        })
        prev_weights = weights.copy()

    store.close()
    return {
        "weekly_rets": pd.Series(weekly_rets, index=rebal_dates[:-1], name="portfolio_return"),
        "weights_hist": weights_hist,
        "returns_panel": returns_panel,
        "funding_panel": funding_panel,
        "regime_weights": regime_weights,
        "rule_states": rule_states,
        "net_forecast": net_forecast,
        "conviction": conviction,
        "rebal_dates": rebal_dates,
        "fs": fs,
        "symbols": symbols,
    }
