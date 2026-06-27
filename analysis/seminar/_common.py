"""Shared harness for the seminar statistical-analysis battery (analysis/seminar/).

Runs the canonical `combined_e2_bv26` pipeline ONCE and caches its outputs to
`out/_pipeline_state.pkl`, so the nine analysis scripts load instantly instead of
re-running a ~2-minute backtest each. Also provides the factor builders (crypto +
Fama-French + macro), weekly-return conventions, and small metric helpers.

All analyses are read-only consumers of `run_v4_pipeline` — nothing here mutates
production behaviour. The strategy return series is the CANONICAL native weekly
series (Sunday-anchored, matches the deck's 0.85 Sharpe); external factors are
resampled to the SAME Sunday weekly grid so betas align without re-anchoring the
strategy.

References: Carver, *Systematic Trading*; Ilmanen, *Expected Returns*; Fama-French
data via pandas_datareader; PRISM `src/` modules (reused, not duplicated).
"""
from __future__ import annotations

import logging
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

from src.config import DB_PATH, DEFAULT_SYMBOLS, PHASE1_SYMBOLS  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline, _compute_books_parallel  # noqa: E402

log = logging.getLogger("seminar")

START, END = "2019-11-01", "2026-06-13"
RULE = "W-SUN"  # strategy weekly_returns are Sunday-anchored; align factors to this grid
SEMINAR_DIR = Path(__file__).resolve().parent
OUT = SEMINAR_DIR / "out"
OUT.mkdir(exist_ok=True)
_CACHE = OUT / "_pipeline_state_v2.pkl"  # v2: + turnover_per_rebal, cost_per_rebal_by_asset

# Canonical combined_e2_bv26 configuration (the production default).
BASE = dict(
    base_vol_target=0.26,
    regime_conditional_cusum={"trending": 0.06, "choppy": 0.06, "stress": 0.08},
    max_rebal_interval_days=14,
    enable_cusum_gating=True,
    enable_daily_mode=True,
    enable_risk_manager=False,
)


def get_store_fs():
    """Fresh DataStore + FeatureStore (caller is responsible for store.close())."""
    store = DataStore(DB_PATH)
    fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start=START, end=END)
    return store, fs


def run_pipeline(fs, book_scores=None, **overrides):
    """Thin wrapper around run_v4_pipeline with the canonical BASE config."""
    kw = {**BASE, **overrides}
    if book_scores is None:
        return run_v4_pipeline(fs, DEFAULT_SYMBOLS, **kw)
    return run_v4_pipeline(fs, DEFAULT_SYMBOLS, book_scores_override=book_scores, **kw)


@dataclass
class State:
    book_scores: dict           # {"tf","ct","fc"} daily forecast panels
    weekly: pd.Series           # canonical weekly SIMPLE return (native Sunday grid)
    weekly_log: pd.Series       # canonical weekly LOG return (pipeline native)
    daily_log: pd.Series        # daily LOG return
    daily_weights: pd.DataFrame # daily portfolio weights (dates x assets)
    daily_nav: pd.Series        # daily NAV
    blended_posterior: pd.DataFrame
    price_panel: pd.DataFrame   # daily close (dates x assets)
    returns_panel: pd.DataFrame # daily LOG returns (dates x assets)
    funding_panel: pd.DataFrame # daily funding (dates x assets)
    turnover_per_rebal: pd.Series      # authoritative Σ|Δw| per rebal date
    cost_per_rebal_by_asset: pd.DataFrame  # rebal × asset charged cost (NAV fraction)


def load_state(force: bool = False) -> State:
    """Run the canonical pipeline once and cache its outputs; load from cache thereafter."""
    if _CACHE.exists() and not force:
        try:
            with open(_CACHE, "rb") as fh:
                return pickle.load(fh)
        except Exception as exc:  # noqa: BLE001 — stale/namespace-mismatched cache → rebuild
            log.warning("seminar cache unreadable (%s); rebuilding", exc)

    store, fs = get_store_fs()
    try:
        book_scores = _compute_books_parallel(fs)
        res = run_pipeline(fs, book_scores=book_scores)
        weekly_log = res.weekly_returns.dropna()
        weekly_log.index = pd.to_datetime(weekly_log.index)
        weekly = (np.exp(weekly_log) - 1.0).rename("prism")
        daily_log = res.daily_returns.dropna()
        daily_log.index = pd.to_datetime(daily_log.index)
        dw = res.daily_weights.copy()
        dw.index = pd.to_datetime(dw.index)
        nav = res.daily_nav.copy() if res.daily_nav is not None else (1 + np.exp(daily_log) - 1).cumprod()
        nav.index = pd.to_datetime(nav.index)
        bp = res.blended_posterior.copy()
        bp.index = pd.to_datetime(bp.index)
        price_panel = fs.price_panel(); price_panel.index = pd.to_datetime(price_panel.index)
        returns_panel = fs.log_returns_panel(horizon=1); returns_panel.index = pd.to_datetime(returns_panel.index)
        funding_panel = pd.DataFrame({s: fs.funding_rate(s) for s in DEFAULT_SYMBOLS})
        funding_panel.index = pd.to_datetime(funding_panel.index)
        bs = {k: v.copy() for k, v in book_scores.items()}
        for v in bs.values():
            v.index = pd.to_datetime(v.index)
        tpr = res.turnover_per_rebal.copy() if res.turnover_per_rebal is not None else pd.Series(dtype=float)
        tpr.index = pd.to_datetime(tpr.index)
        cpra = res.cost_per_rebal_by_asset.copy() if res.cost_per_rebal_by_asset is not None else pd.DataFrame()
        if not cpra.empty:
            cpra.index = pd.to_datetime(cpra.index)
        state = State(bs, weekly, weekly_log, daily_log, dw, nav, bp,
                      price_panel, returns_panel, funding_panel, tpr, cpra)
    finally:
        store.close()
    with open(_CACHE, "wb") as fh:
        pickle.dump(state, fh)
    return state


# ---------------------------------------------------------------------------
# Weekly conventions + metric helpers
# ---------------------------------------------------------------------------

def to_weekly_simple(daily_log: pd.Series, rule: str = RULE) -> pd.Series:
    d = daily_log.dropna(); d.index = pd.to_datetime(d.index)
    return np.exp(d.resample(rule).sum()) - 1.0


def ann_sharpe(weekly_simple: pd.Series, ppy: float = 52.0) -> float:
    r = weekly_simple.dropna()
    if len(r) < 10 or r.std() == 0:
        return float("nan")
    return float(r.mean() / r.std() * np.sqrt(ppy))


def dominant_regime(blended_posterior: pd.DataFrame) -> pd.Series:
    """Per-day dominant regime label from p_trending/p_choppy/p_stress."""
    cols = [c for c in blended_posterior.columns if c.startswith("p_")]
    lab = blended_posterior[cols].idxmax(axis=1).str.replace("p_", "", regex=False)
    return lab


# ---------------------------------------------------------------------------
# Factor builders (crypto + Fama-French + macro), aligned to the strategy grid
# ---------------------------------------------------------------------------

def build_crypto_factors(state: State, rule: str = RULE) -> pd.DataFrame:
    """BTC market, XS 4-wk momentum (L/S), XS funding carry (L/S) — weekly simple, causal."""
    from src.macro.carry_sleeve import build_carry_sleeve_returns, build_xs_funding_carry_returns
    pp = state.price_panel
    btc = pp["BTC"].resample(rule).last().pct_change().rename("crypto_mkt")
    ret28 = pp.pct_change(28)
    mom_sig = ret28.sub(ret28.mean(axis=1), axis=0)
    mom = build_carry_sleeve_returns(mom_sig, pp, 0.0, rule=rule).rename("crypto_mom")
    carry = build_xs_funding_carry_returns(state.funding_panel, pp, 0.0, rule=rule).rename("crypto_carry")
    return pd.concat([btc, mom, carry], axis=1)


def build_ff_factors(rule: str = RULE) -> pd.DataFrame:
    """Fama-French 5 + momentum, weekly-compounded simple. Columns incl. RF. Needs network."""
    import pandas_datareader.data as web
    ff5 = web.DataReader("F-F_Research_Data_5_Factors_2x3_daily", "famafrench",
                         start=START, end=END)[0] / 100.0
    mom = web.DataReader("F-F_Momentum_Factor_daily", "famafrench",
                         start=START, end=END)[0] / 100.0
    ff = ff5.join(mom)
    ff.index = ff.index.to_timestamp()
    ff.columns = [c.strip().replace("-", "_").replace(" ", "") for c in ff.columns]  # Mkt_RF,SMB,HML,RMW,CMA,RF,Mom
    return ff.apply(lambda s: (1.0 + s).resample(rule).prod() - 1.0)


def build_macro_factors(state: State, rule: str = RULE) -> pd.DataFrame:
    """Dollar (DXY), gold, VIX change, 10y real-yield change — weekly."""
    import sqlite3
    con = sqlite3.connect(DB_PATH)

    def s(table, col):
        df = pd.read_sql(f"SELECT date,{col} FROM {table} ORDER BY date", con)
        return pd.Series(df[col].values, index=pd.to_datetime(df["date"]))

    out = pd.concat([
        s("dxy", "close").resample(rule).last().pct_change().rename("dxy"),
        s("commodity_prices", "gold").resample(rule).last().pct_change().rename("gold"),
        s("vix", "close").resample(rule).last().diff().rename("vix_chg"),
        s("tips_10y", "yield_value").resample(rule).last().diff().rename("rates_chg"),
    ], axis=1)
    con.close()
    return out


def aligned_factor_frame(state: State, include=("crypto", "ff", "macro")) -> pd.DataFrame:
    """Strategy excess return + all factor blocks, inner-joined on the weekly grid.

    Returns a frame with 'prism', 'prism_excess' (minus FF RF), and the factor columns.
    """
    blocks = [state.weekly.rename("prism")]
    rf = None
    if "crypto" in include:
        blocks.append(build_crypto_factors(state))
    if "ff" in include:
        ff = build_ff_factors()
        rf = ff["RF"].rename("RF")
        blocks.append(ff[["Mkt_RF", "SMB", "HML", "RMW", "CMA", "Mom"]])
    if "macro" in include:
        blocks.append(build_macro_factors(state))
    if rf is not None:
        blocks.append(rf)
    frame = pd.concat(blocks, axis=1).dropna()
    if rf is not None:
        frame["prism_excess"] = frame["prism"] - frame["RF"]
    else:
        frame["prism_excess"] = frame["prism"]
    return frame


if __name__ == "__main__":
    logging.basicConfig(level=logging.ERROR)
    # Re-import via the package path so the cached State pickles under
    # `analysis.seminar._common.State` (not `__main__.State`), keeping the cache
    # loadable by the analysis scripts that import this module.
    from analysis.seminar._common import load_state, ann_sharpe, dominant_regime  # noqa: F811
    st = load_state(force="--force" in sys.argv)
    print(f"state cached: weekly n={len(st.weekly)} ({st.weekly.index.min().date()}..{st.weekly.index.max().date()})")
    print(f"  native weekly Sharpe (simple, x52): {ann_sharpe(st.weekly):.3f}")
    print(f"  daily n={len(st.daily_log)}  daily_weights {st.daily_weights.shape}  books {list(st.book_scores)}")
    print(f"  regime mix: {dominant_regime(st.blended_posterior).value_counts().to_dict()}")
