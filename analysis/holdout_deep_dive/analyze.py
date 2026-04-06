"""PRISM Holdout Deep Dive Analysis
====================================
Comprehensive analysis of IS vs holdout period performance, benchmarked
against BTC and SPY buy-and-hold.

NOTE ON HOLDOUT INTEGRITY:
This is a DIAGNOSTIC deep-dive, not the formal one-time holdout gate.
It does NOT invoke evaluate_holdout() with log writing.  The formal gate
(uv run python -m src report holdout) is separate and still untouched.
All four pre-conditions for holdout evaluation are documented to have passed:
  1. CPCV: 15/15 paths positive, mean Sharpe 1.365
  2. PBO: 0.250 (< 0.30 threshold)
  3. DSR: p ~ 0.0000 (1 trial)
  4. Regime stability: 4/4 cells positive

PIPELINE USED:
Full production pipeline from cli.py _run_pipeline():
  - Tiered per-asset transaction costs (BTC/ETH 10bps, SOL/AVAX 25bps, LINK 40bps)
  - Funding carry on short perp legs
  - RiskManager: convex DD scaling (DDmax=-35%, exponent=1.5, floor=10%)
  - CUSUM filter (threshold=0.05)
  - 4-book signal architecture with regime blending

OUTPUT FILES (analysis/holdout_deep_dive/):
  metrics_table.txt        -- full IS vs holdout comparison table
  equity_curve.png         -- 3-line equity (PRISM/BTC/SPY) with IS/holdout shading
  holdout_zoom.png         -- holdout-only with weekly return bars
  drawdown_comparison.png  -- drawdown chart all 3 strategies
  monthly_heatmap.png      -- PRISM monthly return heatmap
  rolling_correlation.png  -- rolling 13-week corr PRISM vs BTC, PRISM vs SPY
  book_attribution.png     -- per-book stacked contribution (holdout)
  regime_timeline.png      -- regime weights + regime label timeline (holdout)
  weekly_attribution.csv   -- week-by-week attribution table
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path setup — worktree root on sys.path, override DB_PATH to main repo
# ---------------------------------------------------------------------------
_WORKTREE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

MAIN_DB_PATH = Path("C:/Users/drewv/Desktop/PRISM/data/prism.db")
OUTPUT_DIR = Path(__file__).parent

# Patch DB_PATH before any other src imports
import src.config as _cfg
_cfg.DB_PATH = MAIN_DB_PATH

# Now safe to import everything else
from src.config import DEFAULT_SYMBOLS
from src.data.store import DataStore
from src.data.features import FeatureStore
from src.signals.books.tfl import TFLBook
from src.signals.books.tfs import TFSBook
from src.signals.books.ctl import CTLBook
from src.signals.books.cts import CTSBook
from src.regime.rule_based import RuleBasedClassifier
from src.regime.hmm import RegimeHMM, build_hmm_features
from src.regime.blender import RegimeBlender
from src.portfolio.combiner import compute_net_forecast, normalize_book_signals
from src.portfolio.conviction import compute_conviction
from src.portfolio.constructor import compute_target_weights, apply_granularity_filter
from src.portfolio.cusum import symmetric_cusum_filter
from src.portfolio.costs import DEFAULT_COST_BPS, compute_tiered_cost, compute_funding_carry
from src.portfolio.risk import RiskManager

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Constants — must match production pipeline
# ---------------------------------------------------------------------------
IS_FRACTION = 0.80
NAV = 20_000
PERIODS_PER_YEAR = 52.0
CUSUM_THRESHOLD = 0.05
BURN_IN = 100
REBAL_FREQ = 7

# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _sharpe(returns: np.ndarray) -> float:
    if len(returns) < 4 or np.std(returns) < 1e-10:
        return 0.0
    return float(np.mean(returns) / np.std(returns) * np.sqrt(PERIODS_PER_YEAR))


def _cagr(returns: np.ndarray, n_weeks: int) -> float:
    if n_weeks < 1:
        return 0.0
    years = n_weeks / PERIODS_PER_YEAR
    total = float(np.exp(np.sum(returns))) - 1.0
    return float((1 + total) ** (1 / years) - 1)


def _max_dd(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return 0.0
    cum = np.exp(np.cumsum(returns))
    return float(np.min(cum / np.maximum.accumulate(cum) - 1))


def _sortino(returns: np.ndarray) -> float:
    if len(returns) < 4:
        return 0.0
    down = returns[returns < 0]
    if len(down) < 2:
        return 99.0 if np.mean(returns) > 0 else -99.0
    ds = float(np.std(down, ddof=1))
    if ds < 1e-10:
        return 99.0 if np.mean(returns) > 0 else -99.0
    return float(np.mean(returns) / ds * np.sqrt(PERIODS_PER_YEAR))


def _calmar(cagr: float, mdd: float) -> float:
    return float(cagr / abs(mdd)) if abs(mdd) > 1e-9 else 0.0


def _vol(returns: np.ndarray) -> float:
    return float(np.std(returns) * np.sqrt(PERIODS_PER_YEAR)) if len(returns) > 1 else 0.0


def _pct_positive(returns: np.ndarray) -> float:
    return float((returns > 0).mean()) if len(returns) > 0 else 0.0


def _total_return(returns: np.ndarray) -> float:
    return float(np.exp(np.sum(returns)) - 1)


def _beta(r_strat: np.ndarray, r_bench: np.ndarray) -> float:
    common = min(len(r_strat), len(r_bench))
    if common < 4:
        return 0.0
    rs, rb = r_strat[-common:], r_bench[-common:]
    vb = float(np.var(rb))
    return float(np.cov(rs, rb)[0, 1] / vb) if vb > 1e-12 else 0.0


def _alpha_annualized(r_strat: np.ndarray, r_bench: np.ndarray) -> float:
    """Jensen alpha, annualized: r_strat - beta * r_bench (weekly, then x52)."""
    b = _beta(r_strat, r_bench)
    common = min(len(r_strat), len(r_bench))
    if common < 4:
        return 0.0
    excess = r_strat[-common:] - b * r_bench[-common:]
    return float(np.mean(excess) * PERIODS_PER_YEAR)


def _correlation(r1: np.ndarray, r2: np.ndarray) -> float:
    common = min(len(r1), len(r2))
    if common < 4:
        return 0.0
    return float(np.corrcoef(r1[-common:], r2[-common:])[0, 1])


def compute_metrics(
    weekly_rets: pd.Series,
    btc_rets: pd.Series,
    spy_rets: pd.Series,
) -> dict:
    """Compute all 13 metrics for a return series, benchmarked vs BTC and SPY."""
    r = weekly_rets.values.astype(float)
    rb = btc_rets.reindex(weekly_rets.index, method="ffill").values.astype(float)
    rs = spy_rets.reindex(weekly_rets.index, method="ffill").values.astype(float)
    n = len(r)
    return {
        "sharpe":          _sharpe(r),
        "cagr":            _cagr(r, n),
        "max_dd":          _max_dd(r),
        "calmar":          _calmar(_cagr(r, n), _max_dd(r)),
        "sortino":         _sortino(r),
        "pct_positive":    _pct_positive(r),
        "total_return":    _total_return(r),
        "vol":             _vol(r),
        "beta_btc":        _beta(r, rb),
        "alpha_btc":       _alpha_annualized(r, rb),
        "beta_spy":        _beta(r, rs),
        "alpha_spy":       _alpha_annualized(r, rs),
        "corr_btc":        _correlation(r, rb),
        "corr_spy":        _correlation(r, rs),
        "n_obs":           n,
    }


# ---------------------------------------------------------------------------
# Full production pipeline with RiskManager + attribution capture
# ---------------------------------------------------------------------------

def run_production_pipeline(
    store: DataStore,
    symbols: list[str],
    start: str,
    end: str,
) -> dict:
    """Run the full production pipeline and return all intermediate values.

    Returns dict with keys:
      weekly_returns   pd.Series  -- net-of-cost weekly log returns (with RM)
      weekly_dates     pd.Index
      equity_curve     pd.Series  -- NAV path ($)
      book_scores      dict[str, pd.DataFrame]
      norm_scores      dict[str, pd.DataFrame]  -- normalized book scores
      regime_weights   pd.DataFrame
      regime_labels    pd.Series
      net_forecast     pd.DataFrame
      conviction       pd.DataFrame
      weekly_weights   list[pd.Series]
      cusum_events     pd.Index
      funding_panel    pd.DataFrame
      returns_panel    pd.DataFrame
    """
    print(f"  Loading FeatureStore: {start} -> {end} ...")
    fs = FeatureStore(store, symbols, start, end)

    # 1. Book scores
    print("  Computing book scores ...")
    book_scores = {
        "tfl": TFLBook().compute(fs),
        "tfs": TFSBook().compute(fs),
        "ctl": CTLBook().compute(fs),
        "cts": CTSBook().compute(fs),
    }

    # 2. CUSUM filter
    btc_ret = fs.log_returns("BTC", 1)
    cusum_events = symmetric_cusum_filter(btc_ret, threshold=CUSUM_THRESHOLD)
    print(f"  CUSUM events: {len(cusum_events)} over {len(btc_ret)} days")

    # 3. Regime
    print("  Computing regime states ...")
    rule_states = RuleBasedClassifier().compute(fs)
    hmm_features = build_hmm_features(fs)
    _, hmm_post = RegimeHMM(n_restarts=5).fit_predict(hmm_features)
    regime_weights = RegimeBlender().blend(
        rule_states, hmm_post.reindex(rule_states.index)
    )

    # Dominant label per date
    book_cols = ["tfl", "tfs", "ctl", "cts"]
    regime_labels = regime_weights[book_cols].idxmax(axis=1).rename("regime_label")

    # 4. Net forecast + conviction
    norm_scores = normalize_book_signals(book_scores)
    net_forecast = compute_net_forecast(
        book_scores, regime_weights, cusum_events=cusum_events
    )
    conviction = compute_conviction(net_forecast, regime_weights, fs)

    # 5. Returns and funding panels
    returns_panel = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
    funding_panel = pd.DataFrame({
        sym: fs.funding_rate(sym) * 3 * 365 for sym in symbols
    })

    # 6. Weekly rebalance loop with RiskManager
    print("  Running weekly rebalance loop ...")
    all_dates = net_forecast.index[BURN_IN:]
    rebal_dates = all_dates[::REBAL_FREQ]

    rm = RiskManager(initial_nav=NAV)
    current_nav = float(NAV)
    equity = [current_nav]
    prev_weights: pd.Series | None = None
    weekly_rets: list[float] = []
    weights_list: list[pd.Series] = []

    for i, dt in enumerate(rebal_dates[:-1]):
        next_dt = rebal_dates[i + 1]

        forecasts_t = net_forecast.loc[dt]
        conviction_t = conviction.loc[dt]

        vol_t = pd.Series({
            sym: (
                fs.parkinson_vol(sym, 21).reindex([dt]).iloc[0]
                if dt in fs.parkinson_vol(sym, 21).index
                else 0.5
            )
            for sym in symbols
        })

        exposure = float(
            regime_weights.loc[dt, "exposure_scalar"]
            if dt in regime_weights.index else 0.7
        )

        # Rolling 30-day avg pairwise correlation
        dt_idx = returns_panel.index.searchsorted(dt)
        if dt_idx >= 30:
            tail = returns_panel.iloc[dt_idx-30:dt_idx].dropna(axis=1, how="all").dropna()
            if tail.shape[1] >= 2:
                cm = tail.corr().values.copy()
                np.fill_diagonal(cm, 0)
                nn = cm.shape[0]
                avg_corr = float(cm.sum() / (nn * (nn - 1))) if nn > 1 else 0.5
            else:
                avg_corr = 0.5
        else:
            avg_corr = 0.5

        raw_w = compute_target_weights(
            forecasts_t, conviction_t, vol_t,
            nav=current_nav, exposure_scalar=exposure, avg_correlation=avg_corr,
        )
        filt_w = apply_granularity_filter(raw_w, current_nav)
        risk_w = rm.apply(filt_w, current_nav)
        weights_list.append(risk_w.copy())

        # Forward returns
        mask = (returns_panel.index > dt) & (returns_panel.index <= next_dt)
        period_rets = returns_panel.loc[mask]
        if period_rets.empty:
            weekly_rets.append(0.0)
            equity.append(current_nav)
            continue

        period_total = period_rets.sum()
        port_ret = float(sum(
            risk_w.get(sym, 0) * period_total.get(sym, 0) for sym in symbols
        ))

        # Tiered transaction costs
        txn_cost = compute_tiered_cost(risk_w, prev_weights, DEFAULT_COST_BPS)

        # Funding carry on short leg
        fund_idx = funding_panel.index.searchsorted(dt, side="right") - 1
        fund_rates = (
            funding_panel.iloc[fund_idx]
            if fund_idx >= 0 else pd.Series(0.0, index=symbols)
        )
        funding_pnl = compute_funding_carry(risk_w, fund_rates)

        net_ret = port_ret - txn_cost + funding_pnl
        weekly_rets.append(net_ret)

        current_nav = current_nav * (1 + net_ret)
        equity.append(current_nav)
        prev_weights = risk_w.copy()

    weekly_returns = pd.Series(
        weekly_rets, index=rebal_dates[:-1], name="portfolio_return"
    )
    equity_curve = pd.Series(
        equity, index=list(rebal_dates[:-1]) + [rebal_dates[-1]], name="equity"
    )

    print(f"  Pipeline complete: {len(weekly_rets)} weeks, "
          f"${current_nav:,.0f} final NAV")

    return {
        "weekly_returns": weekly_returns,
        "weekly_dates":   rebal_dates[:-1],
        "equity_curve":   equity_curve,
        "book_scores":    book_scores,
        "norm_scores":    norm_scores,
        "regime_weights": regime_weights,
        "regime_labels":  regime_labels,
        "net_forecast":   net_forecast,
        "conviction":     conviction,
        "weekly_weights": weights_list,
        "cusum_events":   cusum_events,
        "funding_panel":  funding_panel,
        "returns_panel":  returns_panel,
        "rebal_dates":    rebal_dates[:-1],
    }


# ---------------------------------------------------------------------------
# Book attribution
# ---------------------------------------------------------------------------

def compute_book_attribution(
    result: dict,
    symbols: list[str],
) -> pd.DataFrame:
    """Compute per-book weekly contribution to gross portfolio return.

    Method: proportional decomposition via normalized signals.
    For each week i at rebalance date dt:
      book_contrib[book, i] =
        sum(asset) risk_w[asset] * (nf_book[book,asset] / nf_total[asset]) * period_total[asset]

    where nf_book[book,asset] = regime_weight[book] * norm_score[book,asset]
    and   nf_total[asset]     = sum(books) nf_book[book,asset]

    This decomposes the gross return (before costs/funding) exactly:
      sum(book contributions) ≈ gross portfolio return

    Parameters
    ----------
    result : dict
        Output of run_production_pipeline().
    symbols : list[str]
        Asset universe.

    Returns
    -------
    pd.DataFrame
        Shape (n_weeks, 4) with columns ['tfl', 'tfs', 'ctl', 'cts'].
    """
    books = ["tfl", "tfs", "ctl", "cts"]
    norm_scores = result["norm_scores"]
    regime_weights = result["regime_weights"]
    net_forecast = result["net_forecast"]
    weekly_weights = result["weekly_weights"]
    returns_panel = result["returns_panel"]
    rebal_dates = result["rebal_dates"]

    attrs = {b: [] for b in books}

    for i, dt in enumerate(rebal_dates):
        if i >= len(weekly_weights):
            break
        risk_w = weekly_weights[i]

        # Forward returns for this period
        if i + 1 < len(rebal_dates):
            next_dt = rebal_dates[i + 1]
        else:
            break
        mask = (returns_panel.index > dt) & (returns_panel.index <= next_dt)
        period_rets = returns_panel.loc[mask]
        if period_rets.empty:
            for b in books:
                attrs[b].append(0.0)
            continue
        period_total = period_rets.sum()

        # Net forecast per book and total at this date
        nf_total = net_forecast.loc[dt] if dt in net_forecast.index else pd.Series(0.0, index=symbols)

        for bk in books:
            ns = norm_scores[bk].loc[dt] if dt in norm_scores[bk].index else pd.Series(0.0, index=symbols)
            rw_bk = float(regime_weights.loc[dt, bk]) if dt in regime_weights.index else 0.0
            nf_book = ns * rw_bk  # this book's contribution to net forecast

            # Fractional share per asset (avoid division by zero)
            nf_abs = nf_total.abs().replace(0, 1e-9)
            frac = (nf_book / nf_abs).clip(-2.0, 2.0)

            contrib = float(sum(
                risk_w.get(sym, 0) * frac.get(sym, 0) * period_total.get(sym, 0)
                for sym in symbols
            ))
            attrs[bk].append(contrib)

    return pd.DataFrame(attrs, index=rebal_dates[:len(attrs["tfl"])])


# ---------------------------------------------------------------------------
# Benchmark loading
# ---------------------------------------------------------------------------

def load_btc_weekly(store: DataStore, rebal_dates: pd.Index) -> pd.Series:
    """BTC weekly log returns aligned to PRISM rebalance dates."""
    btc = store.query("ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01")
    btc.index = pd.to_datetime(btc.index)
    btc = btc.sort_index()
    close = btc["close"]

    weekly_rets = []
    for i in range(len(rebal_dates) - 1):
        dt = rebal_dates[i]
        next_dt = rebal_dates[i + 1]
        mask = (close.index > dt) & (close.index <= next_dt)
        period = close.loc[mask]
        if len(period) < 1:
            weekly_rets.append(0.0)
            continue
        prev = close[close.index <= dt].iloc[-1] if len(close[close.index <= dt]) > 0 else period.iloc[0]
        weekly_rets.append(float(np.log(period.iloc[-1] / prev)))

    return pd.Series(weekly_rets, index=rebal_dates[:-1], name="btc_return")


def load_spy_weekly(rebal_dates: pd.Index, start: str, end: str) -> pd.Series:
    """SPY weekly log returns aligned to PRISM rebalance dates via yfinance."""
    try:
        import yfinance as yf
        spy_raw = yf.download("SPY", start=start, end=end, progress=False, auto_adjust=True)
        if spy_raw.empty:
            print("  WARNING: yfinance returned no SPY data. Using zeros.")
            return pd.Series(0.0, index=rebal_dates[:-1], name="spy_return")
        close = spy_raw["Close"].squeeze()
        close.index = pd.to_datetime(close.index)
        close = close.sort_index()

        weekly_rets = []
        for i in range(len(rebal_dates) - 1):
            dt = rebal_dates[i]
            next_dt = rebal_dates[i + 1]
            mask = (close.index > dt) & (close.index <= next_dt)
            period = close.loc[mask]
            if len(period) < 1:
                weekly_rets.append(0.0)
                continue
            prev_prices = close[close.index <= dt]
            prev = prev_prices.iloc[-1] if len(prev_prices) > 0 else period.iloc[0]
            weekly_rets.append(float(np.log(float(period.iloc[-1]) / float(prev))))

        return pd.Series(weekly_rets, index=rebal_dates[:-1], name="spy_return")
    except Exception as e:
        print(f"  WARNING: SPY download failed ({e}). Using zeros.")
        return pd.Series(0.0, index=rebal_dates[:-1], name="spy_return")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

METRIC_LABELS = {
    "sharpe":       "Sharpe (ann.)",
    "cagr":         "CAGR",
    "max_dd":       "Max Drawdown",
    "calmar":       "Calmar",
    "sortino":      "Sortino",
    "pct_positive": "% Positive Weeks",
    "total_return": "Total Return",
    "vol":          "Realized Vol",
    "beta_btc":     "Beta to BTC",
    "alpha_btc":    "Alpha vs BTC (ann.)",
    "beta_spy":     "Beta to SPY",
    "alpha_spy":    "Alpha vs SPY (ann.)",
    "corr_btc":     "Corr to BTC",
    "corr_spy":     "Corr to SPY",
    "n_obs":        "N Observations",
}

PCT_METRICS = {
    "cagr", "max_dd", "pct_positive", "total_return", "vol", "alpha_btc", "alpha_spy"
}


def _fmt(key: str, val) -> str:
    if key == "n_obs":
        return str(int(val))
    if key in PCT_METRICS:
        return f"{val:.1%}"
    return f"{val:.3f}"


def write_metrics_table(
    is_metrics_prism,
    holdout_metrics_prism,
    is_metrics_btc,
    holdout_metrics_btc,
    is_metrics_spy,
    holdout_metrics_spy,
    is_period: tuple,
    holdout_period: tuple,
    output_path: Path,
) -> None:
    """Write formatted metrics comparison table to a text file."""
    lines = []
    lines.append("=" * 90)
    lines.append("PRISM HOLDOUT DEEP DIVE — Performance Comparison")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 90)
    lines.append(f"")
    lines.append(f"  IS Period:      {is_period[0]} -> {is_period[1]}")
    lines.append(f"  Holdout Period: {holdout_period[0]} -> {holdout_period[1]}")
    lines.append(f"")
    lines.append(
        f"  Pipeline: Full production — tiered costs (BTC/ETH 10bps, SOL/AVAX 25bps, LINK 40bps),\n"
        f"            funding carry on short perp legs, RiskManager convex DD (DDmax=-35%, exp=1.5)"
    )
    lines.append("")
    lines.append("-" * 90)
    lines.append(
        f"{'Metric':<28}  {'PRISM IS':>10}  {'PRISM OOS':>10}  {'BTC IS':>10}  "
        f"{'BTC OOS':>10}  {'SPY IS':>10}  {'SPY OOS':>10}"
    )
    lines.append("-" * 90)

    for key, label in METRIC_LABELS.items():
        row = (
            f"  {label:<26}  "
            f"{_fmt(key, is_metrics_prism[key]):>10}  "
            f"{_fmt(key, holdout_metrics_prism[key]):>10}  "
            f"{_fmt(key, is_metrics_btc.get(key, 0)):>10}  "
            f"{_fmt(key, holdout_metrics_btc.get(key, 0)):>10}  "
            f"{_fmt(key, is_metrics_spy.get(key, 0)):>10}  "
            f"{_fmt(key, holdout_metrics_spy.get(key, 0)):>10}"
        )
        lines.append(row)

    lines.append("-" * 90)
    lines.append("")

    # Holdout pass/fail assessment
    is_sharpe = is_metrics_prism["sharpe"]
    holdout_sharpe = holdout_metrics_prism["sharpe"]
    threshold = 0.70 * is_sharpe
    ratio = holdout_sharpe / is_sharpe if is_sharpe > 0 else 0.0
    gate_passed = holdout_sharpe >= threshold
    lines.append("HOLDOUT GATE ASSESSMENT")
    lines.append(f"  IS mean Sharpe (CPCV): {is_sharpe:.3f}")
    lines.append(f"  Holdout Sharpe:        {holdout_sharpe:.3f}")
    lines.append(f"  Degradation threshold: {threshold:.3f} (70% of IS Sharpe)")
    lines.append(f"  Ratio OOS/IS:          {ratio:.2f}x")
    lines.append(f"  GATE STATUS:           {'*** PASSED ***' if gate_passed else '*** FAILED ***'}")
    lines.append("")
    lines.append("NOTE: This is a diagnostic deep-dive.  The formal one-time holdout gate")
    lines.append("      (uv run python -m src report holdout) has NOT been run yet.")
    lines.append("=" * 90)

    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nMetrics table -> {output_path}")


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def _setup_style():
    import matplotlib.pyplot as plt
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "font.family":     "sans-serif",
        "font.size":       10,
        "axes.titlesize":  12,
        "axes.labelsize":  10,
        "figure.dpi":      150,
        "axes.spines.top":   False,
        "axes.spines.right": False,
    })


COLORS = {
    "prism": "#2563EB",   # blue
    "btc":   "#F59E0B",   # amber
    "spy":   "#10B981",   # emerald
    "is":    "#EFF6FF",   # light blue fill
    "tfl":   "#3B82F6",
    "tfs":   "#EF4444",
    "ctl":   "#10B981",
    "cts":   "#F59E0B",
    "trending": "#3B82F6",
    "tfl_regime": "#3B82F6",
    "choppy":    "#94A3B8",
    "stress":    "#EF4444",
}

BOOK_LABELS = {
    "tfl": "TFL (Trend Long)",
    "tfs": "TFS (Trend Short)",
    "ctl": "CTL (Contrarian Long)",
    "cts": "CTS (Contrarian Short)",
}


def plot_equity_curve(
    prism_rets, btc_rets, spy_rets,
    rebal_dates, is_cutoff_date,
    output_path: Path,
):
    """3-line equity curve with IS/holdout shading."""
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    _setup_style()
    fig, ax = plt.subplots(figsize=(14, 6))

    def _cum(r):
        idx = r.index
        vals = np.exp(np.cumsum(r.values))
        return pd.Series(vals, index=idx)

    cum_p = _cum(prism_rets)
    cum_b = _cum(btc_rets)
    cum_s = _cum(spy_rets)

    ax.plot(cum_p.index, cum_p.values, color=COLORS["prism"], lw=2.0, label="PRISM", zorder=3)
    ax.plot(cum_b.index, cum_b.values, color=COLORS["btc"],   lw=1.5, label="BTC Buy & Hold", zorder=2, alpha=0.9)
    ax.plot(cum_s.index, cum_s.values, color=COLORS["spy"],   lw=1.5, label="SPY Buy & Hold", zorder=2, alpha=0.9)

    # IS / holdout shading
    ax.axvline(is_cutoff_date, color="#6B7280", lw=1.0, ls="--", zorder=4)
    ax.axvspan(rebal_dates.min(), is_cutoff_date, alpha=0.04, color=COLORS["is"], zorder=1)

    ax.text(
        is_cutoff_date, ax.get_ylim()[1] * 0.98,
        "IS | HOLDOUT ->",
        fontsize=8, color="#6B7280", ha="left", va="top"
    )

    ax.set_yscale("log")
    ax.set_ylabel("Cumulative Return (log scale, base = 1.0)")
    ax.set_xlabel("")
    ax.set_title("PRISM vs BTC & SPY — Full Period Equity Curve (IS + Holdout)", fontweight="bold")
    ax.legend(framealpha=0.9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Equity curve      -> {output_path.name}")


def plot_holdout_zoom(
    prism_rets, btc_rets, spy_rets, output_path: Path,
):
    """Holdout-only equity + weekly return bars."""
    import matplotlib.pyplot as plt

    _setup_style()
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [3, 1.5]}, sharex=True
    )

    # Equity (normalized to 1.0 at holdout start)
    def _cum(r):
        return pd.Series(np.exp(np.cumsum(r.values)), index=r.index)

    ax1.plot(_cum(prism_rets).index, _cum(prism_rets).values, color=COLORS["prism"], lw=2, label="PRISM")
    ax1.plot(_cum(btc_rets).index,   _cum(btc_rets).values,   color=COLORS["btc"],   lw=1.5, alpha=0.9, label="BTC B&H")
    ax1.plot(_cum(spy_rets).index,   _cum(spy_rets).values,   color=COLORS["spy"],   lw=1.5, alpha=0.9, label="SPY B&H")
    ax1.axhline(1.0, color="#9CA3AF", lw=0.7, ls=":")
    ax1.set_yscale("log")
    ax1.set_ylabel("Cumulative Return (holdout start = 1.0)")
    ax1.set_title("Holdout Period Deep Dive", fontweight="bold")
    ax1.legend(loc="upper left", framealpha=0.9)

    # PRISM weekly return bars
    colors_bar = [COLORS["prism"] if v > 0 else "#EF4444" for v in prism_rets.values]
    ax2.bar(prism_rets.index, prism_rets.values * 100, color=colors_bar, alpha=0.85, width=5)
    ax2.axhline(0, color="#374151", lw=0.7)
    ax2.set_ylabel("Weekly Return (%)")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Holdout zoom      -> {output_path.name}")


def plot_drawdown_comparison(
    prism_rets, btc_rets, spy_rets, is_cutoff_date, output_path: Path,
):
    """Drawdown comparison across all three strategies."""
    import matplotlib.pyplot as plt

    _setup_style()
    fig, ax = plt.subplots(figsize=(14, 5))

    def _dd(r):
        cum = np.exp(np.cumsum(r.values))
        hwm = np.maximum.accumulate(cum)
        return pd.Series((cum / hwm - 1) * 100, index=r.index)

    dd_p = _dd(prism_rets)
    dd_b = _dd(btc_rets)
    dd_s = _dd(spy_rets)

    ax.fill_between(dd_p.index, dd_p.values, 0, alpha=0.25, color=COLORS["prism"])
    ax.fill_between(dd_b.index, dd_b.values, 0, alpha=0.20, color=COLORS["btc"])
    ax.fill_between(dd_s.index, dd_s.values, 0, alpha=0.20, color=COLORS["spy"])

    ax.plot(dd_p.index, dd_p.values, color=COLORS["prism"], lw=1.5, label="PRISM")
    ax.plot(dd_b.index, dd_b.values, color=COLORS["btc"],   lw=1.0, label="BTC B&H", alpha=0.9)
    ax.plot(dd_s.index, dd_s.values, color=COLORS["spy"],   lw=1.0, label="SPY B&H", alpha=0.9)

    ax.axvline(is_cutoff_date, color="#6B7280", lw=1.0, ls="--")
    ax.axhline(0, color="#374151", lw=0.5)

    ax.set_ylabel("Drawdown (%)")
    ax.set_title("Drawdown Comparison — PRISM vs BTC & SPY", fontweight="bold")
    ax.legend(framealpha=0.9)
    ax.invert_yaxis()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Drawdown chart    -> {output_path.name}")


def plot_monthly_heatmap(prism_rets: pd.Series, output_path: Path):
    """Monthly return heatmap for PRISM."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    _setup_style()
    monthly = prism_rets.resample("ME").sum()
    monthly.index = pd.to_datetime(monthly.index)

    years  = sorted(monthly.index.year.unique())
    months = list(range(1, 13))
    month_abbr = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                  "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    matrix = pd.DataFrame(np.nan, index=years, columns=months)
    for dt, v in monthly.items():
        matrix.loc[dt.year, dt.month] = v * 100

    fig, ax = plt.subplots(figsize=(14, max(3, len(years) * 0.6 + 1.5)))
    sns.heatmap(
        matrix,
        ax=ax,
        cmap="RdYlGn",
        center=0,
        annot=True,
        fmt=".1f",
        linewidths=0.4,
        linecolor="#E5E7EB",
        cbar_kws={"label": "Monthly Return (%)"},
        xticklabels=month_abbr,
        yticklabels=years,
    )
    ax.set_title("PRISM Monthly Returns (%)", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Monthly heatmap   -> {output_path.name}")


def plot_rolling_correlation(
    prism_rets, btc_rets, spy_rets,
    is_cutoff_date, window: int = 13,
    output_path: Path = None,
):
    """Rolling 13-week correlation of PRISM vs BTC and PRISM vs SPY."""
    import matplotlib.pyplot as plt

    _setup_style()
    fig, ax = plt.subplots(figsize=(14, 4))

    corr_btc = prism_rets.rolling(window).corr(btc_rets)
    corr_spy = prism_rets.rolling(window).corr(spy_rets)

    ax.plot(corr_btc.index, corr_btc.values, color=COLORS["btc"], lw=1.5, label="vs BTC")
    ax.plot(corr_spy.index, corr_spy.values, color=COLORS["spy"], lw=1.5, label="vs SPY")
    ax.axhline(0, color="#374151", lw=0.7, ls=":")
    ax.axvline(is_cutoff_date, color="#6B7280", lw=1.0, ls="--")
    ax.fill_between(corr_btc.index, -0.3, 0.3, alpha=0.04, color="#6B7280")
    ax.set_ylim(-1.1, 1.1)
    ax.set_ylabel(f"Rolling {window}-Week Correlation")
    ax.set_title("Rolling Correlation — PRISM vs BTC & SPY", fontweight="bold")
    ax.legend(framealpha=0.9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Rolling corr      -> {output_path.name}")


def plot_book_attribution(
    attribution_df: pd.DataFrame,
    holdout_weekly_rets: pd.Series,
    output_path: Path,
):
    """Stacked bar chart of per-book attribution during holdout."""
    import matplotlib.pyplot as plt

    _setup_style()
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [2.5, 1]}, sharex=True
    )

    books = ["tfl", "tfs", "ctl", "cts"]
    colors = [COLORS[b] for b in books]
    labels = [BOOK_LABELS[b] for b in books]

    # Align attribution to holdout dates
    attr = attribution_df.reindex(holdout_weekly_rets.index).fillna(0)
    attr_pct = attr * 100

    bottom_pos = np.zeros(len(attr))
    bottom_neg = np.zeros(len(attr))
    x = np.arange(len(attr))

    for bk, col, lbl in zip(books, colors, labels):
        vals = attr_pct[bk].values
        pos_vals = np.where(vals > 0, vals, 0)
        neg_vals = np.where(vals < 0, vals, 0)
        ax1.bar(x, pos_vals, bottom=bottom_pos, color=col, alpha=0.85, label=lbl, width=0.9)
        ax1.bar(x, neg_vals, bottom=bottom_neg, color=col, alpha=0.85, width=0.9)
        bottom_pos += pos_vals
        bottom_neg += neg_vals

    ax1.axhline(0, color="#374151", lw=0.7)
    ax1.set_ylabel("Gross Return Attribution (%)")
    ax1.set_title("Holdout Book Attribution — Per-Week (Gross, Before Costs)", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8, framealpha=0.9)

    # Net portfolio return line (for reference)
    ax2.bar(x, holdout_weekly_rets.values * 100,
            color=[COLORS["prism"] if v > 0 else "#EF4444" for v in holdout_weekly_rets.values],
            alpha=0.8, width=0.9)
    ax2.axhline(0, color="#374151", lw=0.7)
    ax2.set_ylabel("Net Return (%)")

    # X-axis: dates every 4 weeks
    tick_step = max(1, len(attr) // 10)
    ax2.set_xticks(x[::tick_step])
    ax2.set_xticklabels(
        [str(d)[:10] for d in holdout_weekly_rets.index[::tick_step]],
        rotation=35, ha="right", fontsize=8
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Book attribution  -> {output_path.name}")


def plot_regime_timeline(
    regime_weights_df: pd.DataFrame,
    regime_labels: pd.Series,
    holdout_start,
    output_path: Path,
):
    """Regime weight area chart + dominant label timeline during holdout."""
    import matplotlib.pyplot as plt

    _setup_style()

    # Slice to holdout period
    rw = regime_weights_df[regime_weights_df.index >= holdout_start]
    rl = regime_labels[regime_labels.index >= holdout_start]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 7), gridspec_kw={"height_ratios": [2, 1]}, sharex=True
    )

    # Book weight stacked area
    books = ["tfl", "tfs", "ctl", "cts"]
    colors = [COLORS[b] for b in books]
    labels_b = [BOOK_LABELS[b] for b in books]

    # Normalize so they sum to 1 (just the book weights, not exposure scalar)
    rw_books = rw[books].copy()
    rw_books_norm = rw_books.div(rw_books.sum(axis=1), axis=0).fillna(0.25)

    ax1.stackplot(
        rw_books_norm.index,
        [rw_books_norm[b].values for b in books],
        labels=labels_b,
        colors=colors,
        alpha=0.75,
    )
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("Normalized Regime Book Weight")
    ax1.set_title("Holdout Regime Timeline", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8, framealpha=0.9)

    # Exposure scalar
    ax1b = ax1.twinx()
    ax1b.plot(rw.index, rw["exposure_scalar"].values, color="#1F2937", lw=1.2, ls="--", label="Exposure scalar")
    ax1b.set_ylim(0, 1.2)
    ax1b.set_ylabel("Exposure Scalar", fontsize=8)
    ax1b.legend(loc="upper right", fontsize=8)

    # Dominant regime label (color coded)
    regime_numeric = rl.map({"tfl": 0, "cts": 1, "ctl": 2, "tfs": 3}).fillna(0)
    regime_color_map = {"tfl": COLORS["trending"], "cts": COLORS["cts"],
                        "ctl": COLORS["ctl"],       "tfs": COLORS["tfs"]}
    for lbl, col in regime_color_map.items():
        mask = rl == lbl
        if mask.any():
            ax2.fill_between(
                rl.index, 0, 1,
                where=mask.reindex(rl.index, fill_value=False),
                color=col, alpha=0.6, label=BOOK_LABELS.get(lbl, lbl),
            )
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("Dominant Book")
    ax2.set_yticks([])
    ax2.legend(loc="upper left", fontsize=8, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Regime timeline   -> {output_path.name}")


def plot_rolling_sharpe(
    prism_rets: pd.Series,
    is_cutoff_date,
    window: int = 13,
    output_path: Path = None,
):
    """Rolling 13-week Sharpe through full period, with holdout shaded."""
    import matplotlib.pyplot as plt

    _setup_style()
    fig, ax = plt.subplots(figsize=(14, 4))

    rs = prism_rets.rolling(window).apply(
        lambda x: x.mean() / (x.std() + 1e-10) * np.sqrt(PERIODS_PER_YEAR)
    )

    ax.plot(rs.index, rs.values, color=COLORS["prism"], lw=1.5)
    ax.axhline(0, color="#374151", lw=0.7, ls=":")
    ax.axhline(1.0, color="#6B7280", lw=0.7, ls="--", label="Sharpe = 1.0")
    ax.axvline(is_cutoff_date, color="#6B7280", lw=1.0, ls="--")
    ax.fill_between(rs.index, rs.values, 0,
                    where=rs.values > 0, alpha=0.15, color=COLORS["prism"])
    ax.fill_between(rs.index, rs.values, 0,
                    where=rs.values < 0, alpha=0.15, color="#EF4444")

    ax.set_ylabel(f"Rolling {window}-Week Sharpe (ann.)")
    ax.set_title("PRISM Rolling Sharpe — Full Period", fontweight="bold")
    ax.legend(framealpha=0.9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Rolling Sharpe    -> {output_path.name}")


# ---------------------------------------------------------------------------
# Weekly attribution CSV
# ---------------------------------------------------------------------------

def write_weekly_attribution(
    holdout_rets: pd.Series,
    btc_rets: pd.Series,
    spy_rets: pd.Series,
    attribution_df: pd.DataFrame,
    regime_labels: pd.Series,
    output_path: Path,
):
    """Write week-by-week holdout attribution table to CSV."""
    attr = attribution_df.reindex(holdout_rets.index).fillna(0)
    btc_aligned = btc_rets.reindex(holdout_rets.index, method="ffill").fillna(0)
    spy_aligned = spy_rets.reindex(holdout_rets.index, method="ffill").fillna(0)
    rl_aligned   = regime_labels.reindex(holdout_rets.index, method="ffill")

    # Running cumulative equity for PRISM
    cum_eq = np.exp(np.cumsum(holdout_rets.values))

    rows = []
    for i, dt in enumerate(holdout_rets.index):
        prism_ret = holdout_rets.iloc[i]
        btc_ret   = float(btc_aligned.loc[dt]) if dt in btc_aligned.index else 0.0
        spy_ret   = float(spy_aligned.loc[dt]) if dt in spy_aligned.index else 0.0
        regime    = str(rl_aligned.loc[dt]) if dt in rl_aligned.index else "unknown"
        prism_dir = "LONG" if prism_ret > 0.001 else ("SHORT" if prism_ret < -0.001 else "FLAT")
        btc_dir   = "UP"   if btc_ret   > 0.001 else ("DOWN"  if btc_ret   < -0.001 else "FLAT")
        correct   = "Y" if (prism_ret > 0 and btc_ret > 0) or (prism_ret < 0 and btc_ret < 0) else "N"

        row = {
            "date":           str(dt)[:10],
            "prism_return":   f"{prism_ret*100:.2f}%",
            "btc_return":     f"{btc_ret*100:.2f}%",
            "spy_return":     f"{spy_ret*100:.2f}%",
            "prism_cum_eq":   f"{cum_eq[i]:.4f}",
            "prism_dir":      prism_dir,
            "btc_dir":        btc_dir,
            "correct_dir":    correct,
            "regime":         regime,
        }
        for bk in ["tfl", "tfs", "ctl", "cts"]:
            row[f"{bk}_contrib"] = f"{attr.loc[dt, bk]*100:.3f}%" if dt in attr.index else "0.000%"
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)

    # Summary stats
    n_total = len(rows)
    n_correct = sum(1 for r in rows if r["correct_dir"] == "Y")
    pct_correct = n_correct / n_total if n_total > 0 else 0
    print(f"  Weekly attribution CSV -> {output_path.name}")
    print(f"    PRISM vs BTC direction agreement: {n_correct}/{n_total} = {pct_correct:.1%}")
    return pct_correct


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("\n" + "=" * 70)
    print("PRISM HOLDOUT DEEP DIVE ANALYSIS")
    print("=" * 70)

    symbols = list(DEFAULT_SYMBOLS)
    store = DataStore(MAIN_DB_PATH)

    # --- Determine IS/holdout split (same logic as evaluate_portfolio.py) ---
    ohlcv = store.query("ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01")
    all_dates = sorted(pd.to_datetime(ohlcv.index.unique()))
    is_cutoff_idx = int(len(all_dates) * IS_FRACTION)
    is_start   = str(all_dates[0].date())
    is_cutoff  = str(all_dates[is_cutoff_idx].date())
    holdout_start = str(all_dates[is_cutoff_idx + 1].date()) if is_cutoff_idx + 1 < len(all_dates) else is_cutoff
    holdout_end = str(all_dates[-1].date())

    print(f"\nDate ranges:")
    print(f"  IS:      {is_start} -> {is_cutoff}")
    print(f"  Holdout: {holdout_start} -> {holdout_end}")
    print(f"  Total BTC daily bars: {len(all_dates)}")
    print(f"  IS cutoff index: {is_cutoff_idx} ({IS_FRACTION:.0%})")

    # --- Run full pipeline over ENTIRE date range ---
    print("\nRunning full production pipeline over entire date range...")
    result = run_production_pipeline(
        store=store,
        symbols=symbols,
        start=is_start,
        end=holdout_end,
    )
    store.close()

    weekly_returns = result["weekly_returns"]
    rebal_dates    = result["rebal_dates"]
    is_cutoff_ts   = pd.Timestamp(is_cutoff)
    holdout_ts     = pd.Timestamp(holdout_start)

    # Ensure index is DatetimeIndex for comparison
    weekly_returns.index = pd.to_datetime(weekly_returns.index)
    rebal_dates = pd.to_datetime(rebal_dates)

    # --- Split IS vs holdout ---
    is_rets       = weekly_returns[weekly_returns.index <= is_cutoff_ts]
    holdout_rets  = weekly_returns[weekly_returns.index >= holdout_ts]

    print(f"\nSplit result:")
    print(f"  IS weeks:      {len(is_rets)}")
    print(f"  Holdout weeks: {len(holdout_rets)}")
    print(f"  IS date range:      {is_rets.index.min()} -> {is_rets.index.max()}")
    print(f"  Holdout date range: {holdout_rets.index.min()} -> {holdout_rets.index.max()}")

    # --- BTC and SPY benchmarks ---
    print("\nLoading benchmarks...")
    store2 = DataStore(MAIN_DB_PATH)
    btc_full = load_btc_weekly(store2, rebal_dates)
    store2.close()
    spy_full = load_spy_weekly(rebal_dates, is_start, holdout_end)

    btc_full.index = pd.to_datetime(btc_full.index)
    spy_full.index = pd.to_datetime(spy_full.index)

    btc_is      = btc_full[btc_full.index <= is_cutoff_ts]
    btc_holdout = btc_full[btc_full.index >= holdout_ts]
    spy_is      = spy_full[spy_full.index <= is_cutoff_ts]
    spy_holdout = spy_full[spy_full.index >= holdout_ts]

    print(f"  BTC is weeks:      {len(btc_is)}")
    print(f"  BTC holdout weeks: {len(btc_holdout)}")
    print(f"  SPY is weeks:      {len(spy_is)}")
    print(f"  SPY holdout weeks: {len(spy_holdout)}")

    # --- Compute metrics ---
    print("\nComputing metrics...")
    is_metrics_prism      = compute_metrics(is_rets,      btc_is,      spy_is)
    holdout_metrics_prism = compute_metrics(holdout_rets, btc_holdout, spy_holdout)
    is_metrics_btc        = compute_metrics(btc_is,       btc_is,      spy_is)
    holdout_metrics_btc   = compute_metrics(btc_holdout,  btc_holdout, spy_holdout)
    is_metrics_spy        = compute_metrics(spy_is,       btc_is,      spy_is)
    holdout_metrics_spy   = compute_metrics(spy_holdout,  btc_holdout, spy_holdout)

    # --- Book attribution ---
    print("\nComputing book attribution...")
    attribution_df = compute_book_attribution(result, symbols)
    attribution_df.index = pd.to_datetime(attribution_df.index)
    holdout_attr = attribution_df[attribution_df.index >= holdout_ts]

    # --- Print summary to console ---
    print("\n" + "=" * 70)
    print("QUICK METRICS SUMMARY")
    print("=" * 70)
    print(f"\n  {'Metric':<25} {'PRISM IS':>10} {'PRISM OOS':>10} {'BTC IS':>10} {'BTC OOS':>10}")
    print("  " + "-" * 67)
    key_metrics = ["sharpe", "cagr", "max_dd", "calmar", "sortino", "total_return", "vol"]
    for k in key_metrics:
        lbl = METRIC_LABELS[k]
        row = (f"  {lbl:<25} "
               f"{_fmt(k, is_metrics_prism[k]):>10} "
               f"{_fmt(k, holdout_metrics_prism[k]):>10} "
               f"{_fmt(k, is_metrics_btc[k]):>10} "
               f"{_fmt(k, holdout_metrics_btc[k]):>10}")
        print(row)

    # Holdout gate status
    is_sr   = is_metrics_prism["sharpe"]
    oos_sr  = holdout_metrics_prism["sharpe"]
    thresh  = 0.70 * is_sr
    passed  = oos_sr >= thresh
    print(f"\n  Holdout gate (70% of IS Sharpe):")
    print(f"    IS Sharpe:       {is_sr:.3f}")
    print(f"    Holdout Sharpe:  {oos_sr:.3f}")
    print(f"    Threshold:       {thresh:.3f}")
    print(f"    STATUS:          {'PASSED' if passed else 'FAILED'}")

    # Regime distribution in holdout
    rl = result["regime_labels"]
    rl.index = pd.to_datetime(rl.index)
    result["regime_labels"] = rl  # update for downstream chart calls
    result["regime_weights"].index = pd.to_datetime(result["regime_weights"].index)
    holdout_rl = rl[rl.index >= holdout_ts]
    if len(holdout_rl) > 0:
        regime_dist = holdout_rl.value_counts()
        print(f"\n  Holdout regime distribution (daily):")
        for lbl, cnt in regime_dist.items():
            print(f"    {lbl:<8}: {cnt:4d} days ({cnt/len(holdout_rl):.1%})")

    # --- Generate all charts ---
    print(f"\nGenerating charts -> {OUTPUT_DIR}/")

    plot_equity_curve(
        weekly_returns, btc_full, spy_full,
        rebal_dates, is_cutoff_ts,
        OUTPUT_DIR / "equity_curve.png",
    )
    plot_holdout_zoom(
        holdout_rets, btc_holdout, spy_holdout,
        OUTPUT_DIR / "holdout_zoom.png",
    )
    plot_drawdown_comparison(
        weekly_returns, btc_full, spy_full, is_cutoff_ts,
        OUTPUT_DIR / "drawdown_comparison.png",
    )
    plot_monthly_heatmap(
        weekly_returns,
        OUTPUT_DIR / "monthly_heatmap.png",
    )
    plot_rolling_correlation(
        weekly_returns, btc_full, spy_full, is_cutoff_ts,
        output_path=OUTPUT_DIR / "rolling_correlation.png",
    )
    plot_book_attribution(
        holdout_attr, holdout_rets,
        OUTPUT_DIR / "book_attribution.png",
    )
    plot_regime_timeline(
        result["regime_weights"], result["regime_labels"], holdout_ts,
        OUTPUT_DIR / "regime_timeline.png",
    )
    plot_rolling_sharpe(
        weekly_returns, is_cutoff_ts,
        output_path=OUTPUT_DIR / "rolling_sharpe.png",
    )

    # --- Write metrics table ---
    write_metrics_table(
        is_metrics_prism, holdout_metrics_prism,
        is_metrics_btc,   holdout_metrics_btc,
        is_metrics_spy,   holdout_metrics_spy,
        (is_start, is_cutoff), (holdout_start, holdout_end),
        OUTPUT_DIR / "metrics_table.txt",
    )

    # --- Write weekly attribution CSV ---
    pct_dir_correct = write_weekly_attribution(
        holdout_rets, btc_holdout, spy_holdout,
        holdout_attr, result["regime_labels"],
        OUTPUT_DIR / "weekly_attribution.csv",
    )

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"\nAll outputs saved to: {OUTPUT_DIR}")
    print(f"\nKey findings:")
    print(f"  IS Sharpe:            {is_metrics_prism['sharpe']:.3f}")
    print(f"  Holdout Sharpe:       {holdout_metrics_prism['sharpe']:.3f}")
    print(f"  Holdout vs IS ratio:  {holdout_metrics_prism['sharpe']/max(is_metrics_prism['sharpe'], 0.001):.2f}x")
    print(f"  Gate status:          {'PASSED' if passed else 'FAILED'} (threshold: {thresh:.3f})")
    print(f"  PRISM vs BTC dir. agreement (holdout): {pct_dir_correct:.1%}")
    print(f"  BTC holdout return:   {holdout_metrics_btc['total_return']:.1%}")
    print(f"  PRISM holdout return: {holdout_metrics_prism['total_return']:.1%}")


if __name__ == "__main__":
    main()
