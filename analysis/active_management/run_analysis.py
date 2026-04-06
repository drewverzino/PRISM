"""
Comprehensive Active Portfolio Management Analysis
PRISM vs BTC B&H vs SPY B&H

Runs the full production pipeline (tiered costs + funding carry + RiskManager),
computes all active management metrics, and generates publication-quality charts.

Usage (from worktree root):
    uv run python analysis/active_management/run_analysis.py

Output:
    analysis/active_management/charts/*.png
    analysis/active_management/metrics_summary.csv
    analysis/active_management/full_report.txt
    analysis/active_management/drawdowns.csv
    analysis/active_management/rolling_metrics.csv
"""

from __future__ import annotations

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
import yfinance as yf

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = SCRIPT_DIR.parent.parent
MAIN_REPO = Path("C:/Users/drewv/Desktop/PRISM")
DB_PATH = MAIN_REPO / "data" / "prism.db"

if str(WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT))

OUT_DIR = SCRIPT_DIR
CHART_DIR = SCRIPT_DIR / "charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATA_START = "2022-01-01"
DATA_END = "2026-04-15"
IS_END = pd.Timestamp("2025-06-01")
PAPER_START = pd.Timestamp("2026-01-01")
RF_ANNUAL = 0.05
START_NAV = 1_000.0
PIPELINE_NAV = 20_000.0  # RiskManager calibrated at $20K

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 120,
})

COLORS = {"PRISM": "#1f77b4", "BTC B&H": "#ff7f0e", "SPY B&H": "#2ca02c"}

# ---------------------------------------------------------------------------
# 1. Pipeline imports
# ---------------------------------------------------------------------------
print("\n[1] Importing pipeline components...")

from src.data.store import DataStore
from src.data.features import FeatureStore
from src.config import DEFAULT_SYMBOLS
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

# ---------------------------------------------------------------------------
# 2. Run full production pipeline with RiskManager
# ---------------------------------------------------------------------------
print("[2] Running PRISM pipeline (tiered costs + funding carry + RiskManager)...")
print("    This takes ~3 minutes.")

symbols = DEFAULT_SYMBOLS
store = DataStore(DB_PATH)
try:
    fs = FeatureStore(store, symbols, start=DATA_START, end=DATA_END)

    book_scores = {
        "tfl": TFLBook().compute(fs),
        "tfs": TFSBook().compute(fs),
        "ctl": CTLBook().compute(fs),
        "cts": CTSBook().compute(fs),
    }

    btc_log_rets = fs.log_returns("BTC", 1).dropna()
    cusum_events = symmetric_cusum_filter(btc_log_rets, threshold=0.05)

    rule_states = RuleBasedClassifier().compute(fs)
    hmm_feats = build_hmm_features(fs)
    _, hmm_post = RegimeHMM(n_restarts=5).fit_predict(hmm_feats)
    regime_weights = RegimeBlender().blend(rule_states, hmm_post.reindex(rule_states.index))

    net_forecast = compute_net_forecast(book_scores, regime_weights, cusum_events=cusum_events)
    conviction = compute_conviction(net_forecast, regime_weights, fs)

    dates = net_forecast.index[100:]
    rebal_dates = dates[::7]

    returns_panel = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
    funding_panel = pd.DataFrame({
        sym: fs.funding_rate(sym) * 3 * 365 for sym in symbols
    })

    rm = RiskManager(PIPELINE_NAV)
    current_nav = PIPELINE_NAV
    prev_w: pd.Series | None = None
    weekly_rets_raw: list[float] = []
    prism_dates: list[pd.Timestamp] = []

    for i, dt in enumerate(rebal_dates[:-1]):
        next_dt = rebal_dates[i + 1]
        forecasts_t = net_forecast.loc[dt]
        conviction_t = conviction.loc[dt]
        vol_t = pd.Series({
            sym: (
                fs.parkinson_vol(sym, 21).reindex([dt]).iloc[0]
                if dt in fs.parkinson_vol(sym, 21).index else 0.5
            )
            for sym in symbols
        })
        exposure = float(
            regime_weights.loc[dt, "exposure_scalar"]
            if dt in regime_weights.index else 0.7
        )

        dt_idx = returns_panel.index.searchsorted(dt)
        if dt_idx >= 30:
            tail = returns_panel.iloc[dt_idx - 30:dt_idx].dropna(axis=1, how="all").dropna()
            if tail.shape[1] >= 2:
                cm = tail.corr().values.copy()
                np.fill_diagonal(cm, 0)
                nn = cm.shape[0]
                avg_corr = float(cm.sum() / (nn * (nn - 1))) if nn > 1 else 0.5
            else:
                avg_corr = 0.5
        else:
            avg_corr = 0.5

        w = compute_target_weights(
            forecasts_t, conviction_t, vol_t,
            nav=current_nav, exposure_scalar=exposure, avg_correlation=avg_corr,
        )
        w = apply_granularity_filter(w, current_nav)
        w = rm.apply(w, current_nav)

        period_mask = (returns_panel.index > dt) & (returns_panel.index <= next_dt)
        period_rets = returns_panel.loc[period_mask]
        if period_rets.empty:
            weekly_rets_raw.append(0.0)
            prism_dates.append(dt)
            continue

        period_total = period_rets.sum()
        port_ret = sum(w.get(sym, 0) * period_total.get(sym, 0) for sym in symbols)
        txn_cost = compute_tiered_cost(w, prev_w, DEFAULT_COST_BPS)

        fund_idx = funding_panel.index.searchsorted(dt, side="right") - 1
        fund_rates = (
            funding_panel.iloc[fund_idx]
            if fund_idx >= 0 else pd.Series(0.0, index=symbols)
        )
        funding_pnl = compute_funding_carry(w, fund_rates)

        weekly_ret = port_ret - txn_cost + funding_pnl
        current_nav = current_nav * (1 + weekly_ret)
        weekly_rets_raw.append(weekly_ret)
        prism_dates.append(dt)
        prev_w = w.copy()

finally:
    store.close()

prism_returns = pd.Series(
    weekly_rets_raw, index=pd.DatetimeIndex(prism_dates), name="PRISM"
)
print(f"    PRISM: {len(prism_returns)} obs, "
      f"{prism_returns.index[0].date()} -> {prism_returns.index[-1].date()}")

# ---------------------------------------------------------------------------
# 3. BTC from DB -- aligned to PRISM rebalance dates
# ---------------------------------------------------------------------------
print("[3] Loading BTC from prism.db...")
store2 = DataStore(DB_PATH)
try:
    btc_ohlcv = store2.query("ohlcv_spot", symbol="BTC", start=DATA_START, end=DATA_END)
finally:
    store2.close()

btc_close = btc_ohlcv["close"].sort_index()
btc_close.index = pd.to_datetime(btc_close.index).normalize()


def _align_returns(close: pd.Series, rebal_idx: pd.DatetimeIndex) -> pd.Series:
    """Return simple weekly returns aligned to PRISM rebalance periods."""
    rets = []
    for i in range(len(rebal_idx) - 1):
        dt = rebal_idx[i]
        next_dt = rebal_idx[i + 1]
        i0 = close.index.searchsorted(dt, side="right") - 1
        i1 = close.index.searchsorted(next_dt, side="right") - 1
        if 0 <= i0 < len(close) and 0 <= i1 < len(close) and close.iloc[i0] > 0:
            rets.append(float(close.iloc[i1] / close.iloc[i0] - 1))
        else:
            rets.append(0.0)
    return pd.Series(rets, index=rebal_idx[:-1])


full_rebal_idx = pd.DatetimeIndex(prism_dates + [rebal_dates[-1]])
btc_returns = _align_returns(btc_close, full_rebal_idx)
btc_returns.name = "BTC B&H"
print(f"    BTC:  {len(btc_returns)} obs aligned to PRISM dates")

# ---------------------------------------------------------------------------
# 4. SPY from yfinance -- aligned to PRISM dates
# ---------------------------------------------------------------------------
print("[4] Downloading SPY...")
spy_raw = yf.download("SPY", start=DATA_START, end=DATA_END, progress=False, auto_adjust=True)
spy_close = spy_raw["Close"].squeeze()
spy_close.index = pd.to_datetime(spy_close.index).normalize()

spy_returns = _align_returns(spy_close, full_rebal_idx)
spy_returns.name = "SPY B&H"
print(f"    SPY:  {len(spy_returns)} obs aligned to PRISM dates")

# Trim all to the shortest common index
common_idx = prism_returns.index.intersection(btc_returns.index).intersection(spy_returns.index)
prism_returns = prism_returns.reindex(common_idx)
btc_returns = btc_returns.reindex(common_idx)
spy_returns = spy_returns.reindex(common_idx)

# ---------------------------------------------------------------------------
# 5. Equity curves ($1,000 starting)
# ---------------------------------------------------------------------------
print("[5] Building equity curves...")
eq_prism = START_NAV * (1 + prism_returns).cumprod()
eq_btc = START_NAV * (1 + btc_returns).cumprod()
eq_spy = START_NAV * (1 + spy_returns).cumprod()

eq_prism.name = "PRISM"
eq_btc.name = "BTC B&H"
eq_spy.name = "SPY B&H"


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------

def _cagr(returns: pd.Series) -> float:
    n_weeks = len(returns)
    years = n_weeks * 7 / 365
    total = (1 + returns).prod() - 1
    return float((1 + total) ** (1 / max(years, 0.01)) - 1)


def _max_drawdown(returns: pd.Series) -> float:
    eq = (1 + returns).cumprod()
    return float((eq / eq.cummax() - 1).min())


def _max_dd_duration(returns: pd.Series) -> int:
    """Max drawdown duration in weeks (peak to trough, not to recovery)."""
    eq = (1 + returns).cumprod()
    dd = eq / eq.cummax() - 1
    in_dd = dd < -1e-6
    max_dur = 0
    cur_dur = 0
    for v in in_dd:
        if v:
            cur_dur += 1
            max_dur = max(max_dur, cur_dur)
        else:
            cur_dur = 0
    return max_dur


def _time_to_recovery(returns: pd.Series) -> int:
    """Longest time from drawdown peak to full recovery (weeks). -1 if not recovered."""
    eq = (1 + returns).cumprod()
    hwm = eq.cummax()
    dd = eq / hwm - 1

    in_dd = False
    peak_idx = None
    max_recovery = 0

    for i, (d, e, h) in enumerate(zip(dd, eq, hwm)):
        if not in_dd and d < -1e-6:
            in_dd = True
            peak_idx = i
        elif in_dd and e >= h * (1 - 1e-6):
            recovery = i - peak_idx
            max_recovery = max(max_recovery, recovery)
            in_dd = False

    if in_dd:
        return -1  # not yet recovered
    return max_recovery


def _sortino(returns: pd.Series, rf_annual: float = RF_ANNUAL) -> float:
    rf_w = (1 + rf_annual) ** (1 / 52) - 1
    excess = returns - rf_w
    downside = np.minimum(excess, 0)
    downside_vol = np.sqrt(np.mean(downside ** 2)) * np.sqrt(52)
    ann_ret = _cagr(returns)
    return float((ann_ret - rf_annual) / max(downside_vol, 1e-10))


def _calmar(returns: pd.Series) -> float:
    max_dd = _max_drawdown(returns)
    if max_dd >= 0:
        return np.nan
    return float(_cagr(returns) / abs(max_dd))


def _omega(returns: pd.Series, threshold: float = 0.0) -> float:
    gains = (returns[returns > threshold] - threshold).sum()
    losses = (threshold - returns[returns <= threshold]).sum()
    return float(gains / losses) if losses > 1e-10 else np.inf


def _tail_ratio(returns: pd.Series) -> float:
    p95 = np.percentile(returns, 95)
    p5 = np.percentile(returns, 5)
    return float(abs(p95) / abs(p5)) if abs(p5) > 1e-10 else np.inf


def _ulcer_index(returns: pd.Series) -> float:
    eq = (1 + returns).cumprod()
    dd = (eq / eq.cummax() - 1)
    return float(np.sqrt(np.mean(dd ** 2)))


def _pain_index(returns: pd.Series) -> float:
    eq = (1 + returns).cumprod()
    dd = (eq / eq.cummax() - 1)
    return float(dd.mean())


def _gain_to_pain(returns: pd.Series) -> float:
    gains = returns[returns > 0].sum()
    losses = abs(returns[returns < 0].sum())
    return float(gains / losses) if losses > 1e-10 else np.inf


def _capm_regression(
    returns: pd.Series,
    benchmark: pd.Series,
    rf_annual: float = RF_ANNUAL,
) -> dict:
    rf_w = (1 + rf_annual) ** (1 / 52) - 1
    excess_r = returns - rf_w
    excess_b = benchmark - rf_w
    mask = excess_r.notna() & excess_b.notna()
    er = excess_r[mask].values
    eb = excess_b[mask].values
    if len(er) < 5:
        return dict(alpha=np.nan, beta=np.nan, r2=np.nan, t_stat=np.nan, p_value=np.nan)
    slope, intercept, r_value, p_value, std_err = stats.linregress(eb, er)
    alpha_ann = intercept * 52
    t_stat = intercept / std_err if std_err > 1e-10 else np.nan
    return dict(
        alpha=alpha_ann,
        beta=float(slope),
        r2=float(r_value ** 2),
        t_stat=float(t_stat),
        p_value=float(p_value),
        alpha_weekly=float(intercept),
    )


def _active_metrics(
    returns: pd.Series,
    benchmark: pd.Series,
    rf_annual: float = RF_ANNUAL,
    label: str = "",
) -> dict:
    active = returns - benchmark
    tracking_error = float(active.std() * np.sqrt(52))
    ir = float(active.mean() * 52 / max(tracking_error, 1e-10))
    capm = _capm_regression(returns, benchmark, rf_annual)

    treynor = float(
        (_cagr(returns) - rf_annual) / abs(capm["beta"])
    ) if capm["beta"] and abs(capm["beta"]) > 1e-6 else np.nan

    up_mask = benchmark > 0
    down_mask = benchmark < 0
    bench_up_avg = benchmark[up_mask].mean() if up_mask.any() else 1e-10
    bench_dn_avg = benchmark[down_mask].mean() if down_mask.any() else -1e-10
    up_capture = float(returns[up_mask].mean() / bench_up_avg) if abs(bench_up_avg) > 1e-10 else np.nan
    dn_capture = float(returns[down_mask].mean() / bench_dn_avg) if abs(bench_dn_avg) > 1e-10 else np.nan
    capture_ratio = float(up_capture / dn_capture) if (up_capture and dn_capture and abs(dn_capture) > 1e-6) else np.nan

    return {
        f"IR vs {label}": ir,
        f"Tracking Error vs {label}": tracking_error,
        f"Jensen Alpha vs {label} (ann)": capm["alpha"],
        f"Beta to {label}": capm["beta"],
        f"R-squared vs {label}": capm["r2"],
        f"Alpha t-stat vs {label}": capm["t_stat"],
        f"Alpha p-value vs {label}": capm["p_value"],
        f"Treynor Ratio vs {label}": treynor,
        f"Up Capture vs {label}": up_capture,
        f"Down Capture vs {label}": dn_capture,
        f"Capture Ratio vs {label}": capture_ratio,
    }


def compute_all_metrics(
    returns: pd.Series,
    btc_bench: pd.Series,
    spy_bench: pd.Series,
    label: str = "",
) -> dict:
    """Compute the full metric set for one strategy over one period."""
    if len(returns) < 4:
        return {}

    ann_vol = float(returns.std() * np.sqrt(52))
    cagr = _cagr(returns)
    rf_w = (1 + RF_ANNUAL) ** (1 / 52) - 1
    sharpe = float((cagr - RF_ANNUAL) / max(ann_vol, 1e-10))
    max_dd = _max_drawdown(returns)

    # Monthly returns for %-positive months
    eq = (1 + returns).cumprod()
    monthly = eq.resample("ME").last().pct_change().dropna()
    pct_pos_months = float((monthly > 0).mean()) if len(monthly) > 0 else np.nan

    # Best/worst month
    best_month = float(monthly.max()) if len(monthly) > 0 else np.nan
    worst_month = float(monthly.min()) if len(monthly) > 0 else np.nan

    # VaR / CVaR
    var_95 = float(np.percentile(returns, 5))
    var_99 = float(np.percentile(returns, 1))
    cvar_95 = float(returns[returns <= var_95].mean())
    cvar_99 = float(returns[returns <= var_99].mean())

    metrics = {
        "N Weeks": len(returns),
        "Total Return": float((1 + returns).prod() - 1),
        "CAGR": cagr,
        "Ann Vol": ann_vol,
        "Sharpe Ratio": sharpe,
        "Sortino Ratio": _sortino(returns),
        "Calmar Ratio": _calmar(returns),
        "Max Drawdown": max_dd,
        "Max DD Duration (wks)": _max_dd_duration(returns),
        "Time to Recovery (wks)": _time_to_recovery(returns),
        "% Positive Weeks": float((returns > 0).mean()),
        "% Positive Months": pct_pos_months,
        "Best Week": float(returns.max()),
        "Worst Week": float(returns.min()),
        "Best Month": best_month,
        "Worst Month": worst_month,
        "Skewness": float(returns.skew()),
        "Excess Kurtosis": float(returns.kurtosis()),
        "VaR 95% (weekly)": var_95,
        "VaR 99% (weekly)": var_99,
        "CVaR 95% (weekly)": cvar_95,
        "CVaR 99% (weekly)": cvar_99,
        "Omega Ratio": _omega(returns),
        "Tail Ratio": _tail_ratio(returns),
        "Ulcer Index": _ulcer_index(returns),
        "Pain Index": _pain_index(returns),
        "Gain-to-Pain Ratio": _gain_to_pain(returns),
    }

    # Active management vs BTC
    btc_aligned = btc_bench.reindex(returns.index).dropna()
    prism_for_btc = returns.reindex(btc_aligned.index).dropna()
    if len(prism_for_btc) >= 5:
        metrics.update(_active_metrics(prism_for_btc, btc_aligned, label="BTC"))

    # Active management vs SPY
    spy_aligned = spy_bench.reindex(returns.index).dropna()
    prism_for_spy = returns.reindex(spy_aligned.index).dropna()
    if len(prism_for_spy) >= 5:
        metrics.update(_active_metrics(prism_for_spy, spy_aligned, label="SPY"))

    return metrics


# ---------------------------------------------------------------------------
# 6. Drawdown episodes
# ---------------------------------------------------------------------------

def drawdown_episodes(returns: pd.Series, label: str) -> pd.DataFrame:
    """All drawdown episodes with start, trough, end, depth, duration."""
    eq = (1 + returns).cumprod()
    dd = eq / eq.cummax() - 1

    episodes = []
    in_dd = False
    start_i = 0

    for i, (d, e) in enumerate(zip(dd, eq)):
        if not in_dd and d < -0.001:
            in_dd = True
            start_i = i
        elif in_dd and d >= -0.001:
            seg = dd.iloc[start_i:i]
            trough_i = seg.idxmin()
            episodes.append({
                "Strategy": label,
                "Start": dd.index[start_i].date(),
                "Trough": trough_i.date(),
                "End": dd.index[i].date(),
                "Max Depth": seg.min(),
                "Duration (wks)": i - start_i,
                "Recovered": True,
            })
            in_dd = False

    if in_dd:
        seg = dd.iloc[start_i:]
        trough_i = seg.idxmin()
        episodes.append({
            "Strategy": label,
            "Start": dd.index[start_i].date(),
            "Trough": trough_i.date(),
            "End": dd.index[-1].date(),
            "Max Depth": seg.min(),
            "Duration (wks)": len(seg),
            "Recovered": False,
        })

    return pd.DataFrame(episodes)


print("[6] Computing drawdown episodes...")
dd_prism = drawdown_episodes(prism_returns, "PRISM")
dd_btc = drawdown_episodes(btc_returns, "BTC B&H")
dd_spy = drawdown_episodes(spy_returns, "SPY B&H")
all_dd = pd.concat([dd_prism, dd_btc, dd_spy], ignore_index=True)

# Concurrent drawdown: when BTC drops >10%, what does PRISM do?
btc_dd_series = (1 + btc_returns).cumprod()
btc_dd_series = btc_dd_series / btc_dd_series.cummax() - 1
btc_big_dd_weeks = btc_dd_series[btc_dd_series < -0.10].index
prism_during_btc_stress = prism_returns.reindex(btc_big_dd_weeks)

# ---------------------------------------------------------------------------
# 7. Period definitions and per-period metrics
# ---------------------------------------------------------------------------
print("[7] Computing per-period metrics...")

PERIODS = {
    "Full (Apr 2022-Apr 2026)": (None, None),
    "IS (Apr 2022-Jun 2025)": (None, IS_END),
    "Holdout (Jun 2025-Apr 2026)": (IS_END, None),
    "Paper Trading (Jan 2026-Apr 2026)": (PAPER_START, None),
    "2022": (pd.Timestamp("2022-01-01"), pd.Timestamp("2023-01-01")),
    "2023": (pd.Timestamp("2023-01-01"), pd.Timestamp("2024-01-01")),
    "2024": (pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01")),
    "2025": (pd.Timestamp("2025-01-01"), pd.Timestamp("2026-01-01")),
    "2026 YTD": (pd.Timestamp("2026-01-01"), None),
}

strategies = {
    "PRISM": prism_returns,
    "BTC B&H": btc_returns,
    "SPY B&H": spy_returns,
}


def _slice(r: pd.Series, start, end) -> pd.Series:
    s = r
    if start is not None:
        s = s[s.index >= start]
    if end is not None:
        s = s[s.index < end]
    return s


all_period_metrics = {}
for period_name, (start, end) in PERIODS.items():
    for strat_name, ret in strategies.items():
        r = _slice(ret, start, end)
        if strat_name == "PRISM":
            btc_b = _slice(btc_returns, start, end)
            spy_b = _slice(spy_returns, start, end)
            m = compute_all_metrics(r, btc_b, spy_b)
        else:
            m = compute_all_metrics(r, _slice(btc_returns, start, end), _slice(spy_returns, start, end))
        all_period_metrics[(period_name, strat_name)] = m

metrics_df = pd.DataFrame(all_period_metrics).T
metrics_df.index.names = ["Period", "Strategy"]

# ---------------------------------------------------------------------------
# 8. Rolling metrics
# ---------------------------------------------------------------------------
print("[8] Computing rolling metrics...")

WINDOWS = [26, 52]


def _rolling_sharpe(r: pd.Series, window: int) -> pd.Series:
    mu = r.rolling(window).mean()
    sd = r.rolling(window).std()
    return (mu / sd.replace(0, np.nan)) * np.sqrt(52)


def _rolling_capm(
    r: pd.Series, bench: pd.Series, window: int
) -> tuple[pd.Series, pd.Series]:
    """Return rolling (alpha_ann, beta) over the given window."""
    alphas, betas = [], []
    idx = r.index
    for i in range(len(r)):
        if i < window - 1:
            alphas.append(np.nan)
            betas.append(np.nan)
            continue
        ri = r.iloc[i - window + 1:i + 1].values
        bi = bench.iloc[i - window + 1:i + 1].values
        mask = np.isfinite(ri) & np.isfinite(bi)
        if mask.sum() < window // 2:
            alphas.append(np.nan)
            betas.append(np.nan)
            continue
        slope, intercept, *_ = stats.linregress(bi[mask], ri[mask])
        alphas.append(intercept * 52)
        betas.append(float(slope))
    return pd.Series(alphas, index=idx), pd.Series(betas, index=idx)


def _rolling_ir(r: pd.Series, bench: pd.Series, window: int) -> pd.Series:
    active = r - bench
    mu = active.rolling(window).mean()
    sd = active.rolling(window).std()
    return (mu / sd.replace(0, np.nan)) * np.sqrt(52)


rolling = {}
for w in WINDOWS:
    rolling[f"PRISM Sharpe {w}w"] = _rolling_sharpe(prism_returns, w)
    rolling[f"BTC Sharpe {w}w"] = _rolling_sharpe(btc_returns, w)
    rolling[f"SPY Sharpe {w}w"] = _rolling_sharpe(spy_returns, w)

alpha52_btc, beta52_btc = _rolling_capm(prism_returns, btc_returns, 52)
alpha52_spy, beta52_spy = _rolling_capm(prism_returns, spy_returns, 52)
alpha26_btc, beta26_btc = _rolling_capm(prism_returns, btc_returns, 26)
alpha26_spy, beta26_spy = _rolling_capm(prism_returns, spy_returns, 26)

rolling["Alpha 52w vs BTC (ann)"] = alpha52_btc
rolling["Beta 52w to BTC"] = beta52_btc
rolling["Alpha 52w vs SPY (ann)"] = alpha52_spy
rolling["Beta 52w to SPY"] = beta52_spy
rolling["Alpha 26w vs BTC (ann)"] = alpha26_btc
rolling["Beta 26w to BTC"] = beta26_btc

rolling["IR 52w vs BTC"] = _rolling_ir(prism_returns, btc_returns, 52)
rolling["IR 52w vs SPY"] = _rolling_ir(prism_returns, spy_returns, 52)
rolling["IR 26w vs BTC"] = _rolling_ir(prism_returns, btc_returns, 26)
rolling["IR 26w vs SPY"] = _rolling_ir(prism_returns, spy_returns, 26)

rolling_df = pd.DataFrame(rolling)

# ---------------------------------------------------------------------------
# 9. Monthly returns
# ---------------------------------------------------------------------------
print("[9] Building monthly returns...")


def _monthly_returns(r: pd.Series) -> pd.DataFrame:
    """Pivot table: rows=year, cols=month, values=return."""
    eq = (1 + r).cumprod()
    m = eq.resample("ME").last().pct_change().dropna()
    df = m.to_frame("ret")
    df["year"] = df.index.year
    df["month"] = df.index.month
    return df.pivot(index="year", columns="month", values="ret")


month_prism = _monthly_returns(prism_returns)
month_btc = _monthly_returns(btc_returns)
month_spy = _monthly_returns(spy_returns)

# ---------------------------------------------------------------------------
# 10. Charts
# ---------------------------------------------------------------------------
print("[10] Generating charts...")

month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _fmt_pct(x, _):
    return f"{x:.0%}"


# -- Chart 1: Equity curves + drawdown shading ----------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                                gridspec_kw={"height_ratios": [3, 1]})

ax1.plot(eq_prism.index, eq_prism.values, color=COLORS["PRISM"], lw=2, label="PRISM")
ax1.plot(eq_btc.index, eq_btc.values, color=COLORS["BTC B&H"], lw=1.5, ls="--", label="BTC B&H")
ax1.plot(eq_spy.index, eq_spy.values, color=COLORS["SPY B&H"], lw=1.5, ls=":", label="SPY B&H")

# Shade drawdown periods for PRISM
dd_p = eq_prism / eq_prism.cummax() - 1
in_dd_seg = False
seg_start = None
for dt, v in dd_p.items():
    if v < -0.01 and not in_dd_seg:
        in_dd_seg = True
        seg_start = dt
    elif v >= -0.01 and in_dd_seg:
        ax1.axvspan(seg_start, dt, alpha=0.08, color=COLORS["PRISM"])
        in_dd_seg = False

ax1.axvline(IS_END, color="gray", ls=":", lw=1, alpha=0.7)
ax1.axvline(PAPER_START, color="gray", ls="--", lw=1, alpha=0.7)
ax1.text(IS_END, ax1.get_ylim()[0] if ax1.get_ylim()[0] > 0 else 900,
         "IS End", fontsize=7, color="gray", va="bottom")
ax1.text(PAPER_START, ax1.get_ylim()[0] if ax1.get_ylim()[0] > 0 else 900,
         "Paper Start", fontsize=7, color="gray", va="bottom")
ax1.set_ylabel("Portfolio Value ($)")
ax1.set_title("PRISM vs BTC B&H vs SPY B&H -- $1,000 Starting NAV", fontsize=13, fontweight="bold")
ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
ax1.legend(loc="upper left", fontsize=10)

# Drawdown panel
for name, eq, color, ls in [
    ("PRISM", eq_prism, COLORS["PRISM"], "-"),
    ("BTC B&H", eq_btc, COLORS["BTC B&H"], "--"),
    ("SPY B&H", eq_spy, COLORS["SPY B&H"], ":"),
]:
    dd = (eq / eq.cummax() - 1) * 100
    ax2.plot(dd.index, dd.values, color=color, lw=1.5, ls=ls, label=name)

ax2.fill_between(dd_p.index, (dd_p * 100).values, 0, alpha=0.15, color=COLORS["PRISM"])
ax2.axhline(0, color="black", lw=0.5)
ax2.set_ylabel("Drawdown (%)")
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_pct))
ax2.set_xlabel("")
fig.autofmt_xdate()
plt.tight_layout()
plt.savefig(CHART_DIR / "01_equity_curve.png", dpi=150, bbox_inches="tight")
plt.close()
print("    Chart 1: equity curve saved")

# -- Chart 2: Rolling 52w alpha vs BTC with confidence bands --------------
fig, ax = plt.subplots(figsize=(14, 5))
alpha_series = rolling["Alpha 52w vs BTC (ann)"].dropna()

# Bootstrap 1-sigma band using 26w std of alpha
alpha_std = alpha_series.rolling(26).std()
ax.fill_between(alpha_series.index,
                (alpha_series - alpha_std).values,
                (alpha_series + alpha_std).values,
                alpha=0.2, color=COLORS["PRISM"], label="+/-1sigma band")
ax.plot(alpha_series.index, alpha_series.values, color=COLORS["PRISM"], lw=2,
        label="52w rolling alpha vs BTC")
ax.axhline(0, color="black", lw=1)
ax.axhline(alpha_series.mean(), color=COLORS["PRISM"], lw=1, ls="--", alpha=0.5,
           label=f"Mean alpha = {alpha_series.mean():.1%}")
ax.axvline(IS_END, color="gray", ls=":", lw=1, alpha=0.7)
ax.axvline(PAPER_START, color="gray", ls="--", lw=1, alpha=0.7)
ax.set_ylabel("Annualized Alpha vs BTC")
ax.set_title("Rolling 52-Week Jensen's Alpha vs BTC (CAPM, Rf=5%)", fontsize=12, fontweight="bold")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_pct))
ax.legend()
fig.autofmt_xdate()
plt.tight_layout()
plt.savefig(CHART_DIR / "02_rolling_alpha_btc.png", dpi=150, bbox_inches="tight")
plt.close()
print("    Chart 2: rolling alpha saved")

# -- Chart 3: Rolling beta to BTC and SPY (dual axis) ---------------------
fig, ax1b = plt.subplots(figsize=(14, 5))
ax2b = ax1b.twinx()

beta_btc = rolling["Beta 52w to BTC"].dropna()
beta_spy = rolling["Beta 52w to SPY"].dropna()

ax1b.plot(beta_btc.index, beta_btc.values, color=COLORS["BTC B&H"], lw=2,
          label="Beta to BTC (left)")
ax2b.plot(beta_spy.index, beta_spy.values, color=COLORS["SPY B&H"], lw=2, ls="--",
          label="Beta to SPY (right)")
ax1b.axhline(0, color="gray", lw=0.5)
ax2b.axhline(0, color="gray", lw=0.5, ls="--")
ax1b.set_ylabel("Beta to BTC", color=COLORS["BTC B&H"])
ax2b.set_ylabel("Beta to SPY", color=COLORS["SPY B&H"])
ax1b.set_title("Rolling 52-Week Market Beta (PRISM vs Benchmarks)", fontsize=12, fontweight="bold")
lines1, labels1 = ax1b.get_legend_handles_labels()
lines2, labels2 = ax2b.get_legend_handles_labels()
ax1b.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
fig.autofmt_xdate()
plt.tight_layout()
plt.savefig(CHART_DIR / "03_rolling_beta.png", dpi=150, bbox_inches="tight")
plt.close()
print("    Chart 3: rolling beta saved")

# -- Chart 4: Up/Down capture scatter -------------------------------------
fig, (ax_up, ax_dn) = plt.subplots(1, 2, figsize=(14, 6))

for ax_s, bench_ret, bench_label, color in [
    (ax_up, btc_returns, "BTC", COLORS["BTC B&H"]),
    (ax_dn, spy_returns, "SPY", COLORS["SPY B&H"]),
]:
    up_m = bench_ret > 0
    dn_m = bench_ret <= 0
    bx = bench_ret.values
    py = prism_returns.values
    ax_s.scatter(bx[up_m], py[up_m], alpha=0.4, s=12, color="steelblue", label="Bench up weeks")
    ax_s.scatter(bx[dn_m], py[dn_m], alpha=0.4, s=12, color="tomato", label="Bench down weeks")

    # Regression line
    slope, intercept, *_ = stats.linregress(bx, py)
    xr = np.linspace(bx.min(), bx.max(), 100)
    ax_s.plot(xr, intercept + slope * xr, color=color, lw=2, label=f"beta={slope:.2f}")
    ax_s.axhline(0, color="black", lw=0.5)
    ax_s.axvline(0, color="black", lw=0.5)
    ax_s.set_xlabel(f"{bench_label} Weekly Return")
    ax_s.set_ylabel("PRISM Weekly Return")
    ax_s.set_title(f"PRISM vs {bench_label} -- Weekly Scatter")
    ax_s.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_pct))
    ax_s.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_pct))
    ax_s.legend(fontsize=8)

fig.suptitle("Up/Down Capture -- PRISM vs Benchmarks", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(CHART_DIR / "04_capture_scatter.png", dpi=150, bbox_inches="tight")
plt.close()
print("    Chart 4: capture scatter saved")

# -- Chart 5: Monthly return heatmap --------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
hmap_data = [
    (month_prism, "PRISM"),
    (month_btc, "BTC B&H"),
    (month_spy, "SPY B&H"),
]
for ax_h, (mdf, title) in zip(axes, hmap_data):
    cols = [c for c in range(1, 13) if c in mdf.columns]
    mdf_plot = mdf[cols].copy() * 100
    vmax = min(mdf_plot.abs().max().max(), 40)
    sns.heatmap(
        mdf_plot, ax=ax_h, center=0, cmap="RdYlGn",
        vmin=-vmax, vmax=vmax,
        annot=True, fmt=".1f", annot_kws={"size": 7},
        linewidths=0.3, linecolor="lightgray",
        xticklabels=[month_names[c - 1] for c in cols],
        cbar_kws={"format": "%.0f%%"},
    )
    ax_h.set_title(title, fontsize=11, fontweight="bold")
    ax_h.set_xlabel("")
    ax_h.set_ylabel("Year")

fig.suptitle("Monthly Returns (%) -- PRISM vs BTC B&H vs SPY B&H", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(CHART_DIR / "05_monthly_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("    Chart 5: monthly heatmap saved")

# -- Chart 6: Risk-return scatter by year ---------------------------------
fig, ax6 = plt.subplots(figsize=(10, 7))
year_colors = {"2022": "red", "2023": "green", "2024": "royalblue",
               "2025": "purple", "2026 YTD": "orange"}
markers = {"PRISM": "o", "BTC B&H": "s", "SPY B&H": "^"}
sizes = {"PRISM": 120, "BTC B&H": 90, "SPY B&H": 90}

for year_name in ["2022", "2023", "2024", "2025", "2026 YTD"]:
    start_y, end_y = PERIODS[year_name]
    y_color = year_colors.get(year_name, "gray")
    for strat_name, ret in strategies.items():
        r = _slice(ret, start_y, end_y)
        if len(r) < 4:
            continue
        vol = r.std() * np.sqrt(52)
        sr = _cagr(r)
        ax6.scatter(vol, sr, s=sizes[strat_name],
                    color=y_color, marker=markers[strat_name],
                    alpha=0.8, edgecolors="white", linewidths=0.5,
                    label=f"{strat_name} {year_name}")
        ax6.annotate(f"{strat_name[:5]}\n{year_name}",
                     xy=(vol, sr), fontsize=6, ha="center", va="bottom",
                     xytext=(0, 4), textcoords="offset points")

ax6.axhline(0, color="black", lw=0.5)
ax6.set_xlabel("Annualized Volatility")
ax6.set_ylabel("CAGR")
ax6.set_title("Annual Risk-Return by Strategy and Year", fontsize=12, fontweight="bold")
ax6.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_pct))
ax6.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_pct))
plt.tight_layout()
plt.savefig(CHART_DIR / "06_risk_return_scatter.png", dpi=150, bbox_inches="tight")
plt.close()
print("    Chart 6: risk-return scatter saved")

# -- Chart 7: Underwater / drawdown comparison ----------------------------
fig, ax7 = plt.subplots(figsize=(14, 5))
for name, eq, color, ls in [
    ("PRISM", eq_prism, COLORS["PRISM"], "-"),
    ("BTC B&H", eq_btc, COLORS["BTC B&H"], "--"),
    ("SPY B&H", eq_spy, COLORS["SPY B&H"], ":"),
]:
    dd = (eq / eq.cummax() - 1) * 100
    ax7.plot(dd.index, dd.values, color=color, lw=1.8, ls=ls, label=name)
    ax7.fill_between(dd.index, dd.values, 0, alpha=0.08, color=color)

ax7.axhline(0, color="black", lw=0.5)
ax7.axvline(IS_END, color="gray", ls=":", lw=1, alpha=0.7)
ax7.axvline(PAPER_START, color="gray", ls="--", lw=1, alpha=0.7)
ax7.set_ylabel("Drawdown from Peak (%)")
ax7.set_title("Underwater Chart -- All Strategies", fontsize=12, fontweight="bold")
ax7.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_pct))
ax7.legend()
fig.autofmt_xdate()
plt.tight_layout()
plt.savefig(CHART_DIR / "07_drawdown_underwater.png", dpi=150, bbox_inches="tight")
plt.close()
print("    Chart 7: drawdown underwater saved")

# -- Chart 8: Rolling Information Ratio -----------------------------------
fig, ax8 = plt.subplots(figsize=(14, 5))
ir52_btc = rolling["IR 52w vs BTC"].dropna()
ir52_spy = rolling["IR 52w vs SPY"].dropna()
ir26_btc = rolling["IR 26w vs BTC"].dropna()

ax8.plot(ir52_btc.index, ir52_btc.values, color=COLORS["BTC B&H"], lw=2,
         label="52w IR vs BTC")
ax8.plot(ir52_spy.index, ir52_spy.values, color=COLORS["SPY B&H"], lw=2, ls="--",
         label="52w IR vs SPY")
ax8.plot(ir26_btc.index, ir26_btc.values, color=COLORS["BTC B&H"], lw=1.2, ls=":",
         alpha=0.6, label="26w IR vs BTC")
ax8.axhline(0, color="black", lw=1)
ax8.axhline(0.5, color="green", lw=0.8, ls="--", alpha=0.5, label="IR=0.5 threshold")
ax8.axhline(-0.5, color="red", lw=0.8, ls="--", alpha=0.5)
ax8.set_ylabel("Information Ratio (annualized)")
ax8.set_title("Rolling Information Ratio -- PRISM vs Benchmarks", fontsize=12, fontweight="bold")
ax8.legend(fontsize=9)
fig.autofmt_xdate()
plt.tight_layout()
plt.savefig(CHART_DIR / "08_rolling_ir.png", dpi=150, bbox_inches="tight")
plt.close()
print("    Chart 8: rolling IR saved")

# -- Chart 9: Return distribution comparison -------------------------------
fig, ax9 = plt.subplots(figsize=(12, 5))
for name, r, color, ls in [
    ("PRISM", prism_returns, COLORS["PRISM"], "-"),
    ("BTC B&H", btc_returns, COLORS["BTC B&H"], "--"),
    ("SPY B&H", spy_returns, COLORS["SPY B&H"], ":"),
]:
    r_pct = r * 100
    ax9.hist(r_pct, bins=60, alpha=0.3, color=color, density=True, label=f"_{name}")
    kde_x = np.linspace(r_pct.quantile(0.001), r_pct.quantile(0.999), 400)
    kde = stats.gaussian_kde(r_pct.dropna())
    ax9.plot(kde_x, kde(kde_x), color=color, lw=2, ls=ls, label=name)
    ax9.axvline(r_pct.mean(), color=color, lw=1.2, alpha=0.7, ls="--")

ax9.set_xlabel("Weekly Return (%)")
ax9.set_ylabel("Density")
ax9.set_title("Weekly Return Distribution -- All Strategies", fontsize=12, fontweight="bold")
ax9.legend(fontsize=9)
plt.tight_layout()
plt.savefig(CHART_DIR / "09_return_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print("    Chart 9: distribution saved")

# -- Chart 10: Cumulative alpha vs BTC and SPY ----------------------------
fig, ax10 = plt.subplots(figsize=(14, 5))
cum_alpha_btc = (prism_returns - btc_returns).cumsum() * 100
cum_alpha_spy = (prism_returns - spy_returns).cumsum() * 100

ax10.plot(cum_alpha_btc.index, cum_alpha_btc.values, color=COLORS["BTC B&H"], lw=2,
          label="Cumulative excess return vs BTC")
ax10.plot(cum_alpha_spy.index, cum_alpha_spy.values, color=COLORS["SPY B&H"], lw=2, ls="--",
          label="Cumulative excess return vs SPY")
ax10.fill_between(cum_alpha_btc.index, cum_alpha_btc.values, 0,
                  alpha=0.12, color=COLORS["BTC B&H"])
ax10.axhline(0, color="black", lw=0.8)
ax10.axvline(IS_END, color="gray", ls=":", lw=1, alpha=0.7)
ax10.axvline(PAPER_START, color="gray", ls="--", lw=1, alpha=0.7)
ax10.set_ylabel("Cumulative Excess Return (percentage points)")
ax10.set_title("Cumulative Alpha -- PRISM vs BTC B&H and SPY B&H", fontsize=12, fontweight="bold")
ax10.legend()
fig.autofmt_xdate()
plt.tight_layout()
plt.savefig(CHART_DIR / "10_cumulative_alpha.png", dpi=150, bbox_inches="tight")
plt.close()
print("    Chart 10: cumulative alpha saved")

# ---------------------------------------------------------------------------
# 11. Save CSV outputs
# ---------------------------------------------------------------------------
print("[11] Saving outputs...")

metrics_df.to_csv(OUT_DIR / "metrics_summary.csv")
all_dd.to_csv(OUT_DIR / "drawdowns.csv", index=False)
rolling_df.to_csv(OUT_DIR / "rolling_metrics.csv")

# -- Full text report ------------------------------------------------------
lines = []
lines.append("=" * 80)
lines.append("PRISM ACTIVE PORTFOLIO MANAGEMENT REPORT")
lines.append(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}")
lines.append("=" * 80)
lines.append("")

# Period summary for each strategy
for period_name in PERIODS:
    lines.append(f"\n{'-' * 70}")
    lines.append(f"PERIOD: {period_name}")
    lines.append(f"{'-' * 70}")
    for strat_name in ["PRISM", "BTC B&H", "SPY B&H"]:
        m = all_period_metrics.get((period_name, strat_name), {})
        if not m or m.get("N Weeks", 0) < 2:
            continue
        lines.append(f"\n  {strat_name}  (n={m.get('N Weeks', '?')} weeks)")
        lines.append(f"    Total Return:   {m.get('Total Return', np.nan):+.1%}")
        lines.append(f"    CAGR:           {m.get('CAGR', np.nan):+.1%}")
        lines.append(f"    Ann Vol:        {m.get('Ann Vol', np.nan):.1%}")
        lines.append(f"    Sharpe:         {m.get('Sharpe Ratio', np.nan):.3f}")
        lines.append(f"    Sortino:        {m.get('Sortino Ratio', np.nan):.3f}")
        lines.append(f"    Calmar:         {m.get('Calmar Ratio', np.nan):.3f}")
        lines.append(f"    Max DD:         {m.get('Max Drawdown', np.nan):.1%}")
        lines.append(f"    Max DD Dur:     {m.get('Max DD Duration (wks)', '?')} weeks")
        lines.append(f"    % Pos Weeks:    {m.get('% Positive Weeks', np.nan):.1%}")
        lines.append(f"    % Pos Months:   {m.get('% Positive Months', np.nan):.1%}")
        lines.append(f"    Best Week:      {m.get('Best Week', np.nan):+.2%}")
        lines.append(f"    Worst Week:     {m.get('Worst Week', np.nan):+.2%}")
        lines.append(f"    Skew / Kurt:    {m.get('Skewness', np.nan):.2f} / {m.get('Excess Kurtosis', np.nan):.2f}")
        lines.append(f"    VaR 95%:        {m.get('VaR 95% (weekly)', np.nan):.2%}")
        lines.append(f"    CVaR 95%:       {m.get('CVaR 95% (weekly)', np.nan):.2%}")
        lines.append(f"    Omega Ratio:    {m.get('Omega Ratio', np.nan):.2f}")
        lines.append(f"    Tail Ratio:     {m.get('Tail Ratio', np.nan):.2f}")
        lines.append(f"    Ulcer Index:    {m.get('Ulcer Index', np.nan):.4f}")
        lines.append(f"    Gain/Pain:      {m.get('Gain-to-Pain Ratio', np.nan):.2f}")
        if strat_name == "PRISM":
            lines.append("")
            lines.append("  -- Active Management vs BTC --")
            lines.append(f"    Beta to BTC:         {m.get('Beta to BTC', np.nan):.4f}")
            lines.append(f"    Alpha vs BTC (ann):  {m.get('Jensen Alpha vs BTC (ann)', np.nan):+.2%}")
            lines.append(f"    Alpha t-stat:        {m.get('Alpha t-stat vs BTC', np.nan):.2f}")
            lines.append(f"    Alpha p-value:       {m.get('Alpha p-value vs BTC', np.nan):.4f}")
            lines.append(f"    R2 vs BTC:           {m.get('R-squared vs BTC', np.nan):.4f}")
            lines.append(f"    Tracking Error:      {m.get('Tracking Error vs BTC', np.nan):.2%}")
            lines.append(f"    Info Ratio vs BTC:   {m.get('IR vs BTC', np.nan):.3f}")
            lines.append(f"    Treynor vs BTC:      {m.get('Treynor Ratio vs BTC', np.nan):.3f}")
            lines.append(f"    Up Capture vs BTC:   {m.get('Up Capture vs BTC', np.nan):.2f}x")
            lines.append(f"    Dn Capture vs BTC:   {m.get('Down Capture vs BTC', np.nan):.2f}x")
            lines.append(f"    Capture Ratio:       {m.get('Capture Ratio vs BTC', np.nan):.2f}")
            lines.append("")
            lines.append("  -- Active Management vs SPY --")
            lines.append(f"    Beta to SPY:         {m.get('Beta to SPY', np.nan):.4f}")
            lines.append(f"    Alpha vs SPY (ann):  {m.get('Jensen Alpha vs SPY (ann)', np.nan):+.2%}")
            lines.append(f"    Alpha t-stat:        {m.get('Alpha t-stat vs SPY', np.nan):.2f}")
            lines.append(f"    Alpha p-value:       {m.get('Alpha p-value vs SPY', np.nan):.4f}")
            lines.append(f"    R2 vs SPY:           {m.get('R-squared vs SPY', np.nan):.4f}")
            lines.append(f"    Tracking Error:      {m.get('Tracking Error vs SPY', np.nan):.2%}")
            lines.append(f"    Info Ratio vs SPY:   {m.get('IR vs SPY', np.nan):.3f}")
            lines.append(f"    Treynor vs SPY:      {m.get('Treynor Ratio vs SPY', np.nan):.3f}")
            lines.append(f"    Up Capture vs SPY:   {m.get('Up Capture vs SPY', np.nan):.2f}x")
            lines.append(f"    Dn Capture vs SPY:   {m.get('Down Capture vs SPY', np.nan):.2f}x")
            lines.append(f"    Capture Ratio:       {m.get('Capture Ratio vs SPY', np.nan):.2f}")

# Concurrent drawdown analysis
lines.append(f"\n{'-' * 70}")
lines.append("CONCURRENT DRAWDOWN ANALYSIS: PRISM during BTC >10% drawdowns")
lines.append(f"{'-' * 70}")
lines.append(f"  Weeks where BTC is in drawdown > 10%: {len(btc_big_dd_weeks)}")
if len(prism_during_btc_stress) > 0:
    lines.append(f"  PRISM mean return during these weeks:   {prism_during_btc_stress.mean():+.2%}")
    lines.append(f"  PRISM % positive during these weeks:    {(prism_during_btc_stress > 0).mean():.1%}")
    lines.append(f"  PRISM worst week during BTC stress:     {prism_during_btc_stress.min():+.2%}")
    lines.append(f"  BTC mean return same weeks:             {btc_returns.reindex(btc_big_dd_weeks).mean():+.2%}")
    lines.append(f"  BTC/PRISM mean ratio (stress):          "
                 f"{prism_during_btc_stress.mean() / max(abs(btc_returns.reindex(btc_big_dd_weeks).mean()), 1e-10):.2f}")

# Top drawdown episodes
lines.append(f"\n{'-' * 70}")
lines.append("TOP DRAWDOWN EPISODES")
lines.append(f"{'-' * 70}")
for strat in ["PRISM", "BTC B&H", "SPY B&H"]:
    dd_sub = all_dd[all_dd["Strategy"] == strat].sort_values("Max Depth")
    lines.append(f"\n  {strat} -- Top 5 Drawdowns:")
    lines.append(f"  {'Start':<12} {'Trough':<12} {'End':<12} {'Depth':>8} {'Dur(wks)':>10} {'Rec':>5}")
    for _, row in dd_sub.head(5).iterrows():
        lines.append(
            f"  {str(row['Start']):<12} {str(row['Trough']):<12} "
            f"{str(row['End']):<12} {row['Max Depth']:>8.1%} "
            f"{row['Duration (wks)']:>10} {str(row['Recovered']):>5}"
        )

# Benchmark notes
lines.append(f"\n{'-' * 70}")
lines.append("NOTES ON ACTIVE SHARE")
lines.append(f"{'-' * 70}")
full_m = all_period_metrics.get(("Full (Apr 2022-Apr 2026)", "PRISM"), {})
r2_btc = full_m.get("R-squared vs BTC", np.nan)
r2_spy = full_m.get("R-squared vs SPY", np.nan)
lines.append(f"  PRISM R2 vs BTC: {r2_btc:.4f} -> Active Share proxy: {1 - r2_btc:.1%}")
lines.append(f"  PRISM R2 vs SPY: {r2_spy:.4f} -> Active Share proxy: {1 - r2_spy:.1%}")
lines.append("  (Active Share = 1 - R2 is an approximation for a long-short portfolio)")
lines.append("  A Beta ~ 0 to both benchmarks implies near-total active independence.")

lines.append(f"\n{'-' * 70}")
lines.append("OUTPUT FILES")
lines.append(f"{'-' * 70}")
lines.append(f"  metrics_summary.csv    -- All metrics for all periods and strategies")
lines.append(f"  drawdowns.csv          -- All drawdown episodes with depth/duration")
lines.append(f"  rolling_metrics.csv    -- Rolling Sharpe, alpha, beta, IR time series")
lines.append(f"  charts/01_equity_curve.png")
lines.append(f"  charts/02_rolling_alpha_btc.png")
lines.append(f"  charts/03_rolling_beta.png")
lines.append(f"  charts/04_capture_scatter.png")
lines.append(f"  charts/05_monthly_heatmap.png")
lines.append(f"  charts/06_risk_return_scatter.png")
lines.append(f"  charts/07_drawdown_underwater.png")
lines.append(f"  charts/08_rolling_ir.png")
lines.append(f"  charts/09_return_distribution.png")
lines.append(f"  charts/10_cumulative_alpha.png")
lines.append("=" * 80)

report_text = "\n".join(lines)
(OUT_DIR / "full_report.txt").write_text(report_text, encoding="utf-8")
print(report_text)

print(f"\ndone All outputs saved to: {OUT_DIR}")
print(f"  10 charts -> {CHART_DIR}")
print(f"  metrics_summary.csv, drawdowns.csv, rolling_metrics.csv, full_report.txt")
