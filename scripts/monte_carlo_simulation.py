"""Monte Carlo simulation for the PRISM weekly strategy returns.

Generates 5000+ bootstrap equity-curve paths to assess performance robustness:
  - IID bootstrap  (draw with replacement)  -> equity-curve fan chart
  - Stationary block bootstrap (Politis-Romano) -> confidence intervals on metrics

Outputs saved to analysis/monte_carlo/ (relative to project root):
  fig1_fan_chart.png               — Percentile fan chart of equity curves
  fig2_metric_distributions.png    — Sharpe, CAGR, MaxDD, Calmar, Sortino histograms
  fig3_drawdown_probability.png    — P(MaxDD > threshold) vs threshold
  fig4_return_probability.png      — P(CAGR > target) vs horizon
  summary_statistics.json          — Percentile tables for all metrics (block bootstrap)
  weekly_returns.csv               — The observed return series (enables fast re-runs)
  block_bootstrap_metrics.csv      — Raw per-path block bootstrap results
  iid_bootstrap_metrics.csv        — Raw per-path IID bootstrap results

Usage:
    uv run python scripts/monte_carlo_simulation.py
    uv run python scripts/monte_carlo_simulation.py --returns-file analysis/monte_carlo/weekly_returns.csv
    uv run python scripts/monte_carlo_simulation.py --n-sims 10000 --block-length 8

*** ALL RESULTS ARE IN-SAMPLE. Bootstrapped from the IS backtest return series. ***
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive — saves files without display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path setup — handles both main-project and git-worktree layouts
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
PROJ_ROOT = SCRIPT_DIR.parent

sys.path.insert(0, str(PROJ_ROOT))

# Resolve DB path: worktree has no data/ dir, so walk up to main project
_db = PROJ_ROOT / "data" / "prism.db"
if not _db.exists():
    _db = PROJ_ROOT.parent.parent.parent / "data" / "prism.db"
if not _db.exists():
    raise FileNotFoundError(
        f"Cannot locate prism.db. Tried {PROJ_ROOT / 'data' / 'prism.db'} and "
        f"{PROJ_ROOT.parent.parent.parent / 'data' / 'prism.db'}. "
        "Use --returns-file to skip the pipeline entirely."
    )
RESOLVED_DB = _db

DEFAULT_SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
START_DATE = "2022-01-01"
END_DATE = "2026-01-01"
PERIODS_PER_YEAR = 52.0

# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def _ann_sharpe(r: np.ndarray) -> float:
    """Annualized Sharpe from a return array."""
    if len(r) < 2:
        return 0.0
    std = r.std(ddof=1)
    return 0.0 if std < 1e-10 else float(r.mean() / std * np.sqrt(PERIODS_PER_YEAR))


def compute_metrics(returns: np.ndarray) -> dict:
    """Compute Sharpe, CAGR, MaxDD, Calmar, Sortino from a return array."""
    n = len(returns)
    years = n / PERIODS_PER_YEAR

    cum = float(np.prod(1.0 + returns))
    cagr = (max(cum, 1e-10) ** (1.0 / max(years, 1e-6))) - 1.0
    sharpe = _ann_sharpe(returns)

    neg = returns[returns < 0]
    down_std = float(np.sqrt(np.mean(neg ** 2))) if len(neg) > 0 else 1e-10
    down_std = max(down_std, 1e-10)
    sortino = float(returns.mean() / down_std * np.sqrt(PERIODS_PER_YEAR))

    equity = np.cumprod(1.0 + returns)
    hwm = np.maximum.accumulate(equity)
    max_dd = float((equity / hwm - 1.0).min())

    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-6 else 0.0

    return dict(sharpe=sharpe, cagr=cagr, max_drawdown=max_dd, calmar=calmar, sortino=sortino)


def compute_metrics_vectorized(paths: np.ndarray) -> pd.DataFrame:
    """Compute metrics for all bootstrap paths at once. paths shape: (n_sims, n_weeks)."""
    n_sims, n = paths.shape
    years = n / PERIODS_PER_YEAR

    equity = np.cumprod(1.0 + paths, axis=1)           # (n_sims, n)
    final_eq = equity[:, -1]                             # (n_sims,)

    # CAGR
    cagr = np.maximum(final_eq, 1e-10) ** (1.0 / max(years, 1e-6)) - 1.0

    # Sharpe
    means = paths.mean(axis=1)
    stds = paths.std(axis=1, ddof=1)
    stds = np.where(stds < 1e-10, 1e-10, stds)
    sharpe = means / stds * np.sqrt(PERIODS_PER_YEAR)

    # Sortino: downside std per path
    neg_paths = np.where(paths < 0, paths, 0.0)
    down_var = np.mean(neg_paths ** 2, axis=1)
    down_std = np.sqrt(np.where(down_var < 1e-20, 1e-20, down_var))
    sortino = means / down_std * np.sqrt(PERIODS_PER_YEAR)

    # Max drawdown
    hwm = np.maximum.accumulate(equity, axis=1)
    dd = equity / hwm - 1.0
    max_dd = dd.min(axis=1)

    # Calmar
    abs_dd = np.abs(max_dd)
    calmar = np.where(abs_dd > 1e-6, cagr / abs_dd, 0.0)

    return pd.DataFrame({
        "sharpe": sharpe,
        "cagr": cagr,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "sortino": sortino,
    })


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------

def run_pipeline() -> pd.Series:
    """Run the full PRISM signal -> regime -> portfolio pipeline."""
    from src.data.store import DataStore
    from src.data.features import FeatureStore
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

    symbols = DEFAULT_SYMBOLS
    print("    Opening data store...")
    store = DataStore(RESOLVED_DB)
    fs = FeatureStore(store, symbols, START_DATE, END_DATE)

    print("    Computing 4 signal books...")
    book_scores = {
        "tfl": TFLBook().compute(fs),
        "tfs": TFSBook().compute(fs),
        "ctl": CTLBook().compute(fs),
        "cts": CTSBook().compute(fs),
    }

    print("    Computing regime states (rule-based + HMM, 5 restarts)...")
    rule_states = RuleBasedClassifier().compute(fs)
    hmm_features = build_hmm_features(fs)
    _, hmm_post = RegimeHMM(n_restarts=5).fit_predict(hmm_features)
    regime_weights = RegimeBlender().blend(rule_states, hmm_post.reindex(rule_states.index))

    print("    Computing net forecast + CUSUM gating + conviction...")
    btc_rets = fs.log_returns("BTC", horizon=1).dropna()
    cusum_events = symmetric_cusum_filter(btc_rets, threshold=0.05)
    net_forecast = compute_net_forecast(book_scores, regime_weights, cusum_events=cusum_events)
    conviction = compute_conviction(net_forecast, regime_weights, fs)

    print("    Running weekly rebalance loop...")
    dates = net_forecast.index[100:]
    rebal_dates = dates[::7]
    returns_panel = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
    funding_panel = pd.DataFrame({
        sym: fs.funding_rate(sym) * 3 * 365  # 8h -> annualised
        for sym in symbols
    })

    prev_weights: pd.Series | None = None
    weekly_rets = []

    for i, dt in enumerate(rebal_dates[:-1]):
        next_dt = rebal_dates[i + 1]
        forecasts_t = net_forecast.loc[dt]
        conviction_t = conviction.loc[dt]
        vol_t = pd.Series({
            sym: fs.parkinson_vol(sym, 21).reindex([dt]).iloc[0]
            if dt in fs.parkinson_vol(sym, 21).index else 0.5
            for sym in symbols
        })
        exposure = regime_weights.loc[dt, "exposure_scalar"] if dt in regime_weights.index else 0.7

        dt_idx = returns_panel.index.searchsorted(dt)
        if dt_idx >= 30:
            tail = returns_panel.iloc[dt_idx - 30:dt_idx].dropna(axis=1, how="all").dropna()
            if tail.shape[1] >= 2:
                cm = tail.corr().values.copy()
                np.fill_diagonal(cm, 0)
                nn = cm.shape[0]
                avg_corr = cm.sum() / (nn * (nn - 1)) if nn > 1 else 0.5
            else:
                avg_corr = 0.5
        else:
            avg_corr = 0.5

        weights = compute_target_weights(
            forecasts_t, conviction_t, vol_t, nav=20000,
            exposure_scalar=exposure, avg_correlation=avg_corr,
        )
        weights = apply_granularity_filter(weights, 20000)

        period_mask = (returns_panel.index > dt) & (returns_panel.index <= next_dt)
        period_rets = returns_panel.loc[period_mask]
        if period_rets.empty:
            weekly_rets.append(0.0)
            continue

        period_total = period_rets.sum()
        port_ret = sum(weights.get(sym, 0) * period_total.get(sym, 0) for sym in symbols)
        txn_cost = compute_tiered_cost(weights, prev_weights, DEFAULT_COST_BPS)
        fund_idx = funding_panel.index.searchsorted(dt, side="right") - 1
        fund_rates = (
            funding_panel.iloc[fund_idx] if fund_idx >= 0
            else pd.Series(0.0, index=symbols)
        )
        funding_pnl = compute_funding_carry(weights, fund_rates)
        weekly_rets.append(port_ret - txn_cost + funding_pnl)
        prev_weights = weights.copy()

    store.close()
    return pd.Series(weekly_rets, index=rebal_dates[:-1], name="portfolio_return")


def load_or_run(returns_file: str | None) -> pd.Series:
    if returns_file:
        path = Path(returns_file)
        print(f"    Loading returns from {path}")
        return pd.read_csv(path, index_col=0, parse_dates=True).squeeze()
    print("    Running full pipeline (several minutes)...")
    t0 = time.time()
    rets = run_pipeline()
    print(f"    Pipeline done in {time.time() - t0:.0f}s  ({len(rets)} weekly observations)")
    return rets


# ---------------------------------------------------------------------------
# Bootstrap engines
# ---------------------------------------------------------------------------

def run_iid_bootstrap(returns: np.ndarray, n_sims: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """IID bootstrap: draw with replacement. Returns (paths, equity_curves)."""
    rng = np.random.default_rng(seed)
    n = len(returns)
    paths = rng.choice(returns, size=(n_sims, n), replace=True)
    equity = np.cumprod(1.0 + paths, axis=1)
    return paths, equity


def run_block_bootstrap(
    returns: np.ndarray, n_sims: int, block_length: int, seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Stationary block bootstrap. Returns (metrics_df, equity_curves)."""
    from arch.bootstrap import StationaryBootstrap
    bs = StationaryBootstrap(block_length, returns, seed=seed)
    rows: list[dict] = []
    equity_curves: list[np.ndarray] = []

    for pos_data, _ in bs.bootstrap(n_sims):
        sample = pos_data[0].ravel()
        rows.append(compute_metrics(sample))
        equity_curves.append(np.cumprod(1.0 + sample))

    return pd.DataFrame(rows), np.array(equity_curves)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

WIDE = (14, 7)
GRID = (16, 10)

C_IID    = "#1976D2"   # blue
C_BLOCK  = "#388E3C"   # green
C_OBS    = "#E64A19"   # deep orange
C_P5_95  = "#90CAF9"   # light blue fill
C_P25_75 = "#42A5F5"   # mid blue fill
C_MED    = "#0D47A1"   # dark blue line


def _watermark(ax: plt.Axes) -> None:
    ax.text(0.5, 0.5, "IN-SAMPLE", transform=ax.transAxes,
            fontsize=36, color="red", alpha=0.09,
            ha="center", va="center", rotation=25, fontweight="bold")


def plot_fan_chart(
    observed_returns: np.ndarray,
    iid_equity: np.ndarray,
    block_equity: np.ndarray,
    dates: pd.Index,
    output_dir: Path,
) -> Path:
    n = iid_equity.shape[1]
    x = np.arange(n)

    iid_p5,  iid_p25,  iid_p50,  iid_p75,  iid_p95  = np.percentile(iid_equity,   [5, 25, 50, 75, 95], axis=0)
    blk_p5,  blk_p25,  blk_p50,  blk_p75,  blk_p95  = np.percentile(block_equity, [5, 25, 50, 75, 95], axis=0)
    obs_eq = np.cumprod(1.0 + observed_returns)
    obs_sharpe = _ann_sharpe(observed_returns)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7), sharey=True)

    for ax, title_suffix, p5, p25, p50, p75, p95 in [
        (axes[0], f"IID Bootstrap  ({iid_equity.shape[0]:,} paths)",
         iid_p5, iid_p25, iid_p50, iid_p75, iid_p95),
        (axes[1], f"Stationary Block Bootstrap  (block={block_equity.shape[0]:,} paths)",
         blk_p5, blk_p25, blk_p50, blk_p75, blk_p95),
    ]:
        ax.fill_between(x, p5,  p95,  alpha=0.18, color=C_P5_95,  label="5th–95th pct")
        ax.fill_between(x, p25, p75,  alpha=0.35, color=C_P25_75, label="25th–75th pct")
        ax.plot(x, p50, color=C_MED, linewidth=1.6, linestyle="--", label="Median path")
        ax.plot(x, obs_eq, color=C_OBS, linewidth=2.0, zorder=5,
                label=f"Observed  (Sharpe {obs_sharpe:.2f})")
        ax.axhline(y=1.0, color="gray", linewidth=0.8, linestyle=":")
        ax.set_xlabel("Week")
        ax.set_ylabel("Equity (starting = 1.0)")
        ax.set_title(title_suffix, fontsize=10)
        ax.legend(loc="upper left", fontsize=8)

        if len(dates) == n:
            step = max(1, n // 7)
            ax.set_xticks(x[::step])
            ax.set_xticklabels([str(d)[:10] for d in dates[::step]],
                               rotation=30, ha="right", fontsize=7)
        _watermark(ax)

    fig.suptitle(
        "PRISM Monte Carlo — Equity Curve Fan Charts\n"
        "IN-SAMPLE: bootstrapped from the IS backtest return series",
        fontsize=12,
    )
    fig.tight_layout()
    path = output_dir / "fig1_fan_chart.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved {path.name}")
    return path


def plot_metric_distributions(
    obs: dict,
    iid_df: pd.DataFrame,
    block_df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    metrics = [
        ("sharpe",       "Annualized Sharpe",  None),
        ("cagr",         "CAGR (%)",           100.0),
        ("max_drawdown", "Max Drawdown (%)",    100.0),
        ("calmar",       "Calmar Ratio",        None),
        ("sortino",      "Sortino Ratio",       None),
    ]
    pct_labels = [5, 25, 50, 75, 95]

    fig, axes = plt.subplots(2, 3, figsize=GRID)

    for idx, (key, label, scale) in enumerate(metrics):
        ax = axes.flatten()[idx]
        s = scale or 1.0
        iid_v  = iid_df[key].values  * s
        blk_v  = block_df[key].values * s
        obs_v  = obs[key] * s

        ax.hist(iid_v,  bins=80, alpha=0.50, color=C_IID,   density=True, label="IID bootstrap")
        ax.hist(blk_v,  bins=80, alpha=0.50, color=C_BLOCK, density=True, label="Block bootstrap")
        ax.axvline(obs_v,             color=C_OBS,   linewidth=2.0, linestyle="-",
                   label=f"Observed: {obs_v:.2f}")
        ax.axvline(np.median(iid_v),  color=C_IID,   linewidth=1.2, linestyle="--", alpha=0.8,
                   label=f"IID median: {np.median(iid_v):.2f}")
        ax.axvline(np.median(blk_v),  color=C_BLOCK, linewidth=1.2, linestyle="--", alpha=0.8,
                   label=f"Block median: {np.median(blk_v):.2f}")
        ax.set_xlabel(label)
        ax.set_ylabel("Density")
        ax.set_title(label, fontsize=10)
        ax.legend(fontsize=7)

    # Panel 6: summary table (block bootstrap percentiles)
    ax_tbl = axes.flatten()[5]
    ax_tbl.axis("off")
    col_labels = ["Metric", "Observed"] + [f"p{p}" for p in pct_labels]
    rows = []
    for key, label, scale in metrics:
        s = scale or 1.0
        obs_v = obs[key] * s
        row = [label, f"{obs_v:.2f}"] + [f"{np.percentile(block_df[key] * s, p):.2f}" for p in pct_labels]
        rows.append(row)

    tbl = ax_tbl.table(cellText=rows, colLabels=col_labels, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1.05, 1.7)
    ax_tbl.set_title("Block Bootstrap Percentiles", fontsize=10, pad=8)

    fig.suptitle(
        "PRISM Monte Carlo — Metric Distributions  (IID vs Stationary Block Bootstrap)\n"
        "IN-SAMPLE",
        fontsize=12, y=1.01,
    )
    fig.tight_layout()
    path = output_dir / "fig2_metric_distributions.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved {path.name}")
    return path


def plot_drawdown_probability(
    iid_max_dds: np.ndarray,
    block_max_dds: np.ndarray,
    obs_max_dd: float,
    output_dir: Path,
) -> Path:
    thresholds = np.linspace(0, 0.80, 300)
    iid_probs   = np.array([(iid_max_dds   < -t).mean() for t in thresholds]) * 100
    block_probs = np.array([(block_max_dds < -t).mean() for t in thresholds]) * 100

    fig, ax = plt.subplots(figsize=WIDE)
    ax.plot(thresholds * 100, iid_probs,   color=C_IID,   linewidth=2, label="IID bootstrap")
    ax.plot(thresholds * 100, block_probs, color=C_BLOCK, linewidth=2, linestyle="--",
            label="Block bootstrap")
    ax.axvline(abs(obs_max_dd) * 100, color=C_OBS, linewidth=2, linestyle=":",
               label=f"Observed MaxDD  ({abs(obs_max_dd):.1%})")

    # Annotate key thresholds
    for thr, lbl_offset in [(0.10, 4), (0.20, 4), (0.30, 4), (0.50, 4)]:
        p_iid   = float((iid_max_dds   < -thr).mean() * 100)
        p_block = float((block_max_dds < -thr).mean() * 100)
        ax.annotate(
            f"IID:{p_iid:.1f}%\nBlk:{p_block:.1f}%",
            xy=(thr * 100, p_iid),
            xytext=(thr * 100 + lbl_offset, p_iid + 6),
            fontsize=7.5, color="dimgray",
            arrowprops=dict(arrowstyle="->", color="dimgray", lw=0.8),
        )

    ax.set_xlabel("Drawdown Threshold (%)")
    ax.set_ylabel("Probability of Exceeding Threshold (%)")
    ax.set_title(
        f"P(Max Drawdown > Threshold)  —  IID & Block Bootstrap  ({len(iid_max_dds):,} paths)\n"
        "IN-SAMPLE"
    )
    ax.legend(fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_xlim(0, 80)
    ax.grid(True, alpha=0.3)
    _watermark(ax)
    fig.tight_layout()
    path = output_dir / "fig3_drawdown_probability.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved {path.name}")
    return path


def plot_return_probability(
    returns: np.ndarray,
    n_sims: int,
    seed: int,
    output_dir: Path,
) -> Path:
    horizons_wk = [52, 104, 156, 194]
    horizon_labels = ["1 yr", "2 yr", "3 yr", "~3.7 yr"]
    target_cagrs  = [0.0,      0.08,   0.15,   0.20,   0.30]
    target_labels = ["0%",     "8%",   "15%",  "20%",  "30%"]
    colors        = ["#0D47A1", "#1565C0", "#1976D2", "#42A5F5", "#90CAF9"]

    rng = np.random.default_rng(seed + 999)
    xs = [hw / PERIODS_PER_YEAR for hw in horizons_wk]

    fig, ax = plt.subplots(figsize=WIDE)

    for target, tlabel, color in zip(target_cagrs, target_labels, colors):
        probs = []
        for hw in horizons_wk:
            paths  = rng.choice(returns, size=(n_sims, hw), replace=True)
            eq     = np.cumprod(1.0 + paths, axis=1)[:, -1]
            years  = hw / PERIODS_PER_YEAR
            cagr   = eq ** (1.0 / years) - 1.0
            probs.append((cagr > target).mean() * 100)
        ax.plot(xs, probs, marker="o", linewidth=2, color=color, label=f"CAGR > {tlabel}")
        for x_val, p in zip(xs, probs):
            ax.annotate(f"{p:.0f}%", (x_val, p), textcoords="offset points",
                        xytext=(4, 3), fontsize=7, color=color)

    ax.axhline(50, color="gray", linewidth=0.8, linestyle=":", label="50% probability")
    ax.set_xlabel("Horizon (years)")
    ax.set_ylabel("Probability (%)")
    ax.set_title(
        f"Probability of Achieving Target CAGR  —  IID Bootstrap  ({n_sims:,} paths)\n"
        "IN-SAMPLE"
    )
    ax.legend(fontsize=9, loc="center right")
    ax.set_ylim(0, 105)
    ax.set_xticks(xs)
    ax.set_xticklabels(horizon_labels)
    ax.grid(True, alpha=0.3)
    _watermark(ax)
    fig.tight_layout()
    path = output_dir / "fig4_return_probability.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved {path.name}")
    return path


# ---------------------------------------------------------------------------
# Summary output
# ---------------------------------------------------------------------------

def save_summary(
    obs: dict,
    block_df: pd.DataFrame,
    iid_df: pd.DataFrame,
    n_sims: int,
    block_length: int,
    output_dir: Path,
) -> dict:
    pcts = [5, 10, 25, 50, 75, 90, 95]
    summary = {
        "metadata": {
            "n_sims": n_sims,
            "block_length_weeks": block_length,
            "periods_per_year": PERIODS_PER_YEAR,
            "warning": (
                "ALL RESULTS ARE IN-SAMPLE. Bootstrapped from the IS backtest return series. "
                "Not predictive of future performance. See CLAUDE.md §Rule 3."
            ),
        },
        "observed": obs,
        "block_bootstrap_percentiles": {
            key: {f"p{p}": float(np.percentile(block_df[key], p)) for p in pcts}
            for key in obs
        },
        "iid_bootstrap_percentiles": {
            key: {f"p{p}": float(np.percentile(iid_df[key], p)) for p in pcts}
            for key in obs
        },
    }
    json_path = output_dir / "summary_statistics.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"    Saved {json_path.name}")

    block_df.to_csv(output_dir / "block_bootstrap_metrics.csv", index=False)
    iid_df.to_csv(output_dir / "iid_bootstrap_metrics.csv", index=False)
    print("    Saved block_bootstrap_metrics.csv + iid_bootstrap_metrics.csv")
    return summary


def print_report(obs: dict, block_df: pd.DataFrame, iid_df: pd.DataFrame) -> None:
    scale = {"cagr": 100.0, "max_drawdown": 100.0}
    labels = {
        "sharpe": "Sharpe (ann.)",
        "cagr": "CAGR (%)",
        "max_drawdown": "Max DD (%)",
        "calmar": "Calmar",
        "sortino": "Sortino",
    }
    pcts = [5, 25, 50, 75, 95]

    print()
    print("=" * 82)
    print("  PRISM — MONTE CARLO SIMULATION RESULTS")
    print("  *** IN-SAMPLE: bootstrapped from the IS backtest return series ***")
    print("  *** These confidence intervals do NOT account for regime non-stationarity ***")
    print("=" * 82)
    print(f"\n  {'Metric':<16} {'Observed':>10}  "
          + "  ".join(f"{'p'+str(p):>8}" for p in pcts)
          + "   <- block bootstrap 95% CI")
    print("  " + "-" * 78)

    for key, label in labels.items():
        s = scale.get(key, 1.0)
        obs_v = obs[key] * s
        row_pcts = "  ".join(f"{np.percentile(block_df[key] * s, p):8.2f}" for p in pcts)
        print(f"  {label:<16} {obs_v:10.2f}  {row_pcts}")

    print()
    print("  Drawdown risk  (IID bootstrap — counts):")
    iid_dd = iid_df["max_drawdown"].values
    for thr in [0.10, 0.15, 0.20, 0.30, 0.40, 0.50]:
        p_iid = (iid_dd < -thr).mean()
        bar   = "#" * int(p_iid * 30)
        print(f"    P(MaxDD > {thr:4.0%})  {p_iid:6.1%}  {bar}")

    print()
    print("  Checklist (Rule 3 — backtest interpretation):")
    sharpe = obs["sharpe"]
    cagr   = obs["cagr"]
    maxdd  = obs["max_drawdown"]
    calmar = obs["calmar"]
    p5_sharpe = float(np.percentile(block_df["sharpe"], 5))
    print(f"    Sharpe > 4.0?       {'FLAG !' if sharpe > 4.0 else 'ok':<8}  ({sharpe:.2f})")
    print(f"    CAGR > 40%?         {'FLAG !' if cagr > 0.40 else 'ok':<8}  ({cagr:.1%})")
    print(f"    MaxDD < -10%?       {'FLAG !' if abs(maxdd) < 0.10 else 'ok':<8}  ({maxdd:.1%})")
    print(f"    Block p5(Sharpe)>0? {'PASS' if p5_sharpe > 0 else 'FAIL':<8}  ({p5_sharpe:.2f})")
    print("=" * 82)
    print()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="PRISM Monte Carlo simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--returns-file", default=None,
                   help="CSV of pre-computed weekly returns (skips pipeline)")
    p.add_argument("--n-sims", type=int, default=5000,
                   help="Bootstrap simulations per method (default: 5000)")
    p.add_argument("--block-length", type=int, default=6,
                   help="Stationary bootstrap block length in weeks (default: 6)")
    p.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42)")
    p.add_argument("--out-dir", default=None,
                   help="Output directory (default: <proj_root>/analysis/monte_carlo/)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    n_sims       = args.n_sims
    block_length = args.block_length
    seed         = args.seed
    out_dir      = Path(args.out_dir) if args.out_dir else PROJ_ROOT / "analysis" / "monte_carlo"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nPRISM Monte Carlo Simulation")
    print(f"  n_sims={n_sims:,}  block_length={block_length}w  seed={seed}")
    print(f"  Output -> {out_dir}\n")

    # ------------------------------------------------------------------
    # 1. Obtain returns
    # ------------------------------------------------------------------
    print("[1/5] Obtaining strategy returns...")
    weekly_series = load_or_run(args.returns_file)
    rets   = weekly_series.values.astype(float)
    dates  = weekly_series.index
    n, years = len(rets), len(rets) / PERIODS_PER_YEAR
    print(f"    N={n} observations  ({years:.1f} yrs)  "
          f"{str(dates[0])[:10]} -> {str(dates[-1])[:10]}")

    weekly_series.to_csv(out_dir / "weekly_returns.csv")
    print("    Saved weekly_returns.csv")

    obs = compute_metrics(rets)
    print(f"    Observed -> Sharpe {obs['sharpe']:.2f}  CAGR {obs['cagr']:.1%}  "
          f"MaxDD {obs['max_drawdown']:.1%}  Calmar {obs['calmar']:.2f}  "
          f"Sortino {obs['sortino']:.2f}")

    # ------------------------------------------------------------------
    # 2. IID bootstrap
    # ------------------------------------------------------------------
    print(f"\n[2/5] IID bootstrap  ({n_sims:,} paths)...")
    t0 = time.time()
    iid_paths, iid_equity = run_iid_bootstrap(rets, n_sims, seed)
    iid_df = compute_metrics_vectorized(iid_paths)
    print(f"    Done in {time.time() - t0:.1f}s")

    # ------------------------------------------------------------------
    # 3. Stationary block bootstrap
    # ------------------------------------------------------------------
    print(f"\n[3/5] Block bootstrap  ({n_sims:,} paths, block={block_length}w)...")
    t0 = time.time()
    block_df, block_equity = run_block_bootstrap(rets, n_sims, block_length, seed)
    print(f"    Done in {time.time() - t0:.1f}s")

    # ------------------------------------------------------------------
    # 4. Plots
    # ------------------------------------------------------------------
    print("\n[4/5] Generating plots...")
    plot_fan_chart(rets, iid_equity, block_equity, dates, out_dir)
    plot_metric_distributions(obs, iid_df, block_df, out_dir)
    plot_drawdown_probability(
        iid_df["max_drawdown"].values,
        block_df["max_drawdown"].values,
        obs["max_drawdown"],
        out_dir,
    )
    plot_return_probability(rets, n_sims, seed, out_dir)

    # ------------------------------------------------------------------
    # 5. Summary
    # ------------------------------------------------------------------
    print("\n[5/5] Saving summary...")
    save_summary(obs, block_df, iid_df, n_sims, block_length, out_dir)
    print_report(obs, block_df, iid_df)

    print(f"All outputs saved to: {out_dir}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
