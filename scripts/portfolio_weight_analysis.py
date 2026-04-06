"""Portfolio weight & allocation analysis for PRISM.

Runs the full signal→regime→portfolio pipeline and captures:
  1. Book-level weight contributions (TFL, TFS, CTL, CTS) per rebalance date
  2. Asset-level weight evolution (BTC, ETH, SOL, AVAX, LINK)
  3. Net long/short exposure over time
  4. Concentration metrics (HHI, max single-asset weight)
  5. Regime distribution and exposure scalar history

Saves charts to docs/portfolio_analysis/ and a CSV summary to the same dir.
"""

from __future__ import annotations

import sys
import os
from pathlib import Path

# ── project path setup ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
import seaborn as sns
from matplotlib.colors import TwoSlopeNorm

# ── output directory ─────────────────────────────────────────────────────────
OUT_DIR = PROJECT_ROOT / "docs" / "portfolio_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"Output directory: {OUT_DIR}")

# ── style ────────────────────────────────────────────────────────────────────
sns.set_theme(style="darkgrid", palette="deep")
plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.facecolor": "#1a1a2e",
    "axes.facecolor": "#16213e",
    "axes.edgecolor": "#0f3460",
    "text.color": "#e0e0e0",
    "axes.labelcolor": "#e0e0e0",
    "xtick.color": "#e0e0e0",
    "ytick.color": "#e0e0e0",
    "legend.facecolor": "#0f3460",
    "legend.edgecolor": "#e0e0e0",
    "grid.color": "#0f3460",
    "grid.alpha": 0.5,
})

BOOK_COLORS = {
    "tfl": "#4ecdc4",  # teal
    "tfs": "#ff6b6b",  # red
    "ctl": "#a8e063",  # green
    "cts": "#feca57",  # yellow
}

ASSET_COLORS = {
    "BTC": "#f7931a",
    "ETH": "#627eea",
    "SOL": "#9945ff",
    "AVAX": "#e84142",
    "LINK": "#2a5ada",
}

BOOKS = ["tfl", "tfs", "ctl", "cts"]
SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]

# ─────────────────────────────────────────────────────────────────────────────
# Step 1: Run the full PRISM pipeline, capturing intermediate outputs
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1/6] Running PRISM pipeline...")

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
from src.portfolio.combiner import compute_net_forecast, normalize_book_signals
from src.portfolio.conviction import compute_conviction
from src.portfolio.constructor import compute_target_weights, apply_granularity_filter
from src.portfolio.risk import RiskManager
from src.portfolio.cusum import symmetric_cusum_filter
from src.portfolio.costs import DEFAULT_COST_BPS, compute_tiered_cost, compute_funding_carry

store = DataStore(DB_PATH)
fs = FeatureStore(store, SYMBOLS, "2022-01-01", "2025-12-31")

print("  Computing book signals...")
book_scores_raw = {
    "tfl": TFLBook().compute(fs),
    "tfs": TFSBook().compute(fs),
    "ctl": CTLBook().compute(fs),
    "cts": CTSBook().compute(fs),
}

print("  Computing regime states...")
cusum_events = symmetric_cusum_filter(
    fs.log_returns("BTC", horizon=1).dropna(), threshold=0.05
)
rule_states = RuleBasedClassifier().compute(fs)
features = build_hmm_features(fs)
_, hmm_post = RegimeHMM(n_restarts=5).fit_predict(features)
regime_weights = RegimeBlender().blend(rule_states, hmm_post.reindex(rule_states.index))

print("  Computing net forecasts...")
net_forecast = compute_net_forecast(
    book_scores_raw, regime_weights, cusum_events=cusum_events
)
conviction = compute_conviction(net_forecast, regime_weights, fs)

# Also normalize book scores for per-book contribution analysis
book_scores_norm = normalize_book_signals(book_scores_raw, target_scale=0.50)

print("  Running weekly backtest loop...")

# Weekly rebalance dates
dates_full = net_forecast.index[100:]
rebal_dates = dates_full[::7]

nav = 20_000.0
rm = RiskManager(nav)
current_nav = nav
returns_panel = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in SYMBOLS})
funding_panel = pd.DataFrame({
    sym: fs.funding_rate(sym) * 3 * 365 for sym in SYMBOLS
})

prev_weights: pd.Series | None = None
equity = [nav]

# Capture records per rebalance
records = []

for i, dt in enumerate(rebal_dates[:-1]):
    next_dt = rebal_dates[i + 1]
    forecasts_t = net_forecast.loc[dt]
    conviction_t = conviction.loc[dt]
    vol_t = pd.Series({
        sym: (
            fs.parkinson_vol(sym, 21).reindex([dt]).iloc[0]
            if dt in fs.parkinson_vol(sym, 21).index else 0.5
        )
        for sym in SYMBOLS
    })
    exposure = float(
        regime_weights.loc[dt, "exposure_scalar"]
        if dt in regime_weights.index else 0.7
    )

    # Rolling avg correlation
    dt_idx = returns_panel.index.searchsorted(dt)
    if dt_idx >= 30:
        tail = returns_panel.iloc[dt_idx-30:dt_idx].dropna(axis=1, how="all").dropna()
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
        forecasts_t, conviction_t, vol_t, nav=current_nav,
        exposure_scalar=exposure, avg_correlation=avg_corr,
    )
    weights = apply_granularity_filter(weights, current_nav)
    weights = rm.apply(weights, current_nav)

    # ── per-book contribution to net forecast ────────────────────────────────
    # For each book, weight = book_signal × regime_book_weight
    book_contrib_forecast = {}
    for book in BOOKS:
        bk_df = book_scores_norm[book].reindex(index=[dt], columns=SYMBOLS).fillna(0.0)
        rw = float(regime_weights.loc[dt, book]) if dt in regime_weights.index else 0.0
        book_contrib_forecast[book] = float(bk_df.values.mean()) * rw

    # Regime state
    regime_state = str(rule_states.loc[dt]) if dt in rule_states.index else "unknown"
    rw_row = regime_weights.loc[dt] if dt in regime_weights.index else pd.Series(0.0)
    tfl_w = float(rw_row.get("tfl", 0))
    tfs_w = float(rw_row.get("tfs", 0))
    ctl_w = float(rw_row.get("ctl", 0))
    cts_w = float(rw_row.get("cts", 0))

    # ── portfolio weight record ───────────────────────────────────────────────
    row = {
        "date": dt,
        "nav": current_nav,
        "regime": regime_state,
        "exposure_scalar": exposure,
        "avg_corr": avg_corr,
        # Regime template weights
        "rw_tfl": tfl_w,
        "rw_tfs": tfs_w,
        "rw_ctl": ctl_w,
        "rw_cts": cts_w,
        # Book forecast contributions
        "fc_tfl": book_contrib_forecast["tfl"],
        "fc_tfs": book_contrib_forecast["tfs"],
        "fc_ctl": book_contrib_forecast["ctl"],
        "fc_cts": book_contrib_forecast["cts"],
        # Gross leverage
        "gross_leverage": float(weights.abs().sum()),
        "net_exposure": float(weights.sum()),
        "n_active": int((weights.abs() > 0.001).sum()),
    }
    # Per-asset weights
    for sym in SYMBOLS:
        row[f"w_{sym}"] = float(weights.get(sym, 0.0))

    records.append(row)

    # Advance NAV
    period_mask = (returns_panel.index > dt) & (returns_panel.index <= next_dt)
    period_rets = returns_panel.loc[period_mask]
    if not period_rets.empty:
        period_total = period_rets.sum()
        port_ret = sum(
            weights.get(sym, 0) * period_total.get(sym, 0) for sym in SYMBOLS
        )
        txn_cost = compute_tiered_cost(weights, prev_weights, DEFAULT_COST_BPS)
        fund_idx = funding_panel.index.searchsorted(dt, side="right") - 1
        fund_rates = (
            funding_panel.iloc[fund_idx]
            if fund_idx >= 0 else pd.Series(0.0, index=SYMBOLS)
        )
        funding_pnl = compute_funding_carry(weights, fund_rates)
        current_nav = current_nav * (1 + port_ret - txn_cost + funding_pnl)
    equity.append(current_nav)
    prev_weights = weights.copy()

store.close()

df = pd.DataFrame(records).set_index("date")
df.index = pd.to_datetime(df.index)
equity_s = pd.Series(equity, index=[rebal_dates[0]] + list(rebal_dates[1:len(equity)]))
equity_s.index = pd.to_datetime(equity_s.index)

# Save CSV summary
csv_path = OUT_DIR / "portfolio_weights_summary.csv"
df.to_csv(csv_path)
print(f"  Saved CSV: {csv_path}")
print(f"  {len(df)} rebalance dates, {df['n_active'].mean():.1f} avg active positions")

# ─────────────────────────────────────────────────────────────────────────────
# Step 2: Chart 1 — NAV + Regime overlay
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2/6] Chart 1: NAV + Regime overlay...")

REGIME_COLORS = {
    "trending": "#4ecdc4",
    "choppy": "#feca57",
    "stress": "#ff6b6b",
    "unknown": "#888888",
}

fig, axes = plt.subplots(3, 1, figsize=(16, 10),
                         gridspec_kw={"height_ratios": [3, 1, 1]},
                         facecolor="#1a1a2e")
fig.suptitle("PRISM Portfolio: NAV, Exposure & Regime (2022–2025)", fontsize=14,
             color="#e0e0e0", fontweight="bold")

# Panel 1: NAV
ax_nav = axes[0]
ax_nav.plot(equity_s.index, equity_s.values, color="#4ecdc4", lw=1.8, label="NAV")
ax_nav.fill_between(equity_s.index, nav, equity_s.values,
                    where=equity_s.values >= nav, alpha=0.15, color="#4ecdc4")
ax_nav.fill_between(equity_s.index, nav, equity_s.values,
                    where=equity_s.values < nav, alpha=0.15, color="#ff6b6b")
ax_nav.axhline(nav, color="#888888", lw=0.8, ls="--", alpha=0.6)
ax_nav.set_ylabel("Portfolio NAV ($)", color="#e0e0e0")
ax_nav.set_ylim(bottom=nav * 0.5)
ax_nav.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

# Regime shading on NAV panel
REGIME_INT_MAP_CHART = {0: "trending", 1: "choppy", 2: "stress"}
for i in range(len(df)):
    regime_raw = df["regime"].iloc[i]
    regime = REGIME_INT_MAP_CHART.get(int(regime_raw), "unknown") if pd.notna(regime_raw) else "unknown"
    color = REGIME_COLORS.get(regime, "#888888")
    if i < len(df) - 1:
        ax_nav.axvspan(df.index[i], df.index[i+1], alpha=0.07, color=color, lw=0)

ax_nav.legend(loc="upper left")

# Panel 2: Exposure scalar
ax_exp = axes[1]
ax_exp.fill_between(df.index, 0, df["exposure_scalar"], color="#feca57", alpha=0.6)
ax_exp.plot(df.index, df["exposure_scalar"], color="#feca57", lw=1.2)
ax_exp.set_ylabel("Exposure\nScalar", color="#e0e0e0")
ax_exp.set_ylim(0, 1.1)
ax_exp.axhline(1.0, color="#888888", lw=0.6, ls="--", alpha=0.5)

# Panel 3: Gross leverage & n_active
ax_lev = axes[2]
ax_lev.plot(df.index, df["gross_leverage"], color="#a8e063", lw=1.2, label="Gross leverage")
ax_lev2 = ax_lev.twinx()
ax_lev2.bar(df.index, df["n_active"], color="#4ecdc4", alpha=0.35, width=5, label="# active")
ax_lev2.set_ylabel("# Active\nPositions", color="#4ecdc4")
ax_lev2.tick_params(axis="y", labelcolor="#4ecdc4")
ax_lev.set_ylabel("Gross\nLeverage", color="#a8e063")
ax_lev.axhline(1.0, color="#888888", lw=0.6, ls="--", alpha=0.5)
ax_lev.legend(loc="upper left")

for ax in axes:
    ax.set_facecolor("#16213e")
    ax.tick_params(colors="#e0e0e0")
    for spine in ax.spines.values():
        spine.set_edgecolor("#0f3460")

plt.tight_layout()
path = OUT_DIR / "01_nav_regime_overview.png"
fig.savefig(path, bbox_inches="tight", facecolor="#1a1a2e")
plt.close(fig)
print(f"  Saved: {path}")

# ─────────────────────────────────────────────────────────────────────────────
# Step 3: Chart 2 — Book regime template weights over time
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3/6] Chart 2: Book weight allocation over time...")

fig, axes = plt.subplots(2, 1, figsize=(16, 9), facecolor="#1a1a2e")
fig.suptitle("PRISM: Book Weight Allocation Over Time", fontsize=14,
             color="#e0e0e0", fontweight="bold")

# Stacked area of regime template weights
ax1 = axes[0]
rw_cols = ["rw_tfl", "rw_tfs", "rw_ctl", "rw_cts"]
rw_labels = ["TFL", "TFS", "CTL", "CTS"]
rw_colors = [BOOK_COLORS[b] for b in BOOKS]

# Build stacked data
rw_data = df[rw_cols].values
bottom = np.zeros(len(df))
for j, (col, label, color) in enumerate(zip(rw_cols, rw_labels, rw_colors)):
    ax1.fill_between(df.index, bottom, bottom + rw_data[:, j],
                     label=label, color=color, alpha=0.80)
    bottom += rw_data[:, j]

ax1.set_ylabel("Regime Template Weight (sum=1)", color="#e0e0e0")
ax1.set_ylim(0, 1.02)
ax1.legend(loc="upper right", ncol=4)
ax1.set_title("Regime Template Book Weights (TFL+TFS+CTL+CTS = 1.0 per regime)",
              color="#e0e0e0", fontsize=10)

# Regime state coloring band
# regime col is int: 0=Trending, 1=Choppy, 2=Stress → map to visual order (stress=0, choppy=1, trending=2)
regime_num = df["regime"].map({0: 2, 1: 1, 2: 0}).fillna(1)
cmap_regime = matplotlib.colors.ListedColormap(["#ff6b6b", "#feca57", "#4ecdc4"])
ax1_twin = ax1.twinx()
ax1_twin.scatter(df.index, [1.05] * len(df), c=regime_num, cmap=cmap_regime,
                 s=15, alpha=0.9, marker="|")
ax1_twin.set_yticks([])
ax1_twin.set_ylim(0, 1.5)

# Book forecast contribution (actual realized, after normalization + modulation)
ax2 = axes[1]
fc_cols = ["fc_tfl", "fc_tfs", "fc_ctl", "fc_cts"]
fc_data = df[fc_cols].values

for j, (col, label, color) in enumerate(zip(fc_cols, rw_labels, rw_colors)):
    ax2.plot(df.index, df[col], label=label, color=color, lw=1.0, alpha=0.85)

ax2.axhline(0, color="#888888", lw=0.7, ls="--", alpha=0.5)
ax2.set_ylabel("Mean Book Forecast Contribution", color="#e0e0e0")
ax2.legend(loc="upper right", ncol=4)
ax2.set_title("Realized Book Signal Contribution (after Carver normalization × regime weight)",
              color="#e0e0e0", fontsize=10)

for ax in axes:
    ax.set_facecolor("#16213e")
    ax.tick_params(colors="#e0e0e0")
    for spine in ax.spines.values():
        spine.set_edgecolor("#0f3460")

plt.tight_layout()
path = OUT_DIR / "02_book_weight_allocation.png"
fig.savefig(path, bbox_inches="tight", facecolor="#1a1a2e")
plt.close(fig)
print(f"  Saved: {path}")

# ─────────────────────────────────────────────────────────────────────────────
# Step 4: Chart 3 — Asset weight evolution
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4/6] Chart 3: Asset weight evolution...")

weight_cols = [f"w_{sym}" for sym in SYMBOLS]
asset_weights = df[weight_cols].copy()
asset_weights.columns = SYMBOLS

fig = plt.figure(figsize=(16, 12), facecolor="#1a1a2e")
fig.suptitle("PRISM: Asset Weight & Exposure Over Time", fontsize=14,
             color="#e0e0e0", fontweight="bold")
gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.3)

# Panel 1 (top span): net exposure over time
ax_net = fig.add_subplot(gs[0, :])
ax_net.fill_between(df.index, 0, df["net_exposure"],
                    where=df["net_exposure"] >= 0, color="#4ecdc4", alpha=0.5,
                    label="Net long")
ax_net.fill_between(df.index, 0, df["net_exposure"],
                    where=df["net_exposure"] < 0, color="#ff6b6b", alpha=0.5,
                    label="Net short")
ax_net.plot(df.index, df["net_exposure"], color="#e0e0e0", lw=0.8, alpha=0.7)
ax_net.axhline(0, color="#888888", lw=0.8, ls="--")
ax_net.set_ylabel("Net Exposure (% NAV)", color="#e0e0e0")
ax_net.set_title("Portfolio Net Long/Short Exposure Over Time", color="#e0e0e0")
ax_net.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
ax_net.legend(loc="upper right")
ax_net.set_facecolor("#16213e")

# Per-asset weight panels
asset_positions = [(gs[1, 0]), (gs[1, 1]), (gs[2, 0]), (gs[2, 1])]
for idx, sym in enumerate(["BTC", "ETH", "SOL", "LINK"]):
    ax = fig.add_subplot(asset_positions[idx])
    w = asset_weights[sym]
    color = ASSET_COLORS[sym]
    ax.fill_between(w.index, 0, w,
                    where=w >= 0, color=color, alpha=0.55, label="Long")
    ax.fill_between(w.index, 0, w,
                    where=w < 0, color="#ff6b6b", alpha=0.55, label="Short")
    ax.plot(w.index, w, color=color, lw=0.9, alpha=0.85)
    ax.axhline(0, color="#888888", lw=0.6, ls="--")
    ax.set_title(f"{sym} Weight", color=ASSET_COLORS[sym], fontsize=11)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.set_facecolor("#16213e")
    ax.tick_params(colors="#e0e0e0")

# AVAX separate panel inside gs[2,1] — skip last asset since AVAX is excluded
# (or show AVAX on the 5th slot if it has meaningful data)
avax_w = asset_weights["AVAX"]
if avax_w.abs().sum() > 0:
    # Replace last asset (LINK) panel; add AVAX to show it's mostly flat
    pass  # Already handled above since LINK was in position [3]

path = OUT_DIR / "03_asset_weight_evolution.png"
fig.savefig(path, bbox_inches="tight", facecolor="#1a1a2e")
plt.close(fig)
print(f"  Saved: {path}")

# ─────────────────────────────────────────────────────────────────────────────
# Step 5: Chart 4 — Concentration & HHI analysis
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5/6] Chart 4: Concentration analysis...")

# Compute HHI (Herfindahl-Hirschman Index) on absolute weights
asset_weights_abs = asset_weights.abs()
asset_weights_abs_norm = asset_weights_abs.div(asset_weights_abs.sum(axis=1).replace(0, np.nan), axis=0)
hhi = (asset_weights_abs_norm ** 2).sum(axis=1)
max_weight = asset_weights.abs().max(axis=1)
max_weight_sym = asset_weights.abs().idxmax(axis=1)

fig, axes = plt.subplots(3, 1, figsize=(16, 10), facecolor="#1a1a2e")
fig.suptitle("PRISM: Portfolio Concentration Analysis", fontsize=14,
             color="#e0e0e0", fontweight="bold")

# Panel 1: HHI over time
ax_hhi = axes[0]
ax_hhi.fill_between(hhi.index, 0, hhi, color="#a8e063", alpha=0.5)
ax_hhi.plot(hhi.index, hhi, color="#a8e063", lw=1.2)
ax_hhi.axhline(1/5, color="#feca57", lw=0.8, ls="--", label="Equal-weight (1/N=0.20)")
ax_hhi.axhline(1/3, color="#ff6b6b", lw=0.8, ls="--", label="3-asset equiv (0.33)")
ax_hhi.axhline(1.0, color="#ff6b6b", lw=0.6, ls=":", alpha=0.5, label="Full concentration")
ax_hhi.set_ylabel("HHI", color="#e0e0e0")
ax_hhi.set_title("Herfindahl-Hirschman Index (lower = more diversified)", color="#e0e0e0")
ax_hhi.set_ylim(0, 1.05)
ax_hhi.legend(loc="upper right", ncol=3)
ax_hhi.set_facecolor("#16213e")

# Panel 2: Max single-asset weight
ax_max = axes[1]
for sym in SYMBOLS:
    mask = max_weight_sym == sym
    ax_max.scatter(df.index[mask], max_weight[mask],
                   color=ASSET_COLORS[sym], label=sym, s=15, alpha=0.8)
ax_max.axhline(0.30, color="#ff6b6b", lw=0.8, ls="--", label="30% cap")
ax_max.set_ylabel("Max |Weight| per Asset", color="#e0e0e0")
ax_max.set_title("Maximum Single-Asset Weight (with 30% NAV cap)", color="#e0e0e0")
ax_max.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
ax_max.legend(loc="upper right", ncol=6)
ax_max.set_facecolor("#16213e")

# Panel 3: Stacked bar of absolute weights per asset
ax_stack = axes[2]
bottom = np.zeros(len(df))
for sym in SYMBOLS:
    bars = asset_weights_abs[sym].fillna(0).values
    ax_stack.fill_between(df.index, bottom, bottom + bars,
                          color=ASSET_COLORS[sym], alpha=0.75, label=sym)
    bottom += bars

ax_stack.set_ylabel("Sum |Weights| (Gross)", color="#e0e0e0")
ax_stack.set_title("Gross Exposure Per Asset (stacked)", color="#e0e0e0")
ax_stack.legend(loc="upper right", ncol=5)
ax_stack.set_facecolor("#16213e")

for ax in axes:
    ax.tick_params(colors="#e0e0e0")
    for spine in ax.spines.values():
        spine.set_edgecolor("#0f3460")

plt.tight_layout()
path = OUT_DIR / "04_concentration_analysis.png"
fig.savefig(path, bbox_inches="tight", facecolor="#1a1a2e")
plt.close(fig)
print(f"  Saved: {path}")

# ─────────────────────────────────────────────────────────────────────────────
# Step 6: Chart 5 — Regime breakdown & book weight pie charts
# ─────────────────────────────────────────────────────────────────────────────
print("\n[6/6] Chart 5: Regime distribution & average allocations...")

fig = plt.figure(figsize=(18, 10), facecolor="#1a1a2e")
fig.suptitle("PRISM: Regime Distribution & Average Allocations by Regime", fontsize=14,
             color="#e0e0e0", fontweight="bold")

gs2 = gridspec.GridSpec(2, 4, figure=fig, hspace=0.55, wspace=0.4)

# Map integer regime codes to names: 0=Trending, 1=Choppy, 2=Stress
REGIME_INT_MAP = {0: "trending", 1: "choppy", 2: "stress"}
df["regime_name"] = df["regime"].map(REGIME_INT_MAP).fillna("unknown")
regime_counts = df["regime_name"].value_counts()

# Regime distribution bar
ax_reg = fig.add_subplot(gs2[0, :2])
regime_order = ["trending", "choppy", "stress"]
rc_ordered = {r: regime_counts.get(r, 0) for r in regime_order}
colors_reg = [REGIME_COLORS.get(r, "#888888") for r in rc_ordered.keys()]
bars = ax_reg.bar(list(rc_ordered.keys()),
                  [v / len(df) for v in rc_ordered.values()],
                  color=colors_reg, alpha=0.85, edgecolor="#0f3460")
ax_reg.set_ylabel("Fraction of rebalance dates", color="#e0e0e0")
ax_reg.set_title("Regime Distribution (weekly rebalance dates)", color="#e0e0e0")
ax_reg.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
ax_reg.set_xticklabels([r.capitalize() for r in rc_ordered.keys()])
for bar, val in zip(bars, [v / len(df) for v in rc_ordered.values()]):
    ax_reg.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.1%}", ha="center", color="#e0e0e0", fontsize=9)
ax_reg.set_facecolor("#16213e")

# Average book weights per regime (bar chart)
ax_book_reg = fig.add_subplot(gs2[0, 2:])
regimes_order = ["trending", "choppy", "stress"]
x = np.arange(len(BOOKS))
width = 0.25
for ri, regime in enumerate(regimes_order):
    mask = df["regime_name"] == regime
    if mask.sum() == 0:
        continue
    means = [df.loc[mask, f"rw_{b}"].mean() for b in BOOKS]
    bars = ax_book_reg.bar(
        x + ri * width, means, width,
        label=regime.capitalize(), color=REGIME_COLORS[regime], alpha=0.8,
        edgecolor="#0f3460"
    )

ax_book_reg.set_xticks(x + width)
ax_book_reg.set_xticklabels(["TFL", "TFS", "CTL", "CTS"], color="#e0e0e0")
ax_book_reg.set_ylabel("Avg regime template weight", color="#e0e0e0")
ax_book_reg.set_title("Avg Book Weight by Regime", color="#e0e0e0")
ax_book_reg.legend()
ax_book_reg.set_facecolor("#16213e")

# Long/short breakdown per asset
ax_ls = fig.add_subplot(gs2[1, :2])
long_avg = asset_weights.clip(lower=0).mean()
short_avg = asset_weights.clip(upper=0).mean()
x_a = np.arange(len(SYMBOLS))
bar_colors = [ASSET_COLORS[s] for s in SYMBOLS]
ax_ls.bar(x_a - 0.2, long_avg.values, 0.35, label="Avg long weight",
          color=bar_colors, alpha=0.8, edgecolor="#0f3460")
ax_ls.bar(x_a + 0.2, short_avg.values, 0.35, label="Avg short weight",
          color=bar_colors, alpha=0.4, hatch="//", edgecolor="#0f3460")
ax_ls.set_xticks(x_a)
ax_ls.set_xticklabels(SYMBOLS)
ax_ls.axhline(0, color="#888888", lw=0.6)
ax_ls.set_ylabel("Average weight", color="#e0e0e0")
ax_ls.set_title("Average Long vs Short Weight per Asset", color="#e0e0e0")
ax_ls.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
ax_ls.legend()
ax_ls.set_facecolor("#16213e")

# Monthly HHI heatmap
ax_hm = fig.add_subplot(gs2[1, 2:])
monthly = df.resample("ME")[["w_BTC","w_ETH","w_SOL","w_AVAX","w_LINK"]].mean()
monthly.columns = SYMBOLS
cmap_div = sns.diverging_palette(220, 20, as_cmap=True)
sns.heatmap(monthly.T, ax=ax_hm, cmap=cmap_div, center=0,
            linewidths=0.3, linecolor="#1a1a2e",
            xticklabels=[d.strftime("%y-%m") if i % 3 == 0 else ""
                         for i, d in enumerate(monthly.index)],
            yticklabels=SYMBOLS, cbar_kws={"label": "Avg weight"},
            vmin=-0.3, vmax=0.3)
ax_hm.set_title("Monthly Average Asset Weights (heatmap)", color="#e0e0e0")
ax_hm.tick_params(colors="#e0e0e0")
ax_hm.set_facecolor("#16213e")

for ax in [ax_reg, ax_book_reg, ax_ls]:
    ax.tick_params(colors="#e0e0e0")
    for spine in ax.spines.values():
        spine.set_edgecolor("#0f3460")

path = OUT_DIR / "05_regime_distribution_and_allocation.png"
fig.savefig(path, bbox_inches="tight", facecolor="#1a1a2e")
plt.close(fig)
print(f"  Saved: {path}")

# ─────────────────────────────────────────────────────────────────────────────
# Summary statistics printout
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("PRISM Portfolio Allocation Analysis - Summary Statistics")
print("="*65)

print(f"\nBacktest span: {df.index[0].date()} -> {df.index[-1].date()}")
print(f"   Rebalance dates: {len(df)}")

print(f"\nRegime Distribution:")
for regime, cnt in regime_counts.items():
    print(f"   {regime.capitalize():12s}: {cnt:3d} weeks ({cnt/len(df):5.1%})")

print(f"\nAverage Regime Template Book Weights:")
for book in BOOKS:
    mean_w = df[f"rw_{book}"].mean()
    print(f"   {book.upper():5s}: {mean_w:.3f}")

print(f"\nNet Exposure Statistics:")
print(f"   Mean net exposure:   {df['net_exposure'].mean():+.3f}")
print(f"   Std net exposure:    {df['net_exposure'].std():.3f}")
print(f"   % long weeks:        {(df['net_exposure'] > 0).mean():.1%}")
print(f"   % short weeks:       {(df['net_exposure'] < 0).mean():.1%}")

print(f"\nGross Leverage Statistics:")
print(f"   Mean gross leverage:  {df['gross_leverage'].mean():.3f}x")
print(f"   Max gross leverage:   {df['gross_leverage'].max():.3f}x")
print(f"   Avg active positions: {df['n_active'].mean():.1f}")

print(f"\nAverage Asset Weights:")
for sym in SYMBOLS:
    w = df[f"w_{sym}"]
    long_pct = (w > 0.001).mean()
    short_pct = (w < -0.001).mean()
    print(f"   {sym:5s}: mean={w.mean():+.4f}, max={w.max():+.4f}, min={w.min():+.4f}  "
          f"(long {long_pct:.0%}, short {short_pct:.0%})")

print(f"\nConcentration (HHI):")
print(f"   Mean HHI: {hhi.mean():.3f}  (1/N={1/len(SYMBOLS):.2f} for equal weights)")
print(f"   Max HHI:  {hhi.max():.3f}")
print(f"   Min HHI:  {hhi.min():.3f}")

print(f"\nNAV:")
final_nav = equity_s.iloc[-1]
total_ret = (final_nav / nav) - 1
print(f"   Start: ${nav:,.0f} -> End: ${final_nav:,.0f} ({total_ret:+.1%})")

print(f"\nCharts saved to: {OUT_DIR}/")
print("   01_nav_regime_overview.png")
print("   02_book_weight_allocation.png")
print("   03_asset_weight_evolution.png")
print("   04_concentration_analysis.png")
print("   05_regime_distribution_and_allocation.png")
print("   portfolio_weights_summary.csv")
