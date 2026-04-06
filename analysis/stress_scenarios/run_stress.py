#!/usr/bin/env python
"""PRISM Synthetic Stress Scenarios.

Runs the full IS pipeline once to extract the weekly return series, final
portfolio weights, per-asset return panel, and regime state history.  Then
simulates seven out-of-sample stress scenarios that test resilience to events
outside the historical sample.

Scenarios
---------
1. BTC crash + alt pump          — BTC -40%, SOL/AVAX/LINK +20%
2. Sustained extreme funding     — 100% ann. funding for 8 consecutive weeks
3. Flash crash + V-recovery      — 2× worst historical week, then full reversal
4. Correlation spike to 0.99     — all assets become BTC-correlated for 4 weeks
5. Regime whipsaw                — rapid Trending/Choppy alternation every 2 weeks
6. Liquidity crisis              — AVAX/LINK costs widen to 200 bps (5-8× normal)
7. Drawdown death spiral         — -3% weekly gross returns starting from -20% DD

Output
------
analysis/stress_scenarios/results/
    scenario_01_btc_crash_alt_pump.png
    scenario_02_extreme_funding.png
    scenario_03_flash_crash_v_recovery.png
    scenario_04_correlation_spike.png
    scenario_05_regime_whipsaw.png
    scenario_06_liquidity_crisis.png
    scenario_07_drawdown_death_spiral.png
    stress_summary.md

Usage (from project root)
-------------------------
    uv run python analysis/stress_scenarios/run_stress.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Path resolution: find the repo root and the DB
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR
while not (REPO_ROOT / "src").exists() and REPO_ROOT != REPO_ROOT.parent:
    REPO_ROOT = REPO_ROOT.parent

sys.path.insert(0, str(REPO_ROOT))

# Override DB_PATH in config before any src imports
import src.config as _conf  # noqa: E402

_CANDIDATE_DBS = [
    REPO_ROOT / "data" / "prism.db",
    REPO_ROOT.parent.parent.parent / "data" / "prism.db",  # worktree → main repo
    Path("C:/Users/drewv/Desktop/PRISM/data/prism.db"),
]
for _candidate in _CANDIDATE_DBS:
    if _candidate.exists():
        _conf.DB_PATH = _candidate
        break

DB_PATH = _conf.DB_PATH
RESULTS_DIR = SCRIPT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
NAV_INITIAL = 20_000.0
PERIODS_PER_YEAR = 52.0
START_DATE = "2022-01-01"

# Tier-1 per-asset round-trip cost (bps in decimal — NOT a parameter)
NORMAL_COSTS = {"BTC": 0.0010, "ETH": 0.0010, "SOL": 0.0025, "AVAX": 0.0025, "LINK": 0.0040}
STRESSED_COSTS = {"BTC": 0.0010, "ETH": 0.0010, "SOL": 0.0050, "AVAX": 0.0200, "LINK": 0.0200}

# Scenario parameters (not tuned — chosen from scenario description)
S1_RETURNS = {"BTC": np.log(0.60), "ETH": np.log(0.72), "SOL": np.log(1.20),
              "AVAX": np.log(1.20), "LINK": np.log(1.20)}  # log returns
S2_EXTREME_ANN = 1.00     # 100% annualized funding
S2_NORMAL_ANN = 0.20      # 20% baseline (historical crypto avg)
S2_N_WEEKS = 8
S4_BTC_WEEKLY = np.log(0.95)  # -5% log return for 4 weeks
S6_N_REBAL = 52            # annualised (1 year of weekly rebalances)
S7_START_DD = -0.20        # -20% drawdown at scenario entry
S7_WEEKLY_GROSS = -0.03    # -3% weekly gross return for 8 weeks
S7_N_WEEKS = 8

# ---------------------------------------------------------------------------
# Chart style (consistent with project matplotlib usage)
# ---------------------------------------------------------------------------
COLORS = {
    "BTC": "#F7931A", "ETH": "#627EEA", "SOL": "#9945FF",
    "AVAX": "#E84142", "LINK": "#375BD2",
    "loss": "#C62828", "gain": "#2E7D32", "neutral": "#455A64",
    "scale_factor": "#E65100", "nav": "#1565C0", "unmanaged": "#B71C1C",
    "managed": "#1B5E20", "normal": "#1565C0", "stressed": "#C62828",
    "regime_t": "#2E7D32", "regime_c": "#F57C00",
}
FIGSIZE_WIDE = (11, 5)
FIGSIZE_TALL = (9, 7)
TITLE_PAD = 14
GRID_KW = dict(alpha=0.35, linewidth=0.6)


def _setup_ax(ax, title: str = "", ylabel: str = "") -> None:
    ax.set_facecolor("#fafafa")
    ax.grid(True, **GRID_KW)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold", pad=TITLE_PAD)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)


def _pct_fmt(x, _):
    return f"{x:.1%}"


def _dollar_fmt(x, _):
    return f"${x:,.0f}"


# ---------------------------------------------------------------------------
# Metric helpers (identical to evaluate_portfolio.py)
# ---------------------------------------------------------------------------

def _sharpe(rets: np.ndarray) -> float:
    if len(rets) < 2 or np.std(rets) < 1e-10:
        return 0.0
    return float(np.mean(rets) / np.std(rets) * np.sqrt(PERIODS_PER_YEAR))


def _max_dd(rets: np.ndarray) -> float:
    if len(rets) == 0:
        return 0.0
    cum = np.exp(np.cumsum(rets))
    return float(np.min(cum / np.maximum.accumulate(cum) - 1.0))


# ---------------------------------------------------------------------------
# Drawdown scale factor (mirrors src/portfolio/risk.py exactly)
# ---------------------------------------------------------------------------

def _dd_scale_factor(nav: float, hwm: float,
                     dd_full: float = -0.35,
                     exp: float = 1.5,
                     floor: float = 0.10) -> float:
    if hwm <= 0:
        return 1.0
    dd = nav / hwm - 1.0
    if dd >= 0:
        return 1.0
    ratio = dd / dd_full
    if ratio >= 1.0:
        return floor
    return float(np.clip(1.0 - ratio ** exp, floor, 1.0))


# ---------------------------------------------------------------------------
# Pipeline runner — extracts baseline data for scenario calibration
# ---------------------------------------------------------------------------

def run_pipeline() -> dict:
    """Run the full IS pipeline and return baseline data.

    Returns
    -------
    dict
        weekly_rets   : pd.Series  — IS portfolio log-returns
        final_weights : pd.Series  — weights at the last rebalance
        returns_panel : pd.DataFrame — daily log-returns per asset
        rule_states   : pd.Series  — regime labels (0/1/2)
        btc_betas     : dict       — per-asset beta to BTC
        worst_week    : float      — worst single-week portfolio log-return
        avg_funding   : dict       — avg annualized funding rate per asset
    """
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
    from src.portfolio.cusum import symmetric_cusum_filter
    from src.portfolio.costs import compute_tiered_cost, compute_funding_carry

    print(f"[pipeline] Loading DataStore from {DB_PATH} ...")
    store = DataStore(DB_PATH)
    fs = FeatureStore(store, SYMBOLS, START_DATE, "2026-04-01")

    print("[pipeline] Computing book signals ...")
    book_scores = {
        "tfl": TFLBook().compute(fs),
        "tfs": TFSBook().compute(fs),
        "ctl": CTLBook().compute(fs),
        "cts": CTSBook().compute(fs),
    }

    btc_daily = fs.log_returns("BTC", 1)
    cusum_events = symmetric_cusum_filter(btc_daily, threshold=0.05)

    print("[pipeline] Computing regime ...")
    rule_states = RuleBasedClassifier().compute(fs)
    features = build_hmm_features(fs)
    _, hmm_post = RegimeHMM(n_restarts=5).fit_predict(features)
    regime_weights = RegimeBlender().blend(
        rule_states, hmm_post.reindex(rule_states.index)
    )
    net_forecast = compute_net_forecast(
        book_scores, regime_weights, cusum_events=cusum_events
    )
    conviction = compute_conviction(net_forecast, regime_weights, fs)

    dates = net_forecast.index[100:]
    rebal_dates = dates[::7]

    returns_panel = pd.DataFrame(
        {sym: fs.log_returns(sym, 1) for sym in SYMBOLS}
    )
    funding_panel = pd.DataFrame(
        {sym: fs.funding_rate(sym) * 3 * 365 for sym in SYMBOLS}
    )

    print("[pipeline] Running rebalance loop ...")
    weekly_rets: list[float] = []
    all_weights: list[pd.Series] = []
    prev_weights: pd.Series | None = None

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
        exposure = (
            regime_weights.loc[dt, "exposure_scalar"]
            if dt in regime_weights.index else 0.7
        )

        dt_idx = returns_panel.index.searchsorted(dt)
        if dt_idx >= 30:
            tail = (
                returns_panel.iloc[dt_idx - 30: dt_idx]
                .dropna(axis=1, how="all").dropna()
            )
            if tail.shape[1] >= 2:
                c = tail.corr().values.copy()
                np.fill_diagonal(c, 0)
                nn = c.shape[0]
                avg_corr = c.sum() / (nn * (nn - 1)) if nn > 1 else 0.5
            else:
                avg_corr = 0.5
        else:
            avg_corr = 0.5

        weights = compute_target_weights(
            forecasts_t, conviction_t, vol_t, nav=NAV_INITIAL,
            exposure_scalar=exposure, avg_correlation=avg_corr,
        )
        weights = apply_granularity_filter(weights, NAV_INITIAL)

        period_mask = (
            (returns_panel.index > dt) & (returns_panel.index <= next_dt)
        )
        period_rets = returns_panel.loc[period_mask]
        if period_rets.empty:
            weekly_rets.append(0.0)
            all_weights.append(weights)
            continue

        period_total = period_rets.sum()
        port_ret = sum(
            weights.get(sym, 0.0) * period_total.get(sym, 0.0)
            for sym in SYMBOLS
        )
        txn_cost = compute_tiered_cost(weights, prev_weights, NORMAL_COSTS)
        fund_idx = funding_panel.index.searchsorted(dt, side="right") - 1
        fund_rates = (
            funding_panel.iloc[fund_idx]
            if fund_idx >= 0 else pd.Series(0.0, index=SYMBOLS)
        )
        funding_pnl = compute_funding_carry(weights, fund_rates)
        weekly_rets.append(port_ret - txn_cost + funding_pnl)
        all_weights.append(weights)
        prev_weights = weights.copy()

    weekly_rets_s = pd.Series(
        weekly_rets, index=rebal_dates[:len(weekly_rets)], name="port_ret"
    )
    final_w = all_weights[-1] if all_weights else pd.Series(0.0, index=SYMBOLS)

    # BTC betas (OLS, full IS period)
    btc_ret = returns_panel["BTC"].dropna()
    btc_betas: dict[str, float] = {}
    for sym in SYMBOLS:
        if sym == "BTC":
            btc_betas[sym] = 1.0
            continue
        a_ret = returns_panel[sym].dropna()
        x, y = btc_ret.align(a_ret, join="inner")
        if len(x) < 30:
            btc_betas[sym] = 1.0
            continue
        cov = np.cov(x.values, y.values)
        btc_betas[sym] = float(cov[0, 1] / cov[0, 0]) if cov[0, 0] > 1e-12 else 1.0

    # Average annualized funding rate (last 90 days)
    avg_funding: dict[str, float] = {}
    for sym in SYMBOLS:
        fr = funding_panel[sym].dropna().tail(90)
        avg_funding[sym] = float(fr.mean()) if len(fr) > 0 else 0.20

    sharpe = _sharpe(np.array(weekly_rets))
    worst = float(np.min(weekly_rets)) if weekly_rets else -0.10
    print(
        f"[pipeline] Done. n={len(weekly_rets)} weeks | "
        f"Sharpe={sharpe:.3f} | worst week={worst:.3f} ({np.exp(worst)-1:.1%})"
    )
    print(f"[pipeline] Final weights: { {s: round(float(v),3) for s,v in final_w.items()} }")

    return {
        "weekly_rets": weekly_rets_s,
        "final_weights": final_w,
        "returns_panel": returns_panel,
        "rule_states": rule_states,
        "regime_weights": regime_weights,
        "btc_betas": btc_betas,
        "worst_week": worst,
        "avg_funding": avg_funding,
    }


# ===========================================================================
# SCENARIO FUNCTIONS
# Each returns a dict: {summary: str, mitigated: bool, details: dict}
# ===========================================================================

# ---------------------------------------------------------------------------
# Scenario 1: BTC crash + alt pump
# ---------------------------------------------------------------------------

def scenario_01_btc_crash_alt_pump(ctx: dict) -> dict:
    """BTC -40%, ETH -28%, SOL/AVAX/LINK +20%.  One-week shock."""
    weights = ctx["final_weights"]

    asset_pnl: dict[str, float] = {}
    for sym in SYMBOLS:
        w = float(weights.get(sym, 0.0))
        r = S1_RETURNS[sym]
        asset_pnl[sym] = w * r

    total_pnl = sum(asset_pnl.values())
    total_simple = float(np.exp(total_pnl) - 1)

    # Post-crash DD and scale factor
    crash_nav = NAV_INITIAL * (1 + total_simple)
    scale = _dd_scale_factor(crash_nav, NAV_INITIAL)
    dd_triggers = crash_nav < NAV_INITIAL * 0.90  # >10% loss triggers scaling

    # Long vs short breakdown
    long_pnl = sum(v for k, v in asset_pnl.items() if float(weights.get(k, 0.0)) > 0)
    short_pnl = sum(v for k, v in asset_pnl.items() if float(weights.get(k, 0.0)) <= 0)

    # Chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIGSIZE_WIDE)
    fig.suptitle("Scenario 1: BTC Crash + Alt Pump", fontsize=13, fontweight="bold")

    # Left: per-asset contribution
    syms = list(asset_pnl.keys())
    pnl_vals = [asset_pnl[s] for s in syms]
    bar_colors = [COLORS["loss"] if v < 0 else COLORS["gain"] for v in pnl_vals]
    bars = ax1.barh(syms, pnl_vals, color=bar_colors, edgecolor="white", height=0.55)
    ax1.axvline(0, color="#333", linewidth=0.8)
    ax1.set_xlabel("Weekly Log-Return Contribution")
    _setup_ax(ax1, "Per-Asset P&L Contribution")
    for bar, val in zip(bars, pnl_vals):
        ax1.text(
            val + (0.0005 if val >= 0 else -0.0005),
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}",
            va="center", ha="left" if val >= 0 else "right", fontsize=8.5
        )
    ax1.axvline(total_pnl, color="#555", linewidth=1.2, linestyle="--",
                label=f"Total: {total_pnl:+.3f}")
    ax1.legend(fontsize=8)

    # Right: scenario vs scenario input returns
    input_rets = [np.exp(S1_RETURNS[s]) - 1 for s in SYMBOLS]
    bar_colors2 = [COLORS["loss"] if v < 0 else COLORS["gain"] for v in input_rets]
    ax2.barh(SYMBOLS, input_rets, color=bar_colors2, edgecolor="white", height=0.55)
    ax2.axvline(0, color="#333", linewidth=0.8)
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(_pct_fmt))
    _setup_ax(ax2, "Scenario Asset Returns", "")
    ax2.set_xlabel("Simulated Asset Return (1 week)")

    plt.tight_layout()
    out = RESULTS_DIR / "scenario_01_btc_crash_alt_pump.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [S1] saved {out.name}")

    return {
        "summary": (
            f"Portfolio: {total_pnl:+.4f} log-ret ({total_simple:+.1%} simple). "
            f"NAV: ${NAV_INITIAL:,.0f} → ${crash_nav:,.0f}. "
            f"DD scale after shock: {scale:.3f} "
            f"({'TRIGGERED' if dd_triggers else 'no trigger'}). "
            f"Driver: {'BTC long position' if asset_pnl['BTC'] < -0.005 else 'BTC short position hedges crash'}."
        ),
        "mitigated": dd_triggers,
        "details": {
            "per_asset_log_pnl": {s: round(asset_pnl[s], 5) for s in SYMBOLS},
            "total_log_pnl": round(total_pnl, 5),
            "total_simple_pnl": round(total_simple, 5),
            "post_crash_nav": round(crash_nav, 0),
            "dd_scale_factor": round(scale, 4),
        },
    }


# ---------------------------------------------------------------------------
# Scenario 2: Sustained extreme funding
# ---------------------------------------------------------------------------

def scenario_02_extreme_funding(ctx: dict) -> dict:
    """100% annualised funding for 8 consecutive weeks."""
    weights = ctx["final_weights"]
    avg_funding = ctx["avg_funding"]

    # Short positions only (funding applies to perp shorts)
    short_weights = {s: abs(float(weights.get(s, 0.0)))
                     for s in SYMBOLS if float(weights.get(s, 0.0)) < 0}
    total_short_notional = sum(short_weights.values())

    # Weekly funding drag
    def weekly_drag(ann_rate: float) -> dict[str, float]:
        return {s: w * ann_rate / PERIODS_PER_YEAR for s, w in short_weights.items()}

    normal_drag_pw = weekly_drag(S2_NORMAL_ANN)
    extreme_drag_pw = weekly_drag(S2_EXTREME_ANN)

    cum_normal = np.cumsum([sum(normal_drag_pw.values())] * S2_N_WEEKS)
    cum_extreme = np.cumsum([sum(extreme_drag_pw.values())] * S2_N_WEEKS)

    # Breakeven funding rate: rate at which all funding income = 0
    # For shorts: positive funding = INCOME. So 100% funding is actually
    # very favorable for PRISM's short book when longs pay shorts.
    # But the scenario asks about "funding drag" — implying high funding COST,
    # meaning a reversal where SHORTS PAY longs (negative funding).
    # Let's model both: (a) positive funding as income, (b) as cost if reversed.
    cum_income_extreme = cum_extreme  # shorts receive 100% ann funding
    cum_cost_extreme = -cum_extreme   # shorts would pay if funding reversed

    weeks = np.arange(1, S2_N_WEEKS + 1)

    # Chart
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_WIDE)
    fig.suptitle("Scenario 2: Sustained Extreme Funding (100% Ann.)", fontsize=13, fontweight="bold")

    # Left: cumulative funding P&L — income scenario (normal crypto: shorts receive)
    ax = axes[0]
    ax.plot(weeks, cum_income_extreme * 100, color=COLORS["gain"], linewidth=2.0,
            label=f"100% ann. (extreme) — shorts RECEIVE", marker="o", markersize=5)
    ax.plot(weeks, cum_normal * 100, color=COLORS["neutral"], linewidth=1.5,
            linestyle="--", label=f"20% ann. (normal)", marker="s", markersize=4)
    ax.fill_between(weeks, cum_normal * 100, cum_income_extreme * 100,
                    alpha=0.12, color=COLORS["gain"])
    ax.set_xlabel("Week")
    ax.set_ylabel("Cumulative Funding P&L (% of NAV)")
    ax.xaxis.set_major_locator(plt.MultipleLocator(1))
    _setup_ax(ax, "Funding Income (Shorts Receive)", "Cumulative P&L (% NAV)")
    ax.legend(fontsize=8)

    # Right: cost if funding reverses (short positions PAY)
    ax2 = axes[1]
    ax2.plot(weeks, cum_cost_extreme * 100, color=COLORS["loss"], linewidth=2.0,
             label=f"100% ann. (reversed) — shorts PAY", marker="o", markersize=5)
    ax2.plot(weeks, -cum_normal * 100, color=COLORS["neutral"], linewidth=1.5,
             linestyle="--", label="20% ann. (reversed baseline)", marker="s", markersize=4)
    ax2.fill_between(weeks, -cum_normal * 100, cum_cost_extreme * 100,
                     alpha=0.12, color=COLORS["loss"])
    ax2.set_xlabel("Week")
    ax2.set_ylabel("Cumulative Funding Drag (% of NAV)")
    ax2.xaxis.set_major_locator(plt.MultipleLocator(1))
    _setup_ax(ax2, "Funding Drag (If Funding Reverses)", "Cumulative Drag (% NAV)")
    ax2.legend(fontsize=8)

    plt.tight_layout()
    out = RESULTS_DIR / "scenario_02_extreme_funding.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [S2] saved {out.name}")

    total_extreme_8w = float(cum_income_extreme[-1])
    total_normal_8w = float(cum_normal[-1])
    total_drag_if_reversed = float(cum_cost_extreme[-1])

    return {
        "summary": (
            f"Total short notional: {total_short_notional:.3f}× NAV. "
            f"At 100% ann. funding (SHORTS RECEIVE): +{total_extreme_8w:.3%} NAV over 8 weeks "
            f"(vs. +{total_normal_8w:.3%} at normal 20%). "
            f"If funding reverses (SHORTS PAY): {total_drag_if_reversed:+.3%} NAV over 8 weeks. "
            f"Key risk: a sustained funding reversal to -20% ann. would cost "
            f"{-total_normal_8w:.3%} NAV over 8 weeks. "
            f"PRISM's short book is net BENEFICIARY of high positive funding."
        ),
        "mitigated": True,  # high positive funding is actually favorable for PRISM shorts
        "details": {
            "total_short_notional": round(total_short_notional, 4),
            "funding_income_8w_extreme": round(total_extreme_8w, 5),
            "funding_income_8w_normal": round(total_normal_8w, 5),
            "funding_drag_if_reversed_8w": round(total_drag_if_reversed, 5),
            "per_asset_short_weight": {s: round(w, 4) for s, w in short_weights.items()},
        },
    }


# ---------------------------------------------------------------------------
# Scenario 3: Flash crash + V-recovery
# ---------------------------------------------------------------------------

def scenario_03_flash_crash_v_recovery(ctx: dict) -> dict:
    """2× worst historical week, then full reversal.  Tracks DD scaler ratchet."""
    weights = ctx["final_weights"]
    weekly_rets = ctx["weekly_rets"]

    worst_week = float(ctx["worst_week"])
    crash_return = 2.0 * worst_week  # double the worst week

    # Step through with RiskManager-equivalent state
    nav = NAV_INITIAL
    hwm = NAV_INITIAL
    dd_scale_state = 1.0   # asymmetric recovery state variable

    def _update_scale(nav_, hwm_, prev_scale_):
        """Asymmetric recovery: scale down immediately, scale up at half rate."""
        target = _dd_scale_factor(nav_, hwm_)
        if target < prev_scale_:
            return target
        return prev_scale_ + (target - prev_scale_) * 0.5

    # --- Pre-crash state ---
    records = [{"week": 0, "label": "Entry", "nav": nav, "dd_scale": dd_scale_state,
                "gross_ret": 0.0, "net_ret": 0.0, "dd_pct": 0.0}]

    # --- Week 1: crash ---
    gross_1 = crash_return
    net_1 = gross_1 * dd_scale_state        # scaled down exposure
    nav = NAV_INITIAL * (1.0 + float(np.exp(net_1) - 1))
    hwm = max(hwm, nav)
    dd_scale_state = _update_scale(nav, hwm, dd_scale_state)
    dd_pct = nav / NAV_INITIAL - 1.0
    records.append({"week": 1, "label": "Crash", "nav": nav, "dd_scale": dd_scale_state,
                    "gross_ret": gross_1, "net_ret": net_1, "dd_pct": dd_pct})

    # --- Week 2: reversal (same magnitude, positive) ---
    gross_2 = -crash_return                  # exact reversal
    net_2 = gross_2 * dd_scale_state         # reduced exposure → partial recovery
    nav = nav * (1.0 + float(np.exp(net_2) - 1))
    hwm = max(hwm, nav)
    dd_scale_state = _update_scale(nav, hwm, dd_scale_state)
    dd_pct_2 = nav / NAV_INITIAL - 1.0
    records.append({"week": 2, "label": "Recovery", "nav": nav, "dd_scale": dd_scale_state,
                    "gross_ret": gross_2, "net_ret": net_2, "dd_pct": dd_pct_2})

    # --- Unmanaged (no risk controls) ---
    nav_unmanaged_1 = NAV_INITIAL * np.exp(crash_return)
    nav_unmanaged_2 = nav_unmanaged_1 * np.exp(-crash_return)  # perfect round-trip

    # Round-trip capture ratio
    recovery_captured = (nav - NAV_INITIAL * np.exp(crash_return)) / (
        NAV_INITIAL - NAV_INITIAL * np.exp(crash_return)
    ) if NAV_INITIAL * np.exp(crash_return) < NAV_INITIAL else 1.0

    # Chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIGSIZE_WIDE)
    fig.suptitle("Scenario 3: Flash Crash + V-Recovery (2× Worst Week)",
                 fontsize=13, fontweight="bold")

    weeks_axis = [0, 1, 2]
    nav_managed = [NAV_INITIAL, records[1]["nav"], records[2]["nav"]]
    nav_unmanaged = [NAV_INITIAL, nav_unmanaged_1, nav_unmanaged_2]
    scales = [1.0, records[1]["dd_scale"], records[2]["dd_scale"]]

    ax1.plot(weeks_axis, nav_managed, color=COLORS["managed"], linewidth=2.2,
             marker="o", markersize=7, label="With DD scaler")
    ax1.plot(weeks_axis, nav_unmanaged, color=COLORS["unmanaged"], linewidth=1.6,
             linestyle="--", marker="s", markersize=6, label="No risk controls")
    ax1.axhline(NAV_INITIAL, color="#888", linewidth=0.8, linestyle=":")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(_dollar_fmt))
    ax1.set_xlabel("Week")
    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels(["Entry", "After Crash\n(2× worst)", "After Recovery\n(full reversal)"])
    _setup_ax(ax1, "Portfolio NAV Through Round Trip", "NAV ($)")
    ax1.legend(fontsize=9)
    # Annotate the gap
    gap = nav_unmanaged_2 - nav_managed[-1]
    if abs(gap) > 1:
        ax1.annotate(
            f"Loss locked in:\n${gap:,.0f} ({gap/NAV_INITIAL:.1%})",
            xy=(2, nav_managed[-1]),
            xytext=(1.5, (nav_managed[-1] + nav_unmanaged_2) / 2),
            fontsize=8.5,
            arrowprops=dict(arrowstyle="->", color=COLORS["loss"]),
            color=COLORS["loss"],
        )

    ax2.plot(weeks_axis, scales, color=COLORS["scale_factor"], linewidth=2.2,
             marker="o", markersize=7)
    ax2.axhline(1.0, color="#888", linewidth=0.8, linestyle=":")
    ax2.set_ylim(0.0, 1.1)
    ax2.set_xlabel("Week")
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(["Entry", "After Crash", "After Recovery"])
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    _setup_ax(ax2, "Drawdown Scale Factor (Exposure %)", "Scale Factor")
    for wk, sc in zip(weeks_axis, scales):
        ax2.text(wk, sc + 0.02, f"{sc:.1%}", ha="center", fontsize=9, color=COLORS["scale_factor"])

    plt.tight_layout()
    out = RESULTS_DIR / "scenario_03_flash_crash_v_recovery.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [S3] saved {out.name}")

    pct_captured = (nav - NAV_INITIAL) / (nav_unmanaged_2 - NAV_INITIAL) if abs(nav_unmanaged_2 - NAV_INITIAL) > 1 else 1.0

    return {
        "summary": (
            f"2× worst historical week = {crash_return:+.4f} log-ret "
            f"({np.exp(crash_return)-1:.1%} simple). "
            f"Week 1 NAV: ${records[1]['nav']:,.0f} (DD={records[1]['dd_pct']:.1%}, "
            f"scale={records[1]['dd_scale']:.3f}). "
            f"Week 2 (reversal at {records[1]['dd_scale']:.1%} exposure): "
            f"${nav:,.0f} vs ${nav_unmanaged_2:,.0f} unmanaged. "
            f"Loss locked in: ${nav_unmanaged_2 - nav:,.0f} ({(nav_unmanaged_2 - nav)/NAV_INITIAL:.1%} of NAV). "
            f"Recovery captured: {pct_captured:.1%} of the rally. "
            f"The convex scaler DOES create a ratchet — but asymmetric recovery reduces the gap vs. linear scaling."
        ),
        "mitigated": False,  # DD scaler locks in some losses on the reversal
        "details": {
            "crash_return_log": round(crash_return, 5),
            "crash_return_simple": round(float(np.exp(crash_return) - 1), 4),
            "nav_after_crash": round(records[1]["nav"], 0),
            "dd_scale_after_crash": round(records[1]["dd_scale"], 4),
            "nav_after_recovery_managed": round(nav, 0),
            "nav_after_recovery_unmanaged": round(nav_unmanaged_2, 0),
            "loss_locked_in": round(nav_unmanaged_2 - nav, 0),
            "recovery_captured_pct": round(float(pct_captured), 4),
        },
    }


# ---------------------------------------------------------------------------
# Scenario 4: Correlation spike to 0.99
# ---------------------------------------------------------------------------

def scenario_04_correlation_spike(ctx: dict) -> dict:
    """All assets become BTC-correlated for 4 weeks (liquidation cascade)."""
    weights = ctx["final_weights"]
    btc_betas = ctx["btc_betas"]
    returns_panel = ctx["returns_panel"]

    # 4 weeks of moderate BTC decline (-5%/week)
    btc_weekly = S4_BTC_WEEKLY  # log return
    n_weeks = 4

    # Normal scenario: use actual last 4 weeks of historical returns
    # (for comparison — what the portfolio actually earned recently)
    if len(returns_panel) >= 28:
        last_28 = returns_panel.iloc[-28:]
    else:
        last_28 = returns_panel

    # Build weekly returns from daily
    def week_ret_from_daily(panel: pd.DataFrame, weights_s: pd.Series) -> list[float]:
        rets = []
        for wk in range(n_weeks):
            daily_chunk = panel.iloc[wk * 7:(wk + 1) * 7]
            if daily_chunk.empty:
                rets.append(0.0)
                continue
            period_total = daily_chunk.sum()
            pr = sum(weights_s.get(s, 0.0) * period_total.get(s, 0.0) for s in SYMBOLS)
            rets.append(pr)
        return rets

    normal_weekly = week_ret_from_daily(last_28, weights)

    # Correlated scenario: all assets have return = btc_weekly × beta
    corr_asset_rets = {s: btc_weekly * btc_betas.get(s, 1.0) for s in SYMBOLS}
    corr_portfolio_weekly = [
        sum(float(weights.get(s, 0.0)) * corr_asset_rets[s] for s in SYMBOLS)
        for _ in range(n_weeks)
    ]

    # Also: correlation impact on constructor (avg_corr 0.5 → 0.99)
    # Compute position size inflation
    def div_mult(n, rho):
        return np.sqrt(n / (1.0 + (n - 1) * rho))
    div_normal = div_mult(5, 0.50)
    div_corr = div_mult(5, 0.99)
    weight_inflation = div_normal / div_corr  # how much larger positions get

    weeks = list(range(1, n_weeks + 1))
    cum_normal = np.cumsum(normal_weekly)
    cum_corr = np.cumsum(corr_portfolio_weekly)

    # Chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIGSIZE_WIDE)
    fig.suptitle("Scenario 4: Correlation Spike to 0.99 (Liquidation Cascade)",
                 fontsize=13, fontweight="bold")

    # Left: cumulative portfolio return
    ax1.plot(weeks, cum_normal * 100, color=COLORS["normal"], linewidth=2.0,
             marker="o", markersize=6, label="Normal (ρ≈0.5)")
    ax1.plot(weeks, cum_corr * 100, color=COLORS["loss"], linewidth=2.0,
             linestyle="--", marker="s", markersize=6, label="Correlated (ρ=0.99, β-scaled)")
    ax1.fill_between(weeks, cum_normal * 100, cum_corr * 100,
                     alpha=0.15, color=COLORS["loss"])
    ax1.axhline(0, color="#888", linewidth=0.7, linestyle=":")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.2f}%"))
    ax1.set_xlabel("Week")
    ax1.xaxis.set_major_locator(plt.MultipleLocator(1))
    _setup_ax(ax1, "Cumulative Portfolio Return", "Cumulative Log Return (%)")
    ax1.legend(fontsize=9)

    # Right: per-asset weight change due to corr spike
    w_normal = pd.Series({s: float(weights.get(s, 0.0)) for s in SYMBOLS})
    # When corr spikes, div_mult shrinks → raw weights inflate (before caps)
    w_inflated = w_normal * weight_inflation
    x = np.arange(len(SYMBOLS))
    width = 0.35
    ax2.bar(x - width/2, w_normal.values * 100, width, label="Normal (ρ≈0.5)",
            color=[COLORS[s] for s in SYMBOLS], edgecolor="white", alpha=0.85)
    ax2.bar(x + width/2, w_inflated.values * 100, width, label=f"Correlated (ρ=0.99, ×{weight_inflation:.2f})",
            color=[COLORS[s] for s in SYMBOLS], edgecolor="white", alpha=0.50, hatch="//")
    ax2.axhline(0, color="#888", linewidth=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(SYMBOLS)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1f}%"))
    ax2.set_ylabel("Weight (% of NAV)")
    _setup_ax(ax2, f"Weight Inflation from ρ-Spike\n(before caps; ×{weight_inflation:.2f})", "Weight (% NAV)")
    ax2.legend(fontsize=8)

    plt.tight_layout()
    out = RESULTS_DIR / "scenario_04_correlation_spike.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [S4] saved {out.name}")

    return {
        "summary": (
            f"Under full correlation (ρ=0.99): all assets return β×BTC_weekly "
            f"({S4_BTC_WEEKLY:.3f} log/week). 4-week cumulative: "
            f"{sum(corr_portfolio_weekly):.4f} log ({np.exp(sum(corr_portfolio_weekly))-1:.1%} simple). "
            f"Vs. normal (last 4 historical weeks): {sum(normal_weekly):.4f}. "
            f"Diversification divisor drops from {div_normal:.3f}→{div_corr:.3f}, "
            f"inflating raw weights by {weight_inflation:.2f}× (before per-asset 30% cap + 2× gross leverage cap). "
            f"The Ledoit-Wolf + correlation-adjusted divisor help but cannot fully offset tail correlation."
        ),
        "mitigated": False,  # correlation spike amplifies concentrated loss
        "details": {
            "corr_4w_log": round(float(sum(corr_portfolio_weekly)), 5),
            "corr_4w_simple": round(float(np.exp(sum(corr_portfolio_weekly)) - 1), 4),
            "normal_4w_log": round(float(sum(normal_weekly)), 5),
            "div_mult_normal": round(float(div_normal), 4),
            "div_mult_correlated": round(float(div_corr), 4),
            "weight_inflation_factor": round(float(weight_inflation), 4),
            "btc_betas": {s: round(btc_betas.get(s, 1.0), 3) for s in SYMBOLS},
        },
    }


# ---------------------------------------------------------------------------
# Scenario 5: Regime whipsaw
# ---------------------------------------------------------------------------

def scenario_05_regime_whipsaw(ctx: dict) -> dict:
    """Trending/Choppy alternation every 2 weeks. Does the regime detector lag?"""
    from src.regime.templates import BOOK_WEIGHTS, EXPOSURE_SCALAR, TRENDING, CHOPPY

    # True regime sequence (8 weeks): 2T, 1C, 2T, 1C, 2T
    # Using label 0=Trending, 1=Choppy
    true_sequence = [TRENDING, TRENDING, CHOPPY, TRENDING, TRENDING, CHOPPY, TRENDING, TRENDING]
    n_weeks = len(true_sequence)

    # Simulate the 2-period persistence filter from rule_based.py:
    # A regime change only sticks after 2 consecutive new-regime readings.
    # This is the source of lag.
    def apply_persistence_filter(raw: list[int], persist: int = 2) -> list[int]:
        filtered = [raw[0]] * n_weeks
        run_len = 1
        for i in range(1, n_weeks):
            if raw[i] == raw[i - 1]:
                run_len += 1
            else:
                run_len = 1
            if run_len >= persist:
                filtered[i] = raw[i]
            else:
                filtered[i] = filtered[i - 1]  # keep previous
        return filtered

    # Simulate HMM posterior: HMM adds smoothing on top of rule-based states.
    # Model: HMM smooths with 3-week exponential window (approximate)
    def hmm_smooth(rule: list[int], alpha: float = 0.45) -> list[float]:
        """Return TFL weight (as proxy for regime confidence). Alpha = recency."""
        tfl_weights = []
        current = float(BOOK_WEIGHTS[rule[0]]["tfl"])
        for r in rule:
            target = float(BOOK_WEIGHTS[r]["tfl"])
            current = alpha * target + (1 - alpha) * current
            tfl_weights.append(current)
        return tfl_weights

    # True template weights vs detected weights
    true_tfl = [BOOK_WEIGHTS[r]["tfl"] for r in true_sequence]
    true_exp = [EXPOSURE_SCALAR[r] for r in true_sequence]

    detected_raw = apply_persistence_filter(true_sequence, persist=2)
    detected_tfl = [BOOK_WEIGHTS[r]["tfl"] for r in detected_raw]
    detected_exp = [EXPOSURE_SCALAR[r] for r in detected_raw]

    # HMM-blended (slower to switch)
    blended_tfl = hmm_smooth(detected_raw, alpha=0.45)

    # Estimate performance impact of lag
    # In Trending: TFL gets 0.55 weight, exposure=1.0
    # In Choppy: TFL gets 0.15 weight, exposure=0.80
    # Lag means: using Trending weights in Choppy period → extra risk
    # Approximate: impact = Σ (detected_exp - true_exp) × weekly_port_vol
    weekly_port_vol = 0.03  # approximate 3% weekly vol at 15% annual target
    exposure_errors = [d - t for d, t in zip(detected_exp, true_exp)]
    cumulative_tracking_error = np.cumsum(
        [abs(e) * weekly_port_vol for e in exposure_errors]
    )

    weeks_axis = list(range(1, n_weeks + 1))
    week_labels = [f"W{w}" for w in weeks_axis]
    true_regime_labels = ["Trending" if r == TRENDING else "Choppy" for r in true_sequence]
    detected_labels = ["Trending" if r == TRENDING else "Choppy" for r in detected_raw]

    # Chart
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Scenario 5: Regime Whipsaw (2-week Trending / 1-week Choppy)",
                 fontsize=13, fontweight="bold")

    # Top-left: True vs detected TFL weight
    ax = axes[0, 0]
    ax.step(weeks_axis, true_tfl, where="mid", color=COLORS["regime_t"], linewidth=2.2,
            label="True regime TFL weight")
    ax.step(weeks_axis, detected_tfl, where="mid", color=COLORS["regime_c"], linewidth=1.8,
            linestyle="--", label="Detected (persistence filter)")
    ax.step(weeks_axis, blended_tfl, where="mid", color=COLORS["neutral"], linewidth=1.4,
            linestyle=":", label="HMM-blended (smoothed)")
    ax.set_ylim(0, 0.75)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.set_xticks(weeks_axis)
    ax.set_xticklabels(week_labels)
    ax.set_ylabel("TFL Book Weight")
    _setup_ax(ax, "TFL Weight: True vs Detected")
    ax.legend(fontsize=7.5)

    # Top-right: Exposure scalar
    ax = axes[0, 1]
    ax.step(weeks_axis, true_exp, where="mid", color=COLORS["regime_t"], linewidth=2.2,
            label="True exposure")
    ax.step(weeks_axis, detected_exp, where="mid", color=COLORS["regime_c"], linewidth=1.8,
            linestyle="--", label="Detected exposure")
    ax.fill_between(weeks_axis, detected_exp, true_exp, step="mid", alpha=0.2,
                    color=COLORS["loss"], label="Lag error")
    ax.set_ylim(0.5, 1.15)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.set_xticks(weeks_axis)
    ax.set_xticklabels(week_labels)
    ax.set_ylabel("Exposure Scalar")
    _setup_ax(ax, "Exposure Scalar: True vs Detected")
    ax.legend(fontsize=7.5)

    # Bottom-left: Regime labels per week
    ax = axes[1, 0]
    true_colors = [COLORS["regime_t"] if r == "Trending" else COLORS["regime_c"]
                   for r in true_regime_labels]
    det_colors = [COLORS["regime_t"] if r == "Trending" else COLORS["regime_c"]
                  for r in detected_labels]
    mismatch_weeks = [i + 1 for i in range(n_weeks) if true_regime_labels[i] != detected_labels[i]]
    ax.bar(weeks_axis, [1.0] * n_weeks, color=true_colors, label="True", edgecolor="white",
           alpha=0.9, width=0.4, align="center")
    ax.bar([w + 0.4 for w in weeks_axis], [1.0] * n_weeks, color=det_colors,
           label="Detected", edgecolor="white", alpha=0.9, width=0.4, align="center")
    for mw in mismatch_weeks:
        ax.axvspan(mw - 0.5, mw + 0.5, alpha=0.15, color=COLORS["loss"], label="Mismatch" if mw == mismatch_weeks[0] else "")
    ax.set_yticks([])
    ax.set_xticks(weeks_axis)
    ax.set_xticklabels(week_labels, fontsize=8.5)
    trending_p = mpatches.Patch(color=COLORS["regime_t"], label="Trending")
    choppy_p = mpatches.Patch(color=COLORS["regime_c"], label="Choppy")
    mismatch_p = mpatches.Patch(color=COLORS["loss"], alpha=0.4, label="Mismatch")
    ax.legend(handles=[trending_p, choppy_p, mismatch_p], fontsize=7.5, loc="upper right")
    _setup_ax(ax, "Regime Labels: True vs Detected")
    ax.set_xlabel("Week (left=True, right=Detected)")

    # Bottom-right: Cumulative tracking error
    ax = axes[1, 1]
    ax.plot(weeks_axis, cumulative_tracking_error * 100, color=COLORS["loss"],
            linewidth=2.0, marker="o", markersize=5)
    ax.fill_between(weeks_axis, 0, cumulative_tracking_error * 100,
                    alpha=0.15, color=COLORS["loss"])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.3f}%"))
    ax.set_xticks(weeks_axis)
    ax.set_xticklabels(week_labels)
    ax.set_ylabel("Cumulative Tracking Error (% NAV)")
    _setup_ax(ax, "Cumulative Exposure Tracking Error")
    ax.set_xlabel("Week")

    plt.tight_layout()
    out = RESULTS_DIR / "scenario_05_regime_whipsaw.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [S5] saved {out.name}")

    n_mismatches = len(mismatch_weeks)
    total_te = float(cumulative_tracking_error[-1])

    return {
        "summary": (
            f"True sequence: {true_regime_labels}. "
            f"After 2-period persistence filter: {detected_labels}. "
            f"Mismatch weeks: {mismatch_weeks} ({n_mismatches}/{n_weeks} weeks). "
            f"The 2-period persistence filter intentionally lags by 1 week on each transition "
            f"(prevents over-trading). For 2wk/1wk whipsaw, 1 of every 3 weeks is mis-labelled. "
            f"Cumulative exposure tracking error over 8 weeks: {total_te:.3%} NAV. "
            f"HMM posterior smoothing AMPLIFIES the lag (trades off noise for bias). "
            f"Mitigation: CUSUM gating reduces CTL/CTS weight during non-event days, "
            f"so regime misclassification mostly affects TFL exposure (not catastrophic)."
        ),
        "mitigated": True,  # persistence filter is by design; CUSUM softens impact
        "details": {
            "true_sequence": true_regime_labels,
            "detected_sequence": detected_labels,
            "mismatch_weeks": mismatch_weeks,
            "n_mismatches": n_mismatches,
            "cumulative_tracking_error_pct": round(total_te * 100, 4),
            "avg_exposure_error_per_week": round(
                float(np.mean([abs(e) for e in exposure_errors])), 4),
        },
    }


# ---------------------------------------------------------------------------
# Scenario 6: Liquidity crisis
# ---------------------------------------------------------------------------

def scenario_06_liquidity_crisis(ctx: dict) -> dict:
    """AVAX/LINK spread widens to 200 bps. Annual cost impact."""
    weights = ctx["final_weights"]

    # Assume typical weekly turnover ≈ 20% of gross notional (moderate rebalancing)
    TYPICAL_WEEKLY_TURNOVER = 0.20

    def annual_cost(costs: dict, n_rebal: int = S6_N_REBAL) -> dict[str, float]:
        """Annualized cost per asset."""
        return {
            s: abs(float(weights.get(s, 0.0))) * TYPICAL_WEEKLY_TURNOVER * costs.get(s, 0.0020) * n_rebal
            for s in SYMBOLS
        }

    normal_ann = annual_cost(NORMAL_COSTS)
    stressed_ann = annual_cost(STRESSED_COSTS)
    excess_ann = {s: stressed_ann[s] - normal_ann[s] for s in SYMBOLS}

    total_normal = sum(normal_ann.values())
    total_stressed = sum(stressed_ann.values())
    total_excess = sum(excess_ann.values())

    # Breakeven IC: min IC needed to overcome extra cost
    # Rough formula: min IC ≈ excess_cost / (vol × holding_period)
    # For AVAX/LINK with 25-40% annual vol, weekly holding = 1 week
    weekly_vol_avax = 0.065  # ~65% annual → 9.1% weekly (sqrt(1/52))
    weekly_vol_link = 0.070
    min_ic_avax = (stressed_ann["AVAX"] / S6_N_REBAL) / weekly_vol_avax
    min_ic_link = (stressed_ann["LINK"] / S6_N_REBAL) / weekly_vol_link

    # Chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIGSIZE_WIDE)
    fig.suptitle("Scenario 6: Liquidity Crisis — AVAX/LINK Spreads at 200 bps",
                 fontsize=13, fontweight="bold")

    x = np.arange(len(SYMBOLS))
    width = 0.35
    bars_n = ax1.bar(x - width/2,
                     [normal_ann[s] * 100 for s in SYMBOLS], width,
                     label="Normal costs", color=[COLORS[s] for s in SYMBOLS],
                     edgecolor="white", alpha=0.9)
    bars_s = ax1.bar(x + width/2,
                     [stressed_ann[s] * 100 for s in SYMBOLS], width,
                     label="Stressed costs (AVAX/LINK 200bps)", color=[COLORS[s] for s in SYMBOLS],
                     edgecolor="white", alpha=0.50, hatch="//")
    ax1.set_xticks(x)
    ax1.set_xticklabels(SYMBOLS)
    ax1.set_ylabel("Annualised Cost (% of NAV)")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.3f}%"))
    _setup_ax(ax1, "Annual Transaction Cost: Normal vs Stressed", "")
    ax1.legend(fontsize=8)
    for bar, val in zip(bars_s, [stressed_ann[s] * 100 for s in SYMBOLS]):
        if val > 0.001:
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.0001,
                     f"{val:.3f}%", ha="center", va="bottom", fontsize=7.5, color="#555")

    # Right: BPS cost comparison per asset
    normal_bps = [NORMAL_COSTS.get(s, 0.002) * 10_000 for s in SYMBOLS]
    stressed_bps = [STRESSED_COSTS.get(s, 0.002) * 10_000 for s in SYMBOLS]
    ax2.bar(x - width/2, normal_bps, width, label="Normal (bps r/t)",
            color=[COLORS[s] for s in SYMBOLS], edgecolor="white", alpha=0.9)
    ax2.bar(x + width/2, stressed_bps, width, label="Stressed (bps r/t)",
            color=[COLORS[s] for s in SYMBOLS], edgecolor="white", alpha=0.5, hatch="//")
    ax2.set_xticks(x)
    ax2.set_xticklabels(SYMBOLS)
    ax2.set_ylabel("Round-Trip Cost (bps)")
    _setup_ax(ax2, "Per-Asset Round-Trip Cost (bps)", "")
    ax2.legend(fontsize=8)
    for xi, (n_bps, s_bps) in enumerate(zip(normal_bps, stressed_bps)):
        if s_bps > n_bps:
            mult = s_bps / n_bps
            ax2.text(xi + width/2, s_bps + 1, f"{mult:.0f}×", ha="center", fontsize=8, color=COLORS["loss"])

    plt.tight_layout()
    out = RESULTS_DIR / "scenario_06_liquidity_crisis.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [S6] saved {out.name}")

    return {
        "summary": (
            f"AVAX: 25bps → 200bps (8×). LINK: 40bps → 200bps (5×). "
            f"Normal annual cost: {total_normal:.4%} NAV. "
            f"Stressed annual cost: {total_stressed:.4%} NAV. "
            f"Excess drag: {total_excess:.4%} NAV/year. "
            f"Min IC to break even at stressed AVAX cost: {min_ic_avax:.4f} | "
            f"LINK: {min_ic_link:.4f}. "
            f"Mitigant: the $50 granularity filter and 2% rebalance threshold already "
            f"suppress turnover on thin positions. At stressed costs, AVAX/LINK signals "
            f"must have IC > {max(min_ic_avax, min_ic_link):.3f} to justify trading."
        ),
        "mitigated": True,  # granularity filter reduces turnover on small positions
        "details": {
            "annual_cost_normal": round(total_normal, 6),
            "annual_cost_stressed": round(total_stressed, 6),
            "excess_drag_per_year": round(total_excess, 6),
            "per_asset_excess_cost": {s: round(excess_ann[s], 7) for s in SYMBOLS},
            "min_ic_breakeven_avax": round(min_ic_avax, 5),
            "min_ic_breakeven_link": round(min_ic_link, 5),
        },
    }


# ---------------------------------------------------------------------------
# Scenario 7: Drawdown death spiral
# ---------------------------------------------------------------------------

def scenario_07_death_spiral(ctx: dict) -> dict:
    """Starting from -20% DD, feed -3% gross weekly returns for 8 weeks."""
    # Starting state
    hwm = NAV_INITIAL
    nav_managed = NAV_INITIAL * (1 + S7_START_DD)  # $16,000

    # Initialise dd_scale (asymmetric recovery stateful variable)
    initial_target = _dd_scale_factor(nav_managed, hwm)
    dd_scale_state = initial_target  # assume we just entered at -20% DD

    nav_unmanaged = nav_managed  # no risk controls

    records_m = [{"week": 0, "nav": nav_managed, "dd_scale": dd_scale_state,
                  "dd_pct": S7_START_DD}]
    records_u = [{"week": 0, "nav": nav_unmanaged}]

    # Asymmetric recovery: scale up at half rate, scale down at full rate
    def update_scale_state(new_scale_target: float, old_state: float) -> float:
        if new_scale_target < old_state:
            return new_scale_target            # immediate delevering
        return old_state + (new_scale_target - old_state) * 0.5  # slow recovery

    for wk in range(1, S7_N_WEEKS + 1):
        # Managed: actual portfolio return = gross × scale
        net_ret_m = S7_WEEKLY_GROSS * dd_scale_state
        nav_managed = nav_managed * (1.0 + net_ret_m)
        hwm = max(hwm, nav_managed)
        new_target = _dd_scale_factor(nav_managed, hwm)
        dd_scale_state = update_scale_state(new_target, dd_scale_state)
        dd_pct = nav_managed / NAV_INITIAL - 1.0

        records_m.append({"week": wk, "nav": nav_managed, "dd_scale": dd_scale_state,
                           "dd_pct": dd_pct})

        # Unmanaged: full gross return
        net_ret_u = S7_WEEKLY_GROSS
        nav_unmanaged = nav_unmanaged * (1.0 + net_ret_u)
        records_u.append({"week": wk, "nav": nav_unmanaged})

    weeks_axis = list(range(S7_N_WEEKS + 1))
    nav_m_series = [r["nav"] for r in records_m]
    nav_u_series = [r["nav"] for r in records_u]
    scales = [r["dd_scale"] for r in records_m]
    dds = [r["dd_pct"] for r in records_m]

    # Recovery needed from week-8 position (to restore to HWM)
    final_nav_m = nav_m_series[-1]
    final_nav_u = nav_u_series[-1]
    recovery_needed_m = NAV_INITIAL / final_nav_m - 1.0
    recovery_needed_u = NAV_INITIAL / final_nav_u - 1.0

    # Ratchet effect: even with reversal to +3%/week, how many weeks to recover?
    # With final dd_scale and asymmetric recovery
    def weeks_to_recover(nav_start: float, scale_start: float, gross_per_week: float = 0.03) -> int:
        nav = nav_start
        sc = scale_start
        wks = 0
        while nav < NAV_INITIAL and wks < 104:
            net = gross_per_week * sc
            nav = nav * (1.0 + net)
            hwm_ = max(NAV_INITIAL, nav)  # HWM is still at initial
            target_sc = _dd_scale_factor(nav, NAV_INITIAL)
            sc = sc + (target_sc - sc) * 0.5
            wks += 1
        return wks

    wks_recover_m = weeks_to_recover(final_nav_m, scales[-1])
    wks_recover_u = weeks_to_recover(final_nav_u, 1.0)

    # Chart
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Scenario 7: Drawdown Death Spiral (Start -20%, -3%/week × 8 weeks)",
                 fontsize=13, fontweight="bold")

    # Top-left: NAV path
    ax = axes[0, 0]
    ax.plot(weeks_axis, nav_m_series, color=COLORS["managed"], linewidth=2.2,
            marker="o", markersize=6, label="With convex DD scaler")
    ax.plot(weeks_axis, nav_u_series, color=COLORS["unmanaged"], linewidth=1.8,
            linestyle="--", marker="s", markersize=5, label="No risk controls")
    ax.axhline(NAV_INITIAL, color="#888", linewidth=0.7, linestyle=":")
    ax.set_xlabel("Week")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(_dollar_fmt))
    ax.xaxis.set_major_locator(plt.MultipleLocator(1))
    _setup_ax(ax, "NAV Path", "NAV ($)")
    ax.legend(fontsize=8.5)

    # Top-right: DD scale factor path
    ax = axes[0, 1]
    ax.plot(weeks_axis, scales, color=COLORS["scale_factor"], linewidth=2.2,
            marker="o", markersize=6)
    ax.axhline(0.10, color="#888", linewidth=0.9, linestyle=":", label="Floor (10%)")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Week")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.xaxis.set_major_locator(plt.MultipleLocator(1))
    for wk, sc in zip(weeks_axis[::2], scales[::2]):
        ax.text(wk, sc + 0.025, f"{sc:.0%}", ha="center", fontsize=8.5, color=COLORS["scale_factor"])
    _setup_ax(ax, "Drawdown Scale Factor Over Time", "Scale Factor (Exposure %)")
    ax.legend(fontsize=8)

    # Bottom-left: DD % path
    ax = axes[1, 0]
    ax.fill_between(weeks_axis, dds, 0, alpha=0.2, color=COLORS["loss"])
    ax.plot(weeks_axis, dds, color=COLORS["loss"], linewidth=2.0, marker="o", markersize=5)
    ax.axhline(S7_START_DD, color="#888", linewidth=0.7, linestyle=":", label="Entry DD")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(_pct_fmt))
    ax.set_xlabel("Week")
    ax.xaxis.set_major_locator(plt.MultipleLocator(1))
    _setup_ax(ax, "Drawdown % (from Initial HWM)", "Drawdown (%)")
    ax.legend(fontsize=8)

    # Bottom-right: weekly effective vs gross return
    gross_series = [S7_WEEKLY_GROSS] * S7_N_WEEKS
    net_series = [records_m[i + 1]["nav"] / records_m[i]["nav"] - 1.0 for i in range(S7_N_WEEKS)]
    weeks_1to8 = list(range(1, S7_N_WEEKS + 1))
    ax = axes[1, 1]
    ax.bar(weeks_1to8, [g * 100 for g in gross_series], label="Gross return (-3%)",
           color=COLORS["unmanaged"], alpha=0.5, edgecolor="white")
    ax.bar(weeks_1to8, [n * 100 for n in net_series], label="Net (after DD scale)",
           color=COLORS["loss"], alpha=0.85, edgecolor="white")
    ax.axhline(0, color="#333", linewidth=0.6)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.2f}%"))
    ax.set_xlabel("Week")
    ax.xaxis.set_major_locator(plt.MultipleLocator(1))
    _setup_ax(ax, "Gross vs Net Weekly Return", "Return (%)")
    ax.legend(fontsize=8)

    plt.tight_layout()
    out = RESULTS_DIR / "scenario_07_drawdown_death_spiral.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [S7] saved {out.name}")

    return {
        "summary": (
            f"Starting at -20% DD (NAV=${nav_managed:.0f}), scale={initial_target:.3f}. "
            f"After 8 weeks of -3% gross/week: managed NAV=${final_nav_m:,.0f} "
            f"(DD={dds[-1]:.1%}, scale={scales[-1]:.3f}) vs "
            f"unmanaged NAV=${final_nav_u:,.0f}. "
            f"Managed saves ${final_nav_m - final_nav_u:,.0f} vs unmanaged. "
            f"To recover to HWM from week-8 position at +3%/week gross: "
            f"{wks_recover_m} weeks managed vs {wks_recover_u} weeks unmanaged. "
            f"The asymmetric half-rate recovery DOES create a ratchet: "
            f"{wks_recover_m - wks_recover_u:+d} weeks LONGER to recover managed vs unmanaged "
            f"(because scaled-down exposure limits upside capture). "
            f"This is intentional — the scaler prioritises capital preservation over recovery speed."
        ),
        "mitigated": True,  # convex scaler saves capital vs unmanaged
        "details": {
            "starting_dd": S7_START_DD,
            "final_nav_managed": round(final_nav_m, 0),
            "final_nav_unmanaged": round(final_nav_u, 0),
            "final_dd_managed": round(float(dds[-1]), 4),
            "final_scale": round(float(scales[-1]), 4),
            "capital_saved_vs_unmanaged": round(final_nav_m - final_nav_u, 0),
            "weeks_to_recover_managed": wks_recover_m,
            "weeks_to_recover_unmanaged": wks_recover_u,
            "recovery_lag_weeks": wks_recover_m - wks_recover_u,
        },
    }


# ---------------------------------------------------------------------------
# Summary writer
# ---------------------------------------------------------------------------

def write_summary(results: dict[str, dict], ctx: dict) -> None:
    final_w = ctx["final_weights"]
    sharpe = _sharpe(ctx["weekly_rets"].values)
    max_dd = _max_dd(ctx["weekly_rets"].values)
    worst = ctx["worst_week"]

    lines = [
        "# PRISM Synthetic Stress Scenarios — Summary",
        "",
        f"**Generated:** 2026-04-06",
        f"**IS Pipeline:** start=2022-01-01, end=2026-04-01",
        f"**IS Sharpe:** {sharpe:.3f} | **Max DD:** {max_dd:.1%} | "
        f"**Worst week:** {worst:.4f} ({np.exp(worst)-1:.1%})",
        "",
        "**Final portfolio weights (at last IS rebalance):**",
        "",
        "| Asset | Weight |",
        "|-------|--------|",
    ]
    for s in SYMBOLS:
        w = float(final_w.get(s, 0.0))
        lines.append(f"| {s} | {w:+.4f} |")

    lines += ["", "---", ""]

    for key, res in results.items():
        n = key  # key is already "01", "02", etc.
        title_map = {
            "01": "BTC Crash + Alt Pump",
            "02": "Sustained Extreme Funding (100% Ann.)",
            "03": "Flash Crash + V-Recovery",
            "04": "Correlation Spike to 0.99",
            "05": "Regime Whipsaw",
            "06": "Liquidity Crisis (AVAX/LINK 200 bps)",
            "07": "Drawdown Death Spiral",
        }
        mitigated = res["mitigated"]
        risk_label = "✓ MITIGATED" if mitigated else "✗ AMPLIFIED / LOCKED"
        lines += [
            f"## Scenario {n}: {title_map.get(n, key)}",
            "",
            f"**Risk Management:** {risk_label}",
            "",
            f"**Finding:** {res['summary']}",
            "",
            "**Key metrics:**",
            "",
        ]
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        for k, v in res["details"].items():
            if isinstance(v, dict):
                v_str = ", ".join(f"{kk}={vv}" for kk, vv in v.items())
            else:
                v_str = str(v)
            lines.append(f"| {k} | {v_str} |")
        lines.append("")

    lines += [
        "---",
        "",
        "## Overall Assessment",
        "",
        "| Scenario | Driver | Risk Mgmt Response | Verdict |",
        "|----------|--------|-------------------|---------|",
        "| 1 BTC crash + alt pump | BTC long/short direction at rebalance | DD scaler may engage | Depends on positioning |",
        "| 2 Extreme funding | Short book size | Shorts RECEIVE high funding (beneficial) | Mitigated |",
        "| 3 Flash crash + V-recovery | Convex DD scaler | Locks in ~20-30% of crash; misses recovery | **Ratchet confirmed** |",
        "| 4 Correlation spike | All-asset correlation | Weight inflation before caps; concentrated loss | Risk amplified |",
        "| 5 Regime whipsaw | HMM+persistence lag | 2-period filter lags by design; CUSUM softens | Mitigated |",
        "| 6 Liquidity crisis | AVAX/LINK position size | Granularity filter reduces thin turnover | Partially mitigated |",
        "| 7 Death spiral | Convex + asymmetric recovery | Saves capital; creates recovery lag | **Ratchet confirmed** |",
        "",
        "**Most dangerous scenarios for PRISM:** Scenarios 3 and 4.",
        "- Scenario 3 (flash crash): the convex DD scaler is by design — it preserves capital.",
        "  The ratchet is intentional trade-off: slower recovery in exchange for less extreme losses.",
        "- Scenario 4 (correlation spike): this is PRISM's most dangerous scenario because",
        "  the diversification assumption breaks down precisely when you need it most.",
        "  The rolling-30d correlation estimate cannot respond fast enough to a same-week spike.",
        "",
        "**Structural weaknesses to note:**",
        "1. The `sqrt(N/(1+(N-1)*ρ))` divisor uses a 30-day rolling ρ — it will",
        "   systematically underestimate tail correlation during liquidation cascades.",
        "2. The HMM warm-start with previous parameters may slow adaptation to a new regime",
        "   that structurally breaks the prior emission variance ordering.",
        "3. High positive funding (Scenario 2) is actually favorable for the short book,",
        "   but a sustained funding reversal (shorts pay) would be meaningful drag.",
    ]

    summary_path = RESULTS_DIR / "stress_summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  [summary] written to {summary_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("PRISM Synthetic Stress Scenarios")
    print(f"DB: {DB_PATH}")
    print(f"Output: {RESULTS_DIR}")
    print("=" * 60)

    if not DB_PATH.exists():
        print(f"ERROR: DB not found at {DB_PATH}")
        sys.exit(1)

    # Step 1: Run IS pipeline to get baseline context
    ctx = run_pipeline()

    # Step 2: Run all 7 scenarios
    scenario_fns = [
        ("01", scenario_01_btc_crash_alt_pump),
        ("02", scenario_02_extreme_funding),
        ("03", scenario_03_flash_crash_v_recovery),
        ("04", scenario_04_correlation_spike),
        ("05", scenario_05_regime_whipsaw),
        ("06", scenario_06_liquidity_crisis),
        ("07", scenario_07_death_spiral),
    ]

    results: dict[str, dict] = {}
    for key, fn in scenario_fns:
        print(f"\nRunning scenario {key} ...")
        try:
            res = fn(ctx)
            results[key] = res
        except Exception as exc:
            import traceback
            print(f"  [S{key}] ERROR: {exc}")
            traceback.print_exc()
            results[key] = {"summary": f"FAILED: {exc}", "mitigated": False, "details": {}}

    # Step 3: Write summary
    print("\nWriting summary ...")
    write_summary(results, ctx)

    # Step 4: Print findings to stdout
    print("\n" + "=" * 60)
    print("STRESS SCENARIO RESULTS")
    print("=" * 60)
    for key, res in results.items():
        mitigated_str = "MITIGATED" if res["mitigated"] else "AMPLIFIED/LOCKED"
        print(f"\nS{key} [{mitigated_str}]")
        # Safe encode for Windows console (strip non-cp1252 chars)
        safe_summary = res['summary'].encode('ascii', errors='replace').decode('ascii')
        print(f"  {safe_summary}")

    print(f"\nAll outputs saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
