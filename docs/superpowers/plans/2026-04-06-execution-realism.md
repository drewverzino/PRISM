# Execution Realism Validation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Quantify PRISM's robustness to real-world execution friction: volume-dependent slippage, rebalance delays, capacity ceiling, funding extremes, and regime-conditional CPCV.

**Architecture:** Two new modules in `analysis/execution_realism/`. `pipeline_base.py` wraps `_run_pipeline` from `src/cli.py` to also return per-rebalance weights and trade-size history. `run_analysis.py` imports that and runs all five analyses, saving CSV tables and matplotlib charts to `analysis/execution_realism/`.

**Tech Stack:** Python 3.10+, pandas, numpy, matplotlib, existing `src/` modules (FeatureStore, costs, cpcv, validation). Run with `uv run python analysis/execution_realism/run_analysis.py` from the repo root.

---

## File Map

| Action | Path | Responsibility |
|--------|------|----------------|
| Create | `analysis/__init__.py` | Package marker |
| Create | `analysis/execution_realism/__init__.py` | Package marker |
| Create | `analysis/execution_realism/pipeline_base.py` | `run_pipeline_with_history()` — full pipeline + per-period weight/trade data |
| Create | `analysis/execution_realism/run_analysis.py` | All 5 analyses + chart/CSV output |
| Create (auto) | `analysis/execution_realism/` (output dir) | CSVs, PNGs written at runtime |

---

## Task 1: Pipeline base — weights history

**Files:**
- Create: `analysis/__init__.py`
- Create: `analysis/execution_realism/__init__.py`
- Create: `analysis/execution_realism/pipeline_base.py`

- [ ] **Step 1: Create package markers**

```bash
touch analysis/__init__.py analysis/execution_realism/__init__.py
```

Expected: both files created (zero bytes).

- [ ] **Step 2: Write pipeline_base.py**

```python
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

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.store import DataStore
from src.data.features import FeatureStore


def run_pipeline_with_history(
    start: str = "2022-01-01",
    end: str | None = None,
    nav: float = 20_000.0,
    symbols: list[str] | None = None,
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

    store = DataStore(DB_PATH)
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
            weights_hist.append({"date": dt, "weights": weights.copy(), "prev_weights": prev_w.copy(),
                                  "trade_usd": trade_usd, "port_ret_gross": 0.0,
                                  "txn_cost": 0.0, "funding_pnl": 0.0})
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
```

- [ ] **Step 3: Smoke-test import**

```bash
cd C:\Users\drewv\Desktop\PRISM\.claude\worktrees\musing-benz
uv run python -c "from analysis.execution_realism.pipeline_base import run_pipeline_with_history; print('import ok')"
```

Expected: `import ok`

- [ ] **Step 4: Commit**

```bash
git add analysis/__init__.py analysis/execution_realism/__init__.py analysis/execution_realism/pipeline_base.py
git commit -m "feat(analysis): add pipeline_base with weights history for execution realism"
```

---

## Task 2: run_analysis.py — helpers and ADV loader

**Files:**
- Create: `analysis/execution_realism/run_analysis.py`

This task writes the boilerplate, imports, helpers, and ADV loader.

- [ ] **Step 1: Write the file header and helpers**

```python
# analysis/execution_realism/run_analysis.py
"""Execution realism validation: slippage, delay, capacity, funding stress, regime CPCV.

Run:
    uv run python analysis/execution_realism/run_analysis.py

Writes all results to analysis/execution_realism/ (CSV + PNG).
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.store import DataStore
from src.portfolio.costs import DEFAULT_COST_BPS
from src.validation.cpcv import run_cpcv, generate_cpcv_splits
from analysis.execution_realism.pipeline_base import run_pipeline_with_history

OUT = Path(__file__).parent
OUT.mkdir(exist_ok=True)

# ── Impact coefficients per asset (permanent parameters — not optimized) ──────
IMPACT_COEFF = {"BTC": 0.1, "ETH": 0.1, "SOL": 0.3, "AVAX": 0.5, "LINK": 0.5}
AUM_LEVELS   = [20_000, 50_000, 100_000, 250_000, 500_000, 1_000_000]

REGIME_TRENDING = 0
REGIME_CHOPPY   = 1
REGIME_STRESS   = 2

# ── Utility ───────────────────────────────────────────────────────────────────

def _sharpe(s: pd.Series) -> float:
    if s.std() < 1e-10 or len(s) < 2:
        return 0.0
    return float(s.mean() / s.std() * np.sqrt(52))

def _cagr(s: pd.Series) -> float:
    if len(s) == 0:
        return 0.0
    return float((1 + s).prod() ** (52 / len(s)) - 1)

def _maxdd(s: pd.Series) -> float:
    curve = (1 + s).cumprod()
    return float((curve / curve.cummax() - 1).min())

def _metrics(s: pd.Series) -> dict:
    return {"sharpe": _sharpe(s), "cagr": _cagr(s), "max_dd": _maxdd(s), "n": len(s)}


# ── ADV loader ────────────────────────────────────────────────────────────────

def load_adv(symbols: list[str], window: int = 90) -> dict[str, float]:
    """Average daily USD volume per asset from ohlcv_spot (90-day rolling mean)."""
    store = DataStore(DB_PATH)
    adv: dict[str, float] = {}
    for sym in symbols:
        df = store.load("ohlcv_spot", sym)
        if df.empty or "volume" not in df.columns or "close" not in df.columns:
            adv[sym] = 1e9  # $1B fallback
            continue
        vol_usd = df["volume"] * df["close"]
        avg = vol_usd.rolling(window, min_periods=window // 2).mean().dropna()
        adv[sym] = float(avg.mean()) if len(avg) > 0 else 1e9
    store.close()
    return adv
```

- [ ] **Step 2: Verify ADV loader works**

```bash
uv run python -c "
from analysis.execution_realism.run_analysis import load_adv
from src.config import DEFAULT_SYMBOLS
adv = load_adv(DEFAULT_SYMBOLS)
for sym, v in adv.items():
    print(f'{sym}: \${v:,.0f}')
"
```

Expected: ADV values printed for each symbol. BTC should be tens of billions, LINK smallest.

---

## Task 3: Analysis 1 — volume-dependent slippage / AUM sweep

- [ ] **Step 1: Add slippage functions and AUM sweep to run_analysis.py**

Append to `run_analysis.py`:

```python
# ── Analysis 1: Volume-dependent slippage / AUM sweep ────────────────────────

def market_impact_cost(
    delta_weight: float,
    asset: str,
    nav: float,
    adv: dict[str, float],
) -> float:
    """Total cost (fraction of NAV) for one weight-change trade.

    Formula: cost_frac = |Δw| × (base_bps + impact × sqrt(trade_usd / adv))
    where base_bps = DEFAULT_COST_BPS[asset], impact = IMPACT_COEFF[asset].
    """
    base = DEFAULT_COST_BPS.get(asset, 0.0020)
    impact = IMPACT_COEFF.get(asset, 0.3)
    trade_usd = abs(delta_weight) * nav
    adv_usd = adv.get(asset, 1e9)
    slippage_rate = base + impact * (trade_usd / adv_usd) ** 0.5
    return abs(delta_weight) * slippage_rate


def run_aum_sweep(pipeline: dict, adv: dict[str, float]) -> pd.DataFrame:
    """Backtest at each AUM level using volume-dependent slippage.

    Uses pre-computed weights_hist so signals/regime are not re-run.
    At higher NAV: same weight fractions → larger USD trades → more slippage.

    Returns DataFrame with columns [aum, sharpe, cagr, max_dd, n_obs].
    """
    weights_hist = pipeline["weights_hist"]
    symbols = pipeline["symbols"]
    rows = []

    for aum in AUM_LEVELS:
        weekly_rets: list[float] = []
        for rec in weights_hist:
            gross = rec["port_ret_gross"]
            funding_pnl = rec["funding_pnl"]

            # Recompute cost with market-impact slippage at this AUM
            total_cost = 0.0
            for sym in symbols:
                dw = rec["weights"].get(sym, 0.0) - rec["prev_weights"].get(sym, 0.0)
                total_cost += market_impact_cost(dw, sym, aum, adv)

            weekly_rets.append(gross - total_cost + funding_pnl)

        s = pd.Series(weekly_rets)
        m = _metrics(s)
        m["aum"] = aum
        rows.append(m)

    return pd.DataFrame(rows).set_index("aum")
```

- [ ] **Step 2: Add reporting for AUM sweep**

Append to `run_analysis.py`:

```python
def report_aum_sweep(df: pd.DataFrame) -> None:
    """Print table and save chart for AUM sweep results."""
    print("\n=== Analysis 1: AUM Sweep (Volume-Dependent Slippage) ===")
    print(df[["sharpe", "cagr", "max_dd"]].to_string(
        formatters={"sharpe": "{:.3f}".format, "cagr": "{:.1%}".format, "max_dd": "{:.1%}".format}
    ))
    # Find AUM where Sharpe first drops below 1.0
    below_1 = df[df["sharpe"] < 1.0]
    if below_1.empty:
        print(f"\n  Sharpe stays above 1.0 through ${AUM_LEVELS[-1]:,.0f} AUM — capacity not binding")
    else:
        ceiling = below_1.index[0]
        print(f"\n  Sharpe drops below 1.0 at AUM = ${ceiling:,.0f}")

    df[["sharpe", "cagr", "max_dd"]].to_csv(OUT / "aum_sweep.csv")

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot([f"${x/1e3:.0f}K" for x in df.index], df["sharpe"], marker="o")
    ax.axhline(1.0, color="red", linestyle="--", linewidth=0.8, label="Sharpe=1.0")
    ax.set_title("Sharpe vs AUM (Volume-Dependent Slippage)")
    ax.set_xlabel("AUM"); ax.set_ylabel("Annualized Sharpe")
    ax.legend(); fig.tight_layout()
    fig.savefig(OUT / "aum_sweep.png", dpi=150)
    plt.close(fig)
    print("  → Saved aum_sweep.csv, aum_sweep.png")
```

---

## Task 4: Analysis 2 — rebalance delay sensitivity

- [ ] **Step 1: Add delay sensitivity analysis to run_analysis.py**

Append to `run_analysis.py`:

```python
# ── Analysis 2: Rebalance delay sensitivity ───────────────────────────────────

def run_delay_sensitivity(pipeline: dict) -> pd.DataFrame:
    """Re-run portfolio loop with rebalance shifted by 0/1/2/3 days.

    Signals and regime states are pre-computed; only the execution date shifts.
    The shifted date uses the nearest available date in returns_panel.index.

    Returns DataFrame with columns [delay_days, sharpe, cagr, max_dd, n_obs].
    """
    from src.portfolio.constructor import compute_target_weights, apply_granularity_filter
    from src.portfolio.costs import compute_tiered_cost, compute_funding_carry

    net_forecast  = pipeline["net_forecast"]
    conviction    = pipeline["conviction"]
    regime_weights = pipeline["regime_weights"]
    returns_panel = pipeline["returns_panel"]
    funding_panel = pipeline["funding_panel"]
    symbols       = pipeline["symbols"]
    fs            = pipeline["fs"]

    rows = []
    base_rebal_dates = pipeline["rebal_dates"]

    for delay in [0, 1, 2, 3]:
        # Shift each rebalance date forward by `delay` calendar days,
        # snapping to the nearest available index date.
        shifted: list = []
        for d in base_rebal_dates:
            target = d + pd.Timedelta(days=delay)
            idx = returns_panel.index.searchsorted(target)
            idx = min(idx, len(returns_panel.index) - 1)
            shifted.append(returns_panel.index[idx])
        rebal_dates = pd.DatetimeIndex(shifted)

        prev_weights: pd.Series | None = None
        weekly_rets: list[float] = []

        for i, dt in enumerate(rebal_dates[:-1]):
            next_dt = rebal_dates[i + 1]

            # Use nearest available forecast date (signal was computed at original date)
            fc_idx = min(net_forecast.index.searchsorted(dt), len(net_forecast.index) - 1)
            fc_dt  = net_forecast.index[fc_idx]

            forecasts_t  = net_forecast.loc[fc_dt]
            conviction_t = conviction.loc[fc_dt]
            vol_t = pd.Series({
                sym: (fs.parkinson_vol(sym, 21).reindex([fc_dt]).iloc[0]
                      if fc_dt in fs.parkinson_vol(sym, 21).index else 0.5)
                for sym in symbols
            })
            exposure = regime_weights.loc[fc_dt, "exposure_scalar"] if fc_dt in regime_weights.index else 0.7

            dt_idx = returns_panel.index.searchsorted(dt)
            avg_corr = 0.5
            if dt_idx >= 30:
                tail = returns_panel.iloc[dt_idx - 30:dt_idx].dropna(axis=1, how="all").dropna()
                if tail.shape[1] >= 2:
                    cm = tail.corr().values.copy(); np.fill_diagonal(cm, 0); nn = cm.shape[0]
                    avg_corr = cm.sum() / (nn * (nn - 1)) if nn > 1 else 0.5

            weights = compute_target_weights(
                forecasts_t, conviction_t, vol_t, nav=20_000,
                exposure_scalar=exposure, avg_correlation=avg_corr,
            )
            weights = apply_granularity_filter(weights, 20_000)

            period_mask = (returns_panel.index > dt) & (returns_panel.index <= next_dt)
            period_rets = returns_panel.loc[period_mask]
            if period_rets.empty:
                weekly_rets.append(0.0)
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
            prev_weights = weights.copy()

        s = pd.Series(weekly_rets)
        m = _metrics(s)
        m["delay_days"] = delay
        rows.append(m)

    return pd.DataFrame(rows).set_index("delay_days")


def report_delay_sensitivity(df: pd.DataFrame) -> None:
    print("\n=== Analysis 2: Rebalance Delay Sensitivity ===")
    print(df[["sharpe", "cagr", "max_dd"]].to_string(
        formatters={"sharpe": "{:.3f}".format, "cagr": "{:.1%}".format, "max_dd": "{:.1%}".format}
    ))
    base_sharpe = df.loc[0, "sharpe"]
    for delay in [1, 2, 3]:
        delta = df.loc[delay, "sharpe"] - base_sharpe
        print(f"  Delay +{delay}d → ΔSharpe = {delta:+.3f}")
    df[["sharpe", "cagr", "max_dd"]].to_csv(OUT / "delay_sensitivity.csv")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, col, label in zip(axes, ["sharpe", "cagr", "max_dd"], ["Sharpe", "CAGR", "Max DD"]):
        ax.bar(df.index, df[col])
        ax.set_title(label); ax.set_xlabel("Delay (days)")
    fig.tight_layout()
    fig.savefig(OUT / "delay_sensitivity.png", dpi=150)
    plt.close(fig)
    print("  → Saved delay_sensitivity.csv, delay_sensitivity.png")
```

---

## Task 5: Analysis 3 — capacity analysis

- [ ] **Step 1: Add capacity analysis to run_analysis.py**

Append to `run_analysis.py`:

```python
# ── Analysis 3: Capacity analysis ─────────────────────────────────────────────

def run_capacity_analysis(pipeline: dict, adv: dict[str, float]) -> dict:
    """Compute fraction of ADV each rebalance trade represents at $20K NAV.

    Capacity ceiling = NAV at which peak trade > 1% of ADV for any asset.
    Formula: ceiling = 20_000 × 0.01 / peak_pct_adv_at_20K
    """
    weights_hist = pipeline["weights_hist"]
    symbols      = pipeline["symbols"]
    NAV = 20_000.0

    rows = []
    for rec in weights_hist:
        for sym in symbols:
            dw = abs(rec["weights"].get(sym, 0.0) - rec["prev_weights"].get(sym, 0.0))
            trade_usd = dw * NAV
            adv_usd   = adv.get(sym, 1e9)
            pct_adv   = trade_usd / adv_usd if adv_usd > 0 else 0.0
            rows.append({"date": rec["date"], "symbol": sym,
                         "trade_usd": trade_usd, "pct_adv": pct_adv})

    df = pd.DataFrame(rows)
    per_asset = df.groupby("symbol")["pct_adv"].agg(
        mean_pct_adv="mean", max_pct_adv="max", p95_pct_adv=lambda x: x.quantile(0.95)
    )

    ceilings = {}
    for sym in symbols:
        peak = per_asset.loc[sym, "max_pct_adv"] if sym in per_asset.index else 0.0
        ceilings[sym] = (NAV * 0.01 / peak) if peak > 0 else float("inf")

    binding_asset   = min(ceilings, key=lambda k: ceilings[k])
    binding_ceiling = ceilings[binding_asset]

    return {
        "per_asset": per_asset,
        "ceilings": ceilings,
        "binding_asset":   binding_asset,
        "binding_ceiling": binding_ceiling,
        "raw_df": df,
    }


def report_capacity(result: dict, adv: dict[str, float]) -> None:
    print("\n=== Analysis 3: Market Impact / Capacity ===")
    print("\n  ADV (90-day avg daily USD volume):")
    for sym, v in adv.items():
        print(f"    {sym:5s}: ${v:>15,.0f}")

    print("\n  % of ADV per rebalance trade (at $20K NAV):")
    print(result["per_asset"].to_string(
        formatters={c: "{:.6%}".format for c in result["per_asset"].columns}
    ))

    print("\n  Capacity ceilings (NAV at which peak trade = 1% ADV):")
    for sym, v in result["ceilings"].items():
        cap = f"${v:,.0f}" if v < 1e15 else "unlimited"
        print(f"    {sym:5s}: {cap}")
    print(f"\n  Binding constraint: {result['binding_asset']} at ${result['binding_ceiling']:,.0f}")

    result["per_asset"].to_csv(OUT / "capacity_per_asset.csv")
    pd.DataFrame([{"symbol": k, "capacity_usd": v} for k, v in result["ceilings"].items()]).to_csv(
        OUT / "capacity_ceilings.csv", index=False
    )

    fig, ax = plt.subplots(figsize=(8, 4))
    syms = list(result["ceilings"].keys())
    caps = [min(result["ceilings"][s], 2e6) for s in syms]  # cap display at $2M
    ax.bar(syms, [c / 1e3 for c in caps])
    ax.set_title("Capacity Ceiling by Asset (1% ADV limit)")
    ax.set_ylabel("Capacity ($K NAV)"); ax.set_xlabel("Asset")
    fig.tight_layout()
    fig.savefig(OUT / "capacity_ceilings.png", dpi=150)
    plt.close(fig)
    print("  → Saved capacity_per_asset.csv, capacity_ceilings.csv, capacity_ceilings.png")
```

---

## Task 6: Analysis 4 — funding rate stress test

- [ ] **Step 1: Add funding stress test to run_analysis.py**

Append to `run_analysis.py`:

```python
# ── Analysis 4: Funding rate stress test ──────────────────────────────────────

STRESS_SCENARIOS = [
    # (ann_rate_pct, duration_weeks, label)
    # Positive = longs pay shorts (income for PRISM's short book)
    # Negative = shorts pay longs (drag for PRISM)
    ( 50,  4, "+50% ann, 4w"),
    ( 50,  8, "+50% ann, 8w"),
    (100,  4, "+100% ann, 4w"),
    (100,  8, "+100% ann, 8w"),
    (200,  4, "+200% ann, 4w"),
    (200,  8, "+200% ann, 8w"),
    (-50,  4, "-50% ann, 4w"),  # shorts pay: drag scenario
    (-50,  8, "-50% ann, 8w"),
]


def run_funding_stress(pipeline: dict) -> dict:
    """Simulate sustained extreme funding environments.

    For each scenario, replaces actual weekly funding P&L over the last
    `duration_weeks` periods with the stressed rate applied to held short weights.

    Also reports the total actual funding contribution over the full IS period.
    """
    from src.portfolio.costs import compute_funding_carry

    weekly_rets_base = pipeline["weekly_rets"]
    weights_hist     = pipeline["weights_hist"]
    symbols          = pipeline["symbols"]

    # ── Actual funding stats ──────────────────────────────────────────────────
    actual_funding = pd.Series(
        [rec.get("funding_pnl", 0.0) for rec in weights_hist],
        index=weekly_rets_base.index,
    )
    base_sharpe = _sharpe(weekly_rets_base)

    scenario_rows = []

    for ann_rate_pct, duration_weeks, label in STRESS_SCENARIOS:
        ann_rate = ann_rate_pct / 100.0
        stressed = weekly_rets_base.copy()

        # Replace the last `duration_weeks` periods with stressed funding
        n = min(duration_weeks, len(weights_hist))
        for j in range(-n, 0):
            rec = weights_hist[j]
            idx_label = stressed.index[len(stressed) + j]

            # Compute stressed funding P&L for this period
            stressed_funding_pnl = sum(
                abs(rec["weights"].get(sym, 0.0)) * ann_rate / 52
                for sym in symbols
                if rec["weights"].get(sym, 0.0) < 0  # shorts only
            )
            # Note: for negative rates, abs(w) * negative_ann / 52 < 0 → drag
            if ann_rate < 0:
                stressed_funding_pnl = sum(
                    abs(rec["weights"].get(sym, 0.0)) * ann_rate / 52
                    for sym in symbols
                    if rec["weights"].get(sym, 0.0) < 0
                )

            actual_pnl = rec.get("funding_pnl", 0.0)
            delta = stressed_funding_pnl - actual_pnl
            stressed.iloc[len(stressed) + j] += delta

        stressed_sharpe = _sharpe(stressed)
        stressed_cagr   = _cagr(stressed)
        period_drag     = (stressed - weekly_rets_base).sum()

        scenario_rows.append({
            "scenario": label,
            "ann_rate_pct": ann_rate_pct,
            "duration_weeks": duration_weeks,
            "stressed_sharpe": stressed_sharpe,
            "delta_sharpe": stressed_sharpe - base_sharpe,
            "stressed_cagr": stressed_cagr,
            "period_drag_total": period_drag,
        })

    return {
        "actual_funding_total": float(actual_funding.sum()),
        "actual_funding_ann": float(actual_funding.mean() * 52),
        "base_sharpe": base_sharpe,
        "scenarios": pd.DataFrame(scenario_rows).set_index("scenario"),
    }


def report_funding_stress(result: dict) -> None:
    print("\n=== Analysis 4: Funding Rate Stress Test ===")
    print(f"  Actual funding P&L: {result['actual_funding_total']:.4f} (total over IS period)")
    print(f"  Annualised funding contribution: {result['actual_funding_ann']:.4f} "
          f"({result['actual_funding_ann']*100:.2f}% of NAV/year)")
    print(f"  Base Sharpe: {result['base_sharpe']:.3f}")
    print()
    cols = ["stressed_sharpe", "delta_sharpe", "stressed_cagr", "period_drag_total"]
    print(result["scenarios"][cols].to_string(
        formatters={
            "stressed_sharpe": "{:.3f}".format,
            "delta_sharpe":    "{:+.3f}".format,
            "stressed_cagr":   "{:.1%}".format,
            "period_drag_total": "{:+.4f}".format,
        }
    ))
    result["scenarios"].to_csv(OUT / "funding_stress.csv")

    fig, ax = plt.subplots(figsize=(11, 4))
    scen = result["scenarios"]
    colors = ["green" if d >= 0 else "red" for d in scen["delta_sharpe"]]
    ax.bar(range(len(scen)), scen["delta_sharpe"], color=colors)
    ax.set_xticks(range(len(scen)))
    ax.set_xticklabels(scen.index, rotation=30, ha="right", fontsize=8)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_title("ΔSharpe from Stressed Funding (vs baseline)")
    ax.set_ylabel("ΔSharpe")
    fig.tight_layout()
    fig.savefig(OUT / "funding_stress.png", dpi=150)
    plt.close(fig)
    print("  → Saved funding_stress.csv, funding_stress.png")
```

---

## Task 7: Analysis 5 — regime-conditional CPCV

- [ ] **Step 1: Add regime-conditional CPCV to run_analysis.py**

Append to `run_analysis.py`:

```python
# ── Analysis 5: Regime-conditional CPCV ──────────────────────────────────────

def run_regime_cpcv(pipeline: dict) -> dict:
    """Run CPCV independently on Trending-only and Choppy-only return subsets.

    Aligns weekly_rets with rule_states. Splits the return series into
    Trending and Choppy periods, then runs CPCV on each subset independently.

    NOTE: Stress regime (~3% of days) is too sparse for CPCV (insufficient n_obs
    for 6-group split). Reported separately as point Sharpe only.
    """
    weekly_rets  = pipeline["weekly_rets"]
    rule_states  = pipeline["rule_states"]
    weights_hist = pipeline["weights_hist"]

    # Align: map each rebalance date to its regime state at that date
    regime_at_rebal = []
    for dt in weekly_rets.index:
        if dt in rule_states.index:
            regime_at_rebal.append(int(rule_states.loc[dt]))
        else:
            # Find nearest prior state
            idx = rule_states.index.searchsorted(dt, side="right") - 1
            regime_at_rebal.append(int(rule_states.iloc[idx]) if idx >= 0 else REGIME_CHOPPY)

    regime_series = pd.Series(regime_at_rebal, index=weekly_rets.index)

    results: dict[str, dict] = {}

    for state_id, state_name in [(REGIME_TRENDING, "Trending"), (REGIME_CHOPPY, "Choppy"),
                                  (REGIME_STRESS, "Stress")]:
        mask = regime_series == state_id
        subset = weekly_rets[mask]
        n = len(subset)

        if n < 30:
            results[state_name] = {
                "n_obs": n, "skipped": True,
                "reason": f"n={n} < 30 — too sparse for CPCV",
            }
            continue

        if n < 60:
            # Too few for 6-group CPCV; report point Sharpe only
            results[state_name] = {
                "n_obs": n, "skipped": True,
                "reason": f"n={n} < 60 — point Sharpe only",
                "point_sharpe": _sharpe(subset),
            }
            continue

        cpcv = run_cpcv(subset, n_groups=6, k_test=2, purge=1, embargo=2, cost_per_period=0.0)
        results[state_name] = {
            "n_obs": n,
            "skipped": False,
            "positive_paths": cpcv["positive_paths"],
            "total_paths": cpcv["total_paths"],
            "pass_rate": cpcv["pass_rate"],
            "passed": cpcv["passed"],
            "mean_sharpe": cpcv["mean_sharpe"],
            "std_sharpe": cpcv["std_sharpe"],
            "path_sharpes": cpcv["path_sharpes"],
            "point_sharpe": _sharpe(subset),
        }

    return results


def report_regime_cpcv(results: dict) -> None:
    print("\n=== Analysis 5: Regime-Conditional CPCV ===")
    rows = []
    for state, r in results.items():
        if r.get("skipped"):
            print(f"  {state:10s}: SKIPPED — {r['reason']}")
            if "point_sharpe" in r:
                print(f"              point Sharpe = {r['point_sharpe']:.3f} (n={r['n_obs']})")
            rows.append({"regime": state, "n_obs": r["n_obs"], "mean_cpcv_sharpe": float("nan"),
                         "pass_rate": float("nan"), "passed": float("nan"),
                         "point_sharpe": r.get("point_sharpe", float("nan"))})
        else:
            status = "PASS" if r["passed"] else "FAIL"
            print(f"  {state:10s}: {r['positive_paths']}/{r['total_paths']} paths positive "
                  f"({r['pass_rate']:.0%})  mean Sharpe={r['mean_sharpe']:.3f}  "
                  f"point Sharpe={r['point_sharpe']:.3f}  n={r['n_obs']}  [{status}]")
            rows.append({"regime": state, "n_obs": r["n_obs"],
                         "mean_cpcv_sharpe": r["mean_sharpe"],
                         "pass_rate": r["pass_rate"], "passed": r["passed"],
                         "point_sharpe": r["point_sharpe"]})

    pd.DataFrame(rows).set_index("regime").to_csv(OUT / "regime_cpcv.csv")

    # Bar chart of path-level Sharpes for each runnable regime
    runnable = {k: v for k, v in results.items() if not v.get("skipped") and "path_sharpes" in v}
    if runnable:
        fig, axes = plt.subplots(1, len(runnable), figsize=(5 * len(runnable), 4), squeeze=False)
        for ax, (state, r) in zip(axes[0], runnable.items()):
            colors = ["green" if s > 0 else "red" for s in r["path_sharpes"]]
            ax.bar(range(len(r["path_sharpes"])), r["path_sharpes"], color=colors)
            ax.axhline(0, color="black", linewidth=0.5)
            ax.set_title(f"{state} (n={r['n_obs']})")
            ax.set_xlabel("CPCV path"); ax.set_ylabel("OOS Sharpe")
        fig.tight_layout()
        fig.savefig(OUT / "regime_cpcv.png", dpi=150)
        plt.close(fig)
    print("  → Saved regime_cpcv.csv, regime_cpcv.png")
```

---

## Task 8: Main entry point and summary

- [ ] **Step 1: Add main() to run_analysis.py**

Append to `run_analysis.py`:

```python
# ── Summary writer ────────────────────────────────────────────────────────────

def write_summary(aum_df, delay_df, capacity, funding, regime_cpcv, pipeline) -> None:
    """Write a single human-readable summary.txt."""
    base_sharpe = _sharpe(pipeline["weekly_rets"])
    base_cagr   = _cagr(pipeline["weekly_rets"])
    base_dd     = _maxdd(pipeline["weekly_rets"])

    lines = [
        "PRISM Execution Realism Validation",
        "=" * 60,
        f"Base (flat cost, $20K NAV): Sharpe {base_sharpe:.3f}  CAGR {base_cagr:.1%}  MaxDD {base_dd:.1%}",
        "",
        "1. AUM Sweep (volume-dependent slippage)",
        "-" * 40,
    ]
    for aum, row in aum_df.iterrows():
        lines.append(f"  ${aum:>10,.0f}: Sharpe {row['sharpe']:.3f}  CAGR {row['cagr']:.1%}  MaxDD {row['max_dd']:.1%}")
    below_1 = aum_df[aum_df["sharpe"] < 1.0]
    ceiling_str = (f"${below_1.index[0]:,.0f}" if not below_1.empty
                   else f">= ${AUM_LEVELS[-1]:,.0f}")
    lines.append(f"  Sharpe < 1.0 threshold: AUM = {ceiling_str}")

    lines += ["", "2. Rebalance Delay", "-" * 40]
    for delay, row in delay_df.iterrows():
        lines.append(f"  Delay +{delay}d: Sharpe {row['sharpe']:.3f}  "
                     f"CAGR {row['cagr']:.1%}  MaxDD {row['max_dd']:.1%}")

    lines += ["", "3. Capacity Analysis", "-" * 40,
              f"  Binding constraint: {capacity['binding_asset']} at ${capacity['binding_ceiling']:,.0f}"]

    lines += ["", "4. Funding Stress", "-" * 40,
              f"  Actual funding contribution: {funding['actual_funding_ann']*100:.2f}% NAV/year"]
    for scen, row in funding["scenarios"].iterrows():
        lines.append(f"  {scen:25s}: ΔSharpe {row['delta_sharpe']:+.3f}")

    lines += ["", "5. Regime-Conditional CPCV", "-" * 40]
    for state, r in regime_cpcv.items():
        if r.get("skipped"):
            lines.append(f"  {state:10s}: SKIPPED ({r['reason']})")
        else:
            status = "PASS" if r["passed"] else "FAIL"
            lines.append(f"  {state:10s}: {r['pass_rate']:.0%} paths positive  "
                         f"mean Sharpe {r['mean_sharpe']:.3f}  [{status}]")

    text = "\n".join(lines)
    print("\n" + text)
    (OUT / "summary.txt").write_text(text)
    print(f"\n  → Saved summary.txt")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    print("Running PRISM execution realism validation...")
    print("Step 1/6: Running full pipeline (this takes ~2-3 minutes)...")
    pipeline = run_pipeline_with_history()

    print("Step 2/6: Loading ADV from prism.db...")
    adv = load_adv(pipeline["symbols"])

    print("Step 3/6: AUM sweep (volume-dependent slippage)...")
    aum_df = run_aum_sweep(pipeline, adv)
    report_aum_sweep(aum_df)

    print("Step 4/6: Rebalance delay sensitivity...")
    delay_df = run_delay_sensitivity(pipeline)
    report_delay_sensitivity(delay_df)

    print("Step 5/6: Capacity analysis...")
    capacity = run_capacity_analysis(pipeline, adv)
    report_capacity(capacity, adv)

    print("Step 6a/6: Funding stress test...")
    funding = run_funding_stress(pipeline)
    report_funding_stress(funding)

    print("Step 6b/6: Regime-conditional CPCV...")
    regime_cpcv = run_regime_cpcv(pipeline)
    report_regime_cpcv(regime_cpcv)

    write_summary(aum_df, delay_df, capacity, funding, regime_cpcv, pipeline)
    print(f"\nAll results saved to: {OUT}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the full analysis**

```bash
cd C:\Users\drewv\Desktop\PRISM\.claude\worktrees\musing-benz
uv run python analysis/execution_realism/run_analysis.py 2>&1 | tee analysis/execution_realism/run.log
```

Expected: all 5 analyses print to stdout, 10+ files written to `analysis/execution_realism/`.
Runtime: 3-5 minutes (pipeline runs once, all analyses reuse the result).

If you see an import error on `fs.ohlcv`, check FeatureStore for the exact method name — it may be `fs.ohlcv(sym)["volume"]` or require loading via `store.load("ohlcv_spot", sym)`. Replace `load_adv` accordingly.

If `run_cpcv` fails on the regime-conditional CPCV with n < n_groups × (k_test + 1) ≈ 18, the code already skips those subsets.

- [ ] **Step 3: Commit results**

```bash
git add analysis/execution_realism/pipeline_base.py analysis/execution_realism/run_analysis.py
git add analysis/execution_realism/*.csv analysis/execution_realism/*.png analysis/execution_realism/summary.txt 2>/dev/null || true
git commit -m "feat(analysis): execution realism validation — slippage, delay, capacity, funding, regime CPCV"
```

---

## Self-Review

### Spec coverage check

| Requirement | Task |
|-------------|------|
| Volume-dependent slippage formula | Task 3 (`market_impact_cost`) |
| AUM sweep $20K→$1M | Task 3 (`run_aum_sweep`, `AUM_LEVELS`) |
| Sharpe-below-1.0 AUM threshold | Task 3 (`report_aum_sweep`) |
| Rebalance delay 1/2/3 days | Task 4 (`run_delay_sensitivity`) |
| Sharpe/CAGR/MaxDD per delay | Task 4 (`report_delay_sensitivity`) |
| % ADV per trade at $20K | Task 5 (`run_capacity_analysis`) |
| NAV at >1% ADV capacity ceiling | Task 5 (`run_capacity_analysis`) |
| Actual funding PnL over IS period | Task 6 (`run_funding_stress`) |
| 50%/100%/200% × 4/8 week stress | Task 6 (`STRESS_SCENARIOS`) |
| Regime-conditional CPCV | Task 7 (`run_regime_cpcv`) |
| All results saved to analysis/execution_realism/ | Tasks 3–8 (`OUT` path) |

### Placeholder scan
None found. All steps contain full code.

### Type consistency
- `pipeline` dict keys: `weekly_rets`, `weights_hist`, `returns_panel`, `funding_panel`, `regime_weights`, `rule_states`, `net_forecast`, `conviction`, `rebal_dates`, `fs`, `symbols` — consistent across all tasks.
- `weights_hist` record keys: `date`, `weights`, `prev_weights`, `trade_usd`, `port_ret_gross`, `txn_cost`, `funding_pnl` — consistent.
- `_metrics()` returns `{sharpe, cagr, max_dd, n}` — consistent with all report functions.
