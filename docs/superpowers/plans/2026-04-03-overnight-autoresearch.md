# Overnight Autoresearch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable PRISM autoresearch to run unattended overnight in a single long Claude Code session with tiered evaluation, smart stopping, and context management.

**Architecture:** Augment the existing `program.md` agent instructions with three new sections (context management, stopping criteria, tiered evaluation). Create two new evaluation scripts (`evaluate_robustness.py` for Tier 2, `evaluate_portfolio.py` for Tier 3) that the agent runs at appropriate points in the loop. Both scripts follow the same pattern as the existing `evaluate.py`: standalone, machine-parseable stdout output.

**Tech Stack:** Python 3.10+, pandas, numpy, scipy (existing deps). Reuses existing `FeatureStore`, signal books, portfolio pipeline, and validation framework.

---

### Task 1: Create Tier 2 Evaluation Script (`evaluate_robustness.py`)

**Files:**
- Create: `autoresearch/evaluate_robustness.py`

This script computes IC decay curves, rolling IC stability, and signal turnover. It follows the same stdout protocol as `evaluate.py`.

- [ ] **Step 1: Create `autoresearch/evaluate_robustness.py` with IC decay computation**

```python
"""PRISM Autoresearch — Tier 2 Robustness Evaluation.

This file is OFF-LIMITS to the autoresearch agent after creation.
It evaluates signal robustness beyond the Tier 1 IC+correlation gate.

Metrics
-------
1. IC Decay Curve: Spearman IC at [1d, 3d, 7d, 14d, 28d] horizons.
2. Rolling IC Stability: 63-day rolling IC mean, std, % positive windows.
3. Signal Turnover: Average absolute week-to-week change in signal values.

Output
------
Machine-parseable block to stdout (same protocol as evaluate.py).
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.signals.books.ctl import CTLBook  # noqa: E402
from src.signals.books.cts import CTSBook  # noqa: E402
from src.signals.books.tfl import TFLBook  # noqa: E402
from src.signals.books.tfs import TFSBook  # noqa: E402

IS_FRACTION = 0.80
IC_HORIZONS = [1, 3, 7, 14, 28]
ROLLING_IC_WINDOW = 63
TURNOVER_ANNUALIZATION = 52  # weekly

# Tier 2 flag thresholds
IC_HORIZON_CONCENTRATION_RATIO = 3.0  # 7d IC > 3x avg of other horizons
IC_INSTABILITY_RATIO = 2.0            # rolling IC std > 2x mean
IC_POSITIVE_FLOOR = 0.40              # <40% positive windows = flag
MAX_ANNUALIZED_TURNOVER = 5.0         # 500% annualized


def _compute_ic_at_horizon(
    book_scores: pd.DataFrame,
    close_panel: pd.DataFrame,
    horizon: int,
) -> float:
    """Mean Spearman rank IC of book scores vs N-day forward returns."""
    fwd_ret = close_panel.pct_change(horizon).shift(-horizon)
    ics: list[float] = []
    for sym in book_scores.columns:
        if sym not in fwd_ret.columns:
            continue
        sig = book_scores[sym].dropna()
        fwd = fwd_ret[sym].reindex(sig.index).dropna()
        common = sig.index.intersection(fwd.index)
        if len(common) < 30:
            continue
        rho, _ = spearmanr(sig.loc[common], fwd.loc[common])
        if not np.isnan(rho):
            ics.append(rho)
    return float(np.mean(ics)) if ics else 0.0


def _compute_rolling_ic(
    book_scores: pd.DataFrame,
    close_panel: pd.DataFrame,
    horizon: int = 7,
    window: int = ROLLING_IC_WINDOW,
) -> pd.Series:
    """Rolling Spearman IC (averaged across symbols) over time."""
    fwd_ret = close_panel.pct_change(horizon).shift(-horizon)
    common_dates = book_scores.index.intersection(fwd_ret.index)
    common_syms = book_scores.columns.intersection(fwd_ret.columns)

    rolling_ics: list[float] = []
    rolling_dates: list = []

    for i in range(window, len(common_dates)):
        win_dates = common_dates[i - window : i]
        sym_ics: list[float] = []
        for sym in common_syms:
            sig = book_scores.loc[win_dates, sym].dropna()
            fwd = fwd_ret.loc[win_dates, sym].dropna()
            overlap = sig.index.intersection(fwd.index)
            if len(overlap) < 20:
                continue
            rho, _ = spearmanr(sig.loc[overlap], fwd.loc[overlap])
            if not np.isnan(rho):
                sym_ics.append(rho)
        if sym_ics:
            rolling_ics.append(float(np.mean(sym_ics)))
            rolling_dates.append(common_dates[i])

    return pd.Series(rolling_ics, index=rolling_dates, name="rolling_ic")


def _compute_signal_turnover(book_scores: pd.DataFrame) -> float:
    """Average absolute week-to-week change in signal values (annualized)."""
    weekly = book_scores.resample("W").last()
    diffs = weekly.diff().abs()
    avg_weekly_turnover = diffs.mean().mean()
    return float(avg_weekly_turnover * TURNOVER_ANNUALIZATION)


def evaluate_robustness() -> None:
    """Run Tier 2 robustness evaluation and print results."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")

    store = DataStore(DB_PATH)
    try:
        ohlcv = store.query("ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01")
        if ohlcv.empty:
            print("--- AUTORESEARCH TIER2 ---")
            print(f"timestamp: {timestamp}")
            print("ERROR: No OHLCV data found.")
            print("--- END TIER2 ---")
            return

        all_dates = sorted(ohlcv.index.unique())
        is_cutoff_idx = int(len(all_dates) * IS_FRACTION)
        is_start = str(all_dates[0].date()) if hasattr(all_dates[0], "date") else str(all_dates[0])
        is_end = str(all_dates[is_cutoff_idx].date()) if hasattr(all_dates[is_cutoff_idx], "date") else str(all_dates[is_cutoff_idx])

        fs = FeatureStore(store, DEFAULT_SYMBOLS, is_start, is_end)

        books = {
            "tfl": TFLBook(),
            "tfs": TFSBook(),
            "ctl": CTLBook(),
            "cts": CTSBook(),
        }

        book_outputs: dict[str, pd.DataFrame] = {}
        for name, book in books.items():
            try:
                book_outputs[name] = book.compute(fs)
            except Exception:
                book_outputs[name] = pd.DataFrame()

        close_panel = fs.price_panel()

        # --- IC Decay Curves ---
        ic_decay: dict[str, dict[str, float]] = {}
        for bname, scores in book_outputs.items():
            if scores.empty:
                ic_decay[bname] = {str(h): 0.0 for h in IC_HORIZONS}
                continue
            ic_decay[bname] = {}
            for h in IC_HORIZONS:
                ic_decay[bname][str(h)] = _compute_ic_at_horizon(scores, close_panel, h)

        # --- Rolling IC Stability ---
        rolling_stats: dict[str, dict[str, float]] = {}
        for bname, scores in book_outputs.items():
            if scores.empty:
                rolling_stats[bname] = {"mean": 0.0, "std": 0.0, "pct_positive": 0.0}
                continue
            ric = _compute_rolling_ic(scores, close_panel)
            if len(ric) < 5:
                rolling_stats[bname] = {"mean": 0.0, "std": 0.0, "pct_positive": 0.0}
                continue
            rolling_stats[bname] = {
                "mean": float(ric.mean()),
                "std": float(ric.std()),
                "pct_positive": float((ric > 0).mean()),
            }

        # --- Signal Turnover ---
        turnover: dict[str, float] = {}
        for bname, scores in book_outputs.items():
            if scores.empty:
                turnover[bname] = 0.0
                continue
            turnover[bname] = _compute_signal_turnover(scores)

        # --- Flags ---
        flags: list[str] = []
        for bname in book_outputs:
            # IC horizon concentration
            decay_vals = ic_decay[bname]
            ic_7d = decay_vals.get("7", 0.0)
            other_ics = [v for k, v in decay_vals.items() if k != "7"]
            avg_other = float(np.mean(other_ics)) if other_ics else 0.0
            if avg_other > 0 and ic_7d > IC_HORIZON_CONCENTRATION_RATIO * avg_other:
                flags.append(f"IC_HORIZON_CONCENTRATED:{bname}")

            # Rolling IC instability
            rs = rolling_stats[bname]
            if rs["mean"] > 0 and rs["std"] > IC_INSTABILITY_RATIO * rs["mean"]:
                flags.append(f"IC_UNSTABLE:{bname}")
            if rs["pct_positive"] < IC_POSITIVE_FLOOR and rs["pct_positive"] > 0:
                flags.append(f"IC_RARELY_POSITIVE:{bname}")

            # Turnover
            if turnover[bname] > MAX_ANNUALIZED_TURNOVER:
                flags.append(f"HIGH_TURNOVER:{bname}={turnover[bname]:.1f}")

        flag_str = "; ".join(flags) if flags else "NONE"

    finally:
        store.close()

    # --- Output ---
    print("--- AUTORESEARCH TIER2 ---")
    print(f"timestamp: {timestamp}")
    for bname in ["tfl", "tfs", "ctl", "cts"]:
        decay_str = " ".join(f"{h}d={ic_decay[bname][str(h)]:.6f}" for h in IC_HORIZONS)
        print(f"{bname}_ic_decay: {decay_str}")
        rs = rolling_stats[bname]
        print(f"{bname}_rolling_ic: mean={rs['mean']:.6f} std={rs['std']:.6f} pct_pos={rs['pct_positive']:.3f}")
        print(f"{bname}_turnover: {turnover[bname]:.4f}")
    print(f"flags: {flag_str}")
    print("--- END TIER2 ---")


if __name__ == "__main__":
    evaluate_robustness()
```

- [ ] **Step 2: Run Tier 2 to verify it works**

Run: `cd /c/Users/drewv/Desktop/PRISM && uv run python autoresearch/evaluate_robustness.py`
Expected: Output block between `--- AUTORESEARCH TIER2 ---` and `--- END TIER2 ---` with IC decay, rolling IC, and turnover for all four books.

- [ ] **Step 3: Commit**

```bash
git add autoresearch/evaluate_robustness.py
git commit -m "autoresearch: add Tier 2 robustness evaluation (IC decay, rolling IC, turnover)"
```

---

### Task 2: Create Tier 3 Portfolio Evaluation Script (`evaluate_portfolio.py`)

**Files:**
- Create: `autoresearch/evaluate_portfolio.py`

This reuses the existing `_run_pipeline` pattern from `src/cli.py` and the CPCV/PBO validation framework to produce portfolio-level metrics.

- [ ] **Step 1: Create `autoresearch/evaluate_portfolio.py`**

```python
"""PRISM Autoresearch — Tier 3 Portfolio Validation.

This file is OFF-LIMITS to the autoresearch agent after creation.
It runs the full portfolio pipeline + CPCV/PBO on the in-sample period.

Metrics
-------
1. Full IS Backtest: Sharpe, CAGR, max DD, realized vol, Calmar.
2. CPCV Snapshot: % positive paths, mean OOS Sharpe, PBO.

Output
------
Machine-parseable block to stdout (same protocol as evaluate.py).
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.signals.books.ctl import CTLBook  # noqa: E402
from src.signals.books.cts import CTSBook  # noqa: E402
from src.signals.books.tfl import TFLBook  # noqa: E402
from src.signals.books.tfs import TFSBook  # noqa: E402
from src.regime.rule_based import RuleBasedClassifier  # noqa: E402
from src.regime.hmm import RegimeHMM, build_hmm_features  # noqa: E402
from src.regime.blender import RegimeBlender  # noqa: E402
from src.portfolio.combiner import compute_net_forecast  # noqa: E402
from src.portfolio.conviction import compute_conviction  # noqa: E402
from src.portfolio.constructor import (  # noqa: E402
    compute_target_weights,
    apply_granularity_filter,
)
from src.portfolio.cusum import symmetric_cusum_filter  # noqa: E402
from src.validation.cpcv import run_cpcv  # noqa: E402
from src.validation.pbo import compute_pbo  # noqa: E402

IS_FRACTION = 0.80

# Tier 3 degradation thresholds (vs previous run)
SHARPE_DROP_THRESHOLD = 0.15
PBO_RISE_THRESHOLD = 0.10
DD_WORSEN_THRESHOLD = 0.05  # 5 percentage points
CPCV_DROP_THRESHOLD = 0.10  # 10 percentage points


def _run_pipeline_weekly_returns(
    fs: FeatureStore,
    symbols: list[str],
) -> pd.Series:
    """Run signal->regime->portfolio pipeline, return weekly portfolio returns.

    Mirrors the logic in src/cli.py::_run_pipeline() exactly.
    """
    book_scores = {
        "tfl": TFLBook().compute(fs),
        "tfs": TFSBook().compute(fs),
        "ctl": CTLBook().compute(fs),
        "cts": CTSBook().compute(fs),
    }

    btc_returns = fs.log_returns("BTC", 1)
    cusum_events = symmetric_cusum_filter(btc_returns, threshold=0.05)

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

    dates = net_forecast.index[100:]  # skip burn-in
    rebal_dates = dates[::7]
    returns_panel = pd.DataFrame(
        {sym: fs.log_returns(sym, 1) for sym in symbols}
    )
    weekly_rets: list[float] = []

    for i, dt in enumerate(rebal_dates[:-1]):
        next_dt = rebal_dates[i + 1]
        forecasts_t = net_forecast.loc[dt]
        conviction_t = conviction.loc[dt]
        vol_t = pd.Series(
            {
                sym: (
                    fs.parkinson_vol(sym, 21).reindex([dt]).iloc[0]
                    if dt in fs.parkinson_vol(sym, 21).index
                    else 0.5
                )
                for sym in symbols
            }
        )
        exposure = (
            regime_weights.loc[dt, "exposure_scalar"]
            if dt in regime_weights.index
            else 0.7
        )

        # Rolling avg pairwise correlation
        dt_idx = returns_panel.index.searchsorted(dt)
        if dt_idx >= 30:
            tail = (
                returns_panel.iloc[dt_idx - 30 : dt_idx]
                .dropna(axis=1, how="all")
                .dropna()
            )
            if tail.shape[1] >= 2:
                corr_matrix = tail.corr().values.copy()
                np.fill_diagonal(corr_matrix, 0)
                nn = corr_matrix.shape[0]
                avg_corr = (
                    corr_matrix.sum() / (nn * (nn - 1)) if nn > 1 else 0.5
                )
            else:
                avg_corr = 0.5
        else:
            avg_corr = 0.5

        weights = compute_target_weights(
            forecasts_t,
            conviction_t,
            vol_t,
            nav=20000,
            exposure_scalar=exposure,
            avg_correlation=avg_corr,
        )
        weights = apply_granularity_filter(weights, 20000)

        period_mask = (returns_panel.index > dt) & (
            returns_panel.index <= next_dt
        )
        period_rets = returns_panel.loc[period_mask]
        if period_rets.empty:
            weekly_rets.append(0.0)
            continue

        period_total = period_rets.sum()
        port_ret = sum(
            weights.get(sym, 0) * period_total.get(sym, 0) for sym in symbols
        )
        turnover = weights.abs().sum() / 2
        cost = turnover * 0.0012
        weekly_rets.append(port_ret - cost)

    return pd.Series(weekly_rets, index=rebal_dates[:-1], name="portfolio_return")


def _read_previous_tier3() -> dict | None:
    """Read the last Tier 3 result from results_detail.jsonl if it exists."""
    import json

    detail_path = Path(__file__).parent / "results_detail.jsonl"
    if not detail_path.exists():
        return None
    try:
        last_tier3 = None
        for line in detail_path.read_text().strip().split("\n"):
            if not line.strip():
                continue
            entry = json.loads(line)
            if entry.get("tier3") is not None:
                last_tier3 = entry["tier3"]
        return last_tier3
    except Exception:
        return None


def evaluate_portfolio() -> None:
    """Run Tier 3 portfolio validation and print results."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")

    store = DataStore(DB_PATH)
    try:
        ohlcv = store.query(
            "ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01"
        )
        if ohlcv.empty:
            print("--- AUTORESEARCH TIER3 ---")
            print(f"timestamp: {timestamp}")
            print("ERROR: No OHLCV data found.")
            print("--- END TIER3 ---")
            return

        all_dates = sorted(ohlcv.index.unique())
        is_cutoff_idx = int(len(all_dates) * IS_FRACTION)
        is_start = (
            str(all_dates[0].date())
            if hasattr(all_dates[0], "date")
            else str(all_dates[0])
        )
        is_end = (
            str(all_dates[is_cutoff_idx].date())
            if hasattr(all_dates[is_cutoff_idx], "date")
            else str(all_dates[is_cutoff_idx])
        )

        symbols = DEFAULT_SYMBOLS
        fs = FeatureStore(store, symbols, is_start, is_end)

        # --- Run pipeline ---
        weekly_rets = _run_pipeline_weekly_returns(fs, symbols)

        if weekly_rets.empty or len(weekly_rets) < 20:
            print("--- AUTORESEARCH TIER3 ---")
            print(f"timestamp: {timestamp}")
            print("ERROR: Insufficient weekly returns for portfolio evaluation.")
            print("--- END TIER3 ---")
            return

        # --- Backtest metrics ---
        equity = (1 + weekly_rets).cumprod()
        total_ret = float(equity.iloc[-1] - 1)
        n_weeks = len(weekly_rets)
        years = n_weeks / 52
        cagr = float((1 + total_ret) ** (1 / max(years, 0.01)) - 1)
        dd = float((equity / equity.cummax() - 1).min())
        realized_vol = float(weekly_rets.std() * np.sqrt(52))
        sharpe = (
            float(weekly_rets.mean() / (weekly_rets.std() + 1e-10) * np.sqrt(52))
        )
        calmar = float(cagr / abs(dd)) if abs(dd) > 1e-6 else 0.0

        # --- CPCV + PBO ---
        cpcv_result = run_cpcv(weekly_rets, cost_per_period=0.0)
        pbo_result = compute_pbo(cpcv_result["path_sharpes"])

        # --- Compare to previous Tier 3 ---
        prev = _read_previous_tier3()
        flags: list[str] = []
        vs_previous: dict[str, float] = {}

        if prev is not None:
            sharpe_delta = sharpe - prev.get("sharpe", 0)
            pbo_delta = pbo_result["pbo"] - prev.get("pbo", 0)
            dd_delta = dd - prev.get("max_dd", 0)
            cpcv_delta = cpcv_result["pass_rate"] - prev.get("cpcv_pct_positive", 0)
            vs_previous = {
                "sharpe_delta": round(sharpe_delta, 4),
                "pbo_delta": round(pbo_delta, 4),
                "dd_delta": round(dd_delta, 4),
                "cpcv_delta": round(cpcv_delta, 4),
            }
            if sharpe_delta < -SHARPE_DROP_THRESHOLD:
                flags.append(f"SHARPE_DEGRADED:{sharpe_delta:+.3f}")
            if pbo_delta > PBO_RISE_THRESHOLD:
                flags.append(f"PBO_DEGRADED:{pbo_delta:+.3f}")
            if dd_delta < -DD_WORSEN_THRESHOLD:
                flags.append(f"DD_DEGRADED:{dd_delta:+.3f}")
            if cpcv_delta < -CPCV_DROP_THRESHOLD:
                flags.append(f"CPCV_DEGRADED:{cpcv_delta:+.3f}")

        flag_str = "; ".join(flags) if flags else "NONE"

    finally:
        store.close()

    # --- Output ---
    print("--- AUTORESEARCH TIER3 ---")
    print(f"timestamp: {timestamp}")
    print(f"sharpe: {sharpe:.4f}")
    print(f"cagr: {cagr:.6f}")
    print(f"max_dd: {dd:.6f}")
    print(f"realized_vol: {realized_vol:.6f}")
    print(f"calmar: {calmar:.4f}")
    print(f"n_weeks: {n_weeks}")
    print(f"cpcv_pct_positive: {cpcv_result['pass_rate']:.4f}")
    print(f"cpcv_mean_sharpe: {cpcv_result['mean_sharpe']:.4f}")
    print(f"pbo: {pbo_result['pbo']:.4f}")
    print(f"pbo_passed: {pbo_result['passed']}")
    if vs_previous:
        for k, v in vs_previous.items():
            print(f"vs_prev_{k}: {v:+.4f}")
    print(f"flags: {flag_str}")
    print("--- END TIER3 ---")


if __name__ == "__main__":
    evaluate_portfolio()
```

- [ ] **Step 2: Run Tier 3 to verify it works**

Run: `cd /c/Users/drewv/Desktop/PRISM && uv run python autoresearch/evaluate_portfolio.py`
Expected: Output block between `--- AUTORESEARCH TIER3 ---` and `--- END TIER3 ---` with backtest metrics and CPCV/PBO results. This will take 3-5 minutes.

- [ ] **Step 3: Commit**

```bash
git add autoresearch/evaluate_portfolio.py
git commit -m "autoresearch: add Tier 3 portfolio validation (backtest + CPCV + PBO)"
```

---

### Task 3: Update `program.md` — Add Context Management Protocol

**Files:**
- Modify: `autoresearch/program.md` (insert after "## The Loop" section, before "## Research Tracks")

- [ ] **Step 1: Add Context Management Protocol section**

Insert the following after line 159 (the `### Step 8: Repeat` / `Go back to Step 1.` line), before `## Research Tracks`:

```markdown

---

## Context Management Protocol

Overnight sessions can run dozens of experiments. To prevent context window
exhaustion, follow these rules to manage what you read and write.

### Checkpoint File

Every 5 experiments, write (overwrite) `autoresearch/notes/checkpoint.md`
with this exact format:

```
# Autoresearch Checkpoint
**Updated:** YYYY-MM-DD HH:MM (after experiment N)
**Branch:** autoresearch/YYYYMMDD-HHMM

## Current State
- Best composite: [value] (experiment [N])
- IC breakdown: TFL=[x] TFS=[x] CTL=[x] CTS=[x]
- Avg pairwise corr: [x]
- Param count: [x]/25
- Experiments this session: [x] run, [x] kept, [x] discarded

## Last 5 Experiments
| # | Track | Status | Composite | Description |
|---|-------|--------|-----------|-------------|
| N | ... | keep/discard | ... | ... |

## Failure Patterns (do NOT repeat)
- [Pattern 1]: [why it failed]
- [Pattern 2]: [why it failed]

## Track Status
| Track | Experiments | Consecutive Discards | Status |
|-------|-------------|---------------------|--------|
| 1 | ... | .../5 | active/exhausted |
| 2 | ... | .../5 | active/exhausted |
| 3 | ... | .../5 | active/exhausted |
| 4 | ... | .../5 | active/exhausted |
| 5 | ... | .../5 | active/exhausted |
| 6 | ... | .../5 | active/exhausted |

## Next Hypotheses (ranked)
1. [Hypothesis]: [expected mechanism], [target book], [expected IC impact]
2. [Hypothesis]: ...
3. [Hypothesis]: ...
```

### What To Read Each Iteration

To conserve context, follow these selective re-reading rules:

1. **Always read:** `autoresearch/notes/checkpoint.md` (after it exists)
2. **Always read:** The specific signal book file you plan to modify (1 of 4)
3. **Only if unsure about a constraint:** Full `program.md` reference sections
4. **Only if checkpoint seems stale or contradictory:** Full `results.tsv`

Do NOT re-read the full `program.md`, `evaluate.py`, or `CLAUDE.md` every
iteration. You read them once in Step 0. The checkpoint carries forward
everything you need.

### What Goes Where

| Information | Goes in... |
|---|---|
| Raw Tier 1 metrics per experiment | `results.tsv` (append) |
| All tier metrics (structured) | `results_detail.jsonl` (append) |
| Compressed running state | `checkpoint.md` (overwrite every 5) |
| Archival research narrative | `notes/summary_NNN.md` (every 10 experiments) |
| Session-end report | `notes/morning_report_YYYYMMDD.md` (once) |
```

- [ ] **Step 2: Verify the edit was applied correctly**

Run: `grep -n "Context Management Protocol" autoresearch/program.md`
Expected: The new section header appears after the Loop section.

- [ ] **Step 3: Commit**

```bash
git add autoresearch/program.md
git commit -m "autoresearch: add context management protocol to program.md"
```

---

### Task 4: Update `program.md` — Add Tiered Evaluation Protocol

**Files:**
- Modify: `autoresearch/program.md` (insert new section after Context Management Protocol)

- [ ] **Step 1: Add Tiered Evaluation Protocol section**

Insert after the Context Management Protocol section:

```markdown

---

## Tiered Evaluation Protocol

Three evaluation tiers. Higher tiers run less frequently and provide deeper
validation. Tier 1 is the existing `evaluate.py`. Tiers 2 and 3 are new.

### Tier 1: Signal Quality (every experiment)

```bash
uv run python autoresearch/evaluate.py
```

**Gate:** Hard. Must pass (composite improves, flags NONE) to keep.
This is the existing evaluation — no changes.

### Tier 2: Signal Robustness (every "keep")

```bash
uv run python autoresearch/evaluate_robustness.py
```

**Metrics:** IC decay curve [1d/3d/7d/14d/28d], rolling IC stability
(63d window), signal turnover.

**Gate:** Advisory. Log results to `results_detail.jsonl`. Flags include:
- `IC_HORIZON_CONCENTRATED`: 7d IC is >3x average of other horizons
- `IC_UNSTABLE`: rolling IC std > 2x mean IC
- `IC_RARELY_POSITIVE`: <40% of rolling windows have positive IC
- `HIGH_TURNOVER`: annualized turnover > 500%

Tier 2 flags do NOT auto-discard. Review them. If the same flag persists
across 3+ consecutive keeps, investigate before continuing.

### Tier 3: Portfolio Validation (every 5th "keep" in the session)

```bash
uv run python autoresearch/evaluate_portfolio.py
```

**Metrics:** Full IS backtest (Sharpe, CAGR, max DD, realized vol, Calmar),
CPCV snapshot (% positive paths, mean OOS Sharpe, PBO).

**Gate:** Advisory with red flags. Flags fire if ANY of these degrade vs.
the previous Tier 3 run:
- Sharpe drops by >0.15
- PBO increases by >0.10
- Max drawdown worsens by >5 percentage points
- CPCV % positive paths drops by >10 percentage points

If Tier 3 flags fire, investigate before continuing signal modifications.

### Results Detail Log

After every experiment, append one JSON line to `autoresearch/results_detail.jsonl`:

```json
{
  "experiment": N,
  "timestamp": "YYYY-MM-DDTHH:MM:SS",
  "commit": "abc1234",
  "tier1": { "mean_ic": ..., "tfl_ic": ..., ... "flags": "NONE" },
  "status": "keep|discard",
  "track": N,
  "description": "...",
  "tier2": { ... } or null,
  "tier3": { ... } or null
}
```

Tier 2 and Tier 3 fields are `null` when those tiers were not run.
```

- [ ] **Step 2: Verify the edit was applied correctly**

Run: `grep -n "Tiered Evaluation Protocol" autoresearch/program.md`
Expected: The new section header appears.

- [ ] **Step 3: Commit**

```bash
git add autoresearch/program.md
git commit -m "autoresearch: add tiered evaluation protocol to program.md"
```

---

### Task 5: Update `program.md` — Add Stopping Criteria and Morning Report

**Files:**
- Modify: `autoresearch/program.md` (insert after Tiered Evaluation Protocol section)

- [ ] **Step 1: Add Stopping Criteria section**

Insert after the Tiered Evaluation Protocol section:

```markdown

---

## Stopping Criteria

The session stops gracefully when further research is unlikely to yield
improvements. Three criteria — any one triggers a graceful exit.

### Criterion 1: Per-Track Exhaustion (All Tracks Dead)

Each research track has an independent "consecutive discard" counter.
After **5 consecutive discards** on a single track, that track is marked
**exhausted**. You may also explicitly mark a track as exhausted if you
determine (with documented reasoning) that no viable hypotheses remain.

Track discard counters **reset to 0** when a "keep" occurs on that track.

**Session stops when ALL 6 tracks are exhausted.** 5 discards on one track
does NOT stop the session — rotate to the next active track.

### Criterion 2: Parameter Budget Hard Cap

- **15 parameters:** Baseline budget (current state: 13/15).
- **15-20 parameters:** Soft cap. You can add parameters but MUST document
  the justification in the experiment log and checkpoint.
- **20-25 parameters:** 1-in-1-out zone. Adding a new parameter requires
  removing an existing one. Log both the addition and removal with rationale.
- **25 parameters:** Hard cap. No new parameters. If the next hypothesis
  requires a new parameter and no removal candidate exists, stop.

### Criterion 3: Full Rotation Failure

If you complete a full rotation through all 6 tracks (at least one experiment
per active track) with **zero keeps**, the session stops. This catches global
stagnation even when no individual track has hit 5 discards.

### Graceful Exit Procedure

When any stopping criterion fires:

1. Write final checkpoint (`autoresearch/notes/checkpoint.md`)
2. Generate morning report (see below)
3. Commit all changes: `git add -A && git commit -m "autoresearch: overnight session complete — [N] experiments, [K] kept"`
4. Stop cleanly. Do not attempt further experiments.

---

## Morning Report (Step 8)

When stopping criteria fire, generate `autoresearch/notes/morning_report_YYYYMMDD.md`:

```
# Overnight Autoresearch Report — YYYY-MM-DD

## Session Summary
- **Branch:** autoresearch/YYYYMMDD-HHMM
- **Experiments:** [total] run, [kept] kept, [discarded] discarded
- **Stop reason:** [which criterion fired and why]

## Composite Progression
- Start: [value] (experiment [N])
- End: [value] (experiment [M])
- Net change: [+/- value] ([%])

## IC Breakdown (start vs. end)
| Book | Start IC | End IC | Delta |
|------|----------|--------|-------|
| TFL | ... | ... | ... |
| TFS | ... | ... | ... |
| CTL | ... | ... | ... |
| CTS | ... | ... | ... |

## Experiments Summary
| # | Track | Status | Composite | Description |
|---|-------|--------|-----------|-------------|
| ... | ... | ... | ... | ... |

## Track Status
| Track | Experiments | Keeps | Status |
|-------|-------------|-------|--------|
| 1 | ... | ... | active/exhausted |
| 2 | ... | ... | active/exhausted |
| 3 | ... | ... | active/exhausted |
| 4 | ... | ... | active/exhausted |
| 5 | ... | ... | active/exhausted |
| 6 | ... | ... | active/exhausted |

## Tier 2 Highlights
[Any robustness flags across kept experiments]

## Tier 3 Results (if run)
[Portfolio validation metrics, deltas vs. previous]

## Key Findings
1. [Finding 1]
2. [Finding 2]

## Failure Patterns
1. [Pattern 1]: [why it fails, what to avoid]
2. [Pattern 2]: ...

## Recommended Next Actions
1. [Priority 1]
2. [Priority 2]
3. [Priority 3]

## Parameter Budget
[current]/25 used. [List any parameters added/removed this session.]
```

After writing the morning report, commit and exit.
```

- [ ] **Step 2: Verify the edits were applied correctly**

Run: `grep -n "Stopping Criteria\|Morning Report\|Graceful Exit" autoresearch/program.md`
Expected: All three section headers appear in the file.

- [ ] **Step 3: Commit**

```bash
git add autoresearch/program.md
git commit -m "autoresearch: add stopping criteria + morning report to program.md"
```

---

### Task 6: Update `program.md` — Modify Step 5 (Keep or Discard) for Tiered Evaluation

**Files:**
- Modify: `autoresearch/program.md` (edit existing Step 5)

- [ ] **Step 1: Update the existing Step 5 section**

Find the existing Step 5 block (around lines 99-127) and replace the "If keeping:" block to add Tier 2/3 triggers. The full updated Step 5:

```markdown
### Step 5: Keep or Discard

**KEEP** the change if ALL of these hold:
- `test_status` is PASS
- `composite` is strictly higher than previous best
- `flags` is NONE (no overfitting warnings)
- The improvement is plausible given your hypothesis

If keeping:
```bash
git add -A
git commit -m "autoresearch: [track] [brief description]

Hypothesis: [what you expected]
Result: composite [old] -> [new] ([+/- change])
IC: tfl=[x] tfs=[x] ctl=[x] cts=[x]
Params: [count]/25"
```

Then run **Tier 2** evaluation:
```bash
uv run python autoresearch/evaluate_robustness.py
```
Parse the output and log it alongside the keep in `results_detail.jsonl`.
Review any Tier 2 flags — they are advisory but persistent flags across
multiple keeps warrant investigation.

Track your session keep count. On every **5th keep** in this session,
also run **Tier 3**:
```bash
uv run python autoresearch/evaluate_portfolio.py
```
Log Tier 3 results to `results_detail.jsonl`. If Tier 3 flags fire
(portfolio degradation vs. previous run), investigate before continuing.

**DISCARD** if any of the keep conditions fail:
```bash
git checkout -- .
```
Increment the track's consecutive discard counter. Check stopping criteria.

**HOLD FOR REVIEW** if:
- `composite` improved but flags were raised
- Improvement was >50% in a single step
- A new signal has |IC corr| > 0.50 with an existing signal (below 0.70 threshold
  but worth noting)

Log held experiments with status `held` in results.tsv.
```

- [ ] **Step 2: Verify the edit**

Run: `grep -n "Tier 2\|Tier 3\|5th keep\|results_detail" autoresearch/program.md`
Expected: References to Tier 2, Tier 3, 5th keep, and results_detail.jsonl appear in Step 5.

- [ ] **Step 3: Commit**

```bash
git add autoresearch/program.md
git commit -m "autoresearch: update Step 5 with Tier 2/3 triggers and track discard counters"
```

---

### Task 7: Update `program.md` — Update Parameter Budget References

**Files:**
- Modify: `autoresearch/program.md` (update Hard Constraints section and param references)

- [ ] **Step 1: Update Hard Constraint 1 (parameter budget)**

Find the existing Hard Constraint 1 (around line 317-320) and replace with:

```markdown
1. **Parameter budget:** 25 hard cap. Currently 13 used (see PARAM_REGISTRY
   in evaluate.py). Budget tiers:
   - **15 baseline:** Original budget from spec.
   - **15-20 soft cap:** Can add parameters with documented justification.
   - **20-25 one-in-one-out:** Adding requires removing. Log both.
   - **25 hard cap:** No new parameters without removal.
```

- [ ] **Step 2: Update the commit message template in Step 5**

Find `Params: [count]/15` in Step 5 and replace with `Params: [count]/25`.

- [ ] **Step 3: Update Track 2 parameter budget note**

Find the "Parameter budget:" note in Track 2 (around line 212-215) and replace with:

```markdown
**Parameter budget:** Adding a signal with a new window parameter or threshold
costs 1 from the budget (currently 13/25, hard cap). If above 20, you must
remove an underperforming parameter for each one added (1-in-1-out zone).
Below 20, document the justification for the addition.
```

- [ ] **Step 4: Verify**

Run: `grep -n "/25\|hard cap\|soft cap\|one-in-one-out" autoresearch/program.md`
Expected: Updated parameter budget references throughout.

- [ ] **Step 5: Commit**

```bash
git add autoresearch/program.md
git commit -m "autoresearch: update parameter budget to 15/20/25 tiered caps"
```

---

### Task 8: Add Immutable File Entries for New Evaluation Scripts

**Files:**
- Modify: `autoresearch/program.md` (update Immutable Files list)

- [ ] **Step 1: Add the two new evaluation scripts to the Immutable Files list**

Find the Immutable Files section (around line 285) and add two entries:

```markdown
- `autoresearch/evaluate_robustness.py` — Tier 2 robustness evaluation
- `autoresearch/evaluate_portfolio.py` — Tier 3 portfolio validation
```

- [ ] **Step 2: Verify**

Run: `grep -n "evaluate_robustness\|evaluate_portfolio" autoresearch/program.md`
Expected: Both files listed in the Immutable Files section.

- [ ] **Step 3: Commit**

```bash
git add autoresearch/program.md
git commit -m "autoresearch: add Tier 2/3 scripts to immutable files list"
```

---

### Task 9: Initialize `results_detail.jsonl`

**Files:**
- Create: `autoresearch/results_detail.jsonl`

- [ ] **Step 1: Create an empty JSONL file**

```bash
touch autoresearch/results_detail.jsonl
```

This file starts empty. The autoresearch agent appends one JSON line per experiment.

- [ ] **Step 2: Add to `.gitignore` consideration**

Check if `results_detail.jsonl` should be tracked (yes — it's the experiment audit trail, same as `results.tsv`). No gitignore change needed.

- [ ] **Step 3: Commit**

```bash
git add autoresearch/results_detail.jsonl
git commit -m "autoresearch: initialize results_detail.jsonl for tiered evaluation logging"
```

---

### Task 10: Update CLAUDE.md on Main Branch

**Files:**
- Modify: `CLAUDE.md` (update autoresearch section to reflect overnight capabilities)

- [ ] **Step 1: Merge current branch to main**

```bash
git checkout autoresearch/20260403-1854
git merge autoresearch/20260403-2330 --no-edit
```

- [ ] **Step 2: Update CLAUDE.md autoresearch documentation**

Add or update the following in the "Commands" section of `CLAUDE.md`:

```markdown
# --- Autoresearch (overnight mode) ---
# Tiered evaluation
uv run python autoresearch/evaluate.py              # Tier 1: IC + correlation (every experiment)
uv run python autoresearch/evaluate_robustness.py    # Tier 2: IC decay, rolling IC, turnover (every keep)
uv run python autoresearch/evaluate_portfolio.py     # Tier 3: full backtest + CPCV + PBO (every 5th keep)
```

Update the "Completed layers" table to note the overnight autoresearch capability:

```markdown
| Autoresearch framework (overnight mode, tiered eval, smart stopping) | Done | `autoresearch/` | -- |
```

Update the "Known technical decisions" section to add:

```markdown
**Autoresearch overnight mode:** Single long-running Claude Code session with
context management (checkpoint every 5 experiments), tiered evaluation (Tier 1
signal quality → Tier 2 robustness → Tier 3 portfolio validation), and smart
stopping criteria (per-track exhaustion after 5 consecutive discards, parameter
budget 15/20/25 tiered caps, full rotation failure). Morning report generated
on session exit.
```

Update the parameter budget reference from 15 to 25:

```markdown
**Parameter budget status:** 25 hard cap (15 baseline / 20 soft / 25 hard).
Current count: 13/25. Correlation-adjusted divisor uses existing Ledoit-Wolf
covariance (no new parameters). target_scale is calibration, not optimization.
```

- [ ] **Step 3: Commit on main branch**

```bash
git add CLAUDE.md
git commit -m "docs: update CLAUDE.md with overnight autoresearch capabilities"
```

---

## File Map Summary

| File | Action | Task |
|------|--------|------|
| `autoresearch/evaluate_robustness.py` | Create | Task 1 |
| `autoresearch/evaluate_portfolio.py` | Create | Task 2 |
| `autoresearch/program.md` | Modify (add 3 sections, update Step 5, update params) | Tasks 3-8 |
| `autoresearch/results_detail.jsonl` | Create (empty) | Task 9 |
| `CLAUDE.md` | Modify (update docs) | Task 10 |

## Files NOT Modified

| File | Reason |
|------|--------|
| `autoresearch/evaluate.py` | Immutable Tier 1 evaluator |
| `autoresearch/results.tsv` | Format unchanged |
| `src/signals/books/*.py` | Agent-modified during experiments, not by this plan |
| `src/regime/templates.py` | Locked template weights |
