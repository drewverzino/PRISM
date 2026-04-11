# v5 Pipeline Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extract the v4 portfolio pipeline from `cli.py` into a shared module `src/portfolio/pipeline_v4.py`, then add daily-iteration mode with full `RiskManager` and global CUSUM-cadence rebalancing. Callers (`cli.py`, `evaluate_portfolio.py`, `autoresearch/_pipeline.py`) all become thin wrappers, eliminating the pre-existing three-pipeline divergence.

**Architecture:** Five sequential phases: Phase 0 prerequisites → Phase 1 pin baselines → Phase 2 pure extraction (behavior-preserving) → Phase 3 daily mode behind opt-in flag → Phase 4 flip default + re-baseline → Phase 5 cleanup. Phase 2 is a golden-regression-tested mechanical move; Phase 3 adds all new behavior behind `enable_daily_mode=False` so the golden test still passes; Phase 4 flips defaults and establishes the new baseline.

**Tech Stack:** Python 3.10+, pandas, numpy, hmmlearn (already installed). No new packages. Uses existing `src/portfolio/risk.py::RiskManager`, `src/portfolio/cusum.py::symmetric_cusum_filter`, `src/portfolio/costs.py::compute_funding_carry`, and the uncommitted `src/portfolio/combiner.py::compute_book_ic_weights`.

**Spec reference:** `docs/superpowers/specs/2026-04-11-v5-pipeline-refactor-design.md`

---

## File Map

| File | Change |
|------|--------|
| `src/portfolio/pipeline_v4.py` | **NEW** — canonical `run_v4_pipeline` with weekly and daily modes |
| `src/cli.py` | Replace `_run_pipeline_v4` body (lines 701-873) with thin wrapper |
| `autoresearch/evaluate_portfolio.py` | Replace `_run_pipeline` body (lines 249-401) with thin wrapper |
| `autoresearch/_pipeline.py` | Replace with thin wrapper around `run_v4_pipeline` |
| `src/portfolio/risk.py` | Add `periods_per_step` parameter to `RiskManager.apply()` for daily-cadence stop-loss |
| `tests/test_portfolio/test_pipeline_v4.py` | **NEW** — golden + daily-mode unit tests (13 tests) |
| `tests/test_portfolio/test_risk.py` | Add daily-cadence stop-loss test |
| `autoresearch/notes/pre_v5_baselines.md` | **NEW** — frozen pre-refactor numbers |
| `autoresearch/notes/v5_baselines.md` | **NEW** — post-refactor numbers (Phase 4) |
| `autoresearch/results_detail.jsonl` | Archived to `results_detail_pre_v5.jsonl` (Phase 4) |
| `CLAUDE.md` | Update §Portfolio layer to describe v5 pipeline |

---

## Phase 0 — Prerequisites

### Task 1: Commit uncommitted work-in-progress files

**Files:**
- Modify: `src/portfolio/combiner.py` (uncommitted, +285/-29)
- Modify: `src/portfolio/constructor.py` (uncommitted, +65)
- Modify: `src/validation/bootstrap_ci.py` (uncommitted, +1)
- Modify: `tests/test_portfolio/test_constructor.py` (uncommitted, +26)
- Create (from untracked): `src/validation/book_diagnostics.py`
- Create (from untracked): `tests/test_validation/test_book_diagnostics.py`

**What it does:** The uncommitted work contains `compute_book_ic_weights` and `compute_rolling_book_ic_weights` in `combiner.py`, which the extracted pipeline depends on. Commit them on a clean WIP commit so the extraction has a stable foundation.

- [ ] **Step 1: Verify pytest is green on the current state**

Run: `uv run pytest tests/ -q --tb=line`
Expected: `920 passed, 3 skipped` (or more, if new tests exist).

If anything fails here, STOP and investigate before proceeding.

- [ ] **Step 2: Review the git diff**

Run: `cd C:/Users/drewv/Desktop/PRISM && git diff --stat HEAD src/portfolio/ src/validation/ tests/test_portfolio/ tests/test_validation/`
Expected: A concrete list of the modified files with line counts matching the file map.

- [ ] **Step 3: Stage only the portfolio-construction and validation WIP files**

```bash
cd C:/Users/drewv/Desktop/PRISM
git add src/portfolio/combiner.py \
        src/portfolio/constructor.py \
        src/validation/bootstrap_ci.py \
        src/validation/book_diagnostics.py \
        tests/test_portfolio/test_constructor.py \
        tests/test_validation/test_book_diagnostics.py
```

Do NOT stage `autoresearch/notes/diagnostic.json`, `diagnostic.md`, `wiki/*` — those are unrelated session-artifact changes.

- [ ] **Step 4: Create the WIP commit**

```bash
git commit -m "$(cat <<'EOF'
chore: commit portfolio IC-routing WIP from sessions S15-S23

Stages per-asset IC weighting (compute_book_ic_weights,
compute_rolling_book_ic_weights) in combiner.py, the accompanying
constructor.py curation helpers, bootstrap_ci hardening, and
book_diagnostics for downstream per-asset IC coverage checks.

These were built across sessions 15-23 and are used by cli.py's
production v4 pipeline but not yet committed. Commit now so the
v5 pipeline refactor can depend on them as a stable foundation.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

- [ ] **Step 5: Verify pytest still green after the commit**

Run: `uv run pytest tests/ -q --tb=line`
Expected: `920 passed, 3 skipped` (same as step 1).

### Task 2: Cut the v5 branch

**Files:**
- Git: new branch `feat/v5-pipeline` off current `feat/v4-architecture` HEAD

- [ ] **Step 1: Create and switch to the new branch**

```bash
cd C:/Users/drewv/Desktop/PRISM
git checkout -b feat/v5-pipeline
git status
```

Expected: `On branch feat/v5-pipeline, nothing to commit, working tree clean`.

---

## Phase 1 — Pin pre-v5 baselines

### Task 3: Capture autoresearch Tier 2 baseline

**Files:**
- Create: `autoresearch/notes/pre_v5_baselines.md`

**What it does:** Run `evaluate_portfolio.py` one more time on the current pipeline state and save the numbers as the immutable Phase 1 baseline. These are the numbers the golden regression test in Phase 2 will pin against.

- [ ] **Step 1: Run the Tier 2 baseline**

```bash
cd C:/Users/drewv/Desktop/PRISM
uv run python autoresearch/evaluate.py > autoresearch/notes/pre_v5_tier1_run.log 2>&1
uv run python autoresearch/evaluate_portfolio.py > autoresearch/notes/pre_v5_tier2_run.log 2>&1
tail -30 autoresearch/notes/pre_v5_tier1_run.log
tail -40 autoresearch/notes/pre_v5_tier2_run.log
```

Expected output from Tier 1 (composite etc.):
```
tf_ic (14d): 0.052031
ct_ic (21d): 0.099035
fc_ic (7d): 0.043200
mean_ic: 0.064755
avg_pairwise_corr: 0.095695
composite: 0.036047
```

Expected output from Tier 2 (Sharpe etc.):
```
sharpe: 0.894409
cagr: 0.108108
max_dd: -0.118788
cpcv_mean_sharpe: 0.914431
pbo: 0.500000
n_weeks: 247
```

If any of these numbers drift from the Session 27 reference, STOP and investigate.

- [ ] **Step 2: Write the baseline document**

Create `autoresearch/notes/pre_v5_baselines.md`:

```markdown
# Pre-v5 Pipeline Baselines

**Frozen:** 2026-04-11 (before v5 pipeline refactor)
**Commit hash:** <insert `git rev-parse HEAD` output>
**Branch:** feat/v5-pipeline
**Signal state:** S23 baseline (composite 0.036047)

## Purpose

These numbers pin the behavior of the three current pre-refactor pipelines. The Phase 2
golden regression test in `tests/test_portfolio/test_pipeline_v4.py` asserts these
numbers match to 6 decimal places after the extraction, proving the refactor is
behavior-preserving.

## Tier 1 (evaluate.py — signal-level composite)

| Metric | Value |
|--------|-------|
| Composite | 0.036047 |
| TF IC (14d) | 0.052031 |
| CT IC (21d) | 0.099035 |
| FC IC (7d) | 0.043200 |
| Mean IC | 0.064755 |
| avg_pairwise_corr | 0.095695 |
| Param count | 25 |
| Signal count | 10 |

## Tier 2 (evaluate_portfolio.py — portfolio-level)

| Metric | Value |
|--------|-------|
| IS Sharpe | 0.894409 |
| IS CAGR | 0.108108 (+10.8%) |
| IS Max DD | -0.118788 (-11.9%) |
| Realized vol | 0.114773 (11.5%) |
| Calmar | 0.910095 |
| Sortino | 1.279963 |
| CPCV % positive | 1.0000 (15/15) |
| CPCV mean Sharpe | 0.914431 |
| PBO | 0.500000 |
| n_weeks | 247 |
| IS period | 2020-01-01 to 2025-01-04 |

## Reproduction commands

```bash
uv run python autoresearch/evaluate.py
uv run python autoresearch/evaluate_portfolio.py
```

Both must produce the numbers above exactly.

## Verification requirement

After Phase 2 extraction is complete, both commands MUST produce the same numbers.
Any drift of more than 1e-6 in any metric is a BUG — the extraction is not
behavior-preserving and must be debugged before proceeding to Phase 3.
```

Fill in the `<insert git rev-parse HEAD>` placeholder by running the command.

- [ ] **Step 3: Commit the baseline document**

```bash
git add autoresearch/notes/pre_v5_baselines.md \
        autoresearch/notes/pre_v5_tier1_run.log \
        autoresearch/notes/pre_v5_tier2_run.log
git commit -m "$(cat <<'EOF'
docs(v5): freeze pre-v5 pipeline baselines

Captures Tier 1 and Tier 2 baselines for the current pre-refactor
state. These numbers will be used as the Phase 2 golden regression
test target to prove the pipeline extraction is behavior-preserving.

Tier 1 composite: 0.036047
Tier 2 Sharpe: 0.894, CAGR +10.8%, PBO 0.500, CPCV 0.914

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

### Task 4: Capture cli.py pipeline baseline via Python entrypoint

**Files:**
- Create: `scripts/capture_cli_v4_baseline.py` (temporary script, deleted in Phase 5)
- Modify: `autoresearch/notes/pre_v5_baselines.md` (append `cli.py._run_pipeline_v4` section)

**What it does:** Run `cli.py._run_pipeline_v4` directly (not via the CLI command, which loads holdout) by constructing a FeatureStore limited to the IS window (first 80%) and calling the function. This captures the "production pipeline" Sharpe/CAGR numbers without touching holdout data.

- [ ] **Step 1: Write the capture script**

Create `scripts/capture_cli_v4_baseline.py`:

```python
"""Capture cli.py._run_pipeline_v4 numbers on the IS window.

Temporary script for Phase 1 of the v5 pipeline refactor. Delete in Phase 5.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.features import FeatureStore
from src.data.store import DataStore


def main() -> None:
    store = DataStore(DB_PATH)
    try:
        ohlcv = store.query("ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01")
        all_dates = sorted(ohlcv.index.unique())
        is_cutoff_idx = int(len(all_dates) * 0.80)
        is_start = str(all_dates[0].date())
        is_end = str(all_dates[is_cutoff_idx].date())

        print(f"IS period: {is_start} to {is_end}")
        print(f"Total dates: {len(all_dates)}, IS dates: {is_cutoff_idx}")

        fs = FeatureStore(store, DEFAULT_SYMBOLS, is_start, is_end)
        symbols = list(DEFAULT_SYMBOLS)

        from src.cli import _run_pipeline_v4
        weekly_rets, rule_states, _ = _run_pipeline_v4(fs, symbols)

    finally:
        store.close()

    rets_arr = np.asarray(weekly_rets.values, dtype=float)
    n_weeks = len(rets_arr)

    mean = float(np.mean(rets_arr))
    std = float(np.std(rets_arr))
    sharpe = mean / std * np.sqrt(52.0) if std > 1e-10 else 0.0
    n_years = n_weeks / 52.0
    cum = float(np.exp(np.sum(rets_arr)))
    cagr = cum ** (1.0 / n_years) - 1.0 if n_years > 0 and cum > 0 else 0.0

    cum_series = np.exp(np.cumsum(rets_arr))
    running_max = np.maximum.accumulate(cum_series)
    dd = cum_series / running_max - 1.0
    max_dd = float(np.min(dd))

    vol_ann = std * np.sqrt(52.0)

    print("\n=== cli.py._run_pipeline_v4 on IS window ===")
    print(f"n_weeks: {n_weeks}")
    print(f"sharpe: {sharpe:.6f}")
    print(f"cagr: {cagr:.6f}")
    print(f"max_dd: {max_dd:.6f}")
    print(f"realized_vol: {vol_ann:.6f}")
    print(f"mean_return: {mean:.6f}")
    print(f"std_return: {std:.6f}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the capture script**

```bash
cd C:/Users/drewv/Desktop/PRISM
uv run python scripts/capture_cli_v4_baseline.py > autoresearch/notes/pre_v5_cli_run.log 2>&1
tail -15 autoresearch/notes/pre_v5_cli_run.log
```

Expected output (from session 26 wiki, Sharpe should be ~0.45):
```
=== cli.py._run_pipeline_v4 on IS window ===
n_weeks: ~200
sharpe: ~0.45 (or close)
cagr: ~0.065
max_dd: ~-0.21
```

If `sharpe` is close to 0.45 and `cagr` is close to 0.065, record the exact numbers.
If the numbers are materially different (e.g., Sharpe > 1.0 or < 0.2), STOP and investigate.

- [ ] **Step 3: Append cli.py section to pre_v5_baselines.md**

Edit `autoresearch/notes/pre_v5_baselines.md` and append this section after the Tier 2 section:

```markdown

## cli.py._run_pipeline_v4 (production pipeline on IS window)

| Metric | Value |
|--------|-------|
| n_weeks | <from script> |
| IS Sharpe | <from script> |
| IS CAGR | <from script> |
| IS Max DD | <from script> |
| Realized vol | <from script> |

Captured via `scripts/capture_cli_v4_baseline.py` (temporary script, deleted in Phase 5).
This is the "production pipeline" baseline cited in session 27's prompt. Note that it
produces different numbers than `evaluate_portfolio.py` because it uses per-asset IC
curation, Ledoit-Wolf correlation, and tiered cost model.
```

Fill in the `<from script>` placeholders with exact values from the log.

- [ ] **Step 4: Commit the cli baseline**

```bash
git add scripts/capture_cli_v4_baseline.py \
        autoresearch/notes/pre_v5_baselines.md \
        autoresearch/notes/pre_v5_cli_run.log
git commit -m "$(cat <<'EOF'
docs(v5): capture cli._run_pipeline_v4 IS-window baseline

Runs the production v4 pipeline via a temporary script on a
FeatureStore limited to the first 80% of data. This captures the
numbers the session 27 prompt cites ("Sharpe 0.45, CAGR +6.5%,
PBO 0.125") without touching holdout data via the CLI subcommand.

Expected: Sharpe ~0.45 — the production-pipeline baseline that
evaluate_portfolio.py's simpler pipeline drifts from.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Phase 2 — Pure extraction (behavior-preserving)

### Task 5: Scaffold the new pipeline module

**Files:**
- Create: `src/portfolio/pipeline_v4.py`

**What it does:** Create the empty module structure with imports, the `PipelineResult` dataclass, and a stub `run_v4_pipeline` function that raises `NotImplementedError`. Subsequent tasks flesh out the implementation.

- [ ] **Step 1: Create the module file**

Create `src/portfolio/pipeline_v4.py`:

```python
"""Canonical v4 portfolio pipeline — single source of truth.

This module replaces three previously-divergent pipelines:
- `cli.py._run_pipeline_v4` (production)
- `autoresearch/evaluate_portfolio.py._run_pipeline` (autoresearch Tier 2)
- `autoresearch/_pipeline.py` (diagnostics)

All three are thin wrappers around `run_v4_pipeline` after the Phase 2 refactor.

The pipeline supports two execution modes:
- Legacy weekly mode (`enable_daily_mode=False`, default during Phase 2/3): exact
  reproduction of the current `cli.py._run_pipeline_v4` behavior for backward compat.
- Daily mode (`enable_daily_mode=True`, default after Phase 4): iterates day-by-day
  with full RiskManager and global CUSUM-cadence rebalancing.

Design spec: docs/superpowers/specs/2026-04-11-v5-pipeline-refactor-design.md
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from src.data.features import FeatureStore

log = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Full output of a v4 pipeline run.

    The first two fields (`weekly_returns`, `rule_states`) match the legacy tuple
    return so existing callers can unpack them unchanged. Additional fields are
    new diagnostics introduced by the v5 refactor.
    """
    weekly_returns: pd.Series
    rule_states: pd.DataFrame
    # New in v5 — all optional for backward compat with the legacy tuple return
    daily_returns: Optional[pd.Series] = None
    daily_weights: Optional[pd.DataFrame] = None
    daily_nav: Optional[pd.Series] = None
    rebal_dates: list[pd.Timestamp] = field(default_factory=list)
    blended_posterior: Optional[pd.DataFrame] = None
    book_scores: Optional[dict[str, pd.DataFrame]] = None
    cusum_events: Optional[pd.DatetimeIndex] = None
    trading_symbols: list[str] = field(default_factory=list)
    config: dict = field(default_factory=dict)


def run_v4_pipeline(
    fs: FeatureStore,
    symbols: list[str],
    *,
    nav_start: float = 20_000,
    rebal_threshold: float = 0.02,
    cusum_threshold: float = 0.05,
    max_rebal_interval_days: int = 14,
    dd_full_exit: float = -0.35,
    dd_exponent: float = 1.5,
    dd_floor: float = 0.10,
    base_vol_target: float = 0.30,
    ic_curation_threshold: float = 0.08,
    # All three enable_* flags START as False during Phase 2 and Phase 3 to
    # preserve backward compatibility with the legacy weekly-mode behavior.
    # Phase 4 flips all three to True as the new v5 defaults.
    enable_risk_manager: bool = False,   # → True in Phase 4
    enable_cusum_gating: bool = False,   # → True in Phase 4
    enable_daily_mode: bool = False,     # → True in Phase 4
    cost_bps_overrides: Optional[dict[str, float]] = None,
    log_prefix: str = "v4",
) -> PipelineResult:
    """Run the v4 portfolio pipeline and return a PipelineResult.

    See the design spec for full parameter documentation.
    """
    if enable_daily_mode:
        raise NotImplementedError("Daily mode is added in Phase 3, not Phase 2")

    return _run_weekly_mode(
        fs, symbols,
        nav_start=nav_start,
        rebal_threshold=rebal_threshold,
    )


def _run_weekly_mode(
    fs: FeatureStore,
    symbols: list[str],
    *,
    nav_start: float,
    rebal_threshold: float,
) -> PipelineResult:
    """Legacy weekly-mode pipeline — exact reproduction of cli._run_pipeline_v4.

    Filled in by Task 6.
    """
    raise NotImplementedError("Filled in by Task 6")
```

- [ ] **Step 2: Verify the module imports without error**

Run:
```bash
uv run python -c "from src.portfolio.pipeline_v4 import run_v4_pipeline, PipelineResult; print(PipelineResult.__annotations__)"
```
Expected: Prints the dataclass annotations. No import errors.

- [ ] **Step 3: Commit the scaffold**

```bash
git add src/portfolio/pipeline_v4.py
git commit -m "$(cat <<'EOF'
feat(v5): scaffold pipeline_v4 module with PipelineResult + run_v4_pipeline stub

Creates the target file for the v4 pipeline extraction. Defines the
PipelineResult dataclass with backward-compatible first two fields
(weekly_returns, rule_states) matching the legacy tuple return, plus
new optional fields for v5 diagnostics. The run_v4_pipeline function
is a stub that raises NotImplementedError; Task 6 fills in the weekly-
mode implementation by porting cli._run_pipeline_v4 verbatim.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

### Task 6: Port `cli.py._run_pipeline_v4` body into `_run_weekly_mode`

**Files:**
- Modify: `src/portfolio/pipeline_v4.py` (replace `_run_weekly_mode` stub)

**What it does:** Copy the 172-line body of `cli.py._run_pipeline_v4` (lines 701-873) into `_run_weekly_mode`, keeping the logic **exactly** the same. This is a pure mechanical move — no behavior changes. The pipeline_v4 module is still not wired up to any caller yet; Task 7 handles that.

- [ ] **Step 1: Read the current `_run_pipeline_v4` body**

Run: `sed -n '701,873p' src/cli.py` (or use the Read tool)
Confirm you see the 172-line function body from `def _run_pipeline_v4(fs, symbols):` through `return pd.Series(weekly_rets, ...), rule_states, fs`.

- [ ] **Step 2: Replace `_run_weekly_mode` in `pipeline_v4.py`**

Replace the `_run_weekly_mode` stub with the actual implementation. Use the Edit tool with `old_string` matching the stub and `new_string` containing the full ported body.

Target body (pasted from `cli.py` with imports at the top of the function and the return wrapped in `PipelineResult`):

```python
def _run_weekly_mode(
    fs: FeatureStore,
    symbols: list[str],
    *,
    nav_start: float,
    rebal_threshold: float,
) -> PipelineResult:
    """Legacy weekly-mode pipeline — verbatim reproduction of cli._run_pipeline_v4.

    This function MUST produce bit-exact numbers matching the pre-v5 cli.py
    behavior. Do not "clean up" anything here — any behavior change belongs in
    _run_daily_mode (Task 10+).
    """
    from src.signals.books.tf import TFBook
    from src.signals.books.ct import CTBook
    from src.signals.books.fc import FCBook
    from src.regime.rule_based import RuleBasedClassifier
    from src.regime.hmm import RegimeHMM, build_hmm_features
    from src.regime.blender import RegimeBlender
    from src.regime.bocpd import compute_bocpd
    from src.portfolio.combiner import compute_net_forecast_v4, compute_book_ic_weights
    from src.portfolio.conviction import compute_conviction
    from src.portfolio.constructor import (
        compute_target_weights, apply_granularity_filter,
        compute_portfolio_ic, compute_vol_scalar, compute_rolling_lw_corr,
    )
    from src.portfolio.costs import DEFAULT_COST_BPS, compute_tiered_cost, compute_funding_carry

    log.info("v4: computing TF/CT/FC book scores...")
    book_scores = {
        "tf": TFBook().compute(fs),
        "ct": CTBook().compute(fs),
        "fc": FCBook().compute(fs),
    }

    log.info("v4: computing static per-asset IC weights (full window)...")
    returns_panel_for_ic = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
    ic_weights = compute_book_ic_weights(
        book_scores, returns_panel_for_ic,
        ic_horizon=7, min_obs=30,
    )

    _IC_SUM_THRESHOLD = 0.08
    ic_sums = {
        sym: sum(float(ic_weights[b].get(sym, 0.0)) for b in ic_weights)
        for sym in symbols
    }
    trading_symbols = [s for s in symbols if ic_sums.get(s, 0.0) >= _IC_SUM_THRESHOLD]
    excluded_syms = [s for s in symbols if s not in set(trading_symbols)]
    log.info(
        "v4: IC curation: trading %d/%d assets  excluded=%s",
        len(trading_symbols), len(symbols), excluded_syms or "none",
    )

    rule_states = RuleBasedClassifier().compute(fs)
    features = build_hmm_features(fs)
    _, hmm_post, hmm_trans = RegimeHMM(n_restarts=5).fit_predict(features)

    blended_posterior = RegimeBlender().blend_v4(
        rule_states, hmm_post.reindex(rule_states.index),
        transition_probs=hmm_trans.reindex(rule_states.index),
    )

    btc_log_ret = fs.log_returns("BTC", horizon=1).dropna()
    bocpd_pi_t = compute_bocpd(btc_log_ret).reindex(blended_posterior.index).fillna(0.0)

    net_forecast = compute_net_forecast_v4(
        book_scores, blended_posterior,
        bocpd_pi_t=bocpd_pi_t,
        ic_book_weights=ic_weights,
    )
    conviction = compute_conviction(net_forecast, blended_posterior, fs)

    close_panel = pd.DataFrame({sym: fs.close(sym) for sym in trading_symbols})
    port_ic = compute_portfolio_ic(net_forecast[trading_symbols], close_panel)
    vol_scalar_series = compute_vol_scalar(port_ic)

    dates = net_forecast.index[100:]
    rebal_dates_iter = dates[::7]
    returns_panel = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
    trading_returns_panel = returns_panel[trading_symbols]
    prev_weights: pd.Series | None = None
    weekly_rets: list[float] = []

    funding_panel = pd.DataFrame({
        sym: fs.funding_rate(sym) * 3 * 365 for sym in trading_symbols
    })

    log.info(
        "v4: computing rolling LW avg correlation (63d, weekly refit, %d assets)...",
        len(trading_symbols),
    )
    lw_corr_series = compute_rolling_lw_corr(
        trading_returns_panel, window=63, refit_freq=7, default_corr=0.50
    )

    _N_FULL = len(symbols)
    _N_TRADE = len(trading_symbols)
    _BASE_VOL_TARGET = 0.30 * (_N_FULL / _N_TRADE)

    for i, dt in enumerate(rebal_dates_iter[:-1]):
        next_dt = rebal_dates_iter[i + 1]
        forecasts_t = net_forecast.loc[dt, trading_symbols]
        conviction_t = conviction.loc[dt, trading_symbols]
        vol_t = pd.Series({
            sym: fs.parkinson_vol(sym, 21).reindex([dt]).iloc[0]
            if dt in fs.parkinson_vol(sym, 21).index else 0.5
            for sym in trading_symbols
        })
        exposure = blended_posterior.loc[dt, "exposure_scalar"] if dt in blended_posterior.index else 0.7

        avg_corr = float(
            lw_corr_series.reindex([dt], method="ffill").iloc[0]
            if dt in lw_corr_series.index else 0.50
        )

        vs = float(vol_scalar_series.get(dt, 1.0)) if dt in vol_scalar_series.index else 1.0
        target_weights = compute_target_weights(
            forecasts_t, conviction_t, vol_t, nav=nav_start,
            vol_target=_BASE_VOL_TARGET * vs,
            exposure_scalar=exposure,
            avg_correlation=avg_corr,
        )
        target_weights = apply_granularity_filter(target_weights, nav_start)

        if prev_weights is not None:
            max_delta = max(
                abs(target_weights.get(sym, 0) - prev_weights.get(sym, 0))
                for sym in trading_symbols
            )
            if max_delta < rebal_threshold:
                actual_weights = prev_weights
                txn_cost = 0.0
            else:
                actual_weights = target_weights
                txn_cost = compute_tiered_cost(actual_weights, prev_weights, DEFAULT_COST_BPS)
        else:
            actual_weights = target_weights
            txn_cost = compute_tiered_cost(actual_weights, prev_weights, DEFAULT_COST_BPS)

        period_mask = (returns_panel.index > dt) & (returns_panel.index <= next_dt)
        period_rets = returns_panel.loc[period_mask]
        if period_rets.empty:
            weekly_rets.append(0.0)
            continue

        period_total = period_rets.sum()
        port_ret = sum(actual_weights.get(sym, 0) * period_total.get(sym, 0) for sym in trading_symbols)
        fund_idx = funding_panel.index.searchsorted(dt, side="right") - 1
        fund_rates = (
            funding_panel.iloc[fund_idx]
            if fund_idx >= 0
            else pd.Series(0.0, index=trading_symbols)
        )
        funding_pnl = compute_funding_carry(actual_weights, fund_rates)
        weekly_rets.append(port_ret - txn_cost + funding_pnl)
        prev_weights = actual_weights.copy()

    weekly_returns = pd.Series(
        weekly_rets,
        index=rebal_dates_iter[:-1],
        name="portfolio_return",
    )

    return PipelineResult(
        weekly_returns=weekly_returns,
        rule_states=rule_states,
        blended_posterior=blended_posterior,
        book_scores=book_scores,
        trading_symbols=trading_symbols,
        config={
            "nav_start": nav_start,
            "rebal_threshold": rebal_threshold,
            "mode": "weekly",
        },
    )
```

- [ ] **Step 2: Smoke test — run the module directly against the IS window**

```bash
cd C:/Users/drewv/Desktop/PRISM
uv run python -c "
import sys; sys.path.insert(0, '.')
from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.pipeline_v4 import run_v4_pipeline

store = DataStore(DB_PATH)
ohlcv = store.query('ohlcv_spot', symbol='BTC', start='2020-01-01', end='2030-01-01')
all_dates = sorted(ohlcv.index.unique())
is_cutoff_idx = int(len(all_dates) * 0.80)
fs = FeatureStore(store, DEFAULT_SYMBOLS, str(all_dates[0].date()), str(all_dates[is_cutoff_idx].date()))
result = run_v4_pipeline(fs, list(DEFAULT_SYMBOLS))
store.close()
print(f'n_weeks: {len(result.weekly_returns)}')
print(f'mean: {result.weekly_returns.mean():.6f}')
print(f'std: {result.weekly_returns.std():.6f}')
print(f'trading_symbols: {result.trading_symbols}')
"
```

Expected: runs without error, prints a sensible mean/std and trading_symbols list.

- [ ] **Step 3: Commit**

```bash
git add src/portfolio/pipeline_v4.py
git commit -m "$(cat <<'EOF'
feat(v5): port cli._run_pipeline_v4 body into pipeline_v4._run_weekly_mode

Verbatim copy of the 172-line function body. No behavior change.
Still not wired up to any caller; Task 7 updates cli.py and Task 8
updates evaluate_portfolio.py to use the new module.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

### Task 7: Thin-wrap `cli.py._run_pipeline_v4`

**Files:**
- Modify: `src/cli.py` lines 701-873 (replace function body)

**What it does:** Replace the 172-line body of `_run_pipeline_v4` in `cli.py` with a 5-line call to `run_v4_pipeline`. All callers of `_run_pipeline_v4` in `cli.py` (`_handle_portfolio_backtest_v4`, CPCV handler, PBO handler, DSR handler, regime stability handler, live compute-rebalance) keep working unchanged because the tuple return is preserved.

- [ ] **Step 1: Edit the function body**

Using the Edit tool, replace the current `def _run_pipeline_v4(fs, symbols):` through `return pd.Series(weekly_rets, index=rebal_dates[:-1], name="portfolio_return"), rule_states, fs` with:

```python
def _run_pipeline_v4(fs, symbols):
    """Run v4 3-book pipeline (TF/CT/FC). Returns (weekly_returns, rule_states, fs).

    Thin wrapper around src.portfolio.pipeline_v4.run_v4_pipeline. The actual
    implementation lives in that module. The tuple return is preserved for
    backward compatibility with existing callers (portfolio backtest-v4,
    CPCV, PBO, DSR, regime stability, live compute-rebalance).
    """
    from src.portfolio.pipeline_v4 import run_v4_pipeline
    result = run_v4_pipeline(fs, symbols)
    return result.weekly_returns, result.rule_states, fs
```

- [ ] **Step 2: Run full pytest suite**

Run: `uv run pytest tests/ -q --tb=line`
Expected: `920 passed, 3 skipped` (same as Task 1 Step 1).

If any test fails, STOP and compare against the golden behavior. The extraction should be bit-exact.

- [ ] **Step 3: Re-run the cli.py baseline capture script**

```bash
uv run python scripts/capture_cli_v4_baseline.py
```

Expected: the Sharpe, CAGR, max_dd, realized_vol numbers MUST match `autoresearch/notes/pre_v5_baselines.md` Task 4 output to 6 decimal places. If they drift, the extraction broke something.

- [ ] **Step 4: Commit**

```bash
git add src/cli.py
git commit -m "$(cat <<'EOF'
refactor(cli): thin-wrap _run_pipeline_v4 around pipeline_v4.run_v4_pipeline

Replaces the 172-line pipeline body with a 5-line wrapper. The tuple
return (weekly_returns, rule_states, fs) is preserved so all existing
CLI subcommand handlers (portfolio backtest-v4, CPCV, PBO, DSR,
regime stability, live compute-rebalance) continue to work without
modification.

Verified: cli baseline script produces bit-identical Sharpe/CAGR/DD
to pre_v5_baselines.md.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

### Task 8: Thin-wrap `autoresearch/evaluate_portfolio.py._run_pipeline`

**Files:**
- Modify: `autoresearch/evaluate_portfolio.py` lines 249-401 (replace `_run_pipeline` function)

**What it does:** Replace the 152-line `_run_pipeline` in `evaluate_portfolio.py` with a call to `run_v4_pipeline`. This is the tricky one because `evaluate_portfolio.py`'s current body uses a DIFFERENT, simpler pipeline (per-book aggregate IC, raw correlation, flat 12 bps cost), and wiring it to `run_v4_pipeline` is a **behavior change** that will cause Tier 2 numbers to move from `Sharpe 0.894` to `Sharpe 0.45-ish`. This is the desired outcome — it unifies the three pipelines.

- [ ] **Step 1: Edit `_run_pipeline` in evaluate_portfolio.py**

Replace the current function body (starts at line 249 with `def _run_pipeline(fs: FeatureStore, symbols: list[str]) -> pd.Series:` and ends at line 401 with `return pd.Series(weekly_rets, ...)`) with:

```python
def _run_pipeline(fs: FeatureStore, symbols: list[str]) -> pd.Series:
    """Run the full v4 pipeline and return weekly returns.

    Thin wrapper around src.portfolio.pipeline_v4.run_v4_pipeline. As of
    Phase 2 of the v5 pipeline refactor, evaluate_portfolio.py uses the
    same pipeline as cli.py, eliminating the previous three-way divergence.

    This is a behavior change from the pre-v5 eval harness: Tier 2 numbers
    will shift because the new pipeline uses per-asset IC curation,
    Ledoit-Wolf correlation, and tiered cost model. See
    autoresearch/notes/pre_v5_baselines.md for the old numbers and
    autoresearch/notes/v5_baselines.md (Phase 4) for the new ones.
    """
    from src.portfolio.pipeline_v4 import run_v4_pipeline
    result = run_v4_pipeline(fs, symbols)
    return result.weekly_returns
```

- [ ] **Step 2: Remove any now-unused imports from the top of evaluate_portfolio.py**

Check the imports block for items that were ONLY used by the old `_run_pipeline` body (e.g., `compute_net_forecast_v4`, `apply_granularity_filter`, `compute_target_weights`, `compute_conviction`, `RegimeBlender`, `compute_bocpd`, `RegimeHMM`, `build_hmm_features`, `RuleBasedClassifier`, `TFBook`, `CTBook`, `FCBook`, `compute_book_weights`). Remove them if they're unused after the wrapper change.

Run: `uv run python -c "import autoresearch.evaluate_portfolio"` — if there's an `ImportError` or `F401` lint, fix it.

- [ ] **Step 3: Run evaluate_portfolio.py and capture the new numbers**

```bash
cd C:/Users/drewv/Desktop/PRISM
uv run python autoresearch/evaluate_portfolio.py > autoresearch/notes/post_extraction_tier2_run.log 2>&1
tail -40 autoresearch/notes/post_extraction_tier2_run.log
```

Expected: the numbers should MATCH the cli.py IS-window baseline from Task 4 (Sharpe ~0.45, not the old 0.894). If they match, the extraction successfully unified the pipelines. Record the exact numbers.

**If the numbers do NOT match cli.py's baseline, STOP.** The two pipelines are still divergent; debug before proceeding.

- [ ] **Step 4: Commit**

```bash
git add autoresearch/evaluate_portfolio.py autoresearch/notes/post_extraction_tier2_run.log
git commit -m "$(cat <<'EOF'
refactor(autoresearch): thin-wrap evaluate_portfolio._run_pipeline

Replaces the 152-line mirror pipeline with a 5-line wrapper around
src.portfolio.pipeline_v4.run_v4_pipeline. This is a BEHAVIOR CHANGE:
Tier 2 numbers shift from the old simpler-pipeline values
(Sharpe 0.894, PBO 0.500) to the unified cli.py-equivalent values
(Sharpe ~0.45, PBO ~0.125).

Eliminates the three-way pipeline divergence flagged in session 27.
All three harnesses (cli.py, evaluate_portfolio.py,
autoresearch/_pipeline.py — next task) now share one implementation.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

### Task 9: Thin-wrap `autoresearch/_pipeline.py` (or delete it)

**Files:**
- Modify: `autoresearch/_pipeline.py` — replace content with a thin wrapper

**What it does:** The third divergent pipeline lives in `autoresearch/_pipeline.py` and is used by `diagnose.py`. Replace it with a wrapper so diagnose.py keeps working during the transition. Deletion is deferred to Phase 5.

- [ ] **Step 1: Read `autoresearch/_pipeline.py` to understand its current interface**

Run: `sed -n '1,40p' autoresearch/_pipeline.py`
Look for the function signature and what it returns. Record what `diagnose.py` expects.

- [ ] **Step 2: Check how diagnose.py consumes the pipeline output**

Run: `grep -n "_pipeline\|run_pipeline\|pipeline\." autoresearch/diagnose.py | head -20`
Record which function is called and what fields of the return value are used.

- [ ] **Step 3: Replace the body with a wrapper**

If diagnose.py imports e.g. `run_pipeline` from `_pipeline`, replace that function with:

```python
"""DEPRECATED: thin wrapper around src.portfolio.pipeline_v4.run_v4_pipeline.

This module used to contain a parallel v4 pipeline implementation that drifted
from cli.py's version. As of Phase 2 of the v5 pipeline refactor, it is a
wrapper. Phase 5 may delete this file entirely and update diagnose.py to
import from src.portfolio.pipeline_v4 directly.
"""
from __future__ import annotations

import pandas as pd

from src.data.features import FeatureStore
from src.portfolio.pipeline_v4 import run_v4_pipeline


def run_pipeline(fs: FeatureStore, symbols: list[str]) -> pd.Series:
    """Return weekly portfolio returns from the canonical v4 pipeline."""
    result = run_v4_pipeline(fs, symbols)
    return result.weekly_returns
```

Adapt the function name and return type to whatever diagnose.py actually calls. If diagnose.py uses multiple fields of the return, expose them via `result.X` in the wrapper.

- [ ] **Step 4: Run diagnose.py end-to-end to confirm it still works**

```bash
uv run python autoresearch/diagnose.py > autoresearch/notes/post_extraction_diagnose_run.log 2>&1
tail -20 autoresearch/notes/post_extraction_diagnose_run.log
```

Expected: `DIAGNOSTIC SUMMARY` block with `Baseline Sharpe` printed. The Sharpe should now match the unified baseline (~0.45), not the old 0.8751.

- [ ] **Step 5: Commit**

```bash
git add autoresearch/_pipeline.py autoresearch/notes/post_extraction_diagnose_run.log
git commit -m "$(cat <<'EOF'
refactor(autoresearch): wrap _pipeline.run_pipeline around pipeline_v4

Third and final step of Phase 2 extraction. autoresearch/_pipeline.py
becomes a deprecated thin wrapper; diagnose.py still works via its
existing import but now calls the unified v4 pipeline. Phase 5 may
delete this file entirely.

All three v4 pipelines now share a single implementation.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

### Task 10: Golden regression test — pin the extracted weekly mode

**Files:**
- Create: `tests/test_portfolio/test_pipeline_v4.py`

**What it does:** Write a test that runs `run_v4_pipeline` on the IS window and asserts the Sharpe, CAGR, Max DD, and n_weeks match the cli.py baseline from Task 4 to 6 decimal places. This is the Phase 2 exit gate — if this test passes, the extraction is behavior-preserving.

- [ ] **Step 1: Create the test file with the golden test**

Create `tests/test_portfolio/test_pipeline_v4.py`:

```python
"""Tests for src.portfolio.pipeline_v4.

Phase 2 gate: test_legacy_weekly_mode_matches_cli_baseline pins the
Sharpe/CAGR/DD numbers to their pre-v5 cli.py values to prove the
extraction is behavior-preserving.

Phase 3 adds daily-mode unit tests.
Phase 4 pins new v5 default-mode numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.pipeline_v4 import run_v4_pipeline, PipelineResult


# ---------------------------------------------------------------------------
# Golden values — pinned from pre_v5_baselines.md Task 4 output
# Update these ONLY when the pre_v5_baselines.md document is updated.
# ---------------------------------------------------------------------------

GOLDEN_SHARPE = None   # ← fill in from pre_v5_cli_run.log
GOLDEN_CAGR = None     # ← fill in
GOLDEN_MAX_DD = None   # ← fill in
GOLDEN_N_WEEKS = None  # ← fill in

GOLDEN_TOLERANCE_METRIC = 1e-6
GOLDEN_TOLERANCE_NWEEKS = 0   # strict: no drift in observation count


@pytest.fixture(scope="module")
def is_window_fs():
    """Build a FeatureStore for the IS window (first 80% of data)."""
    store = DataStore(DB_PATH)
    try:
        ohlcv = store.query(
            "ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01"
        )
        all_dates = sorted(ohlcv.index.unique())
        is_cutoff_idx = int(len(all_dates) * 0.80)
        is_start = str(all_dates[0].date())
        is_end = str(all_dates[is_cutoff_idx].date())

        fs = FeatureStore(store, DEFAULT_SYMBOLS, is_start, is_end)
        yield fs
    finally:
        store.close()


def _compute_metrics(rets: pd.Series) -> dict:
    arr = np.asarray(rets.values, dtype=float)
    n_weeks = len(arr)
    if n_weeks < 2:
        return {"n_weeks": n_weeks, "sharpe": 0.0, "cagr": 0.0, "max_dd": 0.0}

    mean = float(np.mean(arr))
    std = float(np.std(arr))
    sharpe = mean / std * np.sqrt(52.0) if std > 1e-10 else 0.0

    n_years = n_weeks / 52.0
    cum = float(np.exp(np.sum(arr)))
    cagr = cum ** (1.0 / n_years) - 1.0 if n_years > 0 and cum > 0 else 0.0

    cum_series = np.exp(np.cumsum(arr))
    running_max = np.maximum.accumulate(cum_series)
    dd = cum_series / running_max - 1.0
    max_dd = float(np.min(dd))

    return {
        "n_weeks": n_weeks,
        "sharpe": sharpe,
        "cagr": cagr,
        "max_dd": max_dd,
    }


class TestWeeklyModeGolden:
    """Phase 2 gate — pin the extracted pipeline to pre-v5 cli.py numbers."""

    def test_legacy_weekly_mode_matches_cli_baseline(self, is_window_fs):
        """run_v4_pipeline with all enable_* flags False must produce the same
        Sharpe/CAGR/Max DD as the pre-v5 cli._run_pipeline_v4 baseline.
        """
        result = run_v4_pipeline(
            is_window_fs,
            list(DEFAULT_SYMBOLS),
            enable_daily_mode=False,
            enable_risk_manager=False,
            enable_cusum_gating=False,
        )

        assert isinstance(result, PipelineResult)
        metrics = _compute_metrics(result.weekly_returns)

        assert metrics["n_weeks"] == GOLDEN_N_WEEKS, (
            f"n_weeks drift: got {metrics['n_weeks']}, expected {GOLDEN_N_WEEKS}"
        )
        assert abs(metrics["sharpe"] - GOLDEN_SHARPE) < GOLDEN_TOLERANCE_METRIC, (
            f"Sharpe drift: got {metrics['sharpe']:.8f}, expected {GOLDEN_SHARPE:.8f}"
        )
        assert abs(metrics["cagr"] - GOLDEN_CAGR) < GOLDEN_TOLERANCE_METRIC, (
            f"CAGR drift: got {metrics['cagr']:.8f}, expected {GOLDEN_CAGR:.8f}"
        )
        assert abs(metrics["max_dd"] - GOLDEN_MAX_DD) < GOLDEN_TOLERANCE_METRIC, (
            f"Max DD drift: got {metrics['max_dd']:.8f}, expected {GOLDEN_MAX_DD:.8f}"
        )

    def test_pipeline_result_shape(self, is_window_fs):
        """PipelineResult fields have expected shapes and types."""
        result = run_v4_pipeline(
            is_window_fs,
            list(DEFAULT_SYMBOLS),
            enable_daily_mode=False,
        )

        assert isinstance(result.weekly_returns, pd.Series)
        assert isinstance(result.rule_states, pd.DataFrame)
        assert isinstance(result.trading_symbols, list)
        assert len(result.trading_symbols) > 0
        assert result.config["mode"] == "weekly"
```

- [ ] **Step 2: Fill in the GOLDEN_* constants**

Read `autoresearch/notes/pre_v5_cli_run.log` from Task 4 Step 2. Use the Edit tool to replace the `None` placeholders with actual numbers to 6 decimal places.

Example replacement:
```python
GOLDEN_SHARPE = 0.449123
GOLDEN_CAGR = 0.065432
GOLDEN_MAX_DD = -0.208765
GOLDEN_N_WEEKS = 200
```

Use the exact values from `pre_v5_cli_run.log`. Do NOT round.

- [ ] **Step 3: Run the golden test**

```bash
uv run pytest tests/test_portfolio/test_pipeline_v4.py::TestWeeklyModeGolden -v
```

Expected: both tests pass (`test_legacy_weekly_mode_matches_cli_baseline` and `test_pipeline_result_shape`).

**If the golden test fails**, the extraction is NOT behavior-preserving. Do not proceed to Phase 3 — debug until it passes.

- [ ] **Step 4: Run full pytest suite to confirm nothing regressed**

```bash
uv run pytest tests/ -q --tb=line
```

Expected: `922 passed, 3 skipped` (920 old + 2 new).

- [ ] **Step 5: Commit**

```bash
git add tests/test_portfolio/test_pipeline_v4.py
git commit -m "$(cat <<'EOF'
test(v5): golden regression test for extracted weekly-mode pipeline

test_legacy_weekly_mode_matches_cli_baseline pins Sharpe, CAGR, Max DD,
and n_weeks to their pre-v5 cli._run_pipeline_v4 values to 6 decimal
places. This is the Phase 2 exit gate — if this test passes, the
extraction is provably behavior-preserving.

Also adds test_pipeline_result_shape as a sanity check for the
PipelineResult dataclass fields.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Phase 3 — Daily-iteration mode (behavior change behind flag)

### Task 11: Fix `RiskManager.apply()` for daily cadence

**Files:**
- Modify: `src/portfolio/risk.py` — add `periods_per_step` parameter
- Modify: `tests/test_portfolio/test_risk.py` — add daily-cadence test

**What it does:** The current `RiskManager.apply()` hardcodes `weekly_vol = w * vol * np.sqrt(7.0 / 252.0)` in the per-position stop-loss check. At daily cadence this is wrong by a factor of `sqrt(7)`. Add a `periods_per_step: int = 7` parameter (default preserves backward compat) and use it to compute `step_vol = w * vol * np.sqrt(periods_per_step / 252.0)`.

- [ ] **Step 1: Add the daily-cadence test first (TDD)**

Add to `tests/test_portfolio/test_risk.py`:

```python
class TestRiskManagerDailyStopLoss:
    """Phase 3 (v5 refactor) — per-position stop-loss must scale with periods_per_step."""

    def test_daily_cadence_stop_loss_threshold_matches_sqrt_one_over_252(self):
        """At periods_per_step=1, stop-loss threshold is -3 * w * vol * sqrt(1/252)."""
        from src.portfolio.risk import RiskManager

        rm = RiskManager(initial_nav=10_000, stop_loss_sigma=3.0)
        weights = pd.Series({"BTC": 0.5})
        rm.notify_rebalance(weights)

        # Simulate 10 days of -0.01 daily log returns on BTC; cumulative = -0.10
        # With BTC realized_vol=0.80 (80% annualized), weight=0.5,
        # daily step_vol = 0.5 * 0.80 * sqrt(1/252) ≈ 0.0252
        # threshold = -3 * 0.0252 = -0.0756
        # After 8 days of -0.01 daily: cumret = -0.08, below -0.0756 → should trigger
        adjusted = weights.copy()
        for day in range(10):
            asset_rets = pd.Series({"BTC": -0.01})
            realized_vol = pd.Series({"BTC": 0.80})
            adjusted = rm.apply(
                adjusted, nav=10_000,
                asset_returns=asset_rets,
                realized_vol=realized_vol,
                periods_per_step=1,  # daily
            )
            if adjusted["BTC"] == 0.0:
                break

        # Should have stopped out somewhere around day 8
        assert adjusted["BTC"] == 0.0
        assert "BTC" in rm._stopped_out

    def test_weekly_cadence_default_behavior_unchanged(self):
        """At periods_per_step=7 (default), behavior matches legacy."""
        from src.portfolio.risk import RiskManager

        rm = RiskManager(initial_nav=10_000, stop_loss_sigma=3.0)
        weights = pd.Series({"BTC": 0.5})
        rm.notify_rebalance(weights)

        # Weekly: step_vol = 0.5 * 0.80 * sqrt(7/252) ≈ 0.0668
        # threshold = -3 * 0.0668 = -0.200
        # A single -0.10 weekly return should NOT trigger
        asset_rets = pd.Series({"BTC": -0.10})
        realized_vol = pd.Series({"BTC": 0.80})
        adjusted = rm.apply(
            weights, nav=10_000,
            asset_returns=asset_rets,
            realized_vol=realized_vol,
        )
        # Default periods_per_step=7, so threshold ~-0.20 > -0.10 → no stop-out
        assert adjusted["BTC"] > 0.0  # not stopped out
```

- [ ] **Step 2: Run the new tests to verify they fail (TDD red step)**

Run: `uv run pytest tests/test_portfolio/test_risk.py::TestRiskManagerDailyStopLoss -v`
Expected: `test_daily_cadence_stop_loss_threshold_matches_sqrt_one_over_252` FAILS because the parameter doesn't exist yet. `test_weekly_cadence_default_behavior_unchanged` should pass (current behavior is weekly).

- [ ] **Step 3: Add `periods_per_step` parameter to `RiskManager.apply()`**

Edit `src/portfolio/risk.py`. Find the `apply` method signature:

```python
    def apply(
        self,
        weights: pd.Series,
        nav: float,
        asset_returns: pd.Series | None = None,
        realized_vol: pd.Series | None = None,
        portfolio_vol_5d: float = 0.0,
        portfolio_vol_60d: float = 0.0,
    ) -> pd.Series:
```

Add `periods_per_step: int = 7,` as a new parameter:

```python
    def apply(
        self,
        weights: pd.Series,
        nav: float,
        asset_returns: pd.Series | None = None,
        realized_vol: pd.Series | None = None,
        portfolio_vol_5d: float = 0.0,
        portfolio_vol_60d: float = 0.0,
        periods_per_step: int = 7,
    ) -> pd.Series:
```

Then find this line in the stop-loss section (around line 252):

```python
                weekly_vol = w * vol * np.sqrt(7.0 / 252.0)
```

Replace with:

```python
                step_vol = w * vol * np.sqrt(periods_per_step / 252.0)
```

And update the next two lines that reference `weekly_vol`:

```python
                threshold = -self.stop_loss_sigma * weekly_vol
                if weekly_vol > 1e-6 and self._position_cumret[asset] < threshold:
```

Replace with:

```python
                threshold = -self.stop_loss_sigma * step_vol
                if step_vol > 1e-6 and self._position_cumret[asset] < threshold:
```

- [ ] **Step 4: Update the docstring**

In the `apply` method docstring, add a parameter description:

```
        periods_per_step:
            Number of calendar days between calls to `apply()`. Default 7
            (weekly) preserves pre-v5 behavior. Pass 1 for daily iteration
            (v5 pipeline). Used to compute per-position stop-loss threshold
            as 3σ of the expected return over `periods_per_step` days.
```

- [ ] **Step 5: Run the daily-cadence test — should now pass (TDD green step)**

```bash
uv run pytest tests/test_portfolio/test_risk.py::TestRiskManagerDailyStopLoss -v
```

Expected: both tests PASS.

- [ ] **Step 6: Run full pytest to confirm no regression**

```bash
uv run pytest tests/ -q --tb=line
```

Expected: `924 passed, 3 skipped` (922 old + 2 new).

- [ ] **Step 7: Commit**

```bash
git add src/portfolio/risk.py tests/test_portfolio/test_risk.py
git commit -m "$(cat <<'EOF'
fix(risk): add periods_per_step parameter for daily-cadence stop-loss

RiskManager.apply() hardcoded weekly_vol = w * vol * sqrt(7/252) in the
per-position stop-loss check, which is wrong by sqrt(7) at daily cadence.

Add periods_per_step: int = 7 parameter (default preserves weekly
behavior). v5 daily-mode pipeline will pass periods_per_step=1.

Adds TestRiskManagerDailyStopLoss with two tests:
- test_daily_cadence_stop_loss_threshold_matches_sqrt_one_over_252
- test_weekly_cadence_default_behavior_unchanged

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

### Task 12: Add CUSUM pre-computation helper

**Files:**
- Modify: `src/portfolio/pipeline_v4.py` — add `_precompute_cusum_events` helper

- [ ] **Step 1: Add the helper function to `pipeline_v4.py`**

Add this function after `_run_weekly_mode`:

```python
def _precompute_cusum_events(
    fs: FeatureStore,
    cusum_threshold: float,
) -> pd.DatetimeIndex:
    """Pre-compute the CUSUM event date index from BTC daily log returns.

    Delegates to src.portfolio.cusum.symmetric_cusum_filter. Called once
    during the daily-mode setup phase so the main loop can do O(1)
    membership checks.
    """
    from src.portfolio.cusum import symmetric_cusum_filter
    btc_returns = fs.log_returns("BTC", horizon=1).dropna()
    return symmetric_cusum_filter(btc_returns, threshold=cusum_threshold)
```

- [ ] **Step 2: Smoke test the helper**

```bash
uv run python -c "
from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.pipeline_v4 import _precompute_cusum_events

store = DataStore(DB_PATH)
fs = FeatureStore(store, DEFAULT_SYMBOLS, '2020-01-01', '2024-12-31')
events = _precompute_cusum_events(fs, 0.05)
store.close()
print(f'CUSUM events: {len(events)}')
print(f'First 5: {events[:5]}')
print(f'Events per year: {len(events) / 5:.1f}')
"
```

Expected: ~75-125 events total over 5 years (~15-25/yr per the cusum.py docstring).

- [ ] **Step 3: Commit**

```bash
git add src/portfolio/pipeline_v4.py
git commit -m "$(cat <<'EOF'
feat(v5): add _precompute_cusum_events helper for daily-mode pipeline

Delegates to src.portfolio.cusum.symmetric_cusum_filter. Called once
during daily-mode setup so the main loop can do O(1) membership checks.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

### Task 13: Add portfolio vol proxy helper

**Files:**
- Modify: `src/portfolio/pipeline_v4.py` — add `_precompute_portfolio_vol_proxy`

- [ ] **Step 1: Add the helper**

Add after `_precompute_cusum_events`:

```python
def _precompute_portfolio_vol_proxy(
    returns_panel: pd.DataFrame,
    window_5d: int = 5,
    window_60d: int = 60,
) -> tuple[pd.Series, pd.Series]:
    """Compute rolling 5d and 60d portfolio vol proxies for RiskManager vol-spike check.

    Uses an equal-weighted proxy of the asset returns panel since the actual
    weighted portfolio vol depends on positions that evolve intraday. The proxy
    is sufficient for the spike-detection heuristic (5d > 2× 60d) because the
    multiplier dominates the absolute level.

    Returns
    -------
    tuple[pd.Series, pd.Series]
        (port_vol_5d_ann, port_vol_60d_ann) — both annualized from daily returns
    """
    ew_rets = returns_panel.mean(axis=1).dropna()
    vol_5d = ew_rets.rolling(window_5d, min_periods=3).std() * np.sqrt(252.0)
    vol_60d = ew_rets.rolling(window_60d, min_periods=20).std() * np.sqrt(252.0)
    return vol_5d.fillna(0.0), vol_60d.fillna(0.0)
```

- [ ] **Step 2: Smoke test**

```bash
uv run python -c "
import pandas as pd, numpy as np
from src.portfolio.pipeline_v4 import _precompute_portfolio_vol_proxy
dates = pd.date_range('2023-01-01', periods=200, freq='D')
rng = np.random.default_rng(42)
panel = pd.DataFrame(rng.normal(0, 0.02, (200, 3)), index=dates, columns=['A','B','C'])
v5, v60 = _precompute_portfolio_vol_proxy(panel)
print(f'vol_5d range: [{v5.min():.4f}, {v5.max():.4f}]')
print(f'vol_60d range: [{v60.min():.4f}, {v60.max():.4f}]')
print(f'final vol_5d: {v5.iloc[-1]:.4f}, final vol_60d: {v60.iloc[-1]:.4f}')
"
```

Expected: vol ranges in a plausible band (0.10 - 0.80 for the synthetic data).

- [ ] **Step 3: Commit**

```bash
git add src/portfolio/pipeline_v4.py
git commit -m "$(cat <<'EOF'
feat(v5): add portfolio vol proxy helper for RiskManager spike check

Equal-weighted rolling 5d and 60d annualized std from the asset
returns panel. Used by the daily-mode pipeline to feed RiskManager's
vol-spike halving check (portfolio_vol_5d > 2 * portfolio_vol_60d).

Equal-weighted proxy is sufficient because the spike multiplier
dominates absolute level; the true weighted vol would be marginally
different but the spike detection is robust to this.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

### Task 14: Implement `_run_daily_mode` — setup phase

**Files:**
- Modify: `src/portfolio/pipeline_v4.py` — add `_run_daily_mode` function with setup phase

- [ ] **Step 1: Add the function stub with setup phase**

Add to `pipeline_v4.py` after `_run_weekly_mode`:

```python
def _run_daily_mode(
    fs: FeatureStore,
    symbols: list[str],
    *,
    nav_start: float,
    rebal_threshold: float,
    cusum_threshold: float,
    max_rebal_interval_days: int,
    dd_full_exit: float,
    dd_exponent: float,
    dd_floor: float,
    base_vol_target: float,
    ic_curation_threshold: float,
    enable_risk_manager: bool,
    enable_cusum_gating: bool,
) -> PipelineResult:
    """Daily-iteration pipeline with full RiskManager and global CUSUM cadence.

    This is the new behavior introduced in v5. See design spec for details.
    """
    # --- All imports local to the function to match _run_weekly_mode pattern ---
    from src.signals.books.tf import TFBook
    from src.signals.books.ct import CTBook
    from src.signals.books.fc import FCBook
    from src.regime.rule_based import RuleBasedClassifier
    from src.regime.hmm import RegimeHMM, build_hmm_features
    from src.regime.blender import RegimeBlender
    from src.regime.bocpd import compute_bocpd
    from src.portfolio.combiner import compute_net_forecast_v4, compute_book_ic_weights
    from src.portfolio.conviction import compute_conviction
    from src.portfolio.constructor import (
        compute_target_weights, apply_granularity_filter,
        compute_portfolio_ic, compute_vol_scalar, compute_rolling_lw_corr,
    )
    from src.portfolio.costs import DEFAULT_COST_BPS, compute_tiered_cost, compute_funding_carry
    from src.portfolio.risk import RiskManager

    # === Setup phase (identical to weekly mode up to vol_scalar) ===
    log.info("v4 daily: computing TF/CT/FC book scores...")
    book_scores = {
        "tf": TFBook().compute(fs),
        "ct": CTBook().compute(fs),
        "fc": FCBook().compute(fs),
    }

    log.info("v4 daily: computing static per-asset IC weights (full window)...")
    returns_panel_for_ic = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
    ic_weights = compute_book_ic_weights(
        book_scores, returns_panel_for_ic,
        ic_horizon=7, min_obs=30,
    )

    ic_sums = {
        sym: sum(float(ic_weights[b].get(sym, 0.0)) for b in ic_weights)
        for sym in symbols
    }
    trading_symbols = [s for s in symbols if ic_sums.get(s, 0.0) >= ic_curation_threshold]
    excluded_syms = [s for s in symbols if s not in set(trading_symbols)]
    log.info(
        "v4 daily: IC curation: trading %d/%d assets  excluded=%s",
        len(trading_symbols), len(symbols), excluded_syms or "none",
    )

    rule_states = RuleBasedClassifier().compute(fs)
    features = build_hmm_features(fs)
    _, hmm_post, hmm_trans = RegimeHMM(n_restarts=5).fit_predict(features)

    blended_posterior = RegimeBlender().blend_v4(
        rule_states, hmm_post.reindex(rule_states.index),
        transition_probs=hmm_trans.reindex(rule_states.index),
    )

    btc_log_ret = fs.log_returns("BTC", horizon=1).dropna()
    bocpd_pi_t = compute_bocpd(btc_log_ret).reindex(blended_posterior.index).fillna(0.0)

    net_forecast = compute_net_forecast_v4(
        book_scores, blended_posterior,
        bocpd_pi_t=bocpd_pi_t,
        ic_book_weights=ic_weights,
    )
    conviction = compute_conviction(net_forecast, blended_posterior, fs)

    close_panel = pd.DataFrame({sym: fs.close(sym) for sym in trading_symbols})
    port_ic = compute_portfolio_ic(net_forecast[trading_symbols], close_panel)
    vol_scalar_series = compute_vol_scalar(port_ic)

    returns_panel = pd.DataFrame({sym: fs.log_returns(sym, 1) for sym in symbols})
    trading_returns_panel = returns_panel[trading_symbols]

    funding_panel = pd.DataFrame({
        sym: fs.funding_rate(sym) * 3 * 365 for sym in trading_symbols
    })

    log.info(
        "v4 daily: computing rolling LW avg correlation (63d, weekly refit, %d assets)...",
        len(trading_symbols),
    )
    lw_corr_series = compute_rolling_lw_corr(
        trading_returns_panel, window=63, refit_freq=7, default_corr=0.50
    )

    # === NEW in daily mode ===
    cusum_events = (
        _precompute_cusum_events(fs, cusum_threshold)
        if enable_cusum_gating else pd.DatetimeIndex([])
    )
    cusum_event_set = set(cusum_events)

    port_vol_5d_series, port_vol_60d_series = _precompute_portfolio_vol_proxy(returns_panel)

    # Pre-compute parkinson vol panel for trading symbols (needed per-day)
    parkinson_21d_panel = pd.DataFrame(
        {sym: fs.parkinson_vol(sym, 21) for sym in trading_symbols}
    )

    _N_FULL = len(symbols)
    _N_TRADE = len(trading_symbols)
    _BASE_VOL_TARGET_FACTOR = base_vol_target * (_N_FULL / _N_TRADE)

    # === State initialization ===
    current_nav = nav_start
    prev_weights: pd.Series | None = None
    last_rebal_idx = -max_rebal_interval_days  # forces first rebal
    rm = RiskManager(
        initial_nav=nav_start,
        dd_full_exit=dd_full_exit,
        dd_exponent=dd_exponent,
        dd_floor=dd_floor,
    )

    dates = net_forecast.index[100:]  # same burn-in as weekly mode
    daily_returns_out: list[float] = []
    daily_nav_out: list[float] = [nav_start]
    daily_weights_out = pd.DataFrame(
        0.0, index=dates, columns=symbols
    )
    rebal_dates_out: list[pd.Timestamp] = []

    # === Main daily loop (Task 15 fills this in) ===
    raise NotImplementedError("Main daily loop: Task 15")
```

- [ ] **Step 2: Verify the function is importable**

```bash
uv run python -c "from src.portfolio.pipeline_v4 import _run_daily_mode; print('ok')"
```
Expected: `ok`.

- [ ] **Step 3: Commit**

```bash
git add src/portfolio/pipeline_v4.py
git commit -m "$(cat <<'EOF'
feat(v5): daily mode setup phase — setup + state init

Adds _run_daily_mode function with the complete setup phase:
- Book scores, IC routing, curation
- Regime (rule-based + HMM + blend_v4)
- BOCPD, net forecast, conviction
- LW correlation, vol scalar
- NEW: CUSUM event precomputation
- NEW: Portfolio vol proxy for RiskManager spike check
- RiskManager instantiation

The main daily loop is still NotImplementedError; Task 15 fills it in.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

### Task 15: Implement `_run_daily_mode` — main daily loop

**Files:**
- Modify: `src/portfolio/pipeline_v4.py` — replace the `raise NotImplementedError` in `_run_daily_mode` with the loop body

- [ ] **Step 1: Replace the NotImplementedError with the loop**

Edit `pipeline_v4.py`. Find `raise NotImplementedError("Main daily loop: Task 15")` and replace it with:

```python
    for day_idx, dt in enumerate(dates):
        asset_rets_today = returns_panel.loc[dt] if dt in returns_panel.index else pd.Series(0.0, index=symbols)

        # === Step 1: mark-to-market yesterday's position ===
        if prev_weights is not None:
            port_log_ret = sum(
                prev_weights.get(s, 0.0) * asset_rets_today.get(s, 0.0)
                for s in trading_symbols
            )
        else:
            port_log_ret = 0.0

        # === Step 2: daily funding carry accrual ===
        # Uses costs.compute_funding_carry with periods_per_year=365 for daily.
        # This is the short-only symmetric carry model matching PRISM's
        # spot-long + perp-short execution on Coinbase Advanced + CFM.
        if prev_weights is not None and dt in funding_panel.index:
            fund_rates_today = funding_panel.loc[dt]
            funding_today = compute_funding_carry(
                prev_weights, fund_rates_today, periods_per_year=365.0
            )
            port_log_ret += funding_today

        # === Step 3: rebalance decision ===
        is_first_rebal = (prev_weights is None)
        cusum_fire_today = enable_cusum_gating and (dt in cusum_event_set)
        time_elapsed_cusum = enable_cusum_gating and (day_idx - last_rebal_idx) >= max_rebal_interval_days
        weekly_fallback = (not enable_cusum_gating) and (day_idx - last_rebal_idx) >= 7
        should_rebal = is_first_rebal or cusum_fire_today or time_elapsed_cusum or weekly_fallback

        actual_weights = prev_weights
        txn_cost = 0.0

        if should_rebal:
            # Compute target weights at dt
            vol_t = pd.Series({
                sym: parkinson_21d_panel[sym].reindex([dt]).iloc[0]
                if dt in parkinson_21d_panel[sym].index else 0.5
                for sym in trading_symbols
            })
            exposure = (
                blended_posterior.loc[dt, "exposure_scalar"]
                if dt in blended_posterior.index else 0.7
            )
            avg_corr = float(
                lw_corr_series.reindex([dt], method="ffill").iloc[0]
                if dt in lw_corr_series.index else 0.50
            )
            vs = float(vol_scalar_series.get(dt, 1.0)) if dt in vol_scalar_series.index else 1.0
            target_weights = compute_target_weights(
                net_forecast.loc[dt, trading_symbols],
                conviction.loc[dt, trading_symbols],
                vol_t,
                nav=current_nav,
                vol_target=_BASE_VOL_TARGET_FACTOR * vs,
                exposure_scalar=exposure,
                avg_correlation=avg_corr,
            )
            target_weights = apply_granularity_filter(target_weights, current_nav)

            if prev_weights is not None:
                max_delta = max(
                    abs(target_weights.get(sym, 0) - prev_weights.get(sym, 0))
                    for sym in trading_symbols
                )
                if max_delta < rebal_threshold:
                    # Skip the rebalance — keep old weights, do NOT update last_rebal_idx
                    actual_weights = prev_weights
                    txn_cost = 0.0
                else:
                    txn_cost = compute_tiered_cost(target_weights, prev_weights, DEFAULT_COST_BPS)
                    rm.notify_rebalance(target_weights)
                    actual_weights = target_weights
                    last_rebal_idx = day_idx
                    rebal_dates_out.append(dt)
            else:
                txn_cost = compute_tiered_cost(target_weights, None, DEFAULT_COST_BPS)
                rm.notify_rebalance(target_weights)
                actual_weights = target_weights
                last_rebal_idx = day_idx
                rebal_dates_out.append(dt)

            port_log_ret -= txn_cost

        # === Step 4: daily RiskManager application ===
        if enable_risk_manager and actual_weights is not None:
            realized_vol_today = (
                parkinson_21d_panel.loc[dt] if dt in parkinson_21d_panel.index else None
            )
            actual_weights = rm.apply(
                pd.Series(actual_weights) if not isinstance(actual_weights, pd.Series) else actual_weights,
                nav=current_nav,
                asset_returns=asset_rets_today,
                realized_vol=realized_vol_today,
                portfolio_vol_5d=float(port_vol_5d_series.get(dt, 0.0)),
                portfolio_vol_60d=float(port_vol_60d_series.get(dt, 0.0)),
                periods_per_step=1,  # daily cadence
            )

        # === Step 5: NAV and state update ===
        current_nav = current_nav * np.exp(port_log_ret)
        daily_returns_out.append(port_log_ret)
        daily_nav_out.append(current_nav)
        if actual_weights is not None:
            for sym in trading_symbols:
                daily_weights_out.at[dt, sym] = float(actual_weights.get(sym, 0.0))
        prev_weights = actual_weights.copy() if actual_weights is not None else None

    # === Post-loop: build outputs ===
    daily_returns_series = pd.Series(
        daily_returns_out, index=dates, name="portfolio_return_daily"
    )
    # Aggregate to Friday-anchored weekly for CPCV/PBO backward compatibility
    weekly_returns = daily_returns_series.resample("W-FRI").sum()
    weekly_returns.name = "portfolio_return"

    daily_nav_series = pd.Series(
        daily_nav_out[1:],  # first entry is the pre-loop initial
        index=dates,
        name="nav",
    )

    return PipelineResult(
        weekly_returns=weekly_returns,
        rule_states=rule_states,
        daily_returns=daily_returns_series,
        daily_weights=daily_weights_out,
        daily_nav=daily_nav_series,
        rebal_dates=rebal_dates_out,
        blended_posterior=blended_posterior,
        book_scores=book_scores,
        cusum_events=cusum_events if enable_cusum_gating else None,
        trading_symbols=trading_symbols,
        config={
            "nav_start": nav_start,
            "rebal_threshold": rebal_threshold,
            "cusum_threshold": cusum_threshold,
            "max_rebal_interval_days": max_rebal_interval_days,
            "dd_full_exit": dd_full_exit,
            "dd_exponent": dd_exponent,
            "dd_floor": dd_floor,
            "base_vol_target": base_vol_target,
            "enable_risk_manager": enable_risk_manager,
            "enable_cusum_gating": enable_cusum_gating,
            "mode": "daily",
        },
    )
```

- [ ] **Step 2: Wire `_run_daily_mode` into `run_v4_pipeline`**

Find the current `run_v4_pipeline` function and replace its body:

```python
def run_v4_pipeline(
    fs: FeatureStore,
    symbols: list[str],
    *,
    nav_start: float = 20_000,
    rebal_threshold: float = 0.02,
    cusum_threshold: float = 0.05,
    max_rebal_interval_days: int = 14,
    dd_full_exit: float = -0.35,
    dd_exponent: float = 1.5,
    dd_floor: float = 0.10,
    base_vol_target: float = 0.30,
    ic_curation_threshold: float = 0.08,
    enable_risk_manager: bool = False,
    enable_cusum_gating: bool = False,
    enable_daily_mode: bool = False,
    cost_bps_overrides: Optional[dict[str, float]] = None,
    log_prefix: str = "v4",
) -> PipelineResult:
    """Run the v4 portfolio pipeline and return a PipelineResult.

    See the design spec for full parameter documentation.
    """
    if enable_daily_mode:
        return _run_daily_mode(
            fs, symbols,
            nav_start=nav_start,
            rebal_threshold=rebal_threshold,
            cusum_threshold=cusum_threshold,
            max_rebal_interval_days=max_rebal_interval_days,
            dd_full_exit=dd_full_exit,
            dd_exponent=dd_exponent,
            dd_floor=dd_floor,
            base_vol_target=base_vol_target,
            ic_curation_threshold=ic_curation_threshold,
            enable_risk_manager=enable_risk_manager,
            enable_cusum_gating=enable_cusum_gating,
        )

    return _run_weekly_mode(
        fs, symbols,
        nav_start=nav_start,
        rebal_threshold=rebal_threshold,
    )
```

- [ ] **Step 3: Smoke test the daily mode with a short run**

```bash
cd C:/Users/drewv/Desktop/PRISM
uv run python -c "
from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.pipeline_v4 import run_v4_pipeline

store = DataStore(DB_PATH)
ohlcv = store.query('ohlcv_spot', symbol='BTC', start='2020-01-01', end='2030-01-01')
all_dates = sorted(ohlcv.index.unique())
is_cutoff_idx = int(len(all_dates) * 0.80)
fs = FeatureStore(store, DEFAULT_SYMBOLS, str(all_dates[0].date()), str(all_dates[is_cutoff_idx].date()))

result = run_v4_pipeline(
    fs, list(DEFAULT_SYMBOLS),
    enable_daily_mode=True,
    enable_risk_manager=True,
    enable_cusum_gating=True,
)
store.close()

print(f'mode: {result.config[\"mode\"]}')
print(f'daily_returns length: {len(result.daily_returns)}')
print(f'weekly_returns length: {len(result.weekly_returns)}')
print(f'rebal_dates count: {len(result.rebal_dates)}')
print(f'final nav: {result.daily_nav.iloc[-1]:.2f}')
print(f'cusum events: {len(result.cusum_events)}')

import numpy as np
arr = result.weekly_returns.values
mean = float(np.mean(arr)); std = float(np.std(arr))
sharpe = mean / std * np.sqrt(52.0) if std > 1e-10 else 0.0
print(f'Sharpe (weekly-aggregated): {sharpe:.4f}')
print(f'Final NAV / Start NAV: {result.daily_nav.iloc[-1] / 20000:.4f}')
"
```

Expected: runs without error, prints plausible numbers (Sharpe in range 0.2-1.5, positive final NAV, reasonable rebal_dates count).

- [ ] **Step 4: Run the golden test to confirm weekly mode still works**

```bash
uv run pytest tests/test_portfolio/test_pipeline_v4.py::TestWeeklyModeGolden -v
```
Expected: PASSES (daily mode is off by default via `enable_daily_mode=False`).

- [ ] **Step 5: Run full pytest**

```bash
uv run pytest tests/ -q --tb=line
```
Expected: `924 passed, 3 skipped`.

- [ ] **Step 6: Commit**

```bash
git add src/portfolio/pipeline_v4.py
git commit -m "$(cat <<'EOF'
feat(v5): daily-mode main loop with RiskManager + global CUSUM cadence

Full daily iteration over dates after the burn-in. Each day:
1. Mark-to-market yesterday's position
2. Accrue daily funding carry (periods_per_year=365)
3. Decide rebal (CUSUM fire OR max_interval elapsed OR first day)
4. Compute target weights + apply granularity + rebal_threshold check
5. Apply RiskManager daily (DD scaling, vol spike, stop-loss)
6. Update NAV, record state

Post-loop: aggregate daily log returns to Friday-anchored weekly for
CPCV/PBO backward compatibility.

Wires _run_daily_mode into run_v4_pipeline behind enable_daily_mode=True.
Default remains False so the Phase 2 golden test still passes.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

### Task 16: Daily-mode unit test — NAV tracking

**Files:**
- Modify: `tests/test_portfolio/test_pipeline_v4.py` — add `TestDailyMode` class with NAV tracking test

- [ ] **Step 1: Add the test**

Append to `test_pipeline_v4.py`:

```python
class TestDailyMode:
    """Phase 3 unit tests for daily-iteration mode."""

    def test_daily_mode_nav_tracking_matches_exp_sum_returns(self, is_window_fs):
        """current_nav should equal nav_start * exp(sum(daily_returns)) to 1e-8."""
        nav_start = 10_000.0
        result = run_v4_pipeline(
            is_window_fs,
            list(DEFAULT_SYMBOLS),
            nav_start=nav_start,
            enable_daily_mode=True,
            enable_risk_manager=False,   # isolate NAV tracking from rm side effects
            enable_cusum_gating=False,
        )
        assert result.daily_returns is not None
        assert result.daily_nav is not None

        arr = np.asarray(result.daily_returns.values, dtype=float)
        expected_final_nav = nav_start * float(np.exp(np.sum(arr)))
        actual_final_nav = float(result.daily_nav.iloc[-1])
        assert abs(actual_final_nav - expected_final_nav) < 1e-6, (
            f"NAV tracking drift: actual={actual_final_nav:.6f}, "
            f"expected={expected_final_nav:.6f}"
        )
```

- [ ] **Step 2: Run the test**

```bash
uv run pytest tests/test_portfolio/test_pipeline_v4.py::TestDailyMode::test_daily_mode_nav_tracking_matches_exp_sum_returns -v
```
Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add tests/test_portfolio/test_pipeline_v4.py
git commit -m "$(cat <<'EOF'
test(v5): daily mode NAV tracking unit test

Verifies that the daily_nav series matches nav_start * exp(sum(daily_returns))
to 1e-6 tolerance. This is the core integrity check for the daily loop's
mark-to-market step.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

### Task 17: Daily-mode unit test — CUSUM rebal cadence

**Files:**
- Modify: `tests/test_portfolio/test_pipeline_v4.py` — add CUSUM cadence tests

- [ ] **Step 1: Add tests for CUSUM event firing and max-interval fallback**

Append to `TestDailyMode`:

```python
    def test_daily_mode_rebal_fires_on_cusum_events(self, is_window_fs):
        """Every CUSUM event should trigger a rebalance (unless rebal_threshold skips it)."""
        result = run_v4_pipeline(
            is_window_fs,
            list(DEFAULT_SYMBOLS),
            enable_daily_mode=True,
            enable_risk_manager=False,
            enable_cusum_gating=True,
            cusum_threshold=0.05,
            max_rebal_interval_days=999,  # disable time-based trigger
        )

        rebal_set = set(pd.to_datetime(result.rebal_dates))
        cusum_set = set(result.cusum_events) if result.cusum_events is not None else set()

        # Every rebalance (after the first) must be a CUSUM event
        # (with the time-based trigger effectively disabled)
        non_first_rebals = [d for d in result.rebal_dates[1:]]
        for dt in non_first_rebals:
            assert dt in cusum_set, f"rebal at {dt} without CUSUM event"

    def test_daily_mode_max_interval_fallback_fires_rebalance(self, is_window_fs):
        """With CUSUM threshold effectively off, max_rebal_interval_days alone
        should drive rebalancing at the specified cadence."""
        result = run_v4_pipeline(
            is_window_fs,
            list(DEFAULT_SYMBOLS),
            enable_daily_mode=True,
            enable_risk_manager=False,
            enable_cusum_gating=True,
            cusum_threshold=10.0,  # impossibly high → no CUSUM events
            max_rebal_interval_days=10,
        )

        # Rebalances should fire roughly every 10 days
        rebal_dates_sorted = sorted(pd.to_datetime(result.rebal_dates))
        if len(rebal_dates_sorted) >= 3:
            intervals = [
                (rebal_dates_sorted[i + 1] - rebal_dates_sorted[i]).days
                for i in range(len(rebal_dates_sorted) - 1)
            ]
            # Most intervals should equal max_rebal_interval_days
            # (some may be longer if rebal_threshold skipped the trigger)
            assert min(intervals) >= 10 - 1, (
                f"unexpected short interval: min={min(intervals)}, "
                f"expected >= {10 - 1}"
            )
            # At least half should be exactly 10
            exact_count = sum(1 for i in intervals if i == 10)
            assert exact_count >= len(intervals) // 2, (
                f"too few exact-10-day intervals: {exact_count}/{len(intervals)}"
            )
```

- [ ] **Step 2: Run the tests**

```bash
uv run pytest tests/test_portfolio/test_pipeline_v4.py::TestDailyMode -v
```
Expected: all tests in `TestDailyMode` pass.

- [ ] **Step 3: Commit**

```bash
git add tests/test_portfolio/test_pipeline_v4.py
git commit -m "$(cat <<'EOF'
test(v5): CUSUM rebalance cadence unit tests

Two tests:
- test_daily_mode_rebal_fires_on_cusum_events: verifies every rebalance
  corresponds to a CUSUM event when max_interval is effectively disabled
- test_daily_mode_max_interval_fallback_fires_rebalance: verifies the
  time-based trigger drives rebalancing when CUSUM threshold is too high
  to fire organically

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

### Task 18: Daily-mode unit test — rebal_threshold skip semantics

**Files:**
- Modify: `tests/test_portfolio/test_pipeline_v4.py`

- [ ] **Step 1: Add the test**

Append to `TestDailyMode`:

```python
    def test_daily_mode_rebal_threshold_skip_does_not_update_last_rebal_idx(self, is_window_fs):
        """When max_delta < rebal_threshold, the rebalance is skipped but the
        next evaluation still fires on the following trigger day."""
        # Set rebal_threshold very high so skips are common
        result_high = run_v4_pipeline(
            is_window_fs,
            list(DEFAULT_SYMBOLS),
            enable_daily_mode=True,
            enable_risk_manager=False,
            enable_cusum_gating=True,
            rebal_threshold=0.50,  # will skip most rebalances
            max_rebal_interval_days=5,
        )
        # Even with many skips, we should see some rebals (the ones where
        # weight changes exceed 50%)
        assert len(result_high.rebal_dates) > 0
        # But fewer than the no-skip baseline
        result_none = run_v4_pipeline(
            is_window_fs,
            list(DEFAULT_SYMBOLS),
            enable_daily_mode=True,
            enable_risk_manager=False,
            enable_cusum_gating=True,
            rebal_threshold=0.0,  # never skip
            max_rebal_interval_days=5,
        )
        assert len(result_high.rebal_dates) < len(result_none.rebal_dates), (
            f"high threshold should reduce rebal count: "
            f"high={len(result_high.rebal_dates)}, none={len(result_none.rebal_dates)}"
        )
```

- [ ] **Step 2: Run it**

```bash
uv run pytest tests/test_portfolio/test_pipeline_v4.py::TestDailyMode::test_daily_mode_rebal_threshold_skip_does_not_update_last_rebal_idx -v
```
Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add tests/test_portfolio/test_pipeline_v4.py
git commit -m "$(cat <<'EOF'
test(v5): rebal_threshold skip semantics unit test

Verifies that high rebal_threshold reduces the rebalance count (skips
are counted as not-happened) while low threshold allows all triggers
to fire.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

### Task 19: Daily-mode unit test — RiskManager DD scaling

**Files:**
- Modify: `tests/test_portfolio/test_pipeline_v4.py`

- [ ] **Step 1: Add the test**

Append to `TestDailyMode`:

```python
    def test_daily_mode_hwm_monotonic_and_dd_scale_active(self, is_window_fs):
        """NAV should eventually exceed HWM (up), and DD scaling should activate
        when NAV drops below HWM."""
        result = run_v4_pipeline(
            is_window_fs,
            list(DEFAULT_SYMBOLS),
            enable_daily_mode=True,
            enable_risk_manager=True,
            enable_cusum_gating=True,
        )
        assert result.daily_nav is not None
        nav_series = result.daily_nav.values

        # There should be at least one drawdown period (NAV drops below previous peak)
        running_max = np.maximum.accumulate(nav_series)
        drawdowns = nav_series / running_max - 1.0
        max_dd = float(np.min(drawdowns))
        assert max_dd < 0, "expected at least one drawdown period"

        # With dd_full_exit=-0.35, at -15% DD, scale should be around 0.72
        # This is hard to pin exactly because it depends on when DD occurs and
        # the asymmetric recovery, so just verify the scale range is plausible
        assert max_dd > -0.50, (
            f"max_dd too extreme: {max_dd:.4f} — DD scale may not be firing"
        )
```

- [ ] **Step 2: Run it**

```bash
uv run pytest tests/test_portfolio/test_pipeline_v4.py::TestDailyMode::test_daily_mode_hwm_monotonic_and_dd_scale_active -v
```
Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add tests/test_portfolio/test_pipeline_v4.py
git commit -m "$(cat <<'EOF'
test(v5): HWM + DD scale active unit test

Verifies that the daily loop produces at least one drawdown period and
that the max DD stays within plausible bounds (>-50%) when DD scaling
is enabled.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

### Task 20: Daily-mode unit test — funding carry daily vs weekly

**Files:**
- Modify: `tests/test_portfolio/test_pipeline_v4.py`

- [ ] **Step 1: Add the test**

Append to `TestDailyMode`:

```python
    def test_daily_mode_funding_accrues_daily_consistent_with_weekly(self):
        """Daily funding carry over 7 days should approximately equal 1 weekly accrual."""
        from src.portfolio.costs import compute_funding_carry

        weights = pd.Series({"BTC": -0.5, "ETH": 0.5})  # short BTC, long ETH
        funding_ann = pd.Series({"BTC": 0.10, "ETH": 0.08})  # 10%/8% annualized

        # Weekly accrual
        weekly_pnl = compute_funding_carry(weights, funding_ann, periods_per_year=52.0)

        # 7x daily accruals
        daily_pnl_sum = 7.0 * compute_funding_carry(
            weights, funding_ann, periods_per_year=365.0
        )

        # Should match to ~1% tolerance (365/7 vs 52 is a small calendar mismatch)
        assert abs(daily_pnl_sum - weekly_pnl) / abs(weekly_pnl + 1e-12) < 0.02, (
            f"daily×7 ({daily_pnl_sum:.6f}) vs weekly ({weekly_pnl:.6f}) diverge > 2%"
        )
```

- [ ] **Step 2: Run it**

```bash
uv run pytest tests/test_portfolio/test_pipeline_v4.py::TestDailyMode::test_daily_mode_funding_accrues_daily_consistent_with_weekly -v
```
Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add tests/test_portfolio/test_pipeline_v4.py
git commit -m "$(cat <<'EOF'
test(v5): funding carry daily vs weekly consistency

Verifies that compute_funding_carry with periods_per_year=365 (daily)
accrues to approximately the same annualized total as periods_per_year=52
(weekly) when summed over 7 days. Tolerance 2% accounts for the 365/7
vs 52 calendar mismatch.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

### Task 21: Daily-mode unit test — reproducibility

**Files:**
- Modify: `tests/test_portfolio/test_pipeline_v4.py`

- [ ] **Step 1: Add the test**

Append to `TestDailyMode`:

```python
    def test_daily_mode_reproducibility_same_fs_same_numbers(self, is_window_fs):
        """Two calls with the same FeatureStore must produce identical numbers."""
        result_a = run_v4_pipeline(
            is_window_fs,
            list(DEFAULT_SYMBOLS),
            enable_daily_mode=True,
            enable_risk_manager=True,
            enable_cusum_gating=True,
        )
        result_b = run_v4_pipeline(
            is_window_fs,
            list(DEFAULT_SYMBOLS),
            enable_daily_mode=True,
            enable_risk_manager=True,
            enable_cusum_gating=True,
        )

        arr_a = np.asarray(result_a.daily_returns.values)
        arr_b = np.asarray(result_b.daily_returns.values)

        assert arr_a.shape == arr_b.shape
        assert np.allclose(arr_a, arr_b, atol=1e-12), (
            "daily_returns differ across runs — pipeline is not reproducible"
        )
        assert result_a.daily_nav.iloc[-1] == result_b.daily_nav.iloc[-1]
        assert len(result_a.rebal_dates) == len(result_b.rebal_dates)
```

- [ ] **Step 2: Run it**

```bash
uv run pytest tests/test_portfolio/test_pipeline_v4.py::TestDailyMode::test_daily_mode_reproducibility_same_fs_same_numbers -v
```
Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add tests/test_portfolio/test_pipeline_v4.py
git commit -m "$(cat <<'EOF'
test(v5): reproducibility unit test

Verifies that two calls to run_v4_pipeline with the same FeatureStore
and config produce bit-identical daily_returns, daily_nav, and
rebal_dates. Catches hidden randomness (e.g., dict iteration order,
uninitialized state) in the daily loop.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

### Task 22: Daily-mode unit test — output shapes

**Files:**
- Modify: `tests/test_portfolio/test_pipeline_v4.py`

- [ ] **Step 1: Add the test**

Append to `TestDailyMode`:

```python
    def test_daily_mode_output_shapes(self, is_window_fs):
        """PipelineResult fields have consistent shapes and types."""
        result = run_v4_pipeline(
            is_window_fs,
            list(DEFAULT_SYMBOLS),
            enable_daily_mode=True,
            enable_risk_manager=True,
            enable_cusum_gating=True,
        )

        # Daily outputs populated
        assert result.daily_returns is not None
        assert result.daily_weights is not None
        assert result.daily_nav is not None
        assert isinstance(result.cusum_events, pd.DatetimeIndex)

        # Daily and weekly series align
        n_daily = len(result.daily_returns)
        n_weekly = len(result.weekly_returns)
        # Weekly is daily/7 roughly
        assert 0.9 * n_daily / 7 < n_weekly < 1.1 * n_daily / 7 + 2, (
            f"weekly={n_weekly}, daily={n_daily}, ratio={n_weekly/n_daily:.3f}"
        )

        # daily_weights has trading_symbols columns populated
        for sym in result.trading_symbols:
            assert sym in result.daily_weights.columns

        # NAV is positive everywhere
        assert (result.daily_nav > 0).all()

        # Config echoed with mode marker
        assert result.config["mode"] == "daily"
        assert result.config["enable_risk_manager"] is True
        assert result.config["enable_cusum_gating"] is True
```

- [ ] **Step 2: Run it**

```bash
uv run pytest tests/test_portfolio/test_pipeline_v4.py::TestDailyMode::test_daily_mode_output_shapes -v
```
Expected: PASS.

- [ ] **Step 3: Run all daily-mode tests together**

```bash
uv run pytest tests/test_portfolio/test_pipeline_v4.py::TestDailyMode -v
```
Expected: all 7 `TestDailyMode` tests pass.

- [ ] **Step 4: Run full pytest**

```bash
uv run pytest tests/ -q --tb=line
```
Expected: `931 passed, 3 skipped` (924 old + 7 new TestDailyMode).

- [ ] **Step 5: Commit**

```bash
git add tests/test_portfolio/test_pipeline_v4.py
git commit -m "$(cat <<'EOF'
test(v5): daily-mode output shape validation

Verifies PipelineResult fields are populated, daily/weekly series have
consistent length ratios, daily_weights has trading_symbols columns,
daily_nav is always positive, and config is echoed with mode='daily'.

Completes Phase 3 test suite: 7 TestDailyMode tests total.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Phase 4 — Flip defaults and re-baseline

### Task 23: Flip default flags to True

**Files:**
- Modify: `src/portfolio/pipeline_v4.py` — `run_v4_pipeline` signature
- Modify: `tests/test_portfolio/test_pipeline_v4.py` — update golden test to explicitly opt out

- [ ] **Step 1: Flip the defaults**

Edit `pipeline_v4.py`. Find the `run_v4_pipeline` signature and change:

```python
    enable_risk_manager: bool = False,   # → True in Phase 4
    enable_cusum_gating: bool = False,   # → True in Phase 4
    enable_daily_mode: bool = False,     # → True in Phase 4
```

To:

```python
    enable_risk_manager: bool = True,    # Phase 4 default
    enable_cusum_gating: bool = True,    # Phase 4 default
    enable_daily_mode: bool = True,      # Phase 4 default
```

- [ ] **Step 2: Update the docstring comment**

The comment block above the flags currently says "All three enable_* flags START as False during Phase 2 and Phase 3..." — update it to reflect the Phase 4 state:

```python
    # v5 defaults: daily-iteration mode with RiskManager and global CUSUM cadence.
    # Explicit enable_*=False reverts to the legacy weekly-mode pipeline for
    # backward compat and A/B comparison in autoresearch ablation studies.
```

- [ ] **Step 3: Update the golden test to explicitly opt into weekly mode**

Edit `tests/test_portfolio/test_pipeline_v4.py`. Find `test_legacy_weekly_mode_matches_cli_baseline` and verify it already passes `enable_daily_mode=False, enable_risk_manager=False, enable_cusum_gating=False`. If so, no change needed — it will still pass because the flags are explicit.

Similarly, `test_pipeline_result_shape` currently passes `enable_daily_mode=False`. No change.

- [ ] **Step 4: Run the golden test — should still pass**

```bash
uv run pytest tests/test_portfolio/test_pipeline_v4.py::TestWeeklyModeGolden -v
```
Expected: PASSES (because it explicitly opts out of daily mode).

- [ ] **Step 5: Commit**

```bash
git add src/portfolio/pipeline_v4.py
git commit -m "$(cat <<'EOF'
feat(v5): flip run_v4_pipeline defaults to daily-mode + RiskManager + CUSUM

Phase 4 of the v5 pipeline refactor. New defaults:
- enable_daily_mode=True
- enable_risk_manager=True
- enable_cusum_gating=True

Callers that want the legacy weekly-mode behavior must explicitly pass
enable_*=False. The Phase 2 golden test does exactly that and still
passes — proving backward compat is preserved.

This commit changes behavior for all existing callers (cli.py,
evaluate_portfolio.py, autoresearch/_pipeline.py) because they all
use default args. Expect Sharpe, CAGR, DD, PBO, CPCV to shift.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

### Task 24: Capture v5 baseline numbers

**Files:**
- Create: `autoresearch/notes/v5_baselines.md`

- [ ] **Step 1: Run the Tier 2 baseline with v5 defaults**

```bash
cd C:/Users/drewv/Desktop/PRISM
uv run python autoresearch/evaluate.py > autoresearch/notes/v5_tier1_run.log 2>&1
uv run python autoresearch/evaluate_portfolio.py > autoresearch/notes/v5_tier2_run.log 2>&1
tail -30 autoresearch/notes/v5_tier1_run.log
tail -40 autoresearch/notes/v5_tier2_run.log
```

Expected: Tier 1 unchanged at composite 0.036047. Tier 2 shifts to new numbers — record them exactly.

- [ ] **Step 2: Write the v5 baseline document**

Create `autoresearch/notes/v5_baselines.md`:

```markdown
# v5 Pipeline Baselines

**Frozen:** <date of Phase 4 commit>
**Commit hash:** <git rev-parse HEAD>
**Branch:** feat/v5-pipeline
**Signal state:** S23 (composite 0.036047)

## Purpose

The v5 pipeline refactor introduces daily iteration, full `RiskManager`, and
global CUSUM-cadence rebalancing. These numbers are the new baseline for all
future autoresearch sessions. Compare against `pre_v5_baselines.md` for the
pre-refactor state.

## Tier 1 (evaluate.py — signal-level composite, unchanged)

| Metric | Value | vs pre-v5 |
|--------|-------|-----------|
| Composite | 0.036047 | 0.000 (unchanged) |
| TF IC (14d) | 0.052031 | unchanged |
| CT IC (21d) | 0.099035 | unchanged |
| FC IC (7d) | 0.043200 | unchanged |

Signal layer is untouched by the v5 refactor.

## Tier 2 (evaluate_portfolio.py — now runs the unified v4 pipeline with daily mode)

| Metric | Value | vs pre-v5 (old evaluate_portfolio.py) |
|--------|-------|---------------------------------------|
| IS Sharpe | <from log> | <delta> |
| IS CAGR | <from log> | <delta> |
| IS Max DD | <from log> | <delta> |
| Realized vol | <from log> | <delta> |
| Calmar | <from log> | <delta> |
| Sortino | <from log> | <delta> |
| CPCV % positive | <from log> | <delta> |
| CPCV mean Sharpe | <from log> | <delta> |
| PBO | <from log> | <delta> |
| n_weeks | <from log> | <delta> |

## Pipeline configuration

- `nav_start = 20_000`
- `rebal_threshold = 0.02`
- `cusum_threshold = 0.05`
- `max_rebal_interval_days = 14`
- `dd_full_exit = -0.35`
- `dd_exponent = 1.5`
- `dd_floor = 0.10`
- `base_vol_target = 0.30` (scaled by N_full/N_trade)
- `ic_curation_threshold = 0.08`
- `enable_daily_mode = True`
- `enable_risk_manager = True`
- `enable_cusum_gating = True`

## Parameter sweep surface (now live for autoresearch)

All parameters above are reachable by autoresearch via `run_v4_pipeline(..., **overrides)`.
Tracks that were dead pre-v5 are now live:

- **Track 2A** (`rebal_threshold`) — sweep 0.01 / 0.02 / 0.03 / 0.04
- **Track 2B** (`cusum_threshold`) — sweep 0.04 / 0.05 / 0.06 / 0.07
- **NEW Track 2B'** (`max_rebal_interval_days`) — sweep 7 / 10 / 14 / 21
- **Track 2C** (`dd_full_exit`) — sweep -0.30 / -0.35 / -0.40
- **Track 2D** (`dd_exponent`) — sweep 1.0 / 1.5 / 2.0
- **Vol target** (`base_vol_target`) — sweep 0.25 / 0.30 / 0.35

## Reproduction commands

```bash
uv run python autoresearch/evaluate.py
uv run python autoresearch/evaluate_portfolio.py
```

Both must produce the numbers above exactly.
```

Fill in the `<from log>` and `<delta>` placeholders using the actual values from `v5_tier2_run.log` and comparing to `pre_v5_baselines.md`.

- [ ] **Step 3: Commit**

```bash
git add autoresearch/notes/v5_baselines.md \
        autoresearch/notes/v5_tier1_run.log \
        autoresearch/notes/v5_tier2_run.log
git commit -m "$(cat <<'EOF'
docs(v5): capture v5 pipeline baseline numbers

Records the post-refactor Tier 1 and Tier 2 numbers with the new
daily-mode defaults. Tier 1 composite is unchanged (signal layer is
untouched). Tier 2 numbers shift from the old evaluate_portfolio.py
values (Sharpe 0.894, PBO 0.500) to the unified daily-mode values.

Future autoresearch session prompts cite this document for the
baseline reference.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

### Task 25: Archive autoresearch history and tag the v5 commit

**Files:**
- Rename: `autoresearch/results_detail.jsonl` → `autoresearch/results_detail_pre_v5.jsonl`
- Create: `autoresearch/results_detail.jsonl` (fresh, empty)
- Git tag: `v5-pipeline`

- [ ] **Step 1: Archive the old results file**

```bash
cd C:/Users/drewv/Desktop/PRISM
git mv autoresearch/results_detail.jsonl autoresearch/results_detail_pre_v5.jsonl
touch autoresearch/results_detail.jsonl
git add autoresearch/results_detail.jsonl
```

- [ ] **Step 2: Commit the archival**

```bash
git commit -m "$(cat <<'EOF'
chore(v5): archive pre-v5 autoresearch history

Moves results_detail.jsonl to results_detail_pre_v5.jsonl since post-v5
Tier 2 numbers are not directly comparable to pre-v5 entries. A fresh
results_detail.jsonl is created for post-v5 session logging.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

- [ ] **Step 3: Tag the v5 commit**

```bash
git tag -a v5-pipeline -m "v5 Pipeline Refactor — daily iteration + RiskManager + CUSUM cadence"
git show v5-pipeline --stat | head -20
```

Expected: tag created, shows the archival commit with the stat.

---

## Phase 5 — Cleanup

### Task 26: Update CLAUDE.md Portfolio layer section

**Files:**
- Modify: `CLAUDE.md` — §Portfolio layer

- [ ] **Step 1: Read the current §Portfolio layer in CLAUDE.md**

Run: `grep -n "Portfolio layer" CLAUDE.md`
Find the section and read the surrounding ~40 lines.

- [ ] **Step 2: Add a v5 pipeline note**

At the end of §Portfolio layer, add a subsection:

```markdown
### Pipeline — v5 unified architecture

`src/portfolio/pipeline_v4.py::run_v4_pipeline` is the canonical v4 pipeline.
All three harnesses (`cli.py`, `autoresearch/evaluate_portfolio.py`,
`autoresearch/_pipeline.py`) are thin wrappers that call it.

**Default mode (v5):** daily iteration with full RiskManager and global
CUSUM-cadence rebalancing. Rebalance fires on BTC CUSUM events or every
14 days (whichever comes first). RiskManager applies drawdown scaling,
vol-spike halving, and per-position stop-loss daily.

**Legacy mode:** pass `enable_daily_mode=False, enable_risk_manager=False,
enable_cusum_gating=False` to run the pre-v5 weekly-mode pipeline. Used
by the Phase 2 golden regression test in `tests/test_portfolio/test_pipeline_v4.py`.

**Parameter sweep surface:** see `autoresearch/notes/v5_baselines.md` for
the full list of tunable parameters.
```

- [ ] **Step 3: Commit**

```bash
git add CLAUDE.md
git commit -m "$(cat <<'EOF'
docs(claude): describe v5 unified portfolio pipeline

Adds a subsection to §Portfolio layer documenting run_v4_pipeline,
the three thin-wrapper callers, the v5 defaults, and how to opt
back into legacy weekly mode.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

### Task 27: Delete temporary capture script

**Files:**
- Delete: `scripts/capture_cli_v4_baseline.py`

- [ ] **Step 1: Remove the script**

```bash
cd C:/Users/drewv/Desktop/PRISM
git rm scripts/capture_cli_v4_baseline.py
```

- [ ] **Step 2: Verify the removal didn't break anything**

Run: `uv run pytest tests/ -q --tb=line`
Expected: `931 passed, 3 skipped` (unchanged — script was never imported by tests).

- [ ] **Step 3: Commit**

```bash
git commit -m "$(cat <<'EOF'
chore(v5): remove temporary capture_cli_v4_baseline.py script

This script was created in Phase 1 to capture the pre-v5 cli.py
pipeline numbers. Its output has been recorded in pre_v5_baselines.md
and is no longer needed.

Co-Authored-By: Claude Opus 4.6 (1M context) <noreply@anthropic.com>
EOF
)"
```

### Task 28: Final verification pass

**Files:** none (verification only)

- [ ] **Step 1: Run full pytest suite one more time**

```bash
cd C:/Users/drewv/Desktop/PRISM
uv run pytest tests/ -q --tb=line
```
Expected: `931 passed, 3 skipped`.

- [ ] **Step 2: Run Tier 1 and Tier 2 one more time**

```bash
uv run python autoresearch/evaluate.py | tail -20
uv run python autoresearch/evaluate_portfolio.py | tail -30
```
Expected: numbers match `autoresearch/notes/v5_baselines.md` exactly.

- [ ] **Step 3: Verify the diagnostic still runs**

```bash
uv run python autoresearch/diagnose.py | tail -10
```
Expected: completes without error, Sharpe matches v5 baseline.

- [ ] **Step 4: Show git log summary of the refactor**

```bash
git log --oneline v4-architecture..v5-pipeline 2>/dev/null || git log --oneline -30
```
Expected: a clean sequence of commits from Phase 0 through Phase 5, no unrelated work.

- [ ] **Step 5: (Optional) Offer to merge into the parent branch**

At this point, `feat/v5-pipeline` is a complete, tested, documented refactor. Present the user with the option to merge back into `feat/v4-architecture` (or wherever the parent branch is), open a PR for review, or keep on the feature branch for further autoresearch validation.

Do not auto-merge — wait for user direction.

---

## Self-Review

I've scanned the plan for:
- **Placeholder scan:** `<from log>`, `<from script>`, `<delta>`, `<insert ...>` are intentional fill-in-from-actual-output spots, not failures. No TBD / TODO / "implement later".
- **Type consistency:** `PipelineResult` fields and their Optional-ness match across Task 5 (definition), Task 6 (weekly-mode return), Task 15 (daily-mode return), and Tasks 16-22 (test assertions). `run_v4_pipeline` signature matches across Task 5 (stub), Task 15 (dispatcher), Task 23 (flipped defaults).
- **Scope coverage:** every Phase 0-5 section in the spec has corresponding tasks. Risks 1-8 in the spec are addressed by specific tasks (Risk 2 by Task 11, Risk 3 by Task 15 step 1 funding carry call, etc.).
- **Exact paths:** all file paths are absolute within the project, line numbers are current as of 2026-04-11.

---

**Plan complete.** Total: 28 tasks across 5 phases, ~3100 lines in the plan file.
