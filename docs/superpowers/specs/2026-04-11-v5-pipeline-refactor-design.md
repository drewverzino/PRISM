# PRISM v5 Pipeline Refactor Design

**Date:** 2026-04-11
**Branch:** `feat/v4-architecture` (new branch `feat/v5-pipeline` to be cut for the work)
**Approach:** Extract shared `run_v4_pipeline` into `src/portfolio/pipeline_v4.py`, then add daily-iteration mode with full `RiskManager` and global CUSUM-cadence rebalancing.
**Spec reference:** `docs/PRISM_spec.md` §8 (Portfolio layer), `CLAUDE.md` §Portfolio layer, Session 27 morning report.
**Prior design docs:**
- `docs/superpowers/specs/2026-04-07-autoresearch-v4-migration-design.md` — established current v4 harness
- `docs/superpowers/specs/2026-04-04-autoresearch-v2-design.md` — established Tier 1/2/3 protocol

---

## Problem

PRISM currently has **three parallel v4 pipelines** that give different numbers for the same signal state:

| Pipeline | Location | IS Sharpe | CAGR | PBO | Uses RiskManager? | Uses CUSUM? |
|----------|----------|-----------|------|-----|------------------|-------------|
| Production | `cli.py._run_pipeline_v4` | 0.45 | +6.5% | 0.125 | No | No |
| Autoresearch Tier 2 | `evaluate_portfolio.py._run_pipeline` | 0.894 | +10.8% | 0.500 | No | No |
| Diagnostics | `autoresearch/_pipeline.py` | 0.8751 | — | — | No | No |

These diverge because of portfolio-level differences (per-asset vs aggregate IC weighting, LW vs raw correlation, tiered vs flat costs, funding carry inclusion). The Tier 1 composite matches across all three (0.036047), but Tier 2 numbers do not.

This causes four concrete blockers:

1. **Baseline ambiguity:** autoresearch session prompts cite production-pipeline numbers (Sharpe 0.45, PBO 0.125) but specify the autoresearch Tier 2 harness (Sharpe 0.894, PBO 0.500) as the measurement tool. The "hard floors" in every session prompt are unreachable under the specified harness. (Observed during session 27 — documented in `autoresearch/notes/morning_report_s27.md`.)

2. **Dead tracks in session prompts:** prompts reference `RiskManager` tuning (DDmax, exponent) and `CUSUM` tuning (threshold) as research tracks, but **neither function is wired into any v4 pipeline**. Experiments on those parameters are guaranteed no-ops and waste autoresearch trial budget.

3. **Production pipeline lacks risk controls:** the "production" `cli._run_pipeline_v4` — which the CLI `portfolio full-backtest` command uses for real backtest reporting — has no drawdown scaling, no vol-spike halving, no stop-loss. This is a realism gap in the live-trading precursor.

4. **Drift between harnesses:** every time a portfolio-construction change lands in `cli.py`, `evaluate_portfolio.py` has to be manually kept in sync or the two diverge further. Three pipelines means three chances for silent drift.

---

## Goals

1. **Single source of truth for v4 portfolio construction** — one `run_v4_pipeline` function that every caller (CLI, autoresearch Tier 2, diagnostics) imports.
2. **Wire `RiskManager` into the pipeline** so drawdown scaling, vol-spike halving, and stop-loss are active in backtests (and in the Tier 2 harness, making those parameters sweepable).
3. **Apply global CUSUM-cadence rebalancing** so rebalance events fire on significant BTC moves or on a max-interval time safety-net, not on a hardcoded weekly clock. This operationalizes the Session 27 finding that rebalance cadence is a real PBO lever.
4. **Daily iteration** so NAV, HWM, and per-position stop-loss state are tracked at the natural cadence rather than approximated weekly.
5. **Backward-compatible output interface** — existing CPCV/PBO/DSR tooling consumes weekly returns, and that interface is preserved via Friday-anchored resampling.

## Non-goals

- **Signal code** (`src/signals/books/*`) is not changed. TF, CT, FC books are untouched.
- **Regime code** (`src/regime/*`) is not changed. Rule-based, HMM, blender, BOCPD are untouched.
- **Validation code** (`src/validation/*`) is not changed. CPCV, PBO, DSR consume the same weekly-returns interface.
- **`compute_target_weights`** internals (vol targeting, conviction, Kelly sizing, LW correlation adjustment) are not refactored — they are called from the new pipeline with the same signature.
- **Performance optimization** beyond "don't make it worse than ~3x slower". Correctness first.
- **Paper trading infrastructure** (`src/paper_trading/*`) is not touched.

---

## Scope

### New module: `src/portfolio/pipeline_v4.py`

A single file (~400 lines) exporting:
- `PipelineResult` dataclass
- `run_v4_pipeline(fs, symbols, **config) -> PipelineResult`
- Private helpers for CUSUM pre-computation, rolling portfolio vol, etc.

### Modified files

| File | Change | Approx LoC |
|------|--------|------------|
| `src/portfolio/pipeline_v4.py` | **NEW** — extracted + enhanced pipeline | +450 |
| `src/cli.py` | `_run_pipeline_v4` becomes a thin wrapper | −180 / +30 |
| `autoresearch/evaluate_portfolio.py` | `_run_pipeline` becomes a thin wrapper | −180 / +30 |
| `autoresearch/_pipeline.py` | replaced with thin wrapper (or deleted) | −200 / +20 |
| `tests/test_portfolio/test_pipeline_v4.py` | **NEW** — golden + unit tests | +400 |
| `tests/test_portfolio/test_risk.py` | (existing) add daily-cadence stop-loss fix | +40 |
| `autoresearch/notes/pre_v5_baselines.md` | **NEW** — frozen pre-refactor numbers | +100 |
| `autoresearch/notes/v5_baselines.md` | **NEW** — post-refactor numbers | +100 |
| `autoresearch/results_detail.jsonl` | archived to `results_detail_pre_v5.jsonl` | rename |
| `CLAUDE.md` | document v5 pipeline | +30 |
| `wiki/index.md` | reference new architecture | +10 |

### Files explicitly NOT in scope (leave untouched)

- `src/signals/**` — signal computation
- `src/regime/**` — regime layer
- `src/validation/**` — CPCV, PBO, DSR
- `src/data/**` — FeatureStore, fetchers
- `src/paper_trading/**` — live execution
- `autoresearch/evaluate.py` — Tier 1 harness (signal-level only, no pipeline)
- `autoresearch/evaluate_robustness.py` — Tier 2 harness (signal-level diagnostics, no portfolio)

---

## Architecture

### Module layout

```
src/portfolio/
├── __init__.py
├── absorption.py           (existing, not touched)
├── combiner.py             (existing, uncommitted combiner changes committed as prereq)
├── constructor.py          (existing, not touched)
├── conviction.py           (existing, not touched)
├── costs.py                (existing, not touched)
├── cusum.py                (existing, called by new module)
├── pipeline_v4.py          ← NEW: canonical v4 pipeline
└── risk.py                 (existing, called by new module; bug fix for daily cadence)
```

### Public interface

```python
# src/portfolio/pipeline_v4.py

from dataclasses import dataclass, field
import pandas as pd
from src.data.features import FeatureStore

@dataclass
class PipelineResult:
    """Full output of a v4 pipeline run.

    weekly_returns, rule_states match the legacy tuple return for backward compat.
    Additional fields are new diagnostics.
    """
    weekly_returns: pd.Series            # Friday-anchored, for CPCV/PBO
    daily_returns: pd.Series             # full daily net-of-cost-and-funding
    daily_weights: pd.DataFrame          # dates × symbols
    daily_nav: pd.Series                 # equity curve
    rebal_dates: list[pd.Timestamp]      # actual rebalance fires (irregular)
    rule_states: pd.DataFrame            # regime state history
    blended_posterior: pd.DataFrame      # regime posterior + exposure_scalar
    book_scores: dict[str, pd.DataFrame] # {tf, ct, fc} for debugging
    cusum_events: pd.DatetimeIndex       # for diagnostic access
    trading_symbols: list[str]           # curated universe
    config: dict                         # echoed config for reproducibility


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
    cost_bps_overrides: dict[str, float] | None = None,
    log_prefix: str = "v4",
) -> PipelineResult: ...
```

All config parameters have production-appropriate defaults. Autoresearch sessions override them via keyword arguments without touching source. The three `enable_*` flags are deliberately False in the initial signature so the Phase 2 extraction is pure-mechanical; Phase 4 flips all three to True as the post-refactor default.

### Caller adaptations

**`cli.py._run_pipeline_v4`** becomes:

```python
def _run_pipeline_v4(fs, symbols):
    from src.portfolio.pipeline_v4 import run_v4_pipeline
    result = run_v4_pipeline(fs, symbols)
    return result.weekly_returns, result.rule_states, fs
```

(Three lines, preserving the existing tuple return for `_handle_portfolio_backtest_v4`, CPCV handler, PBO handler, DSR handler, and regime-stability handler.)

**`autoresearch/evaluate_portfolio.py._run_pipeline`** becomes:

```python
def _run_pipeline(fs, symbols):
    from src.portfolio.pipeline_v4 import run_v4_pipeline
    result = run_v4_pipeline(fs, symbols)
    return result.weekly_returns
```

(Two lines, returning only the weekly returns series since that's all Tier 2 metric computation uses.)

**`autoresearch/_pipeline.py`** is replaced with a thin wrapper or deleted entirely. `diagnose.py` is updated to import `run_v4_pipeline` directly.

---

## Pipeline Flow (daily mode)

### Setup phase (once per run)

1. **Book scores**: `{tf, ct, fc}` via each `Book().compute(fs)` (unchanged from current)
2. **Regime states**: `RuleBasedClassifier().compute(fs)`, `RegimeHMM(n_restarts=5).fit_predict(...)`, `RegimeBlender().blend_v4(...)` (unchanged)
3. **Per-asset IC routing**: `compute_book_ic_weights(book_scores, returns_panel_for_ic, ic_horizon=7, min_obs=30)` — requires committing the currently-uncommitted `combiner.py` additions as Phase 0 prerequisite
4. **IC curation**: `trading_symbols = {sym : sum(ic_weights[b][sym]) ≥ ic_curation_threshold}`
5. **BOCPD**: `compute_bocpd(fs.log_returns("BTC", 1), hazard_lambda=1/252)`
6. **Net forecast**: `compute_net_forecast_v4(book_scores, blended_posterior, bocpd_pi_t, ic_book_weights)`
7. **Conviction**: `compute_conviction(net_forecast, blended_posterior, fs)`
8. **Rolling LW correlation**: `compute_rolling_lw_corr(trading_returns_panel, window=63, refit_freq=7, default_corr=0.50)`
9. **Portfolio IC-based vol scalar**: `port_ic = compute_portfolio_ic(...)`, `vol_scalar = compute_vol_scalar(port_ic)`
10. **Daily parkinson vol per asset**: precomputed `fs.parkinson_vol(sym, 21)` for all trading symbols
11. **CUSUM event set**: `symmetric_cusum_filter(fs.log_returns("BTC", 1), threshold=cusum_threshold)` → precomputed index
12. **Rolling 5d / 60d portfolio vol proxies**: computed from daily returns_panel aggregate (for RiskManager vol-spike check). Since we don't have portfolio returns until we compute them, use the simple proxy of `returns_panel.mean(axis=1).rolling(5).std() × sqrt(252)` and same for 60d. This is a diagnostic proxy, not the true portfolio vol.
13. **State initialization**:
    - `current_nav = nav_start`
    - `hwm = nav_start` (tracked externally to RiskManager for diagnostics)
    - `prev_weights = None`
    - `last_rebal_idx = -max_rebal_interval_days` (forces first rebal)
    - `rm = RiskManager(nav_start, dd_full_exit, dd_exponent, dd_floor)`
    - Output accumulators: `daily_returns_out`, `daily_weights_out`, `daily_nav_out`, `rebal_dates_out`

### Daily loop (dates after 100-bar burn-in)

```
for day_idx, dt in enumerate(dates[burn_in:]):

    # === Step 1: mark-to-market yesterday's position ===
    if prev_weights is not None:
        asset_rets_today = returns_panel.loc[dt]  # daily log returns
        port_log_ret = sum(
            prev_weights.get(s, 0.0) × asset_rets_today.get(s, 0.0)
            for s in trading_symbols
        )
    else:
        asset_rets_today = pd.Series(0.0, index=trading_symbols)
        port_log_ret = 0.0

    # === Step 2: daily funding carry accrual ===
    # Uses src/portfolio/costs.py::compute_funding_carry which takes
    # periods_per_year (default 52 for weekly). Daily cadence → 365.
    # This version ONLY applies funding to SHORT positions — longs are
    # spot on Coinbase Advanced, shorts are CFM nano perps. This matches
    # PRISM's actual execution model (CLAUDE.md §Project overview).
    if prev_weights is not None:
        fund_rates_today = funding_panel.loc[dt]  # annualized, × 3 × 365
        funding_today = compute_funding_carry(
            prev_weights, fund_rates_today, periods_per_year=365.0
        )
        port_log_ret += funding_today

    # === Step 3: rebalance decision ===
    is_first_rebal = (prev_weights is None)
    cusum_fire_today = enable_cusum_gating and (dt in cusum_event_set)
    time_elapsed = (day_idx - last_rebal_idx) >= max_rebal_interval_days
    weekly_fallback = (not enable_cusum_gating) and ((day_idx - last_rebal_idx) >= 7)
    should_rebal = is_first_rebal or cusum_fire_today or time_elapsed or weekly_fallback

    actual_weights = prev_weights
    txn_cost = 0.0

    if should_rebal:
        # Compute target weights at dt
        vol_t = pd.Series({
            s: fs.parkinson_vol(s, 21).reindex([dt]).iloc[0]
            if dt in fs.parkinson_vol(s, 21).index else 0.5
            for s in trading_symbols
        })
        exposure = (
            blended_posterior.loc[dt, "exposure_scalar"]
            if dt in blended_posterior.index else 0.7
        )
        avg_corr = float(
            lw_corr_series.reindex([dt], method="ffill").iloc[0]
            if dt in lw_corr_series.index else 0.50
        )
        vs = float(vol_scalar_series.get(dt, 1.0))
        target_weights = compute_target_weights(
            net_forecast.loc[dt, trading_symbols],
            conviction.loc[dt, trading_symbols],
            vol_t,
            nav=current_nav,
            vol_target=base_vol_target × (N_full / N_trade) × vs,
            exposure_scalar=exposure,
            avg_correlation=avg_corr,
        )
        target_weights = apply_granularity_filter(target_weights, current_nav)

        # Rebal_threshold skip check (cost saver)
        if prev_weights is not None:
            max_delta = max(
                abs(target_weights.get(s, 0.0) - prev_weights.get(s, 0.0))
                for s in trading_symbols
            )
            if max_delta < rebal_threshold:
                # Skip the rebalance — keep old weights, do NOT update last_rebal_idx
                actual_weights = prev_weights
                txn_cost = 0.0
            else:
                # Execute rebalance
                txn_cost = compute_tiered_cost(target_weights, prev_weights, DEFAULT_COST_BPS)
                rm.notify_rebalance(target_weights)
                actual_weights = target_weights
                last_rebal_idx = day_idx
                rebal_dates_out.append(dt)
        else:
            # First rebal — always execute
            txn_cost = compute_tiered_cost(target_weights, None, DEFAULT_COST_BPS)
            rm.notify_rebalance(target_weights)
            actual_weights = target_weights
            last_rebal_idx = day_idx
            rebal_dates_out.append(dt)

        port_log_ret -= txn_cost

    # === Step 4: daily RiskManager application ===
    if enable_risk_manager and actual_weights is not None:
        actual_weights = rm.apply(
            pd.Series(actual_weights) if not isinstance(actual_weights, pd.Series) else actual_weights,
            nav=current_nav,
            asset_returns=asset_rets_today,
            realized_vol=parkinson_21d_panel.loc[dt] if dt in parkinson_21d_panel.index else None,
            portfolio_vol_5d=port_vol_5d_series.get(dt, 0.0),
            portfolio_vol_60d=port_vol_60d_series.get(dt, 0.0),
        )

    # === Step 5: NAV and state update ===
    current_nav = current_nav × exp(port_log_ret)
    daily_returns_out.append(port_log_ret)
    daily_nav_out.append(current_nav)
    daily_weights_out.loc[dt] = actual_weights if actual_weights is not None else 0.0
    prev_weights = actual_weights
```

### Post-loop aggregation

- `daily_returns_series = pd.Series(daily_returns_out, index=dates[burn_in:])`
- `weekly_returns = daily_returns_series.resample("W-FRI").sum()` — Friday-anchored weekly log return sums
- `weekly_returns` is the primary output consumed by CPCV, PBO, and DSR — backward compatible with the existing tuple return

### Legacy weekly mode (Phase 3 opt-out)

When `enable_daily_mode=False` (the default during Phase 3), the function falls back to the legacy weekly loop identical to the current `cli._run_pipeline_v4` behavior. This is used for:
- Golden-value regression tests in Phase 2 (bit-exact reproduction of current numbers)
- A/B comparison during Phase 3 before flipping the default

The weekly-mode branch is a straight copy of the current loop, untouched for backward compat. Once Phase 4 flips `enable_daily_mode=True` as the default, the weekly-mode branch can be kept for ablation purposes or deleted in Phase 5.

---

## Phased Rollout Plan

### Phase 0 — Prerequisites (one-shot, before any refactor)

- [ ] Review and commit uncommitted `combiner.py` / `constructor.py` / `bootstrap_ci.py` / `test_constructor.py` / `book_diagnostics.py` changes. These contain `compute_book_ic_weights` which the new pipeline depends on.
- [ ] Cut new branch `feat/v5-pipeline` off current `feat/v4-architecture` HEAD.
- [ ] Confirm pytest green (920 passed) on the clean branch.

### Phase 1 — Pin pre-v5 baselines (no code changes)

- [ ] Run all three current pipelines on the current signal state, capture their Sharpe/CAGR/PBO/CPCV numbers.
  - `cli.py portfolio full-backtest --nav 20000` — via a Python entrypoint that constructs a fs limited to the IS window (first 80% of data), so we don't touch holdout
  - `autoresearch/evaluate_portfolio.py` — already captured: Sharpe 0.894, CAGR 10.8%, PBO 0.500, CPCV 0.914
  - `autoresearch/_pipeline.py` via `diagnose.py` — already captured: Sharpe 0.8751
- [ ] Write `autoresearch/notes/pre_v5_baselines.md` freezing those numbers with commit hash, date, and reproduction commands.
- [ ] Commit the baseline doc.

### Phase 2 — Extraction (pure move, behavior-preserving)

- [ ] Create `src/portfolio/pipeline_v4.py` with `run_v4_pipeline(...)` implementing the **current weekly-mode logic only** (no daily mode yet). Copy the current `cli._run_pipeline_v4` body verbatim, wrapping it in the `PipelineResult` return type.
- [ ] `enable_daily_mode` defaults to `False`. `enable_risk_manager` defaults to `False`. `enable_cusum_gating` defaults to `False`. (During Phase 2, all new features are off — this is a pure mechanical move.)
- [ ] Update `cli.py._run_pipeline_v4` to the thin wrapper above.
- [ ] Update `autoresearch/evaluate_portfolio.py._run_pipeline` to the thin wrapper above.
- [ ] Update `autoresearch/_pipeline.py` to call `run_v4_pipeline(..., enable_risk_manager=False, enable_cusum_gating=False)` — or delete it entirely and point `diagnose.py` at `run_v4_pipeline`.
- [ ] Write the **golden regression test**: `tests/test_portfolio/test_pipeline_v4.py::test_legacy_weekly_mode_matches_current_cli_numbers`. This test pins the Sharpe, CAGR, PBO, CPCV to their Phase 1 values to 6 decimal places.
- [ ] Run `pytest` — golden test must pass.
- [ ] Re-run Tier 1 + Tier 2 baselines — numbers must exactly match Phase 1 pre-v5 numbers.
- [ ] **Commit:** "refactor: extract v4 pipeline into src/portfolio/pipeline_v4.py (behavior-preserving)"

After Phase 2 all three pipelines are a single source. That alone is a win.

### Phase 3 — Add daily mode (behavior change, behind a flag)

- [ ] Add the daily-loop branch to `run_v4_pipeline`, gated by `enable_daily_mode=True`. The weekly branch still runs by default.
- [ ] Add config parameters: `cusum_threshold`, `max_rebal_interval_days`, `enable_risk_manager`, `enable_cusum_gating`.
- [ ] Wire `symmetric_cusum_filter` pre-computation in the setup phase.
- [ ] Wire `RiskManager` instantiation and daily `apply()` calls in the loop.
- [ ] **Fix `RiskManager.apply()` for daily cadence**: the stop-loss formula `weekly_vol = w × vol × sqrt(7/252)` is wrong for daily iteration. Either add a `periods_per_step` parameter to `apply()`, or compute `step_vol = w × vol × sqrt(1/252)` when called daily. Decision: add `periods_per_step: int = 7` parameter (default = weekly for backward compat); daily-mode pipeline passes `periods_per_step=1`.
- [ ] **Fix `compute_funding_carry` for daily cadence**: verify the `holding_period_days` parameter is honored correctly at `1` day; add a test if it isn't already covered.
- [ ] **Daily-mode unit tests** (all in `tests/test_portfolio/test_pipeline_v4.py`):
    - [ ] `test_daily_mode_nav_tracking` — NAV evolution matches `exp(sum(daily_returns))` to 1e-8
    - [ ] `test_daily_mode_rebal_cadence_cusum_events` — rebalance fires on each CUSUM event in a synthetic input
    - [ ] `test_daily_mode_rebal_cadence_max_interval_fallback` — rebalance fires after `max_rebal_interval_days` even with no CUSUM events
    - [ ] `test_daily_mode_rebal_threshold_skip_does_not_update_last_rebal_idx` — preserved semantics
    - [ ] `test_daily_mode_hwm_monotonic_then_dd_scale_active` — HWM only goes up; DD scale kicks in below HWM
    - [ ] `test_daily_mode_stop_loss_zeros_position` — single-asset −15% daily loss zeros the asset, −3σ cumret zeros it via stop-loss
    - [ ] `test_daily_mode_vol_spike_halving_runs_for_5_days` — vol-spike halving applies then releases
    - [ ] `test_daily_mode_funding_accrues_daily` — funding carry is 1/7 of weekly equivalent when `holding_period_days=1`
- [ ] **Integration test with synthetic FeatureStore**: generate 500 days of synthetic OHLCV + funding + MVRV + DVOL, run `run_v4_pipeline(..., enable_daily_mode=True, enable_risk_manager=True, enable_cusum_gating=True)`, verify final NAV, Sharpe, and rebal count are reproducible across three runs with the same seed.
- [ ] Run `pytest` — all new tests pass, golden test still passes (daily mode is off by default).
- [ ] **Commit:** "feat(v5): add daily-iteration mode with RiskManager + global CUSUM cadence"

### Phase 4 — Flip the default and re-baseline

- [ ] Change `enable_daily_mode=True, enable_risk_manager=True, enable_cusum_gating=True` as the new defaults on `run_v4_pipeline`.
- [ ] The Phase 2 golden test will now fail (expected). Update it to a **v5 golden test** with new pinned numbers, OR split into two tests: one that calls with explicit `enable_*=False` flags and pins pre-v5 numbers (proving we didn't break backward compat for opt-out callers), one with defaults that pins new v5 numbers.
- [ ] Re-run Tier 2 baseline: `uv run python autoresearch/evaluate_portfolio.py` → capture new Sharpe/CAGR/PBO/CPCV.
- [ ] Write `autoresearch/notes/v5_baselines.md` with the new numbers, commit hash, date.
- [ ] Archive `autoresearch/results_detail.jsonl` → `autoresearch/results_detail_pre_v5.jsonl` (rename, do not delete).
- [ ] Start a fresh `autoresearch/results_detail.jsonl` with one baseline entry that records the v5 defaults and their numbers.
- [ ] Update `CLAUDE.md` §Portfolio layer to describe the new pipeline flow (daily iteration, RiskManager, CUSUM cadence) and link to `pipeline_v4.py`.
- [ ] Update `wiki/index.md` if there's an active pipeline reference.
- [ ] Tag the commit: `v5-pipeline` via `git tag v5-pipeline`.
- [ ] **Commit:** "feat(v5): default to daily-iteration pipeline; re-baseline autoresearch"

### Phase 5 — Retire redundant code (cleanup, optional)

- [ ] Delete `autoresearch/_pipeline.py` if it's been replaced with a pure wrapper (or keep as a documented thin shim).
- [ ] Decide whether to keep the weekly-mode branch in `run_v4_pipeline` for ablation studies. Recommendation: **keep** it for at least one session-28 autoresearch run so we have an A/B comparison path. Delete in a later PR if unused.
- [ ] Verify pytest green (920+ passing on the full suite).
- [ ] Update `autoresearch/prompts/` templates to reference the new v5 baseline numbers and re-enable Tracks 2B/2C/2D as real experiments.
- [ ] Write a wiki session note documenting the v5 migration.

---

## Validation & Testing

### Pre-existing tests that must still pass

- `tests/test_portfolio/test_constructor.py` (existing, 182 tests) — constructor internals
- `tests/test_portfolio/test_risk.py` (existing) — RiskManager unit tests, including the new daily-cadence stop-loss fix
- `tests/test_signals/test_*_book.py` — all book computation tests
- `tests/test_validation/*` — CPCV, PBO, DSR

### New tests in `tests/test_portfolio/test_pipeline_v4.py`

**Phase 2 (golden regression, pure move):**
1. `test_legacy_weekly_mode_matches_current_cli_numbers` — Sharpe, CAGR, PBO, CPCV pinned to Phase 1 pre-v5 values to 6 decimal places

**Phase 3 (daily-mode unit tests):**
2. `test_daily_mode_nav_tracking`
3. `test_daily_mode_rebal_cadence_cusum_events`
4. `test_daily_mode_rebal_cadence_max_interval_fallback`
5. `test_daily_mode_rebal_threshold_skip_preserves_last_rebal_idx`
6. `test_daily_mode_hwm_monotonic_then_dd_scale_active`
7. `test_daily_mode_stop_loss_zeros_single_asset_on_15pct_loss`
8. `test_daily_mode_stop_loss_zeros_single_asset_on_3sigma_cumret`
9. `test_daily_mode_vol_spike_halving_runs_for_5_days_then_releases`
10. `test_daily_mode_funding_accrues_daily_not_weekly`
11. `test_daily_mode_output_shapes` — PipelineResult fields have expected shapes
12. `test_daily_mode_reproducibility_same_seed_same_numbers` — two runs match bit-exact

**Phase 4 (new v5 pinned baseline):**
13. `test_v5_default_mode_matches_v5_baseline_numbers` — pins the post-refactor numbers

### Validation gates between phases

| Transition | Gate |
|-----------|------|
| Phase 0 → Phase 1 | pytest green, uncommitted changes committed |
| Phase 1 → Phase 2 | `pre_v5_baselines.md` committed with reproducible numbers |
| Phase 2 → Phase 3 | golden regression test passes, Tier 1 + Tier 2 match Phase 1 numbers |
| Phase 3 → Phase 4 | 11 new unit tests pass, integration test reproducible, synthetic backtest produces plausible Sharpe/CAGR/DD (not NaN, not `±inf`) |
| Phase 4 → Phase 5 | `v5_baselines.md` committed, tag in place, `results_detail.jsonl` archived |

---

## Known Risks

### Risk 1 — CPCV path count changes
**Issue:** The current weekly loop produces exactly ~247 independent rebal-anchored observations for the IS window. Daily-mode with CUSUM triggers produces an irregular sequence of rebalances, then Friday-anchored resampling produces ~247 weekly bins. CPCV's N=6 k=2 purge=1 embargo=2 splits were calibrated against the rebal-anchored count.
**Mitigation:** Friday-anchored weekly resampling should produce approximately the same count (247 ± 2). CPCV is designed to be robust to small changes in `n_weeks`. Verify in Phase 4 that CPCV gate threshold (% positive paths) has not structurally shifted.

### Risk 2 — RiskManager stop-loss vol scaling is hardcoded to weekly
**Issue:** `RiskManager.apply()` computes `weekly_vol = w × vol × sqrt(7/252)` for the stop-loss threshold. At daily cadence this is wrong by a factor of `sqrt(7)`.
**Mitigation:** Phase 3 explicit fix — add `periods_per_step: int = 7` parameter to `RiskManager.apply()`, default 7 for backward compat, daily-mode pipeline passes 1. Add unit test.

### Risk 3 — `compute_funding_carry` period parameter + function confusion
**Issue A (period):** The v4 pipeline imports `compute_funding_carry` from `src/portfolio/costs.py`, which takes `periods_per_year: float = 52.0` (weekly default). Calling it daily without `periods_per_year=365` would under-count funding P&L by a factor of 7.
**Issue B (function confusion):** There is a second `compute_funding_carry` in `src/portfolio/risk.py` with a different signature (`holding_period_days=7.0`, symmetric long/short). The two functions compute different things and must not be confused. The v4 pipeline uses the `costs.py` version (short-only, matching PRISM's spot-long + perp-short execution on Coinbase Advanced + CFM).
**Mitigation:**
- Phase 3 pipeline imports explicitly from `src.portfolio.costs` and passes `periods_per_year=365.0` for daily cadence.
- Add a unit test verifying the daily and weekly paths produce the same annualized funding P&L.
- Add a note in `costs.py` and `risk.py` cross-referencing each other and documenting when each should be used. If the `risk.py` version is truly dead code, mark for deletion in Phase 5.

### Risk 4 — Vol-spike check requires portfolio vol
**Issue:** `RiskManager.apply()` takes `portfolio_vol_5d` and `portfolio_vol_60d` as inputs. The current pipeline doesn't compute portfolio-level vol series; the proxy `returns_panel.mean(axis=1).rolling(...).std()` is an approximation that treats all assets as equally weighted.
**Mitigation:** Accept the approximation for Phase 3. Document as a known limitation. If it causes issues, refine in Phase 5 to use actual weighted portfolio vol.

### Risk 5 — Uncommitted `combiner.py` dependency
**Issue:** The extracted pipeline imports `compute_book_ic_weights` which is currently uncommitted (314-line diff on `combiner.py`). If those changes are not committed, Phase 2 breaks.
**Mitigation:** Phase 0 explicitly commits them. Gate Phase 1 start on "Phase 0 complete".

### Risk 6 — Tier 2 runtime increases from ~5 min to ~15 min
**Issue:** Autoresearch sessions become slower. A 10-experiment session is now 150 minutes of Tier 2 time instead of 50 minutes.
**Mitigation:** Accept. Future optimization could be: vectorize the daily loop via NumPy instead of per-day Python iteration, or cache the setup phase across autoresearch experiments within a session.

### Risk 7 — Autoresearch history becomes incomparable
**Issue:** All entries in `results_detail.jsonl` were recorded with the old pipeline. Post-v5 entries cannot be directly compared to them.
**Mitigation:** Phase 4 archives the old file as `results_detail_pre_v5.jsonl` and starts a fresh one. Session prompts explicitly reference "v5 baseline" going forward.

### Risk 8 — Session 27 prompt's hard-floor numbers are even more unreachable
**Issue:** Any in-flight session 28 prompt written with pre-v5 baseline numbers will be doubly wrong.
**Mitigation:** No session 28 is currently in flight. First post-v5 session prompt starts fresh with the v5 baseline.

---

## Migration notes

### What gets archived

- `autoresearch/results_detail.jsonl` → `autoresearch/results_detail_pre_v5.jsonl` (in Phase 4)
- The old `autoresearch/_pipeline.py` → kept in git history, deletable later

### What gets reset

- DSR trial count: the session 27 document tracks "trial count 26". This count becomes meaningless under v5 (different pipeline = different trial space). Reset to 0.
- `autoresearch/notes/checkpoint.md`: update to reflect v5 baseline on next commit.

### Prompt template updates

Future autoresearch session prompts should include a standard block:
```
## v5 Pipeline Baseline (from `autoresearch/notes/v5_baselines.md`)

- IS Sharpe: <new>
- IS CAGR: <new>
- CPCV mean Sharpe: <new>
- PBO: <new>
- Tier 2 runtime: ~15 min

## Parameter sweep surface

- rebal_threshold (Track 2A)
- cusum_threshold (Track 2B — now testable)
- max_rebal_interval_days (new)
- dd_full_exit (Track 2C — now testable)
- dd_exponent (Track 2D — now testable)
- base_vol_target
```

---

## Open Decisions

All decisions below were locked during brainstorming. Included here for spec completeness.

1. **Module name**: `src/portfolio/pipeline_v4.py` — keeps the "v4" architecture identifier for the file name; "v5" is a behavioral version label tracked in commit messages and tags.
2. **Extraction scope**: full shared module, not a wrapper-only approach.
3. **RiskManager integration**: full class, daily `apply()`.
4. **CUSUM scope**: global rebalance cadence (CUSUM event OR max interval elapsed), not per-book gating.
5. **Backward compat during Phase 3**: keep weekly-mode branch behind `enable_daily_mode=False`. Only flipped to `True` in Phase 4.
6. **`RiskManager.apply()` daily-cadence fix**: add `periods_per_step: int = 7` parameter. Default preserves legacy behavior.
7. **`cli.py portfolio full-backtest`**: its current "loads holdout data" concern is a CLI-level issue unrelated to this refactor. Pipeline extraction preserves the current behavior; any holdout concern is addressed separately by the CLI caller, not the pipeline.
8. **Phase 0 prerequisite**: uncommitted `combiner.py` / `constructor.py` / `bootstrap_ci.py` / `test_constructor.py` / `book_diagnostics.py` changes are committed before Phase 1 starts. They are WIP for `compute_book_ic_weights` and per-asset IC routing, and the extracted pipeline depends on them.
