# Lower-Turnover ML: Combined Slow+Fast Pool + Turnover/Net-Sharpe Frontier — Design

**Date:** 2026-06-28
**Status:** Approved design — pending implementation plan
**Branch:** `claude/ml-pipeline-monetization-test` (continuation of the monetization investigation)

## 1. Motivation

The faithful net-of-cost matrix (`docs/research/2026-06-28-ml-monetization-matrix-results.md`)
plus follow-up diagnostics established, for the **linear / vol_scaled** cell:

- **Real gross edge:** zero-cost net Sharpe **0.76** — *above* the books' net (0.54).
- **Cost is the killer:** cost drag **−1.42** (vs books −0.52) → net **−0.66**; ~2.7× the books' turnover cost.
- The cost-aware cvx sizer recovers only ~+0.2; leverage can't help (Sharpe is leverage-invariant
  and cost scales with notional). The binding constraint is **turnover**, not the optimizer.

Root cause: the daily harness modeled on the **82-feature daily registry only** (fast/intraday +
short-horizon). Those features change daily → predictions churn → high turnover. The **292-feature
weekly registry** (slow/multi-horizon: TSMOM 7–126d, MVRV/NUPL cycles, funding carry, macro,
breadth) was **not in the model at all**. Verified: 292 slow + 82 fast, **zero name overlap →
374 combined**, all causal daily panels on the same `RecipeSpec` framework.

**Thesis:** give the model both slow and fast features. Slow features make predictions *persist* →
lower turnover *and* possibly higher gross. Then layer cheap turnover levers and map the
turnover/net-Sharpe frontier to see if ML net can clear the books' net.

## 2. Confirmed decisions

| # | Decision | Choice |
|---|----------|--------|
| D1 | **Sequencing** | **(a) first**, then (b). Phase A = combined pool + slow/fast/combined ablation (the "first fix"). Phase B = one-lever-at-a-time sweeps (smoothing, horizon) on the combined baseline. |
| D2 | Feature pool | `build_combined_feature_library` = union of the 292 slow + 82 fast = **374** causal daily features. Combined is the **default**; slow-only / fast-only are ablation arms. |
| D3 | Signal cell | **linear / vol_scaled** (the only cell with gross edge). GBT gets **one** run on the combined pool (it had no gross edge on fast-only; slow features may revive it), but linear is primary. |
| D4 | Turnover levers (Phase B) | EWMA forecast smoothing (span ∈ {1,3,5,10,21}); longer-horizon target (h ∈ {1,3,5,7}). Both harness-only. |
| D5 | Sweep shape | **One-lever-at-a-time** from the combined/h=1/no-smooth baseline (not a full grid), plus one "best-of" config. Keeps compute bounded. |
| D6 | Metric | Per config: **net Sharpe (+ bootstrap CI), realized turnover, zero-cost ceiling**, via `evaluate_via_pipeline` (default Carver sizer, default gating). |
| D7 | Reference lines | **books net = 0.54**, **books zero-cost = 1.06**. Win condition = ML *net* clears books *net*. |

## 3. Phase A — combined pool + ablation (the first fix)

### 3.1 `build_combined_feature_library` (modify `src/signals/ml/feature_pool/library.py`)
```
def build_combined_feature_library(fs) -> dict[str, pd.DataFrame]:
    return {**build_feature_library(fs), **build_daily_feature_library(fs)}  # 292 + 82 = 374
```
Zero name overlap (verified), so the union is lossless.

### 3.2 Feature-subset selection (frontier runner)
Three arms, same model (linear/vol_scaled, h=1, no smoothing):
- **combined** (374) — the default / first-fix result.
- **slow-only** (292) — `build_feature_library` only.
- **fast-only** (82) — `build_daily_feature_library` only (reproduces the prior −0.66 baseline).

Report each arm's net Sharpe + turnover + zero-cost ceiling. **Headline question for Phase A:**
does the combined pool lower turnover and/or lift net vs fast-only, and which arm carries the edge?

## 4. Phase B — turnover-lever sweeps (on the combined baseline)

### 4.1 Forecast smoothing (modify `src/signals/ml/daily_harness/pipeline_eval.py`)
Add `smooth_span: int = 1` to `evaluate_via_pipeline`; when > 1, EWMA-smooth the OOS prediction
panel (`pred.ewm(span=smooth_span).mean()`, causal/past-only, pandas-3 no-`axis` form) **before**
`predictions_to_forecast`. Sweep span ∈ {1,3,5,10,21} at combined/h=1.

### 4.2 Longer-horizon target (frontier runner uses existing `h` plumbing)
`build_pooled_dataset(..., h=H, target="vol_scaled", vol_panel=...)` with H ∈ {1,3,5,7}. **CV
embargo scales to ≥ H** (`oos_predictions(..., embargo_days=max(2, H))`) to guard the overlapping
forward-return windows. Sweep at combined/no-smooth.

### 4.3 Best-of
One config combining the winning smoothing span + winning horizon on the combined pool.

## 5. Measurement / deliverable (new `scripts/run_turnover_frontier.py`)

For each config call `evaluate_via_pipeline` → collect `(net_sharpe, net_ci, mean_turnover,
zero_cost_sharpe, cagr, max_dd)`. Emit a markdown frontier table grouped by phase, with the books
net (0.54) and books zero-cost (1.06) reference rows, to
`docs/research/2026-06-28-turnover-frontier-results.md`. The decisive read: **does any config's net
Sharpe clear 0.54, and at what turnover / how much of the 0.76 gross survives?**

To report the zero-cost ceiling per cell, `evaluate_via_pipeline` also runs the same config with
`cost_bps_overrides={s: 0.0}` (or the runner does the two calls). Compute is bounded by D5
(one-lever sweeps ≈ 3 + 5 + 4 + 1 ≈ 13 ML configs × {cost, zero-cost} + books) — runnable as a
single (possibly backgrounded) script.

## 6. Guardrails / non-goals

- **Causality:** slow features are already causal-gated (same `ts_standardize` shift-1 convention);
  smoothing is a causal past-only EWMA; embargo ≥ h for longer horizons; purged walk-forward unchanged.
- **Overfit:** 374 features in a purged-WF, regularized (ridge) / depth-capped (GBT) model — same
  controls as the existing harness; report fold/bootstrap CIs, never point estimates.
- **Honest framing:** the realistic win condition is **ML net > books net (0.54)**; recall books
  zero-cost (1.06) > ML zero-cost (0.76), so ML does not beat the books at equal cost — temper
  expectations and say so in the results.
- **Non-goals:** no cvx turnover-aversion knob this round (deprioritized — code change for ~+0.2);
  **no leverage changes** (established: Sharpe is leverage-invariant, cost scales with notional, and
  higher leverage shrinks the idle-cash carry — it cannot close a Sharpe gap); no new features
  beyond the 292∪82 union; no live wiring; holdout untouched.

## 7. Open questions / follow-ups

- If the combined pool meaningfully lowers turnover, a full smoothing×horizon grid (vs one-lever
  sweeps) becomes worth the compute — defer to a follow-up only if Phase A is promising.
- cvx turnover-aversion knob and slow-feature-importance attribution are follow-ups if the frontier
  approaches the books line.
