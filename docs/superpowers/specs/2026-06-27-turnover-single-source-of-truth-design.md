# Turnover & Cost: Single Source of Truth — Design

**Date:** 2026-06-27
**Status:** Approved (design) — pending implementation plan
**Author:** Claude (with drew.verzino)
**Topic:** Make turnover and per-asset cost reporting consistent with the enhanced
(empirical / drift-aware) transaction-cost model, with one authoritative definition.

---

## 1. Problem

After the transaction-cost model was enhanced for realism (`EmpiricalCostModel`,
size-/time-aware bps, `drift_weights` netting), an audit (workflow `wf_2724a42a-746`,
2026-06-27, 5 adversarially-verified claims) found that **turnover is reported by three
different implementations that can return different numbers**, and that the cost the
strategy actually charges is re-derived (sometimes on a stale model) by downstream
analyses. The core defect: every turnover reporter re-derives `Σ|Δw|` from the recorded
`daily_weights` panel, but that panel does **not** contain the `prev_weights` the cost
charge actually used when `cost_drift_correction=True`.

### Consistency matrix (as found)

| Path | Turnover impl | Drift-safe? | Matches cost Δw basis? |
|---|---|---|---|
| Default / `$10MM` revalidation (`drift_correction=False`) | all reducers → `\|target − last_target\|` | n/a (flat held) | ✅ exact |
| Deck (`drift_correction=True`) — `gen_turnover.py`, `dump_results.py` | `dw.diff()` subset to rebal dates | mostly | ⚠️ **one-day drift lag** |
| `dispersion.pnl_decomposition` | `dw[dw>1e-9]`, no rebal subset | ❌ | ❌ counts drift days as rebalances |
| `trading_analytics._turnover_from_weights` | `diff().sum()` over all days | ❌ | ❌ same flaw; docstring falsely claims it "matches" gen_turnover |
| `evaluate_robustness._compute_signal_turnover` | change in raw **signal scores** | n/a | ❌ different quantity (signal churn) |
| `cost_in_sharpe._per_asset_cost` | `dw.diff() × flat DEFAULT_COST_BPS` | ❌ | ❌ re-derives on stale flat model |

Verified anchors: pipeline charge [`pipeline_v4.py:1149-1174`](../../../src/portfolio/pipeline_v4.py),
`_charge_turnover` [`:279-292`](../../../src/portfolio/pipeline_v4.py), weight recording vs drift
[`:1222-1242`](../../../src/portfolio/pipeline_v4.py); flat cost
[`costs.py:101-144`](../../../src/portfolio/costs.py), drift primitive [`:51-98`](../../../src/portfolio/costs.py);
empirical cost [`transaction_cost.py:353-373`](../../../src/data/lake/transaction_cost.py).

**Materiality:** the `$10MM` cost gate (the run that matters) is on the default
drift-off path where turnover == cost Δw exactly — so no validation verdict moves. The
defects are in deck/diagnostic reporting and in latent foot-guns. The deck annual
turnover one-day-lag error was measured at net −0.06% on the annual figure (individual
rebalance bars off by median 1.5%, max 33%).

## 2. Goal / principle

**One authoritative definition of traded turnover and of per-asset charged cost,
emitted by the pipeline at the instant of the trade, consumed identically by every
reader.** No reader recomputes either quantity. The number is correct under any
`cost_drift_correction` setting by construction, because it is taken from the exact
`(target, prev_weights)` pair the cost integrated.

## 3. Approaches considered

1. **Pipeline emits authoritative turnover + per-asset cost; all readers consume. (CHOSEN)**
   The only place with the true `(target, drifted_prev)` pair is the pipeline at the
   charge site. Emit there; readers read. Pros: truly one answer; correct under any flag;
   removes the lag and the drift-unsafety structurally; cost attribution is the real
   charge. Cons: two new `PipelineResult`/`State` fields (cache invalidation), ~6 reader
   sites touched, small refactor to expose per-asset cost.

2. **Shared `two_way_turnover(target, prev)` helper called by all sites. (REJECTED)**
   Does not solve the problem: readers only have the recorded `daily_weights` panel,
   which under drift does not contain the `prev_weights` the cost used. A helper fed from
   the panel cannot reproduce the cost basis. Single definition in *code*, still wrong
   *inputs*.

3. **Minimal in-place: patch each reader to subset to rebal dates + record drifted
   weights. (DECLINED by user)** Keeps three implementations → divergence risk persists.

## 4. Design

### 4.1 Pipeline emissions ([`src/portfolio/pipeline_v4.py`](../../../src/portfolio/pipeline_v4.py))

Add two optional fields to `PipelineResult` ([`:75-99`](../../../src/portfolio/pipeline_v4.py)):

```python
turnover_per_rebal: Optional[pd.Series] = None         # index = executed rebal dates,
                                                        # value = Σ_i |Δw_i| (gross weight change)
cost_per_rebal_by_asset: Optional[pd.DataFrame] = None  # rebal date × asset = charged cost (NAV fraction)
```

Emit in **both** modes at the existing charge sites, using the `(target_weights,
prev_weights)` already in scope:

- **Daily mode** rebal branch ([`:1149-1174`](../../../src/portfolio/pipeline_v4.py)):
  on an *executed* rebalance (not a `max_delta < rebal_threshold` skip, not a cash-hold),
  record `turnover = float(adw.sum())` and the per-asset cost breakdown, keyed by `dt`.
  Skipped/holding days contribute no row (consistent with `txn_cost = 0`). First rebalance
  (`prev_weights is None`) records `Σ|target|` (entry from cash) and the entry cost.
- **Weekly mode** charge ([`:441-474`](../../../src/portfolio/pipeline_v4.py)): same, keyed
  by the weekly rebal date, so readers are mode-agnostic.

The per-asset cost breakdown is obtained by having the charge return it:
- Flat path: a new `tiered_cost_breakdown(new_w, prev_w, cost_bps) -> pd.Series` in
  `costs.py`; `compute_tiered_cost` becomes (or stays) consistent with it. **The scalar
  `txn_cost` that drives NAV must remain bit-identical** — see §4.5.
- Empirical path: a new `EmpiricalCostModel.turnover_cost_breakdown(date, abs_delta_w)
  -> pd.Series` that returns the per-asset `|Δw_i|·bps_i/1e4` it already computes in its
  loop ([`:364-372`](../../../src/data/lake/transaction_cost.py)); `turnover_cost` becomes
  its `.sum()` (bit-exactness permitting; otherwise scalar path retained).

`adw` (the per-asset `|Δw_i|` vector) is formed **once** and feeds the cost charge, the
turnover figure, and the cost breakdown — guaranteeing all three share one Δw.

### 4.2 Readers consume (no re-derivation)

| Reader | Change |
|---|---|
| [`gen_turnover.py:83-94`](../../../scripts/presentation/gen_turnover.py) | replace `dw.diff()` + rebal subset with `traded = causal.turnover_per_rebal` |
| [`dump_results.py:207-221`](../../../scripts/presentation/dump_results.py) | same |
| [`dispersion.pnl_decomposition`](../../../src/validation/dispersion.py) (`:117-158`) | signature: replace `daily_weights` with `turnover_per_rebal`; compute `mean_turnover`, `n_rebals`, `ann_turnover` from it; drop the `dw>1e-9` heuristic. Update callers [`run_diagnostics.py:103`](../../../analysis/ic_dispersion/run_diagnostics.py), [`test_dispersion.py:69`](../../../tests/test_dispersion.py) |
| [`trading_analytics._turnover_from_weights/_turnover_by_regime`](../../../analysis/seminar/trading_analytics.py) (`:85-127`) | read `state.turnover_per_rebal`; overall = `.sum()/years`; by-regime = map each rebal date → dominant regime, group-sum (also removes the regime-boundary diff artifact) |

`gen_turnover.py`'s misleading docstring claim ([`:16-20`](../../../scripts/presentation/gen_turnover.py))
that its convention "matches trading_analytics.py" is corrected: both now read the same
emitted series, so the claim becomes true.

### 4.3 Seminar `State` cache ([`analysis/seminar/_common.py:71-117`](../../../analysis/seminar/_common.py))

Add `turnover_per_rebal` and `cost_per_rebal_by_asset` to the `State` dataclass, populate
from `res` in `load_state`, and **bump the cache version** so stale pickles rebuild
(`force=True` not required for users; version key handles it).

### 4.4 Signal-churn rename ([`autoresearch/evaluate_robustness.py`](../../../autoresearch/evaluate_robustness.py))

The Tier-2 robustness metric measures change in raw book signal scores — a different
quantity from traded turnover. Rename so it stops colliding with "turnover":
- `_compute_signal_turnover` → `_compute_signal_churn`
- `BookRobustnessResult.turnover` → `signal_churn`
- `HIGH_TURNOVER` / `HIGH_TURNOVER_THRESHOLD` → `HIGH_SIGNAL_CHURN` / `HIGH_SIGNAL_CHURN_THRESHOLD`
- flag string `HIGH_TURNOVER:` → `HIGH_SIGNAL_CHURN:`; docstring at module top updated

The metric and its >500%/yr screen are unchanged in behaviour — only the name is made
honest. Update any test/printout referencing the old names.

### 4.5 cost_in_sharpe honesty ([`analysis/seminar/cost_in_sharpe.py:86-98`](../../../analysis/seminar/cost_in_sharpe.py))

`_per_asset_cost` re-derives cost via all-days `dw.diff() × flat DEFAULT_COST_BPS`.
Replace with a read of `state.cost_per_rebal_by_asset` summed per asset / `n_years` — the
**actual charged cost, under whatever cost model the canonical run used**, rebal-isolated
by construction. (The frictionless/multiplier re-runs for gross/net Sharpe are unchanged;
they intentionally sweep flat-bps multipliers.)

### 4.6 Bit-exactness + deck re-freeze

- The charged `txn_cost` scalar and the daily-NAV path must stay **bit-identical**.
  Guarded by the golden regression test (weekly Sharpe `0.892293` at 18 assets). If
  building the per-asset breakdown perturbs float associativity vs the current
  per-asset summation loop, keep the original scalar accumulation as the authoritative
  charged value and treat the breakdown as a reconciling-to-within-eps attribution.
- The deck's frozen `is_backtest.json` `annual_turnover` (~31.76) will move to the
  corrected value (the old number double-counted one day of drift per rebalance).
  **Re-freeze once**, and document the correction in the deck data note.

## 5. Data flow (target state)

```
                 charge site (pipeline_v4, both modes)
   target_weights ─┐
   prev_weights ───┤→ adw = |target − prev|  (ONE vector)
                   ├─→ txn_cost (NAV)            [unchanged, bit-exact]
                   ├─→ turnover_per_rebal[dt] = adw.sum()
                   └─→ cost_per_rebal_by_asset[dt] = adw · bps  (per-asset)
                                  │
        ┌─────────────┬───────────┼───────────────┬─────────────────┐
   gen_turnover   dump_results  dispersion   trading_analytics   cost_in_sharpe
   (turnover)     (turnover)    (turnover)   (turnover by regime) (per-asset cost)
```

## 6. Testing (TDD)

- **Reconciliation unit test:** `cost_per_rebal_by_asset.sum().sum()` ≈ `Σ txn_cost`
  (within float eps) and `turnover_per_rebal.sum()` == Σ over rebalances of `Σ|Δw|`, under
  **both** `cost_drift_correction ∈ {False, True}`.
- **Cross-reader equivalence test:** the annualized turnover from `gen_turnover`,
  `dispersion`, and `trading_analytics` is identical when fed the same run.
- **Property test:** per-asset `cost_i == turnover_i × bps_i` (flat path).
- **Golden regression unchanged** (weekly Sharpe `0.892293`); update the affected reader
  tests (`test_dispersion.py`) and any signal-churn name references.

## 7. Backward compatibility

- New `PipelineResult` / `State` fields are optional → legacy tuple-unpacking callers
  unaffected.
- `dispersion.pnl_decomposition` signature changes (turnover arg) → its two callers and
  one test updated in the same change.
- Seminar cache version bumped → transparent rebuild.

## 8. Out of scope (deliberately untouched)

- **bps convention difference** (flat path charges round-trip bps on `|Δw|`; empirical
  path charges one-way fee+spread+impact). This is a *cost-model* question, not a
  turnover-consistency question; flagged for a separate review.
- **Macro sleeves** (`sleeves.py`, `carry_sleeve.py`) — self-consistent, separate books
  rebuilt weekly; not fed through `pipeline_v4`.
- **Legacy CLI v3 backtest loops** (`cli.py:554-565`, `:704-741`) — flat, drift-blind by
  design; empirical path never reaches them.
- **Paper-trading / dashboard per-asset `trade` deltas** — display-only stale-snapshot
  Δw, no cost attached; not a turnover aggregate.

## 9. Files touched (checklist)

- `src/portfolio/pipeline_v4.py` — `PipelineResult` fields; emit in daily + weekly charge sites
- `src/portfolio/costs.py` — `tiered_cost_breakdown` (per-asset), keep `compute_tiered_cost` bit-exact
- `src/data/lake/transaction_cost.py` — `EmpiricalCostModel.turnover_cost_breakdown`
- `scripts/presentation/gen_turnover.py` — consume `turnover_per_rebal`; fix docstring
- `scripts/presentation/dump_results.py` — consume `turnover_per_rebal`
- `src/validation/dispersion.py` — `pnl_decomposition` takes `turnover_per_rebal`
- `analysis/ic_dispersion/run_diagnostics.py` — pass `res.turnover_per_rebal`
- `analysis/seminar/trading_analytics.py` — consume `state.turnover_per_rebal`
- `analysis/seminar/_common.py` — `State` fields + cache version bump
- `analysis/seminar/cost_in_sharpe.py` — `_per_asset_cost` reads `state.cost_per_rebal_by_asset`
- `autoresearch/evaluate_robustness.py` — signal-churn rename
- `tests/` — reconciliation + cross-reader equivalence + property tests; update `test_dispersion.py`, signal-churn name refs
- deck data — re-freeze `is_backtest.json` `annual_turnover`; note the correction
```
