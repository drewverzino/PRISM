# PRISM Volatility-Forecasting & Regime-Classification Upgrade — Design

**Date:** 2026-06-27
**Status:** Approved design (pre-implementation)
**Author:** Drew Verzino + Claude (brainstorming session)
**Supersedes/relates:** [`2026-06-26-intraday-flatfile-data-remediation-design.md`](2026-06-26-intraday-flatfile-data-remediation-design.md) §6/§8/§10 (RV estimator + flag-gated swap), [`STRATEGY_STATE.md`](../../STRATEGY_STATE.md) §3/§6 (re-validation gate), memory `validation-no-dsr-pbo`, `prism-revalidation-gate-pending`.

---

## 0. One-paragraph summary

The new intraday 5-minute data lake makes it possible to measure volatility and classify
regimes far more accurately than the daily Parkinson-range estimator the strategy uses today.
This design tests, **one pre-registered variant at a time**, whether (a) a 5-minute realized-vol
estimator and a HAR-RV forecast improve risk-targeting, and (b) RV-based and microstructure HMM
emissions reduce regime mislabeling — **and whether either lifts net-of-cost out-of-sample
Sharpe through the true backtest simulation.** The bar is net-of-cost WFCV OOS, not a diagnostic
and not in-sample. A null result is an acceptable, honestly-reported outcome: the strategy is
near-null net-of-cost today (Cell C below), and better measurement cannot manufacture alpha that
realistic costs erased — it can only sharpen risk control and, at the margin, book routing.

---

## 1. Context (grounded; verified this session)

### 1.1 Where the strategy stands (the honest baseline)

Per [`STRATEGY_STATE.md`](../../STRATEGY_STATE.md) §3, on the rebuilt data with the empirical
$10MM cost model wired in (**Cell C** = new data, `cost_model="empirical"`, $10MM, 10% ADV cap):

| Metric | Cell C value |
|---|---|
| IS Sharpe | 0.377 |
| CAGR | 6.0% |
| Max DD | −30.1% |
| **WFCV OOS (trust anchor)** | **3/3 folds positive, mean fold Sharpe 0.27** |
| Per-fold (2022/23/24) | 0.14 / 0.30 / 0.38 |
| Bootstrap 95% lower | −0.46 (CI includes zero) |
| Regime cells positive | 2/4 |
| BTC buy-and-hold Sharpe | 0.77 (same window) |

This is a **disciplined near-null result**: consistently-positive-but-weak OOS, below BTC B&H,
bootstrap CI spanning zero. **Cell C is the incumbent every variant in this design must beat.**

### 1.2 Current volatility implementation (what's actually running)

- **Everything is trailing-realized Parkinson range vol.** `σ²_p = (1/(4·ln2))·(ln(H/L))²`,
  annualized `sqrt(mean(σ²_p, window)·252)`, default window 21d
  ([`features.py:551-577`](../../../src/data/features.py:551)). It is **not a forecast** — the sizing
  denominator uses backward-looking 21d realized vol as the expected-vol proxy.
- **No conditional/forecast vol model is active.** A GARCH(1,1) exists but is a weight-0.0 stub
  ([`tf.py:64`](../../../src/signals/books/tf.py:64)); no HAR-RV anywhere.
- **The 5-minute realized-variance estimator is built but dormant.** `rv_5m` (Andersen-Bollerslev
  RV = Σ of squared 5m log returns, annualized `sqrt(mean(daily_RV,21)·365)`) is populated for all
  18 assets, 2017→2026, 43,682 rows ([`refine.py:66-102`](../../../src/data/lake/refine.py:66)), in the
  `realized_vol` table ([`schema.py:247-254`](../../../src/data/schema.py:247)). **There is no
  `FeatureStore.realized_vol()` accessor and no `vol_estimator` flag** — the only consumer is the
  empirical cost model.
- **Two correctness landmines:** the RV table annualizes on **365** while Parkinson uses **252**
  (a ~20% level jump that would silently de-lever the book if swapped naively); and a silent
  **50%-vol fallback** fires for missing data ([`pipeline_v4.py:1118`](../../../src/portfolio/pipeline_v4.py:1118)).

### 1.3 Current regime implementation (what's actually running)

- The HMM is a **3-state diagonal Gaussian on 5 cross-sectional features** (not the spec's
  `[daily return, 30d vol, 20d autocorr]`): `apmem_innovation` (= `log(Parkinson₂₁ /
  EWM(Parkinson₂₁,21))`), `autocorr_lag5`, `xs_dispersion`, `funding_level`, `signed_breadth`
  ([`hmm.py:84-179`](../../../src/regime/hmm.py:84)). Redesigned in Session 22 because the old daily-vol
  features mislabeled **80.6% of history as Choppy**. **The vol feature is still daily Parkinson.**
- Refit monthly (21d) on a 504d rolling window, 20 restarts, thinning every 5th obs, mean-based
  hierarchical state labeling. **Causal** — no lookahead found.
- Rule-based gate (ADX>28, 30/90 vol-ratio>1.3, breadth>0.55) anchors; the HMM softens it when they
  agree (`blend_v4`, α=0.5), pure rule on disagreement. BOCPD (Adams-MacKay on BTC daily returns)
  nudges φ toward Stress at π>0.80. The `SCALAR_MATRIX` (φ = M @ posterior) is **LOCKED**.
- All the new intraday/microstructure series (5m RV, `order_flow`/CVD, `perp_basis`, `book_depth`
  from 2023-06, `stablecoin_supply`) are **greenfield for regime** — nothing consumes them.

### 1.4 The true simulation environment (the validation surface)

**Confirmed this session, correcting a stale reference:** `analysis/full_simulation/run_simulation.py`
**does not exist** (deleted; the "$1K→$2,288" figure was a $20K-NAV path cosmetically rescaled to
$1K and is invalid). The CLAUDE.md command lines for it and for `src.paper_trading.{rebalance_engine,
position_tracker,mcp_server}` are **stale/phantom**.

The canonical day-by-day NAV simulation is **`run_v4_pipeline` daily-mode**
([`_run_daily_mode`](../../../src/portfolio/pipeline_v4.py:734)), driven by the seminar BASE config
**`combined_e2_bv26`** ([`analysis/seminar/_common.py`](../../../analysis/seminar/_common.py)). It enforces:
empirical size-aware costs, **funding carry on drifted weights**, the $50 granularity filter, CUSUM
rebalance gating, weight-drift P&L, point-in-time universe, leverage caps, and genuine multiplicative
NAV-path compounding.

**The WFCV gate runs through exactly this surface** —
[`walk_forward.py:230`](../../../src/validation/walk_forward.py:230) calls
`run_v4_pipeline(fs, symbols, **base_kwargs)`; with `cost_model="empirical"` it captures funding carry,
NAV-path compounding, modeled slippage/impact, and ADV caps. **What it does not model** — integer
contract fills, margin halts, TWAP fill-price slippage — lives only in `src/execution/` and is
**immaterial at the $10MM institutional framing** (continuous weights are a fine approximation at that
scale). This gap is acknowledged, not hidden.

---

## 2. Objective, non-goals, success criteria

### 2.1 Objective

> **Net-of-cost out-of-sample Sharpe is the bar.** Test whether more accurate volatility
> measurement/forecasting and regime classification, built on the new intraday data, improve the
> WFCV OOS fold distribution of the true backtest sim vs the Cell-C incumbent.

### 2.2 Non-goals (explicitly out of scope)

- **Live paper trading.** `runner.py::_real_pipeline` is a separate, drifted reimplementation
  (static-IC lookahead, 15% vol target, no costs). It is **not touched** by this work and its NAV is
  not comparable to the backtest. (User: "I only care about true backtest sim realism.")
- **Template weights / `SCALAR_MATRIX`** — LOCKED (CLAUDE.md Rule 6). A better-labeled regime changes
  *which* book is authoritative, never the φ values.
- **Re-tuning the vol target** (`base_vol_target=0.26`) — held fixed so the RV swap is leverage-neutral.
- **Changing the trade clock** — weekly/CUSUM cadence unchanged; intraday data improves vol/regime
  *inputs* only, never the trade horizon.
- **DSR / PBO** — retired (memory `validation-no-dsr-pbo`); not computed, not gated.
- **Hindsight-oracle ceiling analysis** — user opted to skip it.
- **Integer-fill / margin / TWAP execution realism** — lives in `src/execution/`, immaterial at $10MM,
  out of scope.

### 2.3 Per-phase success / kill criteria

A variant **ships** only if, run through the true sim (§4):
1. **WFCV OOS improves** vs Cell C — fold distribution shifts up (mean fold Sharpe and/or per-fold
   improvement), still **≥3/4 folds positive**; AND
2. **No degradation** of the bootstrap 95% lower bound or regime-coverage beyond noise; AND
3. (regime variants) the orthogonality gate `|IC corr| < 0.70` and HMM occupancy sanity pass; AND
4. BTC B&H is **reported, not gated**.

A variant is **killed** (revert to incumbent) if WFCV OOS does not improve or any guard degrades. A
phase that produces only nulls is reported as a null — that is a valid scientific outcome here, not a
failure of the work.

---

## 3. Design decisions (locked for this work)

| # | Decision | Choice | Rationale |
|---|---|---|---|
| 1 | RV annualization | Accessor rescales RV to Parkinson's **252** convention (×√(252/365)) | Leverage-neutral swap → WFCV delta reflects estimator quality, not a 20% leverage shift |
| 2 | Hyperparameter tuning | **None** — HAR windows (1/5/22), EWMA spans, refit cadence fixed from literature | Trial economy (Rule 9); keeps outer-fold WFCV un-overfit, so no inner CV loop is needed |
| 3 | HAR form | **Pooled-panel log-HAR** | Fewer effective parameters than per-asset → less overfit; canonical Corsi spec |
| 4 | Phase-1 vol scope | Swap the **sizing denominator only** (leave conviction / HMM / rule-based / book signals on Parkinson) | Controlled experiment — attributes the effect to sizing alone; keeps Phase 1 (vol) and Phase 2 (regime) cleanly separable |
| 5 | WFCV folds | Default 3 (2022/23/24) for Cell-C comparability; **also report a 4th (2025) fold** for coverage | Comparable + more OOS |
| 6 | Estimator plumbing | New `FeatureStore.realized_vol()` / `har_rv()` methods + per-consumer opt-in, **not** a global swap of `parkinson_vol` | A global swap would silently change the HMM emission and conflate Phases 1 and 2 |

---

## 4. Validation protocol (the load-bearing part)

**One harness, one config, one incumbent.** Every variant is a new "cell" in an extension of
[`run_cost_revalidation.py`](../../../scripts/run_cost_revalidation.py), run through `run_v4_pipeline`
**daily-mode** with the **exact `combined_e2_bv26` BASE kwargs** + `{cost_model:"empirical",
cost_nav:10_000_000, participation_cap:0.10}` and the variant's flag.

- **Implementation requirement:** the battery cell must inherit the full `combined_e2_bv26` BASE
  (not bare `run_v4_pipeline` defaults). Verify the pipeline defaults equal the seminar BASE, or pass
  the BASE dict explicitly. No legacy weekly mode, no vectorized shortcut.
- **Battery per cell:** IS metrics, **WFCV OOS (the gate)**, bootstrap CI, regime-stability, CPCV
  (descriptor only), BTC B&H. Reported with full context per Rule 4 — fold distribution + CI, never a
  bare IS Sharpe.
- **Baseline DBs:** new data `data/prism.db`; frozen `data/prism.db.pre_lake_baseline` for before/after
  deltas where relevant.
- **Trial economy:** exactly the pre-registered variants below — 2 in Phase 1, 2 in Phase 2. No sweeps.
  Each gated once. New variants require an amendment to this spec, not an ad-hoc run.

---

## 5. Phase 0 — plumbing (no behavior change; golden bit-exact)

**Goal:** make RV and HAR-RV available behind a flag that is a strict no-op by default.

1. **`FeatureStore.realized_vol(symbol, window=21)`** + **`realized_vol_panel(window)`** — read the
   `realized_vol` table; **rescale to 252** (return `rv_5m · √(252/365)`); Parkinson fallback when RV
   is missing for a symbol/date.
2. **HAR-RV forecaster** (`FeatureStore.har_rv(symbol, ...)` or a small `src/portfolio/vol_forecast.py`
   module) — see §6.2 for the spec.
3. **Replace the silent 0.5-vol fallback** ([`pipeline_v4.py:1118,1259`](../../../src/portfolio/pipeline_v4.py:1118),
   [`risk.py:274`](../../../src/portfolio/risk.py:274)) with **log-and-skip** (do not size an asset off a
   guessed 50% vol).
4. **`vol_estimator: "parkinson" | "realized" | "har"`** kwarg on `run_v4_pipeline`, default
   `"parkinson"`, threaded **only** to the daily-mode sizing vol fetch
   ([`pipeline_v4.py:968`](../../../src/portfolio/pipeline_v4.py:968) and its consumers `:1115`, plus the
   `RiskManager` `realized_vol` at `:1256` so stop-loss thresholds stay matched to sizing vol). Default
   path is **bit-exact** with today — enforced by the existing golden regression test.
5. **Doc hygiene:** fix the stale CLAUDE.md commands (`analysis/full_simulation/run_simulation.py`,
   `src.paper_trading.{rebalance_engine,position_tracker,mcp_server}`) to point at the real entry point
   (`run_v4_pipeline` / seminar harness), so "the simulation" is never ambiguous again.

**Acceptance:** all existing tests green; golden regression bit-exact with `vol_estimator="parkinson"`;
new unit tests for `realized_vol()` (252-rescale, fallback) and `har_rv()` (causality, shape).

---

## 6. Phase 1 — volatility (sizing denominator only)

Two pre-registered variants, each gated once vs Cell C.

### 6.1 Variant 1a — realized-vol estimate (`vol_estimator="realized"`)

Replace the sizing denominator with **trailing 21d 5-minute realized vol** (252-annualized). RV from 5m
returns is materially more efficient than the Parkinson range estimator, so the leverage signal should be
less noisy. Sizing-only; everything else stays Parkinson. **Hypothesis:** less leverage noise →
tighter realized-vol-to-target tracking → marginally better risk-adjusted OOS returns.

### 6.2 Variant 1b — HAR-RV forecast (`vol_estimator="har"`)

The actual *forecast* model. Let `RV_t` = daily realized variance (Σ of squared 5m log returns on day
`t`). **Corsi (2009) HAR on log-variance**, pooled across assets:

```
log RV̄_{t→t+h}  =  β₀ + β_d·log RV_d(t) + β_w·log RV_w(t) + β_m·log RV_m(t) + ε
```

where `RV_d(t)=RV_t`, `RV_w(t)=mean(RV_{t-4..t})`, `RV_m(t)=mean(RV_{t-21..t})`, and the target
`RV̄_{t→t+h}` is the mean daily RV over the next rebalance horizon `h≈7` days. Fit by **pooled OLS on an
expanding window, refit monthly (21d, matching the HMM cadence), strictly causal.** Ex-ante annualized
vol used for sizing:

```
σ̂_{i,t}  =  √( 252 · exp( ŷ_{i,t} + ½·σ̂²_ε ) )     (Jensen / log-normal back-transform)
```

**Hypothesis:** forecasting next-week vol (instead of using stale trailing 21d realized vol) gives a more
accurate ex-ante risk denominator → better vol targeting and OOS Sharpe. **Diagnostic (not the gate):**
realized portfolio vol vs the 15%/26% target, and OOS RV-forecast error vs the trailing-RV benchmark.

**Reference:** Corsi, F. (2009), "A Simple Approximate Long-Memory Model of Realized Volatility," *J.
Financial Econometrics* 7(2).

### 6.3 Edit set (Phase 1, faithful to the true sim)

`src/data/features.py` (new methods) · `src/portfolio/pipeline_v4.py:968`/`:1115`/`:1256` (daily sizing +
risk vol behind the flag) · new tests. **Not touched:** `conviction.py`, `hmm.py`, `rule_based.py`,
book signals (they stay Parkinson in Phase 1 by decision #4); `paper_trading/` (out of scope).

---

## 7. Phase 2 — regime (HMM emissions; SCALAR_MATRIX locked)

Two pre-registered variants, each gated once vs Cell C (and vs the winning Phase-1 config if one shipped).

### 7.1 Variant 2a — RV-based vol emission

Swap the HMM's Parkinson-based `apmem_innovation` for an **RV-based innovation**:

```
rv_innovation(t)  =  log( RV₂₁(t) / EWM(RV₂₁, span=21)(t) )      cross-asset mean
```

(structurally identical to the existing feature, but on the sharper 5m RV). Same 5-feature vector, same
3 states, same locked matrix. **Hypothesis:** a sharper vol-surprise feature reduces the Session-22
Choppy mislabeling and improves book routing → OOS Sharpe. **Diagnostics:** regime occupancy mix
(Trending/Choppy/Stress fractions), label-transition stability, vs the Parkinson-emission baseline.

### 7.2 Variant 2b — microstructure emission(s)

Add **1–2 orthogonal** cross-sectional emissions from the new data, subject to the orthogonality gate:

- **Order-flow imbalance** from `order_flow` (full history 2017+): e.g. cross-asset mean of
  `2·taker_buy_ratio − 1`, or a normalized CVD slope (`net_taker_base`).
- **Perp-basis stress** from `perp_basis` (2020+): cross-asset basis level and/or its rolling z-score —
  a leverage-unwind / funding-stress signal.

**Excluded:** `book_depth` (only 2023-06+ — too short for a full-history 504d HMM refit). Each candidate
must pass **`|rolling-63d IC corr| < 0.70`** vs every existing emission (orthogonality gate) and the HMM
**occupancy sanity** (each state ≥5% of the thinned training sequence). **Hypothesis:** an orthogonal
microstructure dimension the price-only features miss sharpens regime identification → OOS Sharpe.

### 7.3 Edit set (Phase 2, faithful to the true sim)

`src/regime/hmm.py::build_hmm_features` (shared by the pipeline — automatically flows into backtest/WFCV)
· re-run the leakage audit `tests/test_validation/test_leakage_audit.py` (new features must be causal,
expanding-window, no lookahead — Rule 5) · new tests. **Not touched:** `SCALAR_MATRIX`/templates (locked);
`paper_trading/` (out of scope; note its HMM uses 5 restarts vs 20 — irrelevant since paper trading is
excluded).

---

## 8. Risks, leakage surface, and mitigations

- **Lookahead in new features (Rule 5).** Every new vol/regime series must be strictly causal. HAR-RV
  coefficients refit on an expanding window; RV/microstructure emissions use trailing windows. Mitigation:
  the existing leakage audit (perturbation test — appending future data must change past values by exactly
  0.0) is re-run for Phase 2; an analogous causality unit test is added for `har_rv()`.
- **Annualization confound.** Handled by decision #1 (RV rescaled to 252). Without it, the swap would
  de-lever ~20% and the WFCV delta would be uninterpretable.
- **Trial economy / OOS overfitting.** Fixed hyperparameters + exactly 4 pre-registered variants; no
  sweeps; each gated once. New variants require a spec amendment.
- **Coverage degradation.** On-chain is 11–12/18 assets and microstructure series have varied floors;
  any feature must NaN-degrade gracefully (never substitute 0.0) and the granularity/curation machinery
  must handle missing data — verified the silent 0.5-vol fallback is removed in Phase 0.
- **Config faithfulness.** The single biggest faithfulness risk is validating against bare pipeline
  defaults instead of the `combined_e2_bv26` BASE. Mitigation: §4 implementation requirement — pass the
  BASE explicitly or assert defaults equal it.

---

## 9. Deliverables & sequencing

1. **Phase 0** (plumbing) → merge behind default-off flag, golden bit-exact.
2. **Phase 1** (1a, then 1b) → each its own implement→gate cycle; report WFCV battery vs Cell C.
3. **Phase 2** (2a, then 2b) → each its own implement→gate cycle; report vs Cell C (and the Phase-1 winner).
4. **Final report:** consolidated before/after table (Cell C vs each shipped variant), WFCV fold
   distributions, bootstrap CIs, regime diagnostics, BTC B&H, and an honest verdict — including nulls.

Each phase gets its own implementation plan (writing-plans) at the time it is built; this spec governs all four.

---

## 10. Open questions (to resolve at implementation, not blocking)

1. Confirm `run_v4_pipeline` defaults equal `combined_e2_bv26`; if not, thread the BASE dict through the
   battery cells explicitly.
2. HAR-RV home: a `FeatureStore.har_rv()` method vs a standalone `src/portfolio/vol_forecast.py`. Decide
   by where the causal refit-cadence machinery fits most cleanly.
3. HAR target horizon `h`: next-7-day mean daily RV vs next-rebalance-interval RV. Default to 7d; revisit
   only if the CUSUM cadence makes a fixed 7d clearly mismatched (diagnostic, not a tuning knob).
4. Phase-2 microstructure aggregation: confirm the cross-asset reduction (mean vs dispersion) that best
   matches the existing panel-feature structure, gated by orthogonality.
