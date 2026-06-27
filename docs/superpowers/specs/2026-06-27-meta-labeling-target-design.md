# Per-Book Meta-Labeling (Triple-Barrier Target) — Design Spec

**Date:** 2026-06-27 · **Branch context:** `feat/per-book-ml-phase2` · **Status:** Approved design, pending implementation plan
**Author:** Drew Verzino + Claude (brainstorming session)
**Builds on:** `docs/superpowers/specs/2026-06-26-causal-per-book-ml-design.md` (Phase-1 harness),
`docs/superpowers/specs/2026-06-27-phase2-feature-partition-design.md` (Phase-2 features),
and the 2026-06-27 Phase-2 measurement (`docs/presentation/2026-06-27-phase2-summary.md`).

---

## 1. Motivation

Phase 1 (linear ML on existing columns) and Phase 2 (causal feature partition of the new-data
pool) both returned **fair net-of-cost nulls**, confirmed across 2022–2026 OOS folds. Window
(expanding) and model class (linear-first) were already pinned by the prior specs; the **target
was pinned by assertion** (cross-sectionally demeaned forward return, book-specific horizon,
winsorized) and never validated. The target is therefore the most under-examined design axis, and
a mis-specified target can *mask* real feature content — so this is a lever that could change the
conclusion rather than refine a null.

**The binding constraint is cost/turnover, not direction.** The cost-realism re-validation moved
IS Sharpe 0.85 → 0.53 → 0.38 (data swap, then empirical $10MM cost); the Phase-2 nulls were
cost-dominated. **Meta-labeling's entire value proposition is improving precision** — filtering
low-conviction trades, which directly reduces turnover and cost. It attacks our actual failure
mode, unlike "predict returns better." It is also data-efficient (filtering a known signal needs
less data than learning direction from scratch — material at n ≈ 156 effective weekly obs).

**Honest ceiling caveat.** Meta-labeling cannot manufacture direction the primary signal lacks;
its ceiling is bounded by the book's raw directional hit-rate. This is a precision/cost play.
Success = net-of-cost Sharpe up **via** turnover down. A null is a valid, publishable result.

---

## 2. Locked decisions (from the 2026-06-27 brainstorm)

1. **Primary model = the hand-built book signal** (`book.compute()` → `[-1,1]`). Canonical
   meta-labeling; keeps the encoded domain priors; isolates the change to "add a confidence gate."
2. **Output = continuous conviction-scaling:** gated score `= s_b × P_act`, `P_act ∈ [0,1]`,
   clipped `[-1,1]`. No threshold parameter (trial discipline); this is López de Prado's intended
   bet-sizing use; composes with the existing `conviction.py` layer.
3. **Scope = build+validate on CT first, then apply the *frozen* pipeline to TF and FC.** CT has
   the cleanest idiosyncratic edge and was the Phase-1 first integration target. Build order, not
   scope reduction — all three get measured.

### Non-goals
- **No GBT / nonlinear** (same Phase-3 gate as Spec #1 — admitted only after a book clears a floor
  linearly). Secondary model is linear (logistic).
- **No changes** to `SCALAR_MATRIX`, `combiner.py`, `constructor.py`, `conviction.py`, `risk.py`,
  or `pipeline_v4.py`. The gated score plugs into the existing socket.
- **No parameter tuning** of the barrier multiple `k`, horizons, or any threshold. Values are fixed
  from existing strategy constants / first principles. Minimize trial count (Rule 6/9), especially
  now that the 2025 holdout is spent.

---

## 3. Architecture (three layers)

```
book.compute(fs)  ->  s_b(date, asset) in [-1,1]              # PRIMARY (unchanged): direction
feature panels    ->  MetaLabelPipeline.predict -> P_act      # SECONDARY (new): confidence
gated score = (s_b * P_act).clip(-1, 1)                       # OUTPUT -> unchanged combiner/conviction/constructor
```

The gated score is what the nested-WF harness injects via `book_scores_override` (exactly like
Phase 2), so the combiner/constructor/cost path is identical to every prior measurement.

---

## 4. Triple-barrier label (`triple_barrier_labels`)

For each (date, asset) with a non-flat book position (`s_b ≠ 0`):
- **side** = `sign(s_b(date, asset))`.
- Walk the asset's **direction-signed** forward return path over `[date, date + h]`:
  - **Time barrier** `h` = the book's horizon (TF 5 / CT 21 / FC 7 days). Chosen so the harness's
    existing `purge = horizon + embargo` already covers the label's path-dependence (§6).
  - **Profit-take** `+k·σ_p·√h` and **stop-loss** `−k·σ_p·√h`, with **k = 1 (fixed)** and `σ_p` =
    causal Parkinson daily vol (`FeatureStore.parkinson_vol`, rolling, lagged). Symmetric ±1
    horizon-σ move; not tuned.
  - **Label = 1** if PT is touched before SL; **0** if SL first; on time-out (neither touched by
    `date + h`), `1 if signed cumulative return > 0 else 0`.
- Cells with `s_b == 0`, or insufficient forward data (within `h` of the series end), produce **no
  label** (excluded from training; never imputed).

**Documented option (not the default):** a *cost-aware* label = 1 only if the signed move clears
the asset's round-trip cost hurdle. Default keeps the label clean and lets net-of-cost Sharpe be
the arbiter; the cost-aware variant is a one-line follow-on if v1 is promising.

---

## 5. Secondary model (`MetaLabelPipeline`)

- **Estimator:** linear **logistic regression** (L2 or elastic-net penalty, deterministic solver),
  predicting `P_act` as a calibrated-enough probability for scaling. Linear-first; **no GBT**.
- **Features (CT build):** the book's own `compute_panels(fs)` — the most isolated test of "can a
  classifier on the book's own features tell when to trust the book." Using the broader allocated
  Phase-2 partition is a documented follow-on, not v1.
- **Causal machinery (reused from Phase-1/2):** per-fold refit on train rows only; the
  available-since coverage gate (`select_covered_columns`) drops sparse feature columns; zero-impute
  centered features; `StandardScaler` fit on train only. (No winsorization — the target is binary.)
- **Class balance:** report the train base rate; use `class_weight="balanced"` if base rate is far
  from 0.5 (fixed rule, not tuned).
- **Output contract:** `predict(panels) -> (dates × assets)` DataFrame of `P_act ∈ [0,1]`; the
  caller forms `s_b × P_act`. Interface mirrors `MLBookPipeline` so the harness seam is reused.

---

## 6. Causality & leakage (the one new risk)

Triple-barrier labels are **path-dependent** over `[t, t+h]` — the single new leakage surface.
- **Time barrier = book horizon** by construction, so the harness's existing `purge = horizon` +
  `embargo = 2 weeks` already excludes any train label whose barrier window reaches into the test
  fold. No new purge logic is required, but this is **enforced by an explicit leakage test**: assert
  that for every training (date, asset) used, `date + h ≤ last_train_date` (the label is fully
  realized within the train window).
- Features remain causal (existing guarantee). `σ_p` uses causal Parkinson vol (lagged). The label
  uses only the asset's own forward prices (legitimate for a target; the only risk is train/test
  overlap, handled above).

---

## 7. Evaluation & kill criterion

Reuse the nested-WF harness; inject `s_b × P_act` via `book_scores_override`. Per fold, report
**gated vs ungated** (ungated = the plain hand-built book, which is the honest baseline here):
- **Net-of-cost OOS Sharpe** (empirical $10MM model) — the gate.
- **Turnover** of gated vs ungated — the *mechanism*; gating must materially reduce it.
- **Meta-label OOS AUC / precision** — diagnostic on the classifier itself.
- **vs BTC B&H** — reported, not gated.

**Kill criterion (per book):** gated net-of-cost OOS Sharpe > ungated in **≥ 3/4 folds AND**
turnover materially lower. If gated ≈ ungated, meta-labeling adds nothing → **ship the ungated
book**, log the null. Apply the Rule-3 humility checklist to any positive result before believing
it (a fold AUC/Sharpe jump on n≈156 with the holdout spent is a red flag — re-verify the purge).

**Folds:** 2022 / 2023 / 2024 are the **gate**. 2025 (spent holdout) and partial-2026 (live paper
period) are reported as **already-burned context only**, never as the decision gate.

---

## 8. File structure (for the implementation plan)

| Area | File | Change |
|---|---|---|
| New: meta-label core | `src/signals/ml/meta_label.py` | `triple_barrier_labels(returns/close, side, h, k, sigma)`; `MetaLabelPipeline` (fit/predict→P_act), causal, reuses coverage + StandardScaler |
| New: run script | `scripts/run_book_meta_label.py` | CT first; gated-vs-ungated net-of-cost Sharpe + turnover + AUC per fold; then TF/FC on the frozen pipeline |
| Tests | `tests/test_signals/test_meta_label.py` | barrier correctness (PT/SL/time-out cases), label path-causality/purge, classifier interface + determinism, gated-score range |
| Harness | `src/validation/nested_wf.py` | **Reused** — gated scores injected via `book_scores_override` (a thin meta-mode in the run script, or a small `score_source` analogue if cleaner; default path unchanged) |
| Combiner / constructor / conviction / pipeline | — | **Untouched** |

---

## 9. Open items (resolve in planning, non-blocking)
- Whether to inject gated scores purely from the run script (compute `s_b × P_act` and pass via
  `book_scores_override`) or add a minimal `score_source` seam to the harness analogous to
  `panel_source`. Prefer the run-script approach if it avoids touching the harness.
- Logistic penalty (L2 vs elastic-net) and whether to expose it to the inner-CV selection or fix it
  (default: fix L2 to avoid adding trials).
- Exact turnover metric to compare (reuse `turnover_per_rebal` emitted by `pipeline_v4`).
