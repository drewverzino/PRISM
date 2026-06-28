# Per-Book Meta-Labeling (Triple-Barrier) — Measurement Summary

**Date:** 2026-06-27 · **Branch:** `feat/per-book-ml-phase2` · **Status:** complete — **net-of-cost near-null; ship the ungated books.**

**Spec:** `docs/superpowers/specs/2026-06-27-meta-labeling-target-design.md` ·
**Plan:** `docs/superpowers/plans/2026-06-27-meta-labeling.md` ·
**Runner:** `scripts/run_book_meta_label.py` · **Raw:** `docs/presentation/2026-06-27-{tf,ct,fc}-metalabel.json`

---

## What was built

Keep each hand-built book as the directional **primary** (`book.compute → s_b ∈ [-1,1]`); train a
**linear logistic secondary model** on **triple-barrier labels** (time = book horizon, PT/SL = ±k·σ,
k=1 fixed, σ = causal Parkinson vol) over the book's own `compute_panels`; gate the score
`gated = (s_b × P_act).clip(-1,1)` and inject it into the **unchanged** v4 pipeline via
`book_scores_override`. Per fold, measure **gated vs ungated** OOS weekly Sharpe, mean
`turnover_per_rebal`, and the meta-label OOS AUC. Linear-first (no GBT); everything causal
(per-fold refit, purge = horizon + 2-wk embargo, scaler fit on train only); nothing tuned.

**Why this lever (spec §1):** the binding constraint is **cost/turnover, not direction**
(cost-realism revalidation moved IS Sharpe 0.85 → 0.53 → 0.38). Meta-labeling's value proposition
is **precision** — filter low-conviction trades, cut turnover/cost. Success = net-of-cost Sharpe up
**via** turnover down. **A null is a valid, capital-preserving result** (Rule 9; measurement, not rescue).

---

## Result — net-of-cost near-null in all three books

**Gate = 2022 / 2023 / 2024 only.** Net-of-cost, empirical $10MM cost model, daily-mode pipeline.
`ΔX = gated − ungated`. **n ≈ 52 weekly obs / fold, 3 folds — underpowered (Rule 9).**

| Book (horizon) | Δ Sharpe 2022 / 2023 / 2024 | **gate mean ΔSharpe** | gate mean Δturnover | folds gated wins | meta-label AUC (gate) |
|---|---|--:|--:|:--:|---|
| **TF** (h=5) | −0.185 / −0.439 / −0.046 | **−0.223** | −0.010 | **0 / 3** | 0.463 / 0.469 / 0.558 |
| **CT** (h=21) | −0.054 / +0.106 / +0.377 | **+0.143** | −0.043 | **2 / 3** | 0.465 / 0.498 / 0.502 |
| **FC** (h=7) | +0.467 / −0.164 / −0.034 | **+0.090** | −0.031 | **1 / 3** | 0.491 / 0.471 / 0.456 |

Absolute Sharpes (gated → ungated), gate folds: TF 0.115/0.088/0.374 → 0.300/0.527/0.420;
CT 0.246/0.633/0.797 → 0.300/0.527/0.420; FC 0.767/0.363/0.386 → 0.300/0.527/0.420.

### Rule-3 humility checklist
1. **Lookahead — PASS.** Labels causal: fit on train rows only, purge = horizon + embargo (every
   training cell's barrier window ends ≤ train_end), `StandardScaler` fit on train only, all panels +
   `s_b` aligned to one causal date grid. Test-fold AUC uses test-fold labels only as a diagnostic.
2. **Overfitting red flags — the AUC is the story.** The secondary model has **no measurable OOS
   skill in any book or fold**: every gate-fold AUC is **0.46–0.56, i.e. ≈ 0.50 (chance)**, within
   ~1 SE on n≈156. It cannot distinguish "act" from "don't-act."
3. **One-fold artifacts.** FC's +0.090 is driven entirely by 2022 (+0.467); 2023 and 2024 are both
   negative → the explicit "only one sub-period drives outperformance" red flag. Null.
4. **Cost — PASS.** Net-of-cost (empirical $10MM), not gross.
5. **Sample size — underpowered.** 3 annual folds; ΔSharpe of ±0.1–0.2 is indistinguishable from noise.
6. **Kill criterion — not met by any book.** Spec requires **≥ 3/4 gate folds** Sharpe-up *via*
   turnover-down. TF 0/3, FC 1/3, CT 2/3 — none qualifies.

### Why CT's +0.143 is **not** an edge (Rule 8 push-back)
CT is the only book where gating raised the gate-mean Sharpe with turnover down — superficially the
hypothesis. **It is not a validated win**, for two reasons:

- **No skill behind it.** CT's gate AUC is 0.465 / 0.498 / 0.502 ≈ 0.50. If P_act carries no skill,
  the Sharpe change cannot be attributed to the meta-label steering toward better trades.
- **Mechanical shrinkage confound.** `P_act ∈ [0,1]` with mean ≈ base-rate ≈ 0.50, so `s_b × P_act`
  **uniformly shrinks every position by ~half** and *mechanically* lowers turnover — note Δturnover < 0
  in **14 of 15** folds across all books, regardless of result. With AUC ≈ 0.50, CT's bump is most
  consistent with **incidental de-risking / cost reduction from uniform shrinkage**, not precision.
  A genuine win needs AUC > 0.5 **and** Sharpe up via turnover down; CT has the turnover and the
  Sharpe but **not the skill**.

---

## Burned / partial context (NOT the gate — Rule 7)

2025 is the **spent holdout** (burned in a prior Phase-2 session) and 2026 is a **partial (~H1) /
live paper-trading** period. Reported for completeness only; **never a decision input.**

| Book | Δ Sharpe 2025 [BURNED] | Δ Sharpe 2026 [PARTIAL] | AUC 2025 / 2026 |
|---|--:|--:|---|
| TF | −0.137 | −0.421 | 0.529 / 0.442 |
| CT | −0.359 | +0.362 | 0.442 / 0.622 |
| FC | +0.156 | −0.057 | 0.471 / 0.529 |

(2026 absolute Sharpes are negative for all books in a BTC-down H1 — gated and ungated both lose;
e.g. TF gated −1.239 vs ungated −0.818. CT 2026 AUC 0.622 is the lone >0.55 reading but sits on the
burned/partial period and a single ~H1 sample — not actionable.)

---

## Decision

**Ship the ungated books — per-book meta-labeling adds no distinguishable net-of-cost edge.**

- **TF:** gating clearly **hurts** (gate mean −0.223, 0/3). Do not gate.
- **FC:** **null** (one-fold artifact; 1/3). Do not gate.
- **CT:** modest positive gate mean (+0.143, 2/3) **but unskilled** (AUC ≈ 0.50) → a sizing/turnover
  side-effect, not alpha. Treat as null; do not gate.

This is consistent with the **Phase-1** (linear ML on existing columns) and **Phase-2** (causal
feature partition) net-of-cost nulls: the edge is **not** in this layer. The meta-labeling framework
is built, causally clean, and correctly returned "no edge" — a valid, capital-preserving result.

### Documented follow-ons (NOT pursued now — would add trials; Rule 9)
- **Mean-neutralize the gate** (e.g. `P_act / mean(P_act)` or rank-standardize) so it tilts toward
  high-conviction trades **without** the uniform ~½ shrinkage that confounds the turnover/Sharpe read.
  This would isolate precision from de-risking — but only worth doing if a book first shows AUC > 0.5.
- **Cost-aware label** (label = 1 only if the signed move clears the round-trip cost hurdle) — spec §4.
- **Broader Phase-2 feature partition** as the secondary-model design matrix instead of the book's
  own panels.

All three are gated behind a book first clearing **AUC > 0.5 OOS**, which none does here.

---

## Reproduce

```bash
# from the worktree (.claude/worktrees/per-book-ml-phase2)
uv run python scripts/run_book_meta_label.py all          # 3 books x 5 folds, parallel, resumable
uv run python scripts/run_book_meta_label.py ct --year 2022   # single fold smoke test
uv run pytest tests/test_signals/test_meta_label.py -q -o addopts=""   # 8 unit tests
```
