# IC-Filter Results + Diversifying-Overlay Finding (cvx + empirical $25K)

**Date:** 2026-06-28/29
**Status:** OOS, nested-WF (per-fold (K, span) selection — bias-removed), placebo-controlled overlay. Single path + CI. Holdout untouched (Rule 7).
**Spec/plan:** `docs/superpowers/specs/2026-06-28-icir-feature-filter-design.md` · `docs/superpowers/plans/2026-06-28-icir-feature-filter.md`

## The filter worked, and the overlay is the deployable win

### Standalone validation (regime ML, per-fold ICIR filter, vs books)

| config @ $25K | net Sharpe | net 95% CI | turnover | CAGR | MaxDD | per-fold (K, span) |
|---|--:|--:|--:|--:|--:|---|
| **books** | **0.742** | [−0.12, 1.64] | 0.985 | 21.5% | −46.6% | — |
| **linear (regime, IC-filtered)** | **0.642** | [−0.27, 1.49] | 0.599 | 11.4% | −30.9% | (50,21),(None,21),(None,42),(50,42),(50,42) |
| gbt (regime, IC-filtered) | 0.561 | [−0.30, 1.44] | 0.596 | 11.2% | −44.0% | (None,42),(150,42),(50,42),(150,42),(None,42) |

The per-fold inner CV **chose the filter** (K=50 in 3/5 linear folds, not keep-all), lifting the
standalone from the un-filtered **0.264 → 0.642** (+0.38) at lower turnover and drawdown. The
standalone gap to the books shrank from 0.48 to 0.10 — **within noise** (CIs overlap heavily; ML
lower bound <0 on a single path). So: *statistically indistinguishable from the books standalone,
at a better risk profile* — not "beats the books standalone."

### The overlay (placebo-controlled) — the real, deployable result

| | standalone | corr to books | 50/50 blend | inv-vol blend |
|---|--:|--:|--:|--:|
| books | 0.742 | — | — | — |
| **IC-filtered ML** | 0.642 | **+0.020** | **0.956** | **0.969** |
| noise placebo | −0.880 | +0.038 | 0.303 | −0.096 |

The IC-filtered ML is **near-uncorrelated (0.02)** with the books and has a positive standalone
edge, so a **fixed (pre-specified) blend lifts the combined net Sharpe to ~0.96–0.97 vs the books'
0.742** (+0.21). The **noise placebo drags the blend down (0.30 / −0.10)**, so this is *not* the
prior ML-overlay mirage (which was a cvx-demeaning artifact where noise also won). The magnitude
matches the two-uncorrelated-sleeves identity ((0.742+0.642)/√2 ≈ 0.98), confirming genuine
diversification.

## Honest verdict

**As a diversifying overlay, the regime+IC-filtered ML materially improves the books** (combined
~0.96 vs 0.74), placebo-confirmed, at lower turnover and drawdown. This is the first genuinely
deployable ML result of the investigation. **Caveats (discipline intact):**
- Single OOS path; the standalone CIs are wide (lower bounds <0), so the blend's ~0.96 carries a
  wide CI too. The diversification *mechanism* is sound and placebo-confirmed; the *magnitude*
  depends on the ML's standalone 0.642 being a real edge, which a one-touch holdout / live forward
  would settle (NOT touched here — gate discipline).
- $25K retail scale (impact ≈ 0). At $10MM the books are capacity-null, so the overlay question is a
  retail-scale statement (which is PRISM's actual account).
- The filter selection is causal (per-fold ICIR on train; (K, span) by inner CV) — no global tuning,
  unlike the refuted 0.855.

## Implication for the research program

The deployable form is the **books + orthogonal-ML blend**. The north star is therefore to
**maximize the ML's standalone Sharpe while keeping it orthogonal to the books** — blend Sharpe ≈
(S_books + S_ml)/√(2(1+ρ)), so each +0.1 to a low-ρ ML sleeve is ~+0.07 to the blend. Every
downstream lever (model, target, selection, sizing) is now evaluated by its effect on the **blend**,
not the ML standalone alone. See `docs/research/2026-06-29-overnight-ml-program.md`.
