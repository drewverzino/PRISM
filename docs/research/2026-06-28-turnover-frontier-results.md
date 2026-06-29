# Turnover Frontier — Combined Slow+Fast Pool + Smoothing/Horizon Sweeps

**Date:** 2026-06-28
**Status:** OOS (5-fold purged walk-forward → real pipeline). **Single path + parameter sweep — see the honesty section.** Holdout untouched (Rule 7).
**Spec/plan:** `docs/superpowers/specs/2026-06-28-turnover-frontier-design.md` · `docs/superpowers/plans/2026-06-28-turnover-frontier.md`
**Branch:** `claude/ml-pipeline-monetization-test`

## Question

The faithful-monetization matrix showed the linear/vol_scaled ML signal has real gross edge
(zero-cost 0.76) trapped behind turnover (net −0.66). Two levers: (a) give the model the
**combined slow+fast feature pool** (the daily harness used only the 82 fast features; the 292
slow/multi-horizon features were absent), and (b) **reduce turnover** (forecast smoothing,
longer horizon). Does a lower-turnover signal let the gross edge survive to net, and clear the
books (net 0.559)?

## Results (2020-09 → 2026-06, linear/vol_scaled through the real pipeline + idle cash)

| config | net Sharpe | net 95% CI | turnover | zero-cost | CAGR | MaxDD |
|---|--:|--:|--:|--:|--:|--:|
| **books (baseline)** | **0.559** | [−0.39, 1.51] | 0.547 | 1.083 | 10.4% | −26.4% |
| fast-only h1 (original) | −0.658 | [−1.58, 0.26] | 1.611 | (0.76) | −17.0% | −61.2% |
| combined h1 (first fix) | −0.363 | [−1.30, 0.60] | 1.311 | 0.837 | −10.2% | −51.8% |
| slow-only h1 | −0.239 | [−1.16, 0.70] | 1.207 | — | −7.8% | −49.2% |
| combined +smooth3 | −0.208 | [−1.12, 0.71] | 1.110 | — | −6.7% | −50.1% |
| combined +smooth5 | −0.116 | [−1.05, 0.80] | 1.030 | — | −5.1% | −55.5% |
| combined +smooth10 | 0.036 | [−0.96, 0.91] | 0.893 | — | −1.9% | −57.5% |
| combined +smooth21 | 0.330 | [−0.64, 1.20] | 0.703 | — | 5.1% | −50.3% |
| combined h3 / h5 / h7 | −0.19 / −0.09 / −0.16 | — | 1.06–1.22 | — | — | — |
| slow-only +smooth21 | 0.449 | [−0.44, 1.30] | 0.676 | 1.032 | 8.1% | −52.5% |
| combined +smooth42 | 0.558 | [−0.39, 1.45] | 0.531 | 1.017 | 10.6% | −40.8% |
| **slow-only +smooth42** | **0.855** | **[−0.05, 1.73]** | 0.546 | — | 18.5% | −38.9% |
| combined h5 +smooth21 | 0.386 | [−0.50, 1.27] | 0.647 | — | 6.3% | −47.6% |

## What is solid

1. **Slow features carry the low-turnover edge.** slow-only (−0.24) > combined (−0.36) > fast-only
   (−0.66) at h=1; the fast/intraday features *add turnover without enough gross to pay for it*.
   Adding the 292-feature slow pool (the "first fix") was a real +0.30 Sharpe and lower turnover.
2. **Smoothing is a real, monotonic turnover lever.** combined: smooth3 −0.21 → 5 −0.12 → 10 +0.04
   → 21 +0.33 → 42 +0.56, with turnover falling 1.31 → 0.53 in lockstep. Each step trades signal
   responsiveness for cost. The gross ceiling is roughly preserved (combined zero-cost ≈ 0.84–1.02).
3. **Net went positive.** The whole point of the monetization work — a daily ML signal that doesn't
   bleed to costs — is achieved: multiple configs are net-positive, the best (slow+smooth42) at 0.855.

## Why this is NOT "ML beats the books" (the honesty section)

The best config's point estimate (0.855) nominally exceeds the books (0.559) at equal turnover.
It would be a mistake to claim a win:

- **Parameter-selection bias (the big one).** This is the **max over ~14 swept configs**
  (pool × smooth-span × horizon). The maximum of noisy estimates is upward-biased; `slow-only` and
  `span=42` were chosen *because they scored highest on this OOS path*. That is model selection on
  the test set — the overfitting trap the project explicitly guards against (Rules 3, 9).
- **CI lower bound ≈ 0.** slow+smooth42 is **[−0.05, 1.73]** — not distinguishable from zero, and
  overlapping the books' [−0.39, 1.51]. One OOS path. No statistical separation from the books or
  from break-even.
- **Heavy smoothing → book-like.** span 42 ≈ 6-week effective memory on a "daily" forecast — it is a
  slow signal at that point. `combined+smooth42` landed at 0.558 ≈ the books *exactly*; slow-only's
  gross ceiling (1.03) ≈ the books' (1.08). The likely interpretation: heavy smoothing of slow
  features **rediscovers a book-like slow strategy**, not orthogonal new alpha.
- **Worse drawdown.** Even the 0.855 config has MaxDD −38.9% vs the books' −26.4% (and most ML
  configs −45% to −60%). Sharpe flatters it; Calmar would not.

## Backtest checklist (Rule 3)

- **Lookahead — PASS.** OOS = purged/embargoed WF (embargo ≥ h); features causal; smoothing is a
  causal past-only EWMA. The bias here is *meta-parameter selection on the OOS path*, not feature
  lookahead.
- **Overfitting red flags — FLAGGED.** Best-of-sweep reporting + a tuned smoothing knob + CI lower
  bound ~0 = treat 0.855 as optimistic, not a point estimate to trust.
- **Cost realism — PASS.** Real pipeline costs + idle cash; turnover reported.
- **Sample size — single OOS path.** Cite the CIs (wide), not the points.
- **Regime coverage — GOOD** (2021 bull / 2022 bear / 2023–25).

## Verdict

Turnover was the binding constraint, and your two fixes (slow+fast pool, attack turnover) moved the
signal from net −0.66 to a swept-best +0.855 — the most encouraging ML result PRISM has produced,
and the first net-positive one. **But it is not a validated win over the books:** it is a
selection-biased maximum with a CI lower bound at zero, and heavy smoothing makes the winning config
behave like the (slow) books. The honest status is **promising-but-unproven**.

## The decisive next test (follow-up, not done here)

A **nested walk-forward** that selects the smoothing span and feature pool **per-fold** (causally,
on each train block) rather than globally on the OOS path — this removes the selection bias and
yields an unbiased OOS estimate. Only if that holds (and the holdout, touched once, agrees) is
"daily ML, slow pool + smoothing, competitive with the books" a real claim. Secondary: report
Calmar (the drawdown gap), and test whether the ML signal adds value as an **overlay** on the books
(orthogonality) rather than a replacement.
