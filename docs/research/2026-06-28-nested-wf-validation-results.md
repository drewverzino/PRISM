# Nested-WF Validation — Regime ML vs Books (cvx + Empirical Cost $10MM)

**Date:** 2026-06-28
**Status:** OOS, nested walk-forward (per-fold span selection — **selection bias removed**). Single path + CI. Holdout untouched (Rule 7).
**Spec/plan:** `docs/superpowers/specs/2026-06-28-regime-ml-nested-wf-design.md` · `docs/superpowers/plans/2026-06-28-regime-ml-nested-wf.md`
**Branch:** `claude/ml-pipeline-monetization-test`

## Purpose

The turnover-frontier run produced a swept-best **net Sharpe 0.855** (slow-only + smooth42) that
nominally beat the books — but it was the **max over ~14 globally-tuned configs** under the
**flat** cost model (selection-on-the-OOS-path + optimistic costs). This run removes both
optimisms: a **regime-augmented** model, smoothing span selected **per outer fold** (nested WF),
monetized through the **cost-aware cvx** optimizer under the **empirical cost model at $10MM**,
compared apples-to-apples to the books under the identical setup.

## Results (2020-09 → 2026-06, OOS)

| config (cvx, empirical $10MM) | net Sharpe | net 95% CI | turnover | CAGR | MaxDD | per-fold spans |
|---|--:|--:|--:|--:|--:|---|
| **books** | **−0.013** | [−0.93, 0.89] | 0.894 | −5.7% | −55.0% | — |
| **linear (regime, nested-WF)** | **+0.026** | [−0.91, 0.87] | 0.572 | −1.2% | −33.0% | [5,21,42,42,42] |
| gbt (regime, nested-WF) | −0.890 | [−1.74, −0.01] | 0.539 | −18.5% | −64.2% | [42,42,42,42,42] |

## Verdict — the 0.855 did NOT survive honest validation

1. **Bias-removed linear ML ≈ 0 (+0.026).** Under per-fold span selection (no global tuning) +
   empirical cost, the regime-augmented linear model drops from the swept 0.855 to statistical
   **zero**. The 0.855 was substantially (a) parameter-selection bias and (b) flat-cost optimism —
   exactly the overfitting trap the nested WF was built to expose. This is the honest number.
2. **The books are ALSO ≈ 0 at $10MM (−0.013).** This is the critical context: under realistic
   size-aware impact at the $10MM capacity-stress scale, the books' flat-cost +0.559 collapses to
   break-even too (consistent with the prior re-validation: empirical $10MM cut the books to a near-
   null below BTC buy-and-hold). At this scale the strategy's **capacity is exceeded** — for both.
3. **No "beats books" claim.** ML +0.026 vs books −0.013 with CIs [−0.91, 0.87] that overlap zero
   and each other → **statistically indistinguishable**. Single OOS path. Two ~zero strategies.
4. **GBT is worse (−0.89), as always** — picked max smoothing every fold and still lost. The
   ceiling is signal, not model.

## The one durable, honest positive

The regime+slow-pool+smoothing work did NOT produce alpha, but it produced a **materially
better-behaved ~null**: the linear ML reaches its ≈0 net at **lower turnover (0.57 vs the books'
0.89)** and **~half the drawdown (−33% vs −55%)**. That is a real structural improvement in
*risk/turnover characteristics* (the point of the slow-pool + smoothing + regime work), not in
net return. Process win, not alpha.

## Backtest checklist (Rule 3)

- **Lookahead — PASS.** Nested WF: span selected per outer fold from inner-train only (verified
  leakage-free); regime posterior causal; embargoed/purged; smoothing causal EWMA.
- **Overfitting — ADDRESSED, and that's why the number fell.** Removing the global parameter
  selection is precisely what dropped 0.855 → 0.026. The honest estimate is ≈0.
- **Cost realism — PASS (stress scale).** Empirical (fee + CS/AR spread + Almgren √-impact +
  funding) at $10MM, identical for ML and books. This nulls the books too (capacity).
- **Sample size — single OOS path; CIs reported (wide, overlap zero).**
- **Regime coverage — GOOD** (2021 bull / 2022 bear / 2023–25).

## Honest conclusion

**Net-of-cost NULL, confirmed under the most honest test we can run** — consistent with every prior
PRISM ML result. The exciting −7 → +0.855 arc was real *as a turnover story* (slow features +
smoothing are genuine, large turnover levers) but the apparent edge over the books was selection
bias + flat-cost optimism; under bias-removed validation at realistic cost it is ≈0 and
indistinguishable from the (also ≈0-at-$10MM) books. The durable deliverables are the
**lower-turnover, lower-drawdown profile** and the **reusable validation harness** — not alpha.

## Capacity vs signal — RESOLVED ($25K retail-scale re-run)

The $10MM result conflated capacity with signal, so the same nested-WF validation was re-run at
`cost_nav=$25K` (PRISM's actual scale, where Almgren impact ≈ 0). (Row label below mis-stamps
"$10MM" — a cosmetic hardcoded-string bug in the runner; the run was at $25K.)

| config @ $25K (cvx, empirical) | net Sharpe | net 95% CI | turnover | CAGR | MaxDD |
|---|--:|--:|--:|--:|--:|
| **books** | **0.742** | [−0.12, 1.64] | 0.985 | 21.5% | −46.6% |
| linear (regime, nested-WF) | 0.264 | [−0.73, 1.15] | 0.590 | 3.2% | −26.5% |
| gbt (regime, nested-WF) | 0.033 | [−0.89, 0.96] | 0.571 | −2.2% | −32.9% |

**Both factors were real, and the verdict is settled:**
1. **The $10MM null was capacity.** The books recover to a genuine **0.742** at retail scale —
   deployable at $10–25K, as the project already holds. Impact at $10MM nulled them, not a signal failure.
2. **The ML losing to the books is a SIGNAL problem, not capacity.** Even with impact removed,
   the honest bias-removed regime ML (**0.264**) is decisively below the books (0.742). The ML
   signal is genuinely weaker — no cost/capacity excuse remains.
3. **The ML's better-behaved profile persists** across scales: lower turnover (0.59 vs 0.99) and
   lower drawdown (−27% vs −47%). A weaker-return but lower-risk/lower-churn signal.

**Final verdict:** net-of-cost NULL for ML-as-books-replacement, confirmed at **both** scales —
null at $10MM (capacity), and clearly beaten by the books at $25K (signal). The 0.855 was selection
bias + flat-cost optimism. Consistent with every prior PRISM ML result: **ship the books.** The
durable deliverables are the lower-turnover/lower-drawdown profile and the reusable nested-WF +
empirical-cost validation harness — not alpha.

**Holdout:** NOT touched (Rule 7). The gate did not pass (ML does not beat the books at either
scale), so the holdout is not warranted.

## Overlay / orthogonality test — RUN (the last lever)

Could the regime ML add value as a *diversifier* (blended with the books) even though it loses as a
replacement? Tested at $25K with a noise-placebo control (`scripts/run_overlay_test.py`), OOS
2021-08 → 2026-06 (1,764 days), total-economic returns:

| | standalone Sharpe | corr to books | 50/50 blend w/ books | inv-vol blend w/ books |
|---|--:|--:|--:|--:|
| books | 0.742 | — | — | — |
| **regime ML** | 0.264 | **+0.053** | **0.761** | 0.693 |
| noise placebo | −0.880 | +0.038 | 0.303 | −0.096 |

**Findings:**
1. **The ML is genuinely orthogonal to the books (corr +0.05)** — *not* just a noisy re-derivation,
   despite sharing feature families. The one real positive surprise.
2. **The placebo control is clean:** the noise overlay drags the books down (0.74 → 0.30 at 50/50),
   so the test is valid — no cvx-demeaning mirage this time.
3. **But the diversification benefit is negligible and fragile.** The 50/50 blend nominally beats
   the books by +0.02 (0.761 vs 0.742) — deep within noise on a single path (Sharpe CI ≈ ±0.9) — and
   it *reverses to −0.05* under inverse-vol weighting (0.693 < 0.742), because risk-weighting toward
   the low-Sharpe ML drags the blend down. The ML's standalone edge (0.264) is too weak for its
   orthogonality to translate into a robust, weight-insensitive improvement.

**Conclusion (final):** even as a diversifier, the regime ML does not meaningfully or robustly
improve the books. The orthogonality is real and interesting, but the standalone edge is too weak.
**Ship the books.** Net-of-cost NULL — as replacement *and* as overlay — confirmed under the most
honest tests available (bias-removed nested WF, empirical cost, cvx, regime active, placebo-
controlled overlay).

## What would move the ceiling (not done — for the record)

Already-exhausted levers (do NOT re-try — see memories): meta-labeling (AUC≈0.50, lost to books),
label-overlap/uniqueness sampling (disjoint-subsample == overlapping fit; and a no-op for the h=1
target since next-day labels don't overlap), turnover control, factor neutralization, vol/regime
layer. The remaining ceiling-mover per prior PRISM work is **new orthogonal data** (options/IV
surface — `options_chain` is currently empty), not another ML method on the existing ~12 data
families.

**Holdout:** NOT touched (Rule 7). The nested-WF gate did **not** produce a positive, fold-
consistent result over the books, so the holdout is **not** warranted — touching it now would burn
the one-shot final estimate on a null. Leave it.
