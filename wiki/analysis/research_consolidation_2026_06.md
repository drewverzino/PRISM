# Research Consolidation — 2026-06-24 → 06-28 ("ship the books")
**Type:** analysis  **Updated:** 2026-06-28
**Tags:** #consolidation #null-results #ml #vol-regime #sizing #cost #rank-ic-vs-pnl

> **Full ledger (sourced, adversarially verified):** `docs/research/2026-06-28-research-consolidation.md`.
> **Golden current state:** `docs/STRATEGY_STATE.md`. This page is the wiki-navigable summary.

## One-line verdict
Across ~14 research threads, **exactly one produced a deployable gain (idle-cash yield — an accounting
overlay, not alpha). Every ML arm is net-of-cost NULL or a MIRAGE.** The honest strategy headline on
rebuilt data at $10MM costs is a **disciplined near-null: IS Sharpe ≈ 0.38–0.50, below BTC B&H (0.77).**
**Decision: ship the hand-built books.**

## The unifying mechanism: rank-IC ≠ PnL
Models repeatedly learned a low-vol cross-sectional tilt (signal·vol corr ≈ −0.5 to −0.70) that scores
positive rank-IC on the many quiet names but loses money by shorting the few high-vol winners that
dominate crypto returns (2023: shorted INJ +2704%, SOL +920%). Cleanest one-liner: the `vol_risk` family
had the **best gross IC (+0.079) and worst net Sharpe (−1.85)**. The books' edge is structural; no learned
signal/sizer/cadence reproduced it net of cost.

## Verdict ledger

| Thread | Verdict | Key number | Disposition |
|---|---|---|---|
| Cost re-validation ($10MM) | NEAR-NULL | IS Sharpe 0.377 (06-27) / 0.497 (06-28), < BTC 0.768 | merged; honest headline |
| Per-book ML Phase 1 | NULL | mean net Sharpe TF −0.55 / CT −0.77 / FC −0.22 | merged; no ML book deployed |
| Per-book ML Phase 2 | NEAR-NULL | 5-fold net Sharpe TF −0.18 / CT −0.43 / FC −0.85 | merged (`feat/per-book-ml-phase2`) |
| Meta-labeling | NULL | gate AUC ≈ 0.50 (chance) all books | ship UNGATED books |
| Factor-neutral + label-overlap | NULL | matched IC −0.003; headline 0.951 is a noise mirage | merged; null |
| Learned multi-book (5-family) | MIRAGE | gross IC +0.094 but net gate −1.25 vs books +0.42 | ship books |
| ML diversifying overlay | MIRAGE | 0.53→0.72 was a cvx-demeaning artifact (noise also "won") | do not deploy |
| Triple-barrier / daily cadence | NULL | barrier floor never binds; daily churns 5×, < weekly | ship books |
| cvx MVO vs Carver | NEAR-NULL | 0-cost cvx ≈ Carver (1.386 vs 1.379) | Carver kept; cvx reverted |
| **Idle-cash + no-trade band** | **✅ WIN** | CAGR 0.195→~0.24, Sharpe 0.87→~1.06 (accounting, not alpha) | **DEPLOYED, merged `7f9cb04`** |
| Vol/regime (7 levers) | NULL | best 2b WFCV 0.274→0.297, fragile; HAR h=7 = artifact | branch `worktree-vol-regime-upgrade` |
| Turnover SSoT + simple returns | REFACTOR | NAV bit-exact | merged |
| Validation: DSR/PBO retired | POLICY | PBO structural floor ~0.375; DSR mis-specified | nested WFCV is sole anchor |
| Intraday lake + daily feature lib | INFRA | spot 3-way reconciled, |Δclose| 0.04–0.11% | merged (lib on branch `nice-bhabha`) |

## 🔴 Open items
1. **2026-H1 strategy-level OOS failure** (~−0.9 Sharpe, all configs) — the 5-fold WFCV extension exposed
   it; the 3-fold cutoff had hidden it. Not a vol/regime feature problem. **Deferred; top priority.**
2. **Holdout spent** — 2025 Rule-7 holdout deliberately contaminated in the Phase-2 run.
3. Idle-cash operational requirement (collateral must actually earn the rate). Data-version hygiene
   (pin a hash). Task A6 full-pool ML re-run (low expected value).

## Cross-references
- [[performance/v4_current]] (⚠️ superseded) · [[architecture/validation_framework]] (⚠️ DSR/PBO retired)
- [[analysis/temporal_stability]] · [[analysis/statistical_rigor]]
