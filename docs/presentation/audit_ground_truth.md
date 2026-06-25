> **⚠️ REFINED by [audit_interview_prep.md](audit_interview_prep.md) — read that for the authoritative version.**
> Two findings below were corrected after deeper investigation: (1) the universe drop is an **IC-curation
> selection lookahead** (`pipeline_v4.py:699-701` uses end-of-sample IC), **NOT** "data gaps" — the dropped
> assets have full data. (2) DSR fails under the project's **actual** method (`sharpe_std=cpcv_std=0.571`,
> `cli.py:830`), not merely the `1.0` default. Conclusions stand; the reasoning is sharpened there.

# Audit Ground Truth — documented vs reproduced (current data)

Reproduced from source by `scripts/presentation/audit_repro.py` on the current
Mac-re-collected data (`combined_e2_bv26`, 2019-11-01 → 2026-06-13, n=330 weekly obs).
Raw output: `/tmp/audit_repro.json`. **This is hard evidence — the actual code was run.**

> **Headline:** the documented CLAUDE.md validation table does **not** reproduce on
> current data. Several gates flip. The numbers in the deck/docs are from the lost
> canonical Windows dataset; treat them as historical record, not reproducible-on-demand.

## Reconciliation table

| Metric | Documented (CLAUDE.md/deck) | Reproduced (current data) | Reproduces? |
|---|---|---|---|
| Universe actually traded | 18 assets | **11** [BTC,ETH,SOL,AVAX,XRP,DOGE,NEAR,RUNE,AAVE,FIL,INJ] | ❌ missing LINK,DOT,LTC,ADA,BCH,UNI,ICP |
| IS Sharpe | 1.24 | 1.368 arith (rf0,√52) / 1.337 geo (rf5%) | ❌ (different universe) |
| CAGR | 24.3% | 33.2% | ❌ |
| Max DD | −8.0% | −18.7% | ❌ |
| Calmar | 2.43 | 2.22 | ~ |
| Lookahead inflation (S32) | +38% | **+46.5%** (causal 1.368 vs static-IC 2.004) | ⚠️ mechanism yes, magnitude differs |
| CPCV % positive | 15/15 | **15/15** (mean 1.358) | ✅ |
| PBO | 0.375 **FAIL** | **0.25 PASS** | ❌ flips to PASS |
| Bootstrap 95% CI lower | 0.77 | 0.676 | ✅ (>0.4, holds) |
| DSR @ n=147 | PASS, p=0.0038 | **FAIL, p=1.0, deflated −18.9** (sharpe_std=1.0) | ❌ catastrophic |
| WFCV 18-asset | (3/3 or 4/4) | **4/4 positive** (1.61,2.04,1.50,1.19; mean 1.58) | ✅ (on 11 assets) |
| WFCV 10-asset | 3/3 positive | **2/3 positive** (0.22,1.12,−0.09; mean 0.41<0.50) | ❌ FAILS gate |

## The six discrepancies, ranked

1. **CRITICAL — Universe is 11, not 18 — via a SELECTION LOOKAHEAD (corrected).** Only 11 of the
   documented 18 traded. Missing from Phase 1: **LINK, DOT, LTC, ADA**; from Phase 2: **BCH, UNI, ICP**.
   **Not data gaps** — the dropped assets have full coverage (LINK 99.7/94.9/95.7%). The cause is the
   IC-curation gate (`pipeline_v4.py:699-701`): `_compute_ic_sums` uses `col.iloc[-1]` (the *end-of-sample*
   IC) to pick a single fixed universe applied across the whole backtest → hindsight asset selection,
   invisible to CPCV. This is the #1 finding. See audit_interview_prep.md Finding 1.

2. **CRITICAL — DSR fails under the project's own method (corrected).** The codebase computes DSR with
   `sharpe_std=cpcv_std` (`cli.py:830`, all S29–S31 scripts), not the `1.0` default I first used. The
   *actual* `cpcv_std=0.571`, so `E[max]=0.571·√(2·ln N)` exceeds the observed ~1.37 → **DSR p≈0.99–1.0
   FAIL** at every trial count. It only passes at `sharpe_std≈0.3` (tighter CPCV paths than current data
   gives). The documented "PASS p=0.0038" is a lost-data artifact. Honest root cause: the *high CPCV path
   dispersion* (0.571 vs mean 1.358). Still the weakest link in the validation stack.

3. **HIGH — PBO flips to PASS (0.25 vs documented 0.375 FAIL).** The "structural PBO floor"
   narrative does not reproduce. Compounded by the separate finding that the PBO routine is a
   non-canonical CSCV approximation (single-config 15 path-Sharpes, position-index IS→OOS map).
   **Do not lean on either number.**

4. **HIGH — WFCV 10-asset fails.** 2/3 folds positive, 2024 = −0.09, mean 0.41 < 0.50 gate.
   The 18(11)-asset expansion rescues it to 4/4 — but each fold is only ~53 weekly obs, so the
   expansion result may be small-sample. Documented "3/3" does not reproduce on 10 assets.

5. **MEDIUM — Lookahead inflation +46.5% not +38%.** Mechanism (static full-period IC) is real
   and even larger now; the specific % is data-dependent. Cite the mechanism, not "38%".

6. **MEDIUM — IS Sharpe 1.37/1.34 not 1.24.** Two formulas: arithmetic rf=0 √52
   (`cpcv._annualized_sharpe`) gives 1.368; geometric rf=5% (`benchmarks.compute_strategy_metrics`)
   gives 1.337. The documented 1.24 is a lost-canonical-dataset figure.

## What holds (defensible on current data)
- CPCV 15/15 positive ✅ · bootstrap CI lower 0.68 > 0.4 ✅ · WFCV 18(11)-asset 4/4 positive ✅
- The lookahead find-and-fix mechanism ✅ (magnitude differs)

## Bottom line for the interview
If Alexei asks you to reproduce a number live, the **only** headline figures that match the
docs are the *qualitative* gates (CPCV all-positive, bootstrap lower bound, WFCV-18 all-positive).
The IS Sharpe, CAGR, max DD, PBO, DSR, and the asset count all differ. Lead with provenance:
"these documented numbers are from a dataset I lost; on my re-collected data the structure holds
but the levels differ, and two gates (PBO, DSR) move — let me show you exactly where and why."
