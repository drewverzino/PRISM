# PRISM Deck — Validation & Honesty Audit Report

**Date:** 2026-06-11 · **Scope:** all 28 pages of `PRISM_alpha_research.pdf`, all 12 referenced
figures, all 10 data files, `narration.md`, vs ground truth (code, configs, documented record).
**Method:** claims ledger (`audit/claims_ledger.md`) → two adversarial verification workflows
(8 refute-stance agents + completeness critic, ~770k agent tokens) → resolution pass → rebuild
→ final sweep. ~120 distinct numeric values and ~40 verbal claims checked.

## Verdict

After fixes: **every number on every slide traces to a source, every cross-slide difference is
either reconciled or labeled on-slide, and all claims about the system now match the code that
produced the documented results.** 23 findings were fixed, 9 were labeled as convention
differences with materiality stated, 6 were judged negligible and documented.

---

## A. Errors found and FIXED (would have been wrong in front of an audience)

| # | Finding | Severity | Fix |
|---|---|---|---|
| 1 | **Feature tables (slides 5–7) built from a stale S14-era wiki page.** TF showed ablated `tsmom_63d`/`xsmom_21d`; CT showed ablated `Fear & Greed` (IC −0.11) and `OI percentile`, plus `long/short extreme` which doesn't exist in code (it's `funding_divergence`); FC's headline "core trade" row `funding_carry` is ABLATED (IC −0.036, cross-book redundant), as are `oi_carry_pressure` and `cme_basis`. | critical | All three tables rebuilt from `PRIOR_WEIGHTS` in code: TF 8 core + 2 macro tilts (0.05), CT 8 active, FC 6 active. Ablated features now shown in labeled "killed by the gates" footers with their logged reasons — turning the error into evidence of process. |
| 2 | **Conviction formula wrong (slides 10, 11).** Deck showed `c=|f|^½·v^⅕`; `conviction.py` explicitly removed the `|f|^½` term (quadratic-penalty bug) — conviction is `vol_stability^0.2` only. | critical | Formula corrected on both slides; the removal story is now told as a design lesson. |
| 3 | **√N rationale mathematically inverted (slide 11).** Deck claimed √N is the "humble" correlated assumption; √N is the full independence credit (N would be the conservative divisor). | critical | Prose corrected: √N takes the diversification credit; Ledoit–Wolf + the vol layer claw it back. Narration fixed too. |
| 4 | **CT "multi-confirmation ≥2 features" gate (slide 6) does not exist in v4 code** — it was a v3 mechanism; v4 uses per-feature transition gating. | critical | Header + narration restated as transition gating. |
| 5 | **HMM feature list (slides 8, 9) was the pre-S22 version** ("daily return, 30d vol, 20d autocorr"); `hmm.py` uses 5 cross-sectional features (vol surprise, lag-5 autocorr, dispersion, funding level, signed breadth). | critical | Corrected on both slides + narration. |
| 6 | **CT `recession_momentum` definition wrong (slide 6):** deck showed the legacy FRED Δrecession-prob formula; code implements −z((VIX_z+DXY mom_z)/2). | critical | Row replaced with the code-true macro-stress composite; slide 4's data table updated to match (FRED recession-prob is collected but feeds no active feature). |
| 7 | **A4 caption CI overstated:** caption said re-collected 95% CI ≈ [0.89, 2.13]; the figure (and a bit-exact reproduction) shows **[0.73, 2.13]** — 0.89 was a stale pre-data-fix value. The deck calls the lower bound "the planning number," so a +0.16 error was material. | critical | Caption corrected to [0.73, 2.13]. |
| 8 | **"Twelve clean weeks" live-tracking gate (slide 22) had no repo basis** — the documented gate (CLAUDE.md Rule 7) is ≥4 weeks. | critical | Restated as "four-plus clean weeks (documented gate) — in practice a quarter." |
| 9 | f05 walk-forward figure was missing the per-fold α/β/hit-rate rows the narration claimed (an earlier patch silently failed). | minor | Rows applied with asserts; figure regenerated; all 24 table cells verified vs `documented_s32.json`. |
| 10 | Slide 13 "BTC 0.59 over the identical window" — loose window claim; "across four years" under a "2020–2025" header. | minor | Phrasing corrected; convention label added (see B1). |
| 11 | Slide 16 DSR row pointed to "(appendix)" but no appendix page covers DSR sensitivity. | minor | Pointer replaced with the slide-18 cross-reference and explicit basis labels. |
| 12 | Slide 10 cross-reference sent readers to slide 18 for the leak story, which lives in appendix A1. | minor | Pointer corrected. |
| 13 | Watch-trigger false-positive rate "~25%" — exact value Φ(−1.2·√(13/52)) = 27.4%. | nit | Corrected to ~27% (the error had flattered the trigger). |
| 14 | Funding cadence "every 8 hours" — true for Gate/Binance/CFM basis data, but Kraken (a live venue) pays hourly. | nit | "typically every 8 hours; hourly on Kraken." |
| 15 | Slide 17 Fundamental-Law arithmetic used breadth 936 (18×52) while the documented basis is 520 — both give ≈1.5 but the bases differed silently. | nit | Both bases now stated on the slide. |
| 16 | Narration: "inflated by 38%" (direction inverted — it's a 38% haircut / +61% inflation); "200 logged configurations" (conflated DSR's assumed n with the 183-row registry); "nine minutes" (script is ~10). | minor | All corrected. |

## B. Convention differences — LABELED on-slide, with materiality

| # | Difference | Materiality | Treatment |
|---|---|---|---|
| B1 | **BTC Sharpe 0.59 (slide 13) vs 0.92 (slide 20 figure)** — log-weekly vs simple-weekly returns on the same window; the gap is BTC's σ²/2 drag at ~59% vol. | **Material** (0.33 Sharpe) | Both slides now name their convention and cross-reference each other. |
| B2 | PRISM reconstruction Sharpe 1.43 (log) vs 1.51 (simple, drives blends). | Moderate (0.08) | Slide 20 states "standalone Sharpe 1.5 … runs above the documented 1.24; levels illustrative, mechanics robust"; conventions row in provenance. |
| B3 | Reconstruction max drawdown −12.9% (weekly) vs −14.8% (daily). | Moderate (1.9pp) | Slide 21 now reads "reconstruction: −13% weekly / −15% daily basis"; A3 figure box is the daily number. |
| B4 | DSR p = 0.016 (documented, measured cross-config dispersion) vs p<0.001 at σ=0.3 / fail at σ≥0.5 (re-run sensitivity). | Moderate | Both slides label their basis; sensitivity reported as designed. |
| B5 | Bootstrap CIs: documented [0.50, 1.95] vs re-collected [0.73, 2.13] (fixed-block, seeded) vs [0.74, 2.12] (stationary). | Method diff negligible (0.01); dataset diff material and intended | A4 labels both; lower bound remains the planning number on the documented basis (0.50). |
| B6 | Trial counts 183 (registry rows) / ~147 (unique configs at S31) / 200 (DSR's assumed n). | Low | One reconciliation sentence on A2; DSR n=200 is deliberately conservative (more than logged). |
| B7 | Realized vol: "15–20% by construction" vs reconstruction 19.9–20.2% (top of band). | Low | Band kept; reconstruction value sits at its edge and is in provenance. |
| B8 | Slide 12's "every number net of 1× costs" — verified true for the pipeline series (costs inside `run_v4_pipeline`); blend math adds no further costs at the blend layer (labeled as frictionless weekly rebalancing on slide 20 since the PM critique round). | Low | Already labeled. |
| B9 | "11 sources" (mermaid) = the `FETCHER_REGISTRY` count; 13 fetcher modules exist (2 unregistered: deribit_options, kraken_futures). | Negligible | Counting basis recorded in provenance. |

## C. Verified-as-correct (highlights of ~120 checks)

- All figure-embedded numbers match their JSONs (≈80 values: f05 bars+table, f13 all 18 decay
  points + Tier-1 bars + t-stats, f08 sweep, f14 quintiles, f09 α/β/capture, f01 metrics box,
  f16 blends/tail, f10 histogram CI — the figure was right; the caption was wrong).
- Scalar matrix identical in all appearances and equal to `templates.py`. Occupancy 42/36/21
  (wiki). CUSUM 0.06→0.08 (pipeline default). IC screen 0.08 (pipeline default). CPCV 6/2/1/15
  mechanics (`cpcv.py`). Bootstrap 10,000×6w (`bootstrap_ci.py`). Holdout = last 20%
  (`holdout.py`). Caps 30%/2×/$50 (`constructor.py`). Parkinson formula + "5×" (`features.py`).
  Long-side 2× prior (`tf.py`). "~90% of days" funding (`costs.py`). PM blends/tail/correlations
  (independent recomputation, ≤0.006). Veto triggers (`paper_trading_config.yaml`). Leak numbers
  (−38% documented; −31% corroboration). WFCV folds/means/active-mgmt vs documented record.
  Slide-16 statistics vs `stats_suite.json` (PSR, Q5−Q1, t-stats, skew/kurt, hit, VaR/CVaR, Jensen rows).
  Slide-22 platform claims vs `src/execution/*` modules and commit history; dashboard screenshot
  content (regime, gross, shorts) vs the live capture.
- Staleness: every referenced PNG newer than its generator; PDF newest; no orphaned figures;
  footers 1–28 sequential.

## D. Negligible — documented only

306 vs 307 alignable blend weeks (dropping one week *understates* the uplift); yfinance
dividend-adjustment drift ≤0.006 Sharpe on re-fetch; occupancy summing to 99% (≈ labels);
"short BTC/ETH against long alts" caption is a simplification (AVAX/LINK/LTC/UNI also short —
caption says "book of quality alts" framing retained); slide-9 market anecdotes (LUNA/FTX/ETF
rally) are rhetorical color consistent with general market history; HTML comment numbering
inside deck.html is stale (cosmetic, non-rendering).

## E. Final fresh-eyes sweep (post-fix render, 4 agents over all 28 pages)

The closing sweep verified **all 23 fixes and 9 labels present on the rendered pages** and
**zero critical number errors**. It surfaced 21 residual findings (1 critical layout, 12 minor,
8 nits) — all resolved in a final fix round:

**Honesty/labeling (fixed):** slide 6's kill-footer had attributed all three v2-addendum kills
to the suspicious-IC flag (code: only one; the others were cross-book correlation and
net-negative composite — now stated correctly). Slide 7's "10 designed" reconciled (3 gate
kills + 1 never-activated model stub); its "lost the most features" comparative was also
wrong (CT lost six) and was restated. The WFCV slides (14, 18) now name the **documented
10-asset Phase-1 basis** (the A3 replication covers 18 assets); slide 15 carries the same
label plus a per-fold-vs-full-period β reconciliation. Slide 12 now names the reconstruction
basis of the cost sweep (1× = 1.43) next to the 1.24 headline. Slides 13/19 now present
~200 weekly obs as the **power-analysis basis** (the documented path has ~250). Slide 18's
"four years" → "the sample"; "Purged CV" → "Combinatorial purged CV". Slide 25 discloses the
registry's one malformed status row (105+77=182 of 183). Slide 28 (A5) now carries the
reconstruction provenance label, and f11 was added to the provenance ledger. Slide 4 notes
Fear & Greed is pulled but retired. Slide 20 now states the blend layer is frictionless
(inputs already net of costs).

**Layout/rendering (fixed):** slide 18's bottom card row was clipped at the page edge
(roomy-card sizing dropped); footer collisions cleared on slides 5, 11, 15, 20, 25, 26;
slide 2's headline equation no longer line-wraps; f01's metrics box no longer clips;
f05's "Jensen α (BTC)" label renders fully; f08's 1× label moved off the dashed marker;
f04's gridlines now sit behind the bars; f13's legend moved off the lines; slide 9's
card titles align.

**Accepted as-is:** f13's rolling-IC panel legend still touches the series (the panel is
full of lines by design; legend is boxed and readable).

## F. Sign-off round (independent re-verification of section E's own fixes)

A second adversarial workflow (3 agents: claims-vs-ground-truth, pixel-level layout,
cross-slide consistency) re-checked everything the §E fix round touched. **Zero critical
findings** — every load-bearing number re-verified against code/JSONs (FC's 6-of-10 count
exact; results.tsv = 183 rows: 105 discard / 77 keep / 1 malformed; wfcv_18asset 4/4 folds
positive; the PM blend's PRISM input bit-identical to the net-of-cost 1× sweep point).
Its 11 minor + 9 nit findings were then fixed:

- **Holdout wording made fully honest (5 places + narration):** "the last 20% of history
  has never been run" was in tension with the labeled full-period June-2026 replication.
  Now: the *canonical* holdout was never run and was lost still sealed; the replication
  traverses that calendar on re-collected data with the frozen config (disclosed on the
  slide-18 card); the live forward test is named as the cleanest unbiased read left, and
  it replaces the holdout in the slide-21 falsifiers and the slide-22 close.
- Slide 15's beta sentence corrected (fold betas are small and **straddle zero** —
  +0.035/−0.027/+0.052 — they do not "wander around 0.05"); slide 12's "slide 16
  reconciles" pointer corrected (slide 16 labels its basis; A3 does the reconciling);
  slide 17 now says "documented **10-asset** basis" so it can't read as contradicting
  slide 13's 18-asset headline; slide 25 says "n = 200 **trials**" (kills the verbal
  collision with slide 13's n=200 observations); slide 13's power claim softened to
  CLAUDE.md's actual statement (minimum detectable Sharpe, not "indistinguishable from
  zero"); slide 20 states 306-of-307 alignable weeks and scopes net-of-costs to the PRISM
  input; slide 18's CPCV card tagged documented with the 1.24 coincidence noted; slide 6's
  kill list completed with variance_ratio; slide 4's options Feeds marked "TF wired,
  pending"; A3's figure box now tags MaxDD −14.8% as **daily basis**.
- Layout root cause eliminated: the footer moved from 0.28in to 0.12in from the page
  bottom (plus two figure trims), so no footer sits inside any takeaway box on slides
  15/20/25/26/28 — verified on the re-rendered pages.

## Conventions (single source of truth)

| Quantity | Documented (canonical) | Reconstruction (log) | Reconstruction (simple / PM) |
|---|---|---|---|
| PRISM Sharpe | 1.24 | 1.43 | 1.51 |
| BTC B&H Sharpe | — | 0.59 | 0.92 |
| PRISM MaxDD | −8.0% (daily) | −14.8% daily | −12.9% weekly |
| Bootstrap 95% CI | [0.50, 1.95] | [0.73, 2.13] fixed-block / [0.74, 2.12] stationary | — |
| Realized vol | ~16% | 19.9% | 20.2% |

Sharpe everywhere = mean/std·√52, no risk-free deduction. Log-weekly is the project-internal
convention; simple-weekly is used only in the PM blend layer (industry-standard for blending).
