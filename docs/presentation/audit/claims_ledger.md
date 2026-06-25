# Claims Ledger — PRISM Deck Audit (2026-06-11)

> **RESOLVED 2026-06-11:** all ❌ and ⚠ rows below were fixed or labeled in the same audit
> session — dispositions, materiality judgments, and the conventions table live in
> `../AUDIT_REPORT.md`. A final 4-agent fresh-eyes sweep over the rendered 28 pages then
> verified every fix present, found zero critical number errors, and its 21 residual
> findings (layout + labeling) were fixed in a closing round (AUDIT_REPORT.md §E). Post-fix corrections to this ledger's own expectations: the A4 CI
> expectation [0.89, 2.13] was itself stale (figure correctly shows [0.73, 2.13]); the f05
> table rows existed in intent but not in the rendered figure until re-applied; CT's
> multi-confirmation gate and the FRED-based recession feature turned out to be v3-legacy
> claims (removed); slide feature tables were rebuilt from code PRIOR_WEIGHTS.

Every numeric/verbal claim in `PRISM_alpha_research.pdf` (28 pages), its source, provenance
class, convention, and audit status. Statuses: ✅ verified · ⚠ caveat needed (convention/label)
· ❌ error (fix required) · ◻ pending verifier.

Provenance classes: **DOC** = documented S32 record (`documented_s32.json` + repo docs);
**RR** = re-run 2026-06 on re-collected data; **PM** = PM blend analysis (`pm_analysis.json`).
Conventions: LW = log-weekly returns; SW = simple-weekly; dD/wD = daily/weekly drawdown basis.

## Family 1 — Return-metric conventions (PRE-REGISTERED SUSPECTS)

| Claim | Slides | Value | Source | Conv | Status |
|---|---|---|---|---|---|
| PRISM Sharpe documented | 13,16ctx,18,20ctx | 1.24 | DOC is_18asset_causal | LW (canonical) | ✅ |
| PRISM Sharpe reconstruction | 16 | 1.43 | RR is_backtest | LW | ✅ (t_NW 3.82) |
| PRISM Sharpe recon (blends) | 20ctx "1.5" | 1.511 | PM standalone | SW | ⚠ convention gap vs 1.43 — label |
| BTC B&H Sharpe | 13 "0.59 identical window" | 0.59 | RR benchmarks | LW | ❌ window claim loose ("identical") + ⚠ convention clash with slide 20 |
| BTC B&H Sharpe (blend chart) | 20 fig | 0.92 | PM standalone | SW | ⚠ label so 0.59 vs 0.92 is explained |
| MaxDD documented | 13,21 | −8.0% | DOC | dD (canonical) | ✅ |
| MaxDD reconstruction (weekly) | 21 "−13%" | −12.9% | PM standalone | SW/wD | ⚠ basis label |
| MaxDD reconstruction (daily) | A3 fig box | −14.8% | RR is_backtest | LW/dD | ⚠ basis label (vs −13% on s21) |
| Realized vol claim | 21 "15–20% by construction" | recon 19.9 LW / 20.2 SW | RR | — | ⚠ at top edge — keep but verify wording |
| CAGR documented | 13 | 24.3% | DOC | — | ✅ |
| Calmar | 13 "2.4" | 2.43 DOC | DOC | — | ✅ |
| "across four years" | 13 hero3 | window 2020–2025 (~6y header) | — | — | ❌ inconsistent phrasing — fix |
| "~200 weekly obs" power claim | 13,19 | CLAUDE power analysis n≈200; canonical golden n=247 | DOC | — | ⚠ label as power-analysis basis |

## Family 2 — WFCV

| Claim | Slides | Value | Source | Status |
|---|---|---|---|---|
| Folds +0.90/+1.60/+1.01 | 14 fig, 18 | documented_s32 wfcv_10asset_causal | DOC 10-asset | ✅ |
| Mean fold 1.17, agg 1.14, 159 obs | 14 fig | same | ✅ |
| Retired "mean 1.26" appears nowhere | — | grep=0 | ✅ |
| Per-fold α/β/hit rows | 14 fig table | jensen_alpha_btc .172/.218/.046; beta .035/−.027/.052; hit 53/58/55% | DOC | ◻ verify fig vs JSON |
| "+19% while BTC −65%" | 14ctx, narration | CAGR_2022 18.6%; BTC −64.7% | DOC | ✅ (rounding fine) |

## Family 3 — Bootstrap / DSR

| Claim | Slides | Value | Source | Status |
|---|---|---|---|---|
| Documented CI [0.50, 1.95] | 18, A4 text | DOC bootstrap_weekly_ci | ✅ |
| A4 histogram CI (~0.89, 2.13) | A4 fig | RR seeded fixed-block on is_backtest LW | ⚠ TWO CIs on one page — method+data labels required |
| Stationary RR CI [0.74, 2.12] | (not displayed) | RR validation_gates | ✅ provenance only |
| DSR p = 0.016 @ 200 | 18 | DOC (CLAUDE) | ⚠ label "documented, measured σ across configs" |
| DSR p<0.001 (σ=0.3), fails σ≥0.5 | 16 | RR stats_suite sensitivity | ❌ "(appendix)" pointer dangling — no appendix covers it; fix pointer + label basis |

## Family 4 — Signals & features (MAJOR FINDINGS vs CODE)

Ground truth = `src/signals/books/{tf,ct,fc}.py` PRIOR_WEIGHTS (the code that produced the
documented results). The wiki page used to build the slides is S14-era and stale.

| Claim | Slide | Code truth | Status |
|---|---|---|---|
| TF "8 active features" header | 5 | 8 core active (tsmom_7d, tsmom_21d, oi_momentum, btc_leadlag, breadth, vol_dispersion, gex, cpv) + copper_gold & credit_spread at 0.05 | ⚠ header right, table wrong |
| TF table row tsmom_63d | 5 | **ABLATED (weight 0)** S15-4/S17-11 | ❌ remove or mark ablated |
| TF table row xsmom_21d | 5 | **ABLATED (weight 0)** S16-1/S17-10 | ❌ remove or mark ablated |
| TF macro tilts missing | 5 | copper_gold 0.05, credit_spread 0.05 ACTIVE (S32) | ❌ add (marked as 0.05 tilts) |
| CT "10 features" | 6 | **8 active**: mvrv(2), funding_extreme(2), dvol_fear(2), liq_cascade(2), funding_divergence(1), recession_momentum(1), iv_skew(1), pc_oi(1) | ❌ fix count + rows |
| CT row "OI percentile" | 6 | oi_exhaustion **ABLATED** S16-2 (anti-predictive in bulls) | ❌ |
| CT row "Fear & Greed" | 6 | **ABLATED** (IC −0.109; dvol_fear captures it) | ❌ |
| CT row "long/short extreme" | 6 | not in code — code has **funding_divergence** (XS) | ❌ replace |
| CT "≥2/10 must agree" | 6 | activation over ACTIVE features | ⚠ rephrase "≥2 active features" |
| FC "9 features" | 7 | **6 active**: persistence, relative_funding, funding_momentum, stability, vrp, term_structure | ❌ fix count + rows |
| FC row "funding carry — the core trade" | 7 | **ABLATED** (redundant with CT funding_extreme, IC −0.036) | ❌ core-trade framing must move to relative_funding |
| FC rows oi_carry_pressure, cme_basis | 7 | **ABLATED** | ❌ remove or mark |
| Options-dependent features (gex, cpv, iv_skew, pc_oi, term_structure) | 5,6,7 | code comments: "NaN in current backtest; ready for options data" | ⚠ footnote "wired, awaiting options-chain history" |
| Tier-1 TS IC 0.058/0.079/0.025 vs doc 0.052/0.099/0.043 | 17 fig | RR stats_suite vs v5_baselines | ◻ verify fig |
| "IC ≈ 0.05 × √(18×52) → Sharpe >1" | 17ctx | FL: 0.05×30.6=1.53; DOC version IC .065×√520=1.48 | ⚠ breadth basis differs (negligible: both ≈1.5) |
| Book pairwise corr ≈ 0.10 | 2 | DOC v5_baselines 0.0957 | ✅ |
| Orthogonality example ρ=−0.95 | (A1-era; check current) | fc funding_magnitude r=−0.951 | ✅ where used |
| IC horizons 14/21/7 | 5,6,7 | evaluate.py BOOK_IC_HORIZONS | ✅ (wiki's 5d is stale, code wins) |

## Family 5 — Trial counts

| Claim | Slides | Status |
|---|---|---|
| DSR @ 200 trials | 16,18 | ⚠ ceiling basis (CLAUDE: passes at n=200) — label |
| ~147 ledger at S31 | A2 ctx | ✅ |
| 183 registry rows / 42% keep | A2 fig+ctx | ✅ (registry: 183 rows, 77 keep = 42.1%) |
| Reconciliation sentence | A2 | ❌ add: 183 registry rows ⊃ ~147 unique configs at S31; DSR run at conservative n=200 |

## Family 6 — PM blends (verified by prior workflow; re-verify post-edit)

| Claim | Slides | Status |
|---|---|---|
| 0.75→0.99 (10%) →1.23 (20%); −21→−17 | 20 fig+ctx | ✅ (verified to 0.006; BTC-side exact) |
| Tail median −2.0 / worst −3.5 / mean +0.5 (one +12.6 wk) | 20 | ✅ |
| corr +0.14 BTC / +0.04 SPY | 20,21 | ✅ |
| 306 vs 307 alignable weeks | 20ctx | ✅ provenance'd (understates uplift) |
| Veto triggers −15/−25/13w/−11.7% | 21 | ✅ vs paper_trading_config.yaml |
| Rolling 26w corr −0.3..+0.5 | 21 | ✅ pm_analysis rolling series |
| "fires ~25% of time by chance at SR 1.2" | 21 | ◻ verify: Φ(−1.2/√52·√13)=Φ(−0.60)≈27% — "~25%" ok |

## Family 7 — Costs

| Claim | Slides | Status |
|---|---|---|
| 10–40bps per asset | 12 | ✅ costs.py (BTC/ETH 10, SOL/AVAX 25, LINK 40, fallback 20) |
| Sweep 1.69/1.43/1.16/0.89 | 12 fig | ◻ verify fig vs cost_sensitivity.json |
| Drag ≈ 0.26 | 12 | ✅ 1.687−1.426 |
| Funding ~90% of days | 2 | ✅ costs.py docstring (DOC claim) |

## Family 8 — Regime

| Claim | Slides | Status |
|---|---|---|
| Scalar matrix 9 values ×3 appearances | 2(no),8,9 | ◻ verify identical (8 table, 9 cards) vs templates.py |
| Occupancy 42/36/21 | 8,9 | ✅ wiki regime_layer |
| CUSUM 0.06→0.08 stress | 9 | ✅ pipeline default |
| HMM features: return, 30d vol, 20d autocorr | 8 | ⚠ S22 wiki says redesigned to 5 cross-sectional features — CLAUDE.md still says 3; resolve which the S32 run used (check src/regime/hmm.py build_hmm_features) |
| State semantics | 9 | ✅ templates.py comments |

## Family 9 — Leak

| Claim | Slides | Status |
|---|---|---|
| 1.68 → 1.04 = −38% | A1, 10ctx, narration | ✅ (1.0441/1.6816−1 = −37.9%) |
| Corroboration 2.07 → 1.43 (−31%) | A1 | ✅ |
| 956 unit tests stayed green | A1 | ✅ morning_report_s32 preflight |
| PBO 0.375 (18a causal) vs 0.500 (10a causal) usage | 18 vs prov | ✅ labeled correctly |

## Family 10 — Headline & validation cards

| Claim | Slides | Status |
|---|---|---|
| 1.24 / 24.3% / −8.0% / 2.43 | 13 | ✅ DOC |
| CPCV 15/15 mean 1.24 | 18 | ✅ DOC |
| FL ceiling ≈1.5 (IC .065) | (13 card removed? check) 17ctx | ◻ |
| A3 replication claims (15/15, all folds +, CI>0) | 26 | ✅ RR validation_gates + wfcv jsons (4/4 folds) |
| Holdout sealed | 18,21,22 | ✅ |

## Family 11 — Narration vs slides

◻ Full diff pending verifier (esp. slides 5/6/7 narration after feature-table fixes;
slide 13 BTC/window phrasing; FC "core trade" line).

## Family 12 — Staleness & references

◻ Verify: 12 referenced PNGs mtime ≥ generator script mtime; PDF newest; no orphan refs;
slide-number cross-references (10→"slide 18", 21→"slide 18") still correct after any edits.

---

## Re-audit 2026-06-12 (post-accessibility-rework) — closure

Full sweep documented in `../AUDIT_REPORT_2026-06-12.md`. Status by family:

| Family | Status 2026-06-12 |
|---|---|
| 1 Return-metric conventions | ✅ re-verified; BTC 0.59 window caveat found & fixed (slide 12/18/narration now "≈ 0.6, 0.59–0.64 by window alignment"; provenance row added) |
| 2 WFCV | ✅ all 24 table cells + figure title (mean 1.17 / agg 1.14 / 159 wk) exact vs documented_s32.json |
| 3 Bootstrap/DSR | ✅ A3 [0.73, 2.13] = f10 seed-42 recompute; vs validation_gates [0.74, 2.12] Δ0.01 = sampling noise (provenance row added). DSR card now states 200-assumed vs 183-logged explicitly |
| 4 Signals & features | ✅ A5–A7 counts exact vs PRIOR_WEIGHTS (TF 8+2 tilts, CT 8, FC 6/10); kill total 11 = 2+6+3 verified incl. ct.py variance_ratio; A5 now discloses the GARCH stub (parity with A7) |
| 5 Trial counts | ✅ 147/183/200 story now explicit on slide 17 and in narration |
| 6 PM blends | ✅ all blend/tail/corr numbers exact vs pm_analysis.json; f16 hyphens → true minus; May '21 ticks disambiguated |
| 7 Costs | ✅ sweep values exact; f08 y-axis label was clipped off-canvas — margin fixed, now renders |
| 8 Regime | ✅ matrix = SCALAR_MATRIX; CUSUM 0.06→0.08 = pipeline default; slide-8 prose multipliers match matrix |
| 9 Leak | ✅ 1.68→1.04 (−38%), 2.07→1.43; f04_bars annotation true-minus (false alarm on f04_leak_story, which is orphaned) |
| 10 Headline & validation | ✅ all cards re-verified; footers/kickers/breadcrumbs/cross-refs correct on all 28 pages |
| 11 Narration vs slides | ✅ CLOSED — full diff run; word count corrected (1,580 ≈ 9.9 min); §1 "ten minutes"; §12 BTC "about zero-point-six" |
| 12 Staleness & references | ✅ CLOSED — 11 embedded PNGs fresh (5 regenerated this audit); 7 orphaned PNGs (f02, f03, f04_leak_story, f06, f07, f12, f14_alpha_stats) confirmed unreferenced; deck.html comments renumbered; NUMBERS_PROVENANCE slide refs updated |

## Second pass 2026-06-12 (small-account removal) — deltas

| Claim | Change | Status |
|---|---|---|
| Carry mechanism (slides 3/6, narration §3) | "spot + short perp per asset" was WRONG (spec line 107: no spot book, one signed weight/asset) → rewritten as single-leg funding collection, portfolio-level netting | ✅ fixed, fact-checked |
| Parkinson 5× (slide 10, narration §10) | "reacts 5× faster" → "≈ 5× more statistically efficient" (matches features.py/CLAUDE.md/Parkinson 1980) | ✅ fixed |
| Caps row (slide 10, new) | 30%/2.0× enforced on finished weights — constructor.py + empirical max gross 2.000 | ✅ verified |
| Near-zero net row (slide 10, new) | net_exposure mean −0.023, ±20% hard cap, matches A4 | ✅ verified |
| Replication rulebar (slide 17, new) | 15/15 CPCV, 4/4 WF folds (2025: 1.187), bootstrap CI low 0.742>0 | ✅ verified |
| Small-account framing | zero residuals (3-agent sweep, deck + narration) | ✅ CLEAN |

## Data refresh 2026-06-12 (window → 2026-05-31, n=330) — deltas

All RE-RUN family values superseded; see NUMBERS_PROVENANCE.md (refreshed rows) and
AUDIT_REPORT_2026-06-12.md Addendum 2. Documented rows unchanged (guard: byte-identical).
Key new claims: BTC aligned 0.56 (benchmarks.btc_metrics_aligned) · WFCV 5 folds incl.
2026 YTD partial +1.51 · PBO re-run 0.25 (documented 0.375 FAIL stays primary) ·
hit 58.8% below red-flag (60.9% prior read disclosed) · FC tier-1 IC 0.010 (t 0.6) ·
VaR/CVaR row added · AGG corr −0.02. 38/38 deck-text checks + independent 9-page
verification PASS.

## Slides 12–16 carry 2025/2026 (2026-06-13)

S12: refreshed band 1.37/33%/−19% (330wk →2026-05) beneath unchanged documented heroes.
S13: replication strip gained OOS CAGR row (+32/+61/+29/+18/+21%). S14: rebuilt on
18-asset reconstruction 5-fold (2022→2026) — alpha + every fold, BTC β near-zero every
fold; HONEST FLAG: 24-wk 2026 SPY β ≈0.48 shown + annotated. S15/16 already →2026.
Documented guard byte-identical; 13/13 checks pass. See AUDIT_REPORT Addendum 3.
