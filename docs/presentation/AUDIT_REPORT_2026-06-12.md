# Re-Audit Report — 2026-06-12 (post-accessibility-rework)

Full honesty + visual-design sweep of `deck.html` (28 pages), the 11 embedded figure
PNGs, `narration.md`, and `NUMBERS_PROVENANCE.md`, run after the 2026-06-12
accessibility rework (slides collapsed/renumbered, plain-word formulas, appendix
A5–A8, sentence-case mandate). Prior audit: `AUDIT_REPORT.md` (2026-06-11).

**Method.** Five tracks: (1) number-consistency matrix — every quantitative claim in
the deck checked against `data/*.json`, code ground truth (`templates.py::SCALAR_MATRIX`,
`costs.py::DEFAULT_COST_BPS`, book `PRIOR_WEIGHTS`, `pipeline_v4.py::ic_curation_threshold`,
`paper_trading_config.yaml`), and `NUMBERS_PROVENANCE.md`, with derived numbers
recomputed in Python; (2) figure forensics — every annotation in the 11 embedded PNGs
transcribed at zoom and cross-checked against its JSON and generating script;
(3) narration diff — every voiced number vs the slide it narrates, plus the timing claim;
(4) visual/design pass over all 28 rendered pages (two independent reviewers);
(5) adversarial verification — every candidate finding independently re-verified at
source + render before classification. Findings classified ERROR / CONVENTION /
NEGLIGIBLE / FALSE POSITIVE.

---

## A. What reconciled cleanly (no action)

Every load-bearing number verified exactly against its source. Highlights:

- **Slide 7/8 authority matrix** = `SCALAR_MATRIX` exactly (1.20/0.50/0.30 ·
  0.60/1.10/1.20 · 0.90/1.00/0.80); slide-8 prose multipliers match the matrix.
- **Slide 13 WFCV table** — all 24 cells match `documented_s32.json::wfcv_10asset_causal`
  (Sharpe, CAGR, MaxDD, Sortino, Calmar, α, β, hit rate; rounding correct everywhere).
  Figure title "mean 1.17 · aggregate 1.14 over 159 OOS weeks" recomputes exactly.
- **Slide 15 statistics table** — all 8 rows match `stats_suite.json` (1.43/t 3.82,
  PSR 99.98%, α 22.0%→+22%/t 3.06/β 0.047→0.05/R² 0.0196→0.02, SPY row, Q5−Q1
  +0.80%/t 2.60/2,219 days, skew 0.396→+0.40, kurt 2.126→+2.1, hit 60.9%, DSR
  σ-sensitivity p=3.9e-07→p<0.001 at σ=0.3, fail at σ≥0.5).
- **Slide 18 PM numbers** — blends (0.75→0.99→1.23; BTC 0.92→1.04), correlations
  (+0.142→+0.14, +0.038→+0.04), tail (median −2.0% verified as the median of the six
  weeks; worst −3.54%→−3.5%; mean +0.51%→+0.5%; the +12.57%→+12.6% carrier week),
  306-of-307 weeks — all match `pm_analysis.json`.
- **Kill-count arithmetic** — slide 6's "11 signals killed" = A5 (2: tsmom_63d,
  xsmom_21d) + A6 (6: fear_greed, oi_exhaustion, 3 v2-addendum, variance_ratio) +
  A7 (3: funding_carry, oi_carry_pressure, cme_basis), all verified zero-weight in
  the three books' `PRIOR_WEIGHTS`.
- **Feature counts** — TF 10 nonzero weights = "8 + two 0.05 macro tilts" ✓; CT 8 active ✓;
  FC "6 of 10 (3 killed + 1 stub)" ✓ — exactly per code.
- **Cross-slide references** — every in-text slide pointer correct after the renumbering
  (11→15, 12→18, 14→15, 15→17, 17→13/15/A2, 16→A8, A4→A2). Footers 1–28 sequential;
  kicker numbering and agenda↔section mapping consistent; breadcrumbs on 5–11 with the
  correct chip active.
- **Other verified claims**: "11 sources" = `FETCHER_REGISTRY` count (11); pairwise
  corr ≈ 0.10 = documented 0.0957 (v5_baselines); IC floor 0.08 =
  `ic_curation_threshold` default; −25% kill switch = `kill_switch_max_dd`; CUSUM
  0.06→0.08 = `regime_conditional_cusum`; "halved the Sharpe" = 1.04→0.54 universe
  sweep; cost drag 0.26 = 1.687−1.426; fundamental-law ceilings 0.065·√520 = 1.48 and
  0.05·√936 = 1.53, "both ≈ 1.5"; "<16% up-capture" = 15.77% (true); |β| ≤ 0.18 figure
  claim = max |β_spy| 0.177 (true); leak −38% = 1−1.0441/1.6816; replication −31% =
  1−1.4261/2.0658 (deck quotes the pair, not a percentage — correct); f01 metrics line,
  f08 sweep values, f04_bars, f10 CI labels, quintile bars, f13 ICs/t-stats — all match
  their JSONs.

## B. Errors found and FIXED

| # | Where | Finding | Fix |
|---|---|---|---|
| 1 | `f16_pm_blend.py` → slide 18 | Drawdown annotations (−21/−17/−75/−63%) and tail title (median −2.0%, worst −3.5%) rendered ASCII hyphens, inconsistent with true-minus ticks in the same chart | Wrapped in `style.m()`; regenerated |
| 2 | `f16_pm_blend.py` → slide 18 | Two tail weeks both labeled "May '21" (2021-05-16 and 2021-05-23) — ambiguous | Tick format now "%b %d / 'yy"; regenerated |
| 3 | `f13_signal_stats.py` → slide 16 | Panel-1 y-label lowercase ("time-series Spearman IC…") — violates the sentence-case mandate | Capitalized; regenerated |
| 4 | `f09_alpha_character.py` → slide 14 | Legend entries "vs BTC"/"vs SPY" lowercase in panels 1–2 | "Vs BTC"/"Vs SPY"; regenerated |
| 5 | `f08_cost_sensitivity.py` → slide 11 | Y-axis title set in code but **clipped off-canvas** (left margin 0.07 too small for the exact-canvas export); top-left annotation crowded the 1.75 tick | Margin 0.07→0.12; 0× annotation pushed right (ha="left", +12pt); regenerated — label now renders |
| 6 | Slide 12 + slide 18 glossary + narration §12 | BTC benchmark "0.59 over the same years": the artifact is log-weekly on the **full** 2019-11→2026-01 history (W-FRI, 323 wk). Aligned to the strategy's exact 307 weeks it is 0.61 (W-FRI) / 0.64 (W-SUN, the strategy's own anchor) — the stated 0.59 understated the benchmark by ~0.05, in PRISM's favor | Now "≈ 0.6 (0.59–0.64 depending on exact window alignment)"; slide 18 reads "≈ 0.6 there"; narration says "about zero-point-six"; provenance row added with the full computation. Conclusion unchanged at any value in the range |
| 7 | Slide 17 DSR card | "Try 200 configurations … using our logged trial registry" conflated the DSR's assumed n (200) with the registry count (183) | Card now states both explicitly: "Assessed at 200 assumed trials, above the 183 logged in our registry" (matches the narration, which was already precise) |
| 8 | Slide 20 | Appendix list wrapped with an orphaned "·" starting line 2 | Explicit line break: 3 + 3 items per line |
| 9 | `narration.md` header + §1 | "~1,540 words ≈ 9.6 minutes" stale (actual 1,580 ≈ 9.9 min @160wpm); §1 said "next nine minutes" | Header now 1,580/9.9; §1 says "ten minutes" |
| 10 | Slide 25 (A5) | TF's never-activated GARCH model stub undisclosed while A7 discloses FC's equivalent stub — inconsistent disclosure granularity | One-line parenthetical added to the A5 glossary |
| 11 | `deck.html` comments | 9 HTML section comments carried stale pre-rework numbering (non-rendering) | All 28 renumbered to match rendered pages |
| 12 | `NUMBERS_PROVENANCE.md` | Said "pptx"; 11 rows referenced pre-rework slide numbers (slide 9→11, 19→18, 2→3, A5→A4, etc.); "−24.3%" for BTC worst-6 mean (JSON: −24.247→−24.2%); no row for the ≈250-weeks claim | All corrected; three rows added (≈250 weeks = 80% IS pool of ~310; BTC window/anchor caveat; bootstrap-CI seed note); re-audit banner added |

All five touched figures regenerated, PDF re-rendered (28 pages), slide JPGs
regenerated, and every changed page visually re-verified.

## C. Convention differences — explained, materiality-rated (no fix needed)

| Item | Explanation | Materiality |
|---|---|---|
| A3 bootstrap CI "[0.73, 2.13]" vs `validation_gates.json` [0.742, 2.120] | Same method (fixed-block 6w, 10,000 reps) on the same 307 weekly returns; the figure recomputes at render time with seed 42, the gates artifact came from a separate run. Slide text matches the figure it captions. | **Negligible** (Δ 0.01 on both bounds = bootstrap sampling noise). Documented in provenance. |
| 1.24 (slides 12/17) vs 1.43 (slides 11/15/21–23) vs 1.5 (slide 18) | Documented-vs-reconstruction datasets (1.24 vs 1.43, labeled on-slide and reconciled in A2) and log-vs-simple weekly returns (1.43 vs 1.51, named in the slide-18 method note). | Material gaps, **fully labeled** — the deck names the basis at every occurrence; narration voices the 1.24↔1.43 reconciliation on slide 12. |
| MaxDD −8.0% (slide 12, documented daily) vs −14.8% (A2, reconstruction daily) vs −12.9% (slide 18 input, weekly) | Different dataset and different sampling basis; A2/A3 label theirs. | Labeled; consistent with the conventions table in `AUDIT_REPORT.md`. |
| WFCV mean 1.17 (deck) vs CLAUDE.md "mean 1.26 (2023/24/25)" | Different artifacts: the deck uses the S32 documented 10-asset 3-fold record (2022/23/24, `documented_s32.json`); the CLAUDE.md line describes a different fold set. Deck is internally consistent and labeled "documented 10-asset record." | No deck change. CLAUDE.md's line is the outlier — worth a doc-side reconciliation someday. |
| Trial counts 147 / 183 / 200 | ~147 unique configs at S31; 183 registry rows total; DSR deliberately assessed at a conservative n=200. Slide 17 + narration now both state 200-vs-183 explicitly. | Resolved by fix #7. |

## D. False positives dismissed during adversarial verification

1. **"−38% haircut uses a hyphen" (slide 21)** — false: the embedded figure is
   `f04_bars.png` from `f15_chart_only_exports.py`, which wraps the annotation in
   `style.m()`; render verified true-minus. (The reviewer had read the *orphaned*
   `f04_leak_story.py`.)
2. **"−1.24 label collides with a tick" (slide 13 figure)** — false at full
   resolution; ticks point outward (style.py default) and the label is clear. JPEG
   compression artifact at thumbnail size.
3. **"Formula box teal on slide 10 but blue on 3/9"** — false: all three are
   `var(--mint)` in source; perceived difference is antialiasing/JPEG chroma at
   different font sizes.
4. **"Bitcoin/bitcoin inconsistent"** — false: the deck consistently capitalizes at
   sentence start and lowercases mid-sentence (common-noun house style; narration
   matches).
5. **Numerals starting sentences/cells ("956 unit tests…", "8 features active")** —
   the sentence-case mandate governs letters; numerals are conventional.
6. **A8 underbrace labels lowercase** — standard math-annotation register; intentional.

## E. Open recommendations (judgment calls — not applied)

1. **f16 panel 1–2**: the 30%-sleeve endpoints (blend Sharpe ≈ 1.44 / DD ≈ −15%) are
   unannotated while mid-curve points are labeled — annotating the endpoint would
   strengthen the monotonicity story.
2. **f13 panel 3**: legend box sits inside the plot over data ink — could move outside.
3. **Slide 13**: figure annotation arrow crosses the SPY bar; table's first header
   cell is empty (could read "Metric").
4. **Slides 17/27**: card grid / 6-row table leave a noticeable empty band above the
   footer (vertical imbalance vs sibling slides).
5. **Orange semantics**: CT-book amber (#D97706) vs BTC orange (#F7931A) are distinct
   tokens by design, but a cold viewer may briefly carry "orange = contrarian" from
   section 01 into the BTC bars of section 02. The legend labels resolve it; a
   one-word voice cue ("orange is bitcoin here") would remove all doubt.
6. **Quintile chart (slide 15)**: Q4 (+0.42%) dips below Q2/Q3 — the deck's precise
   claim (Q5−Q1 spread, t=2.60) is accurate and the dip is honestly displayed, but
   have a prepared answer for "why isn't it monotone?" (per-date quintiles on 18
   assets are noisy at mid-ranks; the tails are where the forecast separates).
7. **Slide 12 hero density**: the Sharpe descriptor now carries the window-alignment
   parenthetical; if it feels heavy on camera, the parenthetical could move to the
   provenance glossary box below.

## F. Post-fix verification

- 4 figure scripts patched, 5 PNG regenerations (f08, f09, f13, f16 ×2), all verified
  at full resolution.
- `node render_pdf.mjs` → 28 pages; `pdftoppm` JPGs regenerated.
- Every changed page (11, 12, 14, 16, 17, 18, 20, 25) re-read at render: fixes
  present, no new layout regressions (slide-18 bottom card intact, slide-12 heroes
  fit, A5 glossary fits).
- Narration word count re-verified after edits: 1,581 ≈ 9.9 min @160wpm — header
  claim accurate.

---

# Addendum — second pass, 2026-06-12 evening (small-account removal + content backfill)

User-directed change: remove all small-account/retail framing; focus purely on
strategy process and backtest performance; backfill freed space with substantive
content. Verified by a 3-agent workflow (residual sweep / layout / adversarial
fact-check of new claims).

## Removals
- Slide 10 "Small-account realism" row ($50 ticket, $10–25K retail account) — deleted.
- Slide 18 context: "at the strategy's stated retail capacity, not an institutional
  capacity claim" → "not a capacity claim".
- Slide 3: "nano perps / Coinbase's small-size contract" → "perpetual futures".
- Slide 5 honesty note: "Nano perps launched mid-2025" → "The execution venue's
  perpetual contracts launched mid-2025" (data-provenance disclosure preserved).
- Narration §10: "Hard caps keep it honest for a small account" → concentration/
  leverage framing.
- Residual sweep verdict: CLEAN — remaining "US accounts" (geo-block, data
  provenance), "my own brokerage setup" (platform close), and Kraken funding-cadence
  mentions are legitimate non-retail content.

## Additions (each adversarially fact-checked before inclusion)
- Slide 10 rebuilt: six process rows (was four). New: "Hard caps, not preferences"
  (verified: constructor.py clips per-asset at 0.30 then rescales gross to 2.0×;
  empirically max gross in is_backtest.json = 2.000 exactly); "Long/short by
  construction" (verified: net_exposure mean −0.023, 100% of days |net| < 0.5, ±20%
  hard net cap; same claim as A4); Parkinson row promoted from the mathnote.
  `.construction` margins 0.85in → 0.34in to hold six rows; renders clean.
- Slide 17: new "Replicated:" rulebar — CPCV/walk-forward/bootstrap re-run June 2026
  (verified: 15/15 paths positive, 4/4 folds positive incl. new 2025 fold at 1.187,
  CI lower 0.742 > 0). Also fixes the dead-space imbalance flagged in §E.
- Narration §17 voices the replication; §10 voices caps + near-zero net.

## Errors CAUGHT by the fact-check workflow and fixed (both pre-existing — they had
## survived the 2026-06-11 audit and this morning's re-audit)
1. **Carry mechanism misdescribed (slides 3, 6, narration §3).** The deck said
   "PRISM holds spot and shorts the perpetual against it: direction nets out" — a
   same-asset cash-and-carry pair. The system holds ONE signed weight per asset
   (spec line 107 "No spot book. Positive weight = long perp. Negative weight =
   short perp"; constructor returns a single Series; engine routes one leg by sign).
   A carry position is single-leg; direction nets out at the PORTFOLIO level, not
   per asset. Rewritten: "takes whichever side of each contract collects the
   payment — usually short — and the portfolio's offsetting legs keep net market
   direction near zero"; slide 6 FC trades line now "Mostly short perpetuals where
   funding is richest; direction offsets at the portfolio level, not per asset."
2. **Parkinson "reacts ≈ 5× faster" (slide 10, narration §10).** The documented
   claim (features.py, CLAUDE.md, Parkinson 1980) is ≈ 5× higher *statistical
   efficiency*, not reaction speed — and the pipeline uses a fixed 21-day window.
   Rewritten to the efficiency claim on the slide; narration says "a day's range
   carries about five times the statistical information of a single close."

## Residual nits (accepted)
- Slide 10 right-column row tops sit ~15px lower than left (one title wraps) — cosmetic.
- Slide 18 method card ends ~18px above the footer — tight but clear.

Narration after all edits: 1,640 words ≈ 10.2 min @160wpm (header updated).
PDF re-rendered (28 pages), slide JPGs regenerated, changed pages (3, 5, 6, 10, 17,
18) visually re-verified.

---

# Addendum 2 — data refresh to current window (2026-06-12, late evening)

User-directed: re-run every re-runnable number on data through today; add rows/columns
for the new data. User-confirmed: documented record stays as the labeled anchor
(it cannot be re-run — original machine lost); reconstruction numbers refresh; WFCV
replication gains a labeled partial-2026 fold.

## What was done
1. Top-up incremental backfill (free APIs) → store current through 2026-06-11/12.
   Verified `recession_prob` staleness (72d, monthly FRED) is inert — the CT
   "recession_momentum" feature computes from VIX+DXY, not that table.
2. `dump_results.py`/`dump_stats.py` END: 2026-01-01 → 2026-06-13 (the only reason
   the old numbers stopped at 2025-12-21). Added the 5th WFCV fold (test 2026 YTD)
   and a `btc_metrics_aligned` benchmarks block (W-SUN, strategy's exact weeks).
3. Full pipeline + stats + PM re-run; 7 figures regenerated; deck, narration,
   provenance updated; PDF re-rendered.

## New reconstruction window: 2020-02-09 → 2026-05-31 (330 weekly obs)
Old → new headline moves (all reported as-is): Sharpe 1.43→1.37 · CAGR 32.9→33.2% ·
MaxDD −14.8→−18.7% (2026 H1 drawdown) · Calmar 2.22→1.77 · cost drag 0.26→0.24 ·
leak pair 2.07→1.43 ⇒ 2.00→1.37 (−32%) · CPCV 15/15 mean 1.45→1.36 · PBO 0.50→0.25
(now passes even the strict bar on this basis; documented 0.375 FAIL stays primary) ·
bootstrap CI [0.74,2.12]→[0.68,2.08] (f10 seed-42: [0.66,2.08]) · BTC aligned 0.56 ·
hit rate 60.9%→58.8% (now below the red-flag line; both reads disclosed on slide 15) ·
skew +0.40→+0.11 · Q5−Q1 0.80→0.72%/7d (t 2.50, 2,380 days) · FC tier-1 IC
0.025→0.010 (t 0.6 — not significant on this window; disclosed in provenance) ·
PM: standalone 1.51→1.47, 60/40 blend 0.79→1.04→1.28→1.47, tail median −2.0→−1.6%,
worst −3.5→−4.2%, carrier week +12.6→+9.6%.

WFCV replication (18 assets): +1.61 / +2.04 / +1.50 / +1.19 / **+1.51 (2026 YTD,
24 wk, PARTIAL)** — all five folds positive.

## Rows/columns added
- Slide 13: replication strip (mini-table, 5 fold columns incl. 2026 YTD*).
- Slide 15: VaR/CVaR(95%) row; PSR>1.0 (81.9%) added to the PSR row detail.
- Slide 18: AGG correlation (−0.02) added; f16 gained 30%-endpoint labels.
- Slide 12: exact aligned BTC benchmark (0.56) replaces the "0.59–0.64" hedge.

## Why pre-2026 path values moved (investigated, explained)
The top-up backfill re-upserted FULL CoinMetrics (MVRV/NUPL) and Deribit (DVOL)
history (~3,200 rows each) — upstream revisions shifted CT-book signals, hence
path-level numbers (e.g. the 2021-05-16 tail week +12.6%→+9.6%). The pipeline
itself is deterministic (HMM restarts use fixed seeds 0..19). Same six BTC
worst-weeks; structural conclusions unchanged.

## Verification
- Documented-values guard: slide-12 heroes, slide-13 documented table, slide-17
  pills — **byte-identical** to the pre-refresh snapshot.
- 38/38 deck-text checks against new JSONs pass; zero stale old-window values.
- Independent agent verified all 9 changed pages against the JSONs (including an
  exact reproduction of f10's seeded bootstrap CI) — zero critical findings.
- `documented_s32.json` corroboration sub-block annotated as superseded by the
  refreshed leak_ablation.json (it retains the 06-10 run for the record).
- Narration: 1,685 words ≈ 10.5 min @160wpm; header updated.

## Accepted nits
- Slide 13 footnote wraps with a short last line; "−1.24" label sits near the plot
  edge (legible). Slide 23's figure CI [0.66, 2.08] vs validation artifact
  [0.68, 2.08]: seed/method noise, labeled "≈", both documented in provenance.

---

# Addendum 3 — slides 12–16 explicitly carry 2025/2026 (2026-06-13)

User: "slides 12–16 need to show the 2025, 2026 numbers or have them incorporated."
Mapped the gap: 15 (full 330-wk sample) and 16 (rolling IC) already ran through
May 2026; 13's replication strip already showed 2025/2026 Sharpe; 12 and 14 were
the real gaps. User-confirmed: rebuild slide 14 on the 5-fold reconstruction basis;
leave 15/16 as-is.

## Changes
- **Slide 12:** added a full-width "Refreshed to current data" band — Sharpe 1.37 /
  CAGR 33% / MaxDD −19% over 330 weeks through May 2026 (2025 + 2026 H1 included).
  Documented heroes (1.24 / 24.3% / −8.0%) unchanged — verified byte-identical.
  Scoped `.headline12` CSS tightened hero spacing so the band clears the footer
  (first render clipped it; refixed and re-verified).
- **Slide 13:** added an OOS CAGR row to the replication strip (+32/+61/+29/+18/+21%,
  2022→2026 YTD) so 2025/2026 show in two metrics, not just Sharpe.
- **Slide 14:** rebuilt `f09_alpha_character.py` from the documented 10-asset 3-fold
  (2022/23/24) to the **18-asset reconstruction 5-fold (2022→2026)**, reading
  `wfcv_18asset.json` active metrics. Story holds: positive alpha every fold
  (+18/+60/+19/+12/+16% vs BTC), BTC beta near-zero every fold (|β| ≤ 0.15),
  down-capture negative every fold.
- **Slides 15, 16:** unchanged — already through May 2026.

## Honesty flag (surfaced to user before the change, applied on-slide)
The 24-week **2026 partial fold shows an elevated SPY beta ≈ 0.48 (R² 0.27)** — it
breaks the old "|β| ≤ 0.2 vs both benchmarks" claim. Not hidden: the beta-panel bar
is annotated "24-wk partial," the panel subtitle reads "BTC beta near-zero every
fold; SPY tight but for the 2026 partial," and the slide-14 glossary states the
≈0.48 SPY beta explicitly as a noisy short-sample caveat. The 2023 alpha of +60%
reflects that fold's 60.9% OOS CAGR (Sharpe 2.04, single 53-week recovery fold) —
shown as-is.

## Verification
- Documented-values guard (slide-12 heroes, slide-13 documented table, slide-17
  pills): **byte-identical** to the snapshot.
- 13/13 new-content checks pass; no stale slide-14 framing remains.
- Slide 14 chart values cross-checked against `wfcv_18asset.json`; slides 12/13/14
  visually verified at render (slide 12 band fits, no clip).
- Narration §12/§14 updated; 1,730 words ≈ 10.8 min @160wpm (header updated).
