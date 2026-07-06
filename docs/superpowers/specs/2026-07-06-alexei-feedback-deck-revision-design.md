# Alexei feedback — deck revision design (2026-07-06)

**Context.** Alexei Smirnov (cc Gordon) reviewed `docs/presentation/PRISM_alpha_research.pdf`
and sent five comments. Talk is within a few days. This spec defines exactly what changes,
where, and what new analysis runs. Audience register per memory: quant PMs, rigor-as-pitch;
the Q&A landmines are the real pitch surface.

**Scope decided with Drew (2026-07-06):**
- Deliverables: deck + cue-card edits, plus the two execution analyses explicitly selected
  (window-volume impact recalc, bid-ask bounce target test).
- OUT of scope: reply email to Alexei/Gordon; honest-basis 25-asset universe rerun;
  full narrative restructure.
- Sequencing: **edits first** (shippable deck within a day), analyses in parallel; every
  analysis-dependent line has a text-callout fallback so the deck is never blocked on a script.

---

## C1 — Slide count (comment 1: "22 is a lot for 12 minutes")

Decision: **relabel + light trim** (not a restructure).

1. `deck.html` has 18 `<section class="slide">` elements; the PDF page count is what Alexei
   counted as 22 (appendix pages included). First step: render the PDF and confirm the actual
   page count and which pages are appendix.
2. Add an explicit presented/backup boundary: the appendix divider slide (line ~912) gains a
   line to the effect of "The 12-minute talk covers slides 1–N. Everything after this divider
   is backup for Q&A — not presented." Optionally mirror a slide-count note on the title slide.
3. Verify the two near-duplicate "learned layer" slides ("The learned layer: a near-orthogonal
   complement to the books" vs "A learned layer: near-orthogonal, regime-routed") — 20 h1
   titles vs 18 sections suggests one is already commented out. If both render, keep one.
4. Trim at most 1–2 main slides by merging, chosen with Drew during implementation (the
   results-slide split was deliberately iterated recently — do not silently undo it).

## C2 — "net = 0 * gross <= 2x" (comment 2)

Root cause found: `net ≈ 0 · gross ≤ 2×` — the middot separating two independent constraints
reads as multiplication in the PDF. Mechanical fix at all three sites:

- Pipeline diagram node, `deck.html:439` → "dollar-neutral (net ≈ 0), gross ≤ 2×"
  (or comma-separated compact form fitting the node).
- Hard-caps row, `deck.html:632` → same treatment.
- Optimizer constraint list, `deck.html:1060` → replace `·` separators inside the `s.t.`
  list with commas: `s.t. vol ≤ σ*, gross ≤ 2×, per-asset ≤ 30%, net ≈ 0, Σ Ledoit–Wolf`.
- Sweep the whole deck for any other middot adjacent to math symbols that could misread
  as multiplication.

## C3 — Forecast window & regression targets (comment 3)

Currently only in the appendix (per-book IC horizons) and the ML slide. Add one explicit
statement to the main flow — on the feature-engineering slide (near the IC SCREEN node,
`deck.html:491`) or the combination slide, whichever fits:

> "The books forecast **next-7-day cross-sectional returns** (rank IC; features evaluated at
> per-book IC horizons of 7/14/21 days), rebalanced weekly. The books are IC/rank-scored,
> not regressions; the one fitted model — the appendix ML layer — regresses next-day
> vol-scaled, cross-sectionally demeaned returns (ridge)."

Exact wording to be tightened at implementation; the load-bearing facts are: horizon = 7d
cross-sectional, weekly rebalance, rank-IC not regression for the books, ML target stated.
Mirror one line in the cue card talk track.

## C4 — 18-asset universe (comment 4)

Decision (Drew, after verification of the record): **no funnel story on slides.** Reviewers
care about the final tradable products. One number — **18** — everywhere.

Verified facts (for the cue card, not the slides): universe = `PHASE1_SYMBOLS` (10, CFM) +
`PHASE2_SELECTED` (8 of the 15 Kraken-perp-tradable `PHASE2_ALL` candidates, ranked by total
positive per-asset IC; universe size chosen where IS Sharpe peaked across
10/13/15/18/20/25-asset configs — session_32 record). Post-audit, per-asset book IC curation
inside the pipeline is causal/point-in-time, so a wrongly-admitted asset is automatically
de-weighted toward zero.

Slide changes:
1. Sweep deck for any 15/25/10+8 mentions — none should remain on any slide.
2. Data slide gains a one-line criteria statement, as properties of the final set.
   **Wording guardrail:** say "18 perp-tradable assets" (true of all 18), never "the 18
   assets with tradable perps" (implies exhaustiveness; falsifiable — more perps exist).
   Two variants for Drew to choose at review:
   - **Variant A (recommended):** "Universe: 18 perp-tradable assets on US-accessible venues
     (Coinbase CFM / Kraken Futures) — full-history data coverage across the feature
     families; admitted by per-asset IC screen."
   - **Variant B:** same line without the IC-screen clause.
   Rationale for A: Alexei's comment literally asks for the selection criteria; a
   tradability-only answer leaves his "vibes" concern intact for anyone who knows the venues
   list more than 18 perps.
3. Cue card gets the full honest Q&A entry regardless of variant: two-stage story
   (instrument-defined candidate set → IC-screened admission), the size-by-Sharpe fact if
   probed, the causal-curation defense, and the caveat that the 25-asset blanket numbers
   (0.54 vs 1.24) are on the old pre-audit basis — no honest-basis 25-asset run exists.

## C5 — Bid-ask bounce, volume, VWAP (comment 5)

Already in place: fee + ½-spread + √-impact cost model calibrated on a real book walk;
2-hour VWAP replay on real 5m data (~6 bps/trade ≈ 0.06 Sharpe) via
`scripts/presentation/exec_vwap_fill.py`; lag sensitivity via `exec_lag_sensitivity.py`.

Three additions (all selected):

1. **Explicit callouts on the cost slide (immediate, no new numbers).** State plainly:
   fills are modeled as instantaneous at the daily close; the √-impact denominator is
   **daily ADV**, which overstates available volume for a ~2-hour execution window; the
   VWAP replay is the measured mitigation. This is exactly the "call this out explicitly"
   option Alexei offered.
2. **Window-volume impact recalc (new script, builds on `exec_vwap_fill.py` scaffolding).**
   Re-charge the √-impact term against the ~2-hour execution-window quote volume from the
   Binance 5m lake instead of daily ADV; report the net-Sharpe delta on the $1MM basis and
   the shifted capacity curve. One number updates the cost slide (and its caption).
   Fallback if the lake windows are incomplete: keep callout #1 and say the recalc is running.
3. **Bounce target test (new script).** Re-evaluate the headline cross-sectional stat
   (Q5−Q1 = +1.18%/7d, t≈2.85; quintile monotonicity) with targets computed on
   next-open-to-next-open and window-VWAP-to-window-VWAP returns instead of close-to-close,
   split majors vs wide-spread alts. One line lands on the predictive-stats slide
   ("headline stat is (in)sensitive to bounce-robust targets: X") + a cue-card Q&A entry.
   Fallback: cue-card-only verbal answer.

Both scripts follow the existing exec-script guardrails: returns-level, no canonical-code
change, reconstruct-and-verify baseline (corr > 0.98) before applying the perturbation,
deck-basis Sharpe conventions (W-SUN + [::7] native).

## Cue card + rebuild + housekeeping

- `cue_card.md`: update slide-count/timing line; add/extend Q&A landmines (universe criteria
  per C4; bounce and ADV per C5); add the forecast-horizon line to the talk track.
- Rebuild `PRISM_alpha_research.pdf` and the cue deck (`make_cue_deck_pdf.py`); visually
  verify every changed slide via `_shot.mjs` before declaring done.
- Housekeeping: remove or archive untracked strays `deck 2.html`, `deck 3.html` so a stale
  file can't be exported by mistake.

## Acceptance checklist

- [ ] PDF page count confirmed; presented/backup boundary explicit on the divider
- [ ] No middot-as-multiplication readings remain near math
- [ ] Forecast horizon + target statement present in the main flow
- [ ] "18" is the only universe number on any slide; criteria line in chosen variant
- [ ] Cost slide carries the close-fill + daily-ADV callout
- [ ] Window-volume impact number on the cost slide (or fallback text)
- [ ] Bounce-robustness line on the predictive-stats slide (or cue-card fallback)
- [ ] Cue card updated (timing, landmines, talk track)
- [ ] PDFs rebuilt; changed slides visually verified
