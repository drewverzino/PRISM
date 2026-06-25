# Deck emphasis — ensemble-of-weak-learners design + research process

## Context
The PRISM video deck (`docs/presentation/deck.html` → `PRISM_alpha_research.pdf` + `narration.md`)
presents the strategy as a linear build (data → books → regime → combine → size → costs → results).
The user wants to **foreground two things the deck under-sells** for its goal — a Baruch MFE
"Fundamentals of Alpha Research" video that doubles as a quant-research **intern-screening** artifact:

1. **The novel design** — three deliberately-weak sub-books combining into one regime-gated forecast,
   i.e. an *ensemble of weak learners*.
2. **The research process** that produced it — how it was built, and how signals were vetted.

The ensemble material exists but is scattered (combination formula on slide 9, the Fundamental-Law
rationale on slide 16, the math on appendix A8); the research-process material is largely absent from
the main flow (a process slide was cut earlier). The video is ~8 min now; the brief allows 5–10.

**Scope agreed with the user:** reframe slide 9 **and add ONE** research-process slide (not a 2-slide
section; not reframe-only). The new slide covers **journey + signal-vetting only** (universe curation
dropped). The honesty/validation story (IC leak, gauntlet) stays where it is — *not* re-centered.

## Change 1 — Reframe slide 9 → "The novel design: an ensemble of weak learners"
Stays slide 9 (the COMBINE step of the breadcrumb). Current title "Three opinions, one forecast" is
re-angled; reuse the existing math-block + two-column accent-row layout (`deck.html` ~lines 414–435).

- **Lead claim:** the edge is the *architecture*, not any single signal. The three books are
  *deliberately weak* — each measured IC ≈ 0.05, near-useless alone — and become one forecast through
  two **causal routing gates**.
- **The two gates:** *regime authority* (`[Mπ]_b`, which book has theoretical edge in the current
  market state, from the fixed matrix) × *demonstrated skill* (`ω = IC⁺(data ≤ t)`, per-asset
  information coefficient, causal, floored at zero — no track record, no voice). Keep the formula
  block and the stress worked-example (trend +0.8 × authority 0.30 × skill 0.05 ≈ +0.012).
- **Why it works (pulled up from slide 16):** the **Fundamental Law of Active Management** —
  Sharpe ≈ IC × √breadth. Many weak, low-correlation learners over ≈ 936 bets (18 assets × 52 weeks)
  compound to a ceiling ≈ 1.5. This is the theoretical justification for combining weak learners
  rather than chasing one strong signal.
- **Novelty, stated honestly:** vs. blending signal families with *fixed* weights, PRISM routes
  authority by **regime** *and* by **measured skill** — both strictly causal. Keep the one-line
  pointer to the IC-leak story (→ appendix A1). Math reference stays appendix A8.
- **Placement of the "why it works" line:** render the Fundamental-Law statement (Sharpe ≈ IC × √breadth
  → ceiling ≈ 1.5) as a highlighted line directly under the formula block (or as one accent row),
  so design + rationale sit together. The four existing accent rows are re-angled to the ensemble
  framing; slide 9's existing IC-floor / "not every asset trades" point **stays** (the
  "10 → 25 dilutes, screen to 18" clause may be trimmed for focus but is not required to change —
  universe curation is only *dropped from the new process slide*, not removed from slide 9).

**Slide 16 ("Signal level") stays** as the measured EVIDENCE (per-book ICs really are 0.01–0.08; they
drift → authority re-earned monthly). Light reframe of its context to call back to "the weak learners
from the design slide." Do not duplicate the full Fundamental-Law statement on both — the *claim*
lives on slide 9, the *measurement* on slide 16.

## Change 2 — New slide after Costs (new slide 12) → "Research process: how the design was earned"
Inserted between current slide 11 (Costs) and current slide 12 (Headline) — *outside* the
DATA→…→COSTS breadcrumb, as the bridge from "what it is" to "does it work." Kicker
`01 · STRATEGY · RESEARCH PROCESS`. Two beats (no universe curation):

1. **Journey funnel** — visual = existing `figures/f07_iteration_funnel.png` (reads the live registry
   `autoresearch/results.tsv`): **183 experiments logged → 77 kept (≈ 42%) → 1 final configuration**,
   with "**105 discarded — negative results logged, not hidden**," plus the v3→v4→v5 timeline =
   "**32 documented research sessions**." (The "183 logged" ties to the DSR trial-count reference
   already in the deck — "200 assumed trials, above the 183 logged.")
2. **Signal-vetting gates** — native HTML cards/rows: every candidate signal must clear
   (a) orthogonality — |rolling-IC corr| < 0.70 with everything already in its book;
   (b) per-asset IC screen; (c) ablation. **11 signals were built, tested, and killed by the
   evidence**, each logged with its reason (detail in appendix A5–A7).

**Keep the two funnels distinct:** 183 *experiments/configs* (105 discarded) is the config-level
funnel from `f07`; "**11 signals killed**" is the signal-level vetting gate. Do not conflate them.

Takeaway rulebar: *"Most of what I tried did not survive — and that's the point."*

Figure note: `f07`'s `style.assertion_title(...)` is a no-op, so its internal title text does not
render — the visible content is the funnel, the "183 / 77 / 1" labels, the "105 discarded" annotation,
and the 32-session timeline. The slide's title + context are native HTML. Confirm it fits the new
slide's `.fig` height (use `FIGSIZE_WIDE`-shaped placement like other banner figures).

## Change 3 — Narration (`docs/presentation/narration.md`) — re-voice + extend
**Register change (applies to the WHOLE script):** re-voice every paragraph in a **formal,
first-person research-talk register**. Drop the conversational interjections ("So — does it work?",
"here's a moment I'm proud of", "the punchline", "read it the way I do", "not one bet in three
costumes", "for the statisticians", etc.); use measured, precise academic phrasing; read numbers as
**numerals** ("a Sharpe ratio of 1.37", not the spelled-out "one-point-three-seven"). Keep first
person but restrained ("I identified… I report"). Keep the teleprompter scaffolding (slide markers,
running timestamps, light `[advance]` / `(pause)` cues). **Reference voice** = the user-approved
sample for the headline slide: *"The headline result is an annualized Sharpe ratio of 1.37 — return
per unit of risk — against 0.56 for bitcoin buy-and-hold over the same period. … This figure warrants
caution: it represents a single in-sample path of roughly 330 weekly observations — a sample size at
which a Sharpe ratio below one is not reliably distinguishable from zero."*

**Content changes (on top of the re-voice):** rewrite the slide-9 paragraph around the ensemble
framing + Fundamental-Law rationale; add a new paragraph for the research-process slide (journey +
vetting), placed between the Costs and Headline paragraphs.

**Pacing:** numerals read shorter than the spelled-out forms, so the script tightens; re-time to
≈ 8–8.5 min at a natural 150–160 wpm. Renumber the `[SLIDE N]` markers and timestamps for every
paragraph after the insertion.

## Change 4 — Mechanics (renumbering)
Inserting at position 12 shifts slides 12–28 → 13–29 (deck becomes **29 pages**):
- Bump every footer `PRISM · N` for N ≥ 12.
- Update cross-references: slide-17 holdout card "see slide 19" → "see slide 20"; any "slide 12/13/18/19"
  text refs; the appendix divider list (now slide 21); verify no "next slide" reference on Costs now
  points at the new process slide unintentionally.
- Agenda (slide 2) keeps its five-section structure — the process slide folds under "01 · STRATEGY";
  optionally append "…and the process that built it" to the STRATEGY line. No agenda renumbering.
- Appendix labels A1–A8 are textual and unchanged; only their footer numbers shift.

## Verification
- Render `node docs/presentation/render_pdf.mjs` → **29 pages**; visually QA (subagent, fresh eyes)
  the reframed slide 9, the new process slide, and 2–3 shifted slides.
- `grep -nE "PRISM · [0-9]+" deck.html` → footers sequential **1–29**, no gaps/dupes; spot-check that
  every "slide N" / "see slide N" cross-ref resolves to the intended slide.
- Confirm the `f07` numbers shown (183 / 77 / 105 / 32) match `results.tsv` + the `ERAS` list, and that
  "11 signals killed" still reconciles with appendix A5–A7 (2 + 6 + 3 = 11).
- Narration: spoken-word count ≈ 1,100–1,300 (≈ 8–8.5 min); new process paragraph present; stale-number
  grep still clean. **Register check:** grep for casual interjections ("the punchline", "moment I'm
  proud of", "read it the way I do", "— does it work", "costumes", "for the statisticians") → none;
  spelled-out hyphenated numbers ("-point-") → none; reads cleanly aloud in the approved formal voice.
- Regenerate all slide JPGs at `-r 72`.

## Out of scope (explicitly)
Universe-curation chart (`f12`) — dropped from the new slide. No re-running the expansion sweep. No
re-centering on the IC-leak/validation honesty story (it stays where it is). No new appendix slides.
