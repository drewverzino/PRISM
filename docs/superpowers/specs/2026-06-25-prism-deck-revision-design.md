# PRISM Final-Presentation Revision — Design Spec

**Date:** 2026-06-25
**Author:** Drew Verzino (with Claude)
**Context:** Revising the PRISM research deck for the Baruch MFE PM-presentation
selection round, per reviewer (Alexei) feedback. Deadline ~Tuesday. Selection:
≤6 of ~9 students present to PMs.

**Driving constraint:** 40 slides → **15 self-contained main slides + a
hold-in-reserve appendix**, ~15-minute runtime. Less repetition, first-order
results in the main deck, depth in the appendix.

---

## Reviewer feedback → workstreams

Alexei's substantive asks, grouped into four workstreams (A–D). Sequence
**A → B → C → D**: A and B settle the numbers; C is independent; D (deck) is last
so every figure quotes final values.

### Workstream A — Turnover/cost drift correction *(decided: wire in + re-run)*

**Problem.** `drift_weights()` (`costs.py:51`) implements the propagation Alexei
described — `w_drift_i = w_i(1+r_i) / (1 + Σ_j w_j r_j)` — and is unit-tested, but
is **called nowhere** in the pipeline. The daily loop holds weights flat between
rebalances (`pipeline_v4.py:1118–1122`), so:
- the turnover figure's `w.diff()` at a rebalance reduces to `new − old`
  (`dump_results.py:214`, `gen_turnover.py:84`), and
- `compute_tiered_cost` charges cost on `target − stale_prev`
  (`pipeline_v4.py:1055`).

Both use the naive convention Alexei flagged. The deck's turnover (≈16× one-way)
and cost drag (≈0.5 Sharpe) are therefore computed on the wrong basis.

**Plan.**
1. **A0 — determinism gate.** Run the full deck pipeline twice; confirm
   bit-identical weekly returns. (HMM restarts are seeded `range(n_restarts)`, so
   expected to pass.) If it fails, fix seeding before any re-dump. *In progress.*
2. **A1 — cost path.** Track drifted held weights in the daily loop; charge
   `compute_tiered_cost(target, drift_weights(prev, period_returns))`. Keep the
   default path bit-exact when there is no drift (entry from cash).
3. **A2 — turnover figure.** Compute per-rebalance turnover as
   `Σ|target − drifted_held|` in `gen_turnover.py` and `dump_results.py`.
4. **A3 — re-run + regenerate** `is_backtest.json`, `turnover.json`, figures.
   Headline Sharpe will move; **direction unknown until run** (naive overstates
   cost for trend legs that trade with their drift, can understate for contrarian
   legs that trade against it). Honest either way.
5. **A4 — daily turnover view** for the deck (per-rebalance turnover over time),
   the figure Alexei explicitly asked for.

### Workstream B — Regime-authority model *(decided: deploy fitted, validate OOS)*

**Problem.** The 9-cell `SCALAR_MATRIX` (`templates.py:72`) is heuristic. To a
sophisticated audience, heuristically-specified multipliers read as hidden grid
search (Alexei). But CLAUDE.md Rule 6 locks these weights specifically to keep
them out of the DSR trial count.

**Resolution — make authority a causal estimator, not a fitted constant.**
Replace `SCALAR_MATRIX` with `compute_rolling_regime_authority`, built to mirror
the existing `compute_rolling_book_ic_weights` (`combiner.py:95`): expanding
window, monthly refit, min-obs guard, **uses only past data**. At each refit, for
each regime r, measure each book's per-regime skill (IC/Sharpe over past days
classified r) and form the authority weights (IC-proportional or per-regime
max-Sharpe). This is exactly Alexei's recipe (isolate regime → per-book Sharpe →
allocate), estimated *causally*.

**Why this satisfies Rule 6.** Not optimizing a fixed template on full-sample
results (the reverted v2 mistake, `templates.py:9`). Estimating from past data
only, refit through time — the same status the IC layer already has. Adds ~2
estimator hyperparameters, not 9 free parameters.

**OOS validation is automatic.** `run_walk_forward_cv` (`walk_forward.py:342`)
runs the full causal pipeline on `[train_start, test_end]` and slices the test
period (`walk_forward.py:354`). A causal authority estimator is validated OOS with
zero new harness code.

**Critical caveat.** Per-regime estimation — especially **stress** (rare, short) —
is noisy. Include **shrinkage toward the heuristic prior** as the bias-variance
knob. Keep the model **linear/parsimonious** (per-regime IC/max-Sharpe), NOT a
nonlinear fit on ~50–100 obs/regime.

**Plumbing.** Default-off `authority_override` (a.k.a. `phi_override`) kwarg in
`run_v4_pipeline`, mirroring `ic_weights_override` / `blended_posterior_override`.
Default `None` ⇒ heuristic `SCALAR_MATRIX`, bit-exact with today.

**Decision gate (protects the deadline).** Compare fitted vs heuristic on IS +
WFCV + PBO/DSR:
- **Fitted wins OOS** → deploy it; present as "data-driven, walk-forward-validated
  regime weights."
- **Heuristic wins OOS** (likely — priors often beat noisy in-sample fits) → keep
  the heuristic deployed; present the model + comparison as the *justification*:
  "I built the fitted version; the principled prior generalizes better — here's
  the evidence."

Either branch lands a model-backed regime story, so B cannot blow the deadline.

### Workstream C — Cost-spread justification *(presentation-only, no number change)*

Keep the per-asset bps table (sourced from `config.COST_BPS`) but **anchor each
tier to observable microstructure**: round-trip ≈ half-spread × multiplier + taker
fee + slippage, drawn from observed bid-ask spreads at the times traded (Alexei:
"0.8–0.9× bid-ask spread"). BTC/ETH ≈ 10 bps; thin Phase-2 alts 40–60 bps.
Document the derivation in `costs.py` and on the costs slide. We do **not**
re-implement a spread×participation model (out of scope for the deadline); we
justify the levels already in use.

### Workstream D — Deck restructure (40 → 15 main)

Built on final A/B numbers. Structural cuts are number-independent and start now.

**Explicit cuts on the current 40-slide deck (user-directed):**
| Slide | Action |
|---|---|
| 2 Agenda | Delete |
| 19 Signal-level IC | → Appendix |
| 22 Desk diagnostics | → Appendix |
| 27 "I built every layer" | Delete (platform pitch) |
| 29 Platform/dashboard | Delete (personal-trading/dashboard) |
| 7 + 9 | Merge: each book tied to the regime it leads (TF→trending, CT→stress/choppy, FC→choppy) + fold in the **feature elevator-pitch** (TSMOM 7/14/28d, MVRV/2σ, funding-dispersion windows) |

**Remaining merges/moves to reach 15:**
- Merge 3 + 4 (thesis + literature)
- Merge 5 + 6 (system map + data families)
- Merge 15 + 16 (bootstrap + walk-forward → one OOS slide)
- 17 (alpha-character), 18 (NW/Jensen detail), 24 (PCA/factor detail), 25
  (macro-conditional) → Appendix; keep only first-order results + a one-line
  "99.7% idiosyncratic" in the main deck
- Merge 21 (stability) into 23 (validation gauntlet)

**Final 15 main:** Title · Thesis+Lit · System+Data · Books×Regime(+features) ·
Regime-authority *(model-backed)* · Ensemble · Construction · Costs+spread ·
Headline · Equity curve · OOS (bootstrap+WF) · Turnover *(drift-corrected)* ·
Validation gauntlet · PM view · Next-steps+close.

**Other deck fixes:** "market-neutral" → "beta-neutral to BTC"; trim next-steps to
~6 items; no live-platform language anywhere (incl. slide 1 subtitle).

**Appendix** retained as optional backup (Alexei endorsed): detailed stats, full
feature tables, math, references, the regime-authority fitted-vs-heuristic
comparison.

---

## Out of scope (deliberately)

- Re-implementing the cost model as a spread×participation engine.
- Any nonlinear regime-weight model.
- Changing signal parameters (fixed from literature) or the universe.
- Touching the sealed holdout.

## Open risks

- A/B both move the headline; the deck must be rebuilt on final numbers, not the
  current 0.95.
- The fitted regime model may not beat the heuristic OOS — handled by the gate.
- Re-dump determinism — gated by A0.
