# ML Research Coda — Deck Design Spec (2026-06-29)

## Goal
Extend the existing PRISM books deck (`docs/presentation/deck.html`) with a short, formal
"ML enhancement" coda that answers the natural PM question — *has the structural alpha been
pushed further with ML?* — as a confident, systematic research conclusion with a forward plan.
Books remain the headline alpha; the ML work is the close, not a second pitch.

## Audience & tone (binding constraints)
- **Audience:** quant PMs / subject-matter experts evaluating a research hire.
- **Confident, not confessional.** State conclusions as research results, not "I tried/failed/
  caught myself." No parade of nulls; rigor shows through *method*, not apology.
- **Formal register.** Descriptive slide titles, no zingers (contrast: avoid the existing deck's
  "beats bitcoin in every down-bitcoin year" voice within the coda).
- **Minimal citations.** The coda reports *this strategy's measured results*, not literature.
- **Every number and every design choice carries its justification** — metric + window + sample
  size + in/out-of-sample + cost basis, and a one-line reason for each design choice.
- **Honesty preserved.** Never imply the ML beats the books. The ML is a near-orthogonal
  diversifier whose magnitude the forward test will establish.

## Placement
Main flow, at the existing close (replaces/extends slide 15 "From a proven edge to a robust one"
and the appendix roadmap framing). Rationale: the current close is already an ML-roadmap slide but
is outdated ("270-feature pool runs next"); the coda completes that thread confidently. Slide 2
(the overlay detail) may move to the appendix if the main flow needs to stay tighter — default is
main flow.

## Slides

### Slide A — "An ML enhancement layer: systematic evaluation"
Reframes the outdated roadmap slide. Content: what was evaluated end-to-end and the conclusion.
- **Scope evaluated** (one compact row each, each with its method): feature creation (374-feature
  daily pool: price/funding/on-chain/5-min microstructure); feature selection (per-fold causal
  ICIR filter); model (ridge vs gradient-boosting vs elastic-net); target (vol-scaled demeaned
  forward return vs triple-barrier); sizing/optimization (cost-aware convex sizing); AFML methods
  (meta-labeling, triple-barrier labeling); regime integration.
- **Conclusion (stated plainly):** *Evaluated net-of-cost on a nested walk-forward, the structural
  alpha resides in the books; an ML layer functions as a near-orthogonal diversifier, not a
  replacement.* Justification line: best ML configuration (regime-augmented, IC-filtered ridge)
  reaches OOS Sharpe 0.64 vs the books' 0.74 on the identical basis (1,764 trading days,
  2021-08–2026-06, net of the empirical size-aware cost model at $25k, nested walk-forward).
- **Method callouts** (how-we-work, not apology): causal per-fold validation; net-of-cost gating;
  placebo controls; size-aware cost model.

### Slide B — "ML as a near-orthogonal, regime-routed diversifier"
The positive, confident finding + one new figure.
- **Orthogonality:** ML sleeve correlation to the books ρ ≈ 0.02 (overlapping OOS daily returns,
  1,764 days). Justification of "real, not artifact": a shuffled-noise overlay *degrades* the blend
  (Sharpe ≈ 0.30), so the diversification is signal, not a sizing effect.
- **Regime routing:** weight to the ML sleeve is set by the HMM regime posterior — *the same
  regime-authority principle the books use* — favored in trending, reduced in stress (fixed a-priori
  schedule 0.75/0.50/0.25, not optimized; justification: mirrors the locked book regime matrix).
- **Result:** the regime-routed books+ML blend is **positive in both BTC-up and BTC-down regimes**
  (OOS Sharpe ≈ 1.0 overall; up ≈ 1.67 / down ≈ +0.04), and exceeds a regime-shuffle placebo
  (≈ 0.86) — confirming the regime *timing* carries information.
- **Honest bound (formal):** single out-of-sample path with wide confidence bounds; the magnitude
  is to be established by the forward test. The mechanism (orthogonality) is placebo-validated.
- **Figure (new):** `f_ml_regime_blend.png` — books vs ML-sleeve vs regime-routed-blend Sharpe,
  split by BTC up/down regime (grouped bars). Data from `scripts/exp_regime_blend.py` outputs.

### Slide C — "Next steps"
Confident, logical forward path (no apology).
1. **Paper forward test** — the predetermined gate before any capital; evaluates the blend live on
   unseen data. Justification: out-of-sample backtest is necessary but not sufficient.
2. **Options/IV data (Deribit skew & term structure)** — the one information lever not yet pulled;
   it targets the regime where the overlay is weakest (downside transitions). Justification:
   measured weakness is regime-specific; IV skew/term structure are forward-looking downside-risk
   signals the current feature set lacks.

## Numbers to display (all with on-slide justification)
| metric | value | basis (shown on slide) |
|---|---|---|
| Books OOS Sharpe | 0.74 | 1,764 trading days 2021-08–2026-06, net empirical cost @ $25k, nested WF |
| ML sleeve OOS Sharpe | 0.64 | same basis; best config (regime-aug, IC-filtered ridge) |
| ML↔books correlation | ≈ 0.02 | overlapping OOS daily returns |
| Noise-overlay placebo blend | ≈ 0.30 | shuffled-noise overlay (orthogonality control) |
| Regime-routed blend Sharpe | ≈ 1.0 | fixed a-priori regime schedule; up ≈ 1.67 / down ≈ +0.04 |
| Regime-shuffle placebo blend | ≈ 0.86 | shuffled-posterior control |

## Build approach
- Edit `deck.html` in place, matching existing `<section class="slide">` / `.hdr` / `.kicker` /
  `.t` / `.context` / `.card` / `.col` markup and CSS variables (no new styles unless required).
- Generate `f_ml_regime_blend.png` via a new `scripts/presentation/f_ml_regime_blend.py` following
  the existing figure-script pattern (matplotlib, `scripts/presentation/style.py`); numbers sourced
  from the committed `exp_regime_blend.py` / `exp_blend_by_model.py` results, not re-run live.
- Re-render the PDF via the existing `docs/presentation/render_pdf.mjs`.
- No changes to existing slides except the roadmap slide being reframed into Slide A.

## Out of scope
- Re-toning existing (zingier) slides — offered separately, not done here.
- Any new ML experiments — the coda reports completed, committed results only.
- Re-running pipelines for figure data — use committed experiment outputs.
