# Carry-Sleeve Overlay — Verdict (NEGATIVE)

**Date:** 2026-06-25
**Branch:** `feature/macro-sleeve-overlay`
**Spec:** `docs/superpowers/specs/2026-06-24-carry-sleeve-overlay-design.md`
**Plan:** `docs/superpowers/plans/2026-06-24-carry-sleeve-overlay.md`
**Driver:** `analysis/carry_overlay/run_carry_overlay.py` · **Sleeve code:** `src/macro/carry_sleeve.py`

## Hypothesis

PRISM's failing gates (bootstrap-lower 0.275, DSR, WFCV-10) fail on cross-regime return
**dispersion**, worst in the low-signal 2024–25 chop. FC (funding carry) is the only book with
positive IC every year (+0.025/yr). Trading carry as a **standalone, risk-parity–combined sleeve**
(the s·√k diversification lever) might add consistent orthogonal return that lifts the weak folds
and compresses dispersion — moving the gates.

## What was tested

Two sleeve constructions, each screened at a Phase-0 kill-gate (standalone Sharpe + corr-to-core +
per-year), the survivor then risk-parity combined (crypto_risk_frac=0.70) and run through the
full-period before/after gates. All parameters fixed from the spec; nothing swept. Current data,
332 W-FRI weeks, core W-FRI Sharpe ≈ 1.00.

## Phase 0 (kill-gate) results

| Sleeve | standalone Sharpe | corr to core | 2022 / 2023 / 2024 / 2025 | decision |
|---|---|---|---|---|
| FC-book (dollar-**tilt**) | −0.21 | 0.012 | −0.79 / +0.54 / −0.04 / −0.78 | **KILL** |
| XS funding (dollar-**neutral**) | +0.13 | 0.035 | −0.85 / +0.42 / +0.77 / +0.58 | **KILL** |

- **FC-book sleeve:** negative standalone. FC's positive IC does NOT survive as a standalone
  dollar-tilt sleeve — as carry it goes net-long in bears (funding negative) and eats carry-crash
  losses (2022 −0.79, 2025 −0.78). IC ≠ standalone tradeable Sharpe. (Confirms spec risk #2.)
- **XS dollar-neutral factor:** the demeaning removed the market beta (corr 0.035) and turned the
  weak folds positive (2024 +0.77, 2025 +0.58) — exactly the dispersion-compressor profile we wanted.
  Killed only by the full-period standalone Sharpe (0.13 < 0.20), dragged entirely by the 2022 bear
  (−0.85).

## Phase 1 (combined before/after gates) — XS sleeve

The standalone screen tests *mean* edge, but our objective is *dispersion compression*; the XS
factor's profile (orthogonal, positive in the weak folds) warranted running the real combined test
despite the marginal standalone miss. Result:

| gate | core alone | + XS carry (70/30) | Δ |
|---|---|---|---|
| IS Sharpe | 0.999 | 0.910 | −0.090 |
| CPCV mean Sharpe | 1.007 | 0.936 | −0.071 |
| CPCV % positive | 15/15 | 15/15 | 0 |
| **Bootstrap CI lower (target)** | 0.378 | 0.281 | **−0.097 (wrong way)** |
| DSR p | 1.0 | 1.0 | ~0 (still fail) |
| PBO | 0.625 | 0.375 | −0.25 (variance artifact, not alpha) |

The mild mean dilution dominated; the bootstrap lower bound — the gate we targeted — moved the wrong
way. WFCV was not run: the acceptance bar requires bootstrap-lower to *rise* and Sharpe not to
degrade; both failed, so no WFCV outcome could flip the verdict.

## Verdict: REJECTED

Carry does not survive as a standalone overlay. Its edge exists only as a **regime-routed, IC-weighted
signal inside PRISM**, where the blend and conditioning manage the market-beta / carry-crash risk that
sinks it standalone. The dispersion-compression hypothesis was reasonable a priori but empirically
false on current data.

## What NOT to do next (overfitting guards)

- Do not cherry-pick out 2022 to pass the standalone screen.
- Do not chase more carry variants (funding-vs-IV spread, BTC/ETH-only) hoping one passes — that is
  the torture-the-data trap; two constructions + the combined test agree.
- Do not re-weight FC inside PRISM beyond IC-proportional (that is the optimization trap).

## Honest status

The dispersion problem remains unsolved. Levers ruled out by measurement this session: HMM robustness
(HMM is healthy on the daily path), conditional vol-management (mismatched — targets crashes not
chop), FC-book carry overlay, XS carry overlay. Un-tested genuine levers: additive-breadth universe
expansion, CT-chop signal strengthening. Otherwise the honest position is the audit narrative: a
real-but-marginal edge (Sharpe ~0.85), CPCV/PBO pass, bootstrap/DSR borderline-fail — paper-only,
with the strongest story being *"I caught my own overfitting."*

**Code is retained** (`src/macro/carry_sleeve.py`, `analysis/carry_overlay/`, tests) as a reusable,
tested negative-result harness — not deleted, so the result is reproducible.
