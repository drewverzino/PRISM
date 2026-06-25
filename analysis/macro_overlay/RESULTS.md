# Macro-Sleeve Overlay — Results

**Date:** 2026-06-24
**Spec:** `docs/superpowers/specs/2026-06-24-macro-sleeve-overlay-design.md` (pre-registered)
**Harness:** `analysis/macro_overlay/run_macro_overlay.py`
**Data:** yfinance (SPY/GLD/DBC/UUP adj close, SPY dividends, `^IRX` 3m T-bill), cached to `data/macro/*.parquet`, ingested 2026-06-24.
**Window:** crypto weekly returns 2020-02-09 → 2026-06-14 (n=332; pipeline 100-period burn-in trims the 2019-11 start). Combined series n=301 (macro vol-match warm-up).

## Headline table (net of costs)

| Strategy | n | Sharpe | CPCV mean | CPCV std | CPCV pos | Boot lo | Boot hi | DSR p (n_trials=147) | DSR pass |
|---|---|---|---|---|---|---|---|---|---|
| **PRISM-alone (crypto)** | 332 | 0.854 | 0.868 | 0.491 | 15/15 | **0.255** | 1.457 | 1.0 | ❌ |
| Combined: **equal-risk** (HEADLINE) | 301 | 0.800 | 0.820 | 0.547 | 14/15 | **0.095** | 1.504 | 1.0 | ❌ |
| Combined: inverse-vol (robust) | 301 | 0.755 | 0.804 | 0.569 | 14/15 | 0.031 | 1.488 | 1.0 | ❌ |
| Combined: crypto-tilt 50/50 (robust) | 301 | 1.012 | 1.018 | 0.470 | 15/15 | **0.346** | 1.672 | 1.0 | ❌ |

Gate targets: bootstrap lower ≥ 0.4; DSR p < 0.05. PRISM-alone reproduces the audit's two failures
(boot lo 0.255 ≈ audit 0.275; DSR fail).

## Per-sleeve diagnostics

| Sleeve | Standalone Sharpe | Corr w/ crypto |
|---|---|---|
| crypto | 0.85 | 1.00 |
| SPY (equity, TF+carry) | 0.52 | **−0.03** |
| GLD (gold, TF) | 0.57 | **0.02** |
| DBC (commodities, TF) | 0.30 | **−0.01** |
| UUP (dollar, TF) | **−0.30** | **−0.02** |

## Verdict: the overlay did NOT clear the gates. Honest negative result.

**What worked (the hypothesis's mechanical premise):** the macro sleeves are genuinely
uncorrelated with crypto — correlations of −0.03 / 0.02 / −0.01 / −0.02, essentially zero. The
"new uncorrelated return streams" premise is empirically real. The data delivered the orthogonality.

**What failed (why it doesn't rescue the gates):** the macro sleeves are individually **too weak**,
and one is **negative** — UUP (dollar TF) at −0.30 Sharpe over 2020–2026 (the dollar chopped; trend
didn't work), DBC at 0.30. Crypto's standalone Sharpe (0.85) is far higher than any macro sleeve.

The **pre-registered equal-risk headline made the gates slightly worse, not better:**
- Sharpe 0.854 → 0.800; CPCV std 0.491 → **0.547 (rose)**; boot lo 0.255 → **0.095 (worse)**.
- Equal-risk hands a full risk budget to a −0.30-Sharpe sleeve (UUP) and a 0.30 sleeve (DBC),
  diluting crypto's 0.85. Risk parity is only optimal when sleeves have **comparable Sharpes**; here
  they differ by ~1.2 Sharpe units, so equal-risk is the wrong combiner. The diversification (vol
  reduction) is real but the mean dilution dominates → Sharpe and the bootstrap lower bound fall.
- The predicted CPCV-dispersion shrink did **not** fire for equal-risk; adding a negative-Sharpe,
  sub-period-variable sleeve (UUP) widened the path-Sharpe spread instead.

**The only improvement — crypto-tilt 50/50 (a labeled robustness variant, NOT the headline):**
Sharpe 0.854 → 1.012, CPCV std 0.491 → 0.470 (slight shrink), boot lo 0.255 → 0.346. It improved
precisely because it kept crypto dominant (50% risk budget) so crypto's high Sharpe isn't diluted,
while the ~0 correlation macro sleeves trim tail risk. **But it still fails both gates** (boot lo
0.346 < 0.4; DSR fail). We do **not** elevate this to "the answer" — selecting the weighting that
looked best post-hoc would be exactly the overfitting the pre-registration exists to prevent.

## Why the gates still fail (root cause)

Both failing gates are dispersion problems driven by (a) a marginal base Sharpe (~0.85) and (b) high
CPCV path dispersion (~0.49) from the 2022 bear dominating some time-block paths. Weak, uncorrelated
macro sleeves reduce **return** volatility but not enough of the **Sharpe-distribution** dispersion to
move DSR, and they cost mean Sharpe. To clear the gates you would need uncorrelated sleeves with
Sharpes **comparable to crypto's 0.85** — the macro TF sleeves here (0.3–0.6, one negative) are too
weak. That is consistent with the literature (standalone cross-asset CTA Sharpe ~0.3–0.5) and with
this project's standing conclusion: the edge is real but marginal.

## Integrity notes

- **No p-hacking.** Headline = pre-registered equal-risk. Crypto-tilt and inverse-vol are labeled
  robustness, reported but not selected. No parameter was swept; `N_TRIALS` was set to the audit's
  cumulative 147 (the macro config adds 1) so the combined strategy faces the same DSR hurdle as
  PRISM-alone — not the trivially-passing `n_trials=1`.
- **No lookahead found (Rule 5):** TF position lagged one week; carry z causal; vol-match trailing+
  shifted; macro→crypto alignment is asof-backward. The conservative/negative result is itself
  evidence against accidental inflation.
- **Costs included:** macro 5–10 bps round-trip on turnover; crypto carries PRISM's internal costs.

## Recommendation

The pre-registered macro overlay is an **honest negative**: uncorrelated breadth is real but the
available macro sleeves are too weak to rescue a marginal-Sharpe crypto strategy, and equal-risk
weighting actively hurts. Do **not** tune the tilt/drop-UUP to manufacture a pass — that re-introduces
the overfitting the whole program warned against. The defensible conclusions:
1. The "add uncorrelated breadth" lever is directionally sound (correlations ~0, crypto-tilt lifted
   Sharpe to ~1.0 and boot-lo to 0.35) but **insufficient** with weak macro TF sleeves.
2. Reinforces the project's core finding: **the edge is marginal; there is no cheap fix on this data.**
3. If pursued further, the honest path is *stronger or more numerous* uncorrelated sleeves (more
   instruments per sleeve for real cross-sectional breadth; better-Sharpe signals), validated under
   the same pre-registration discipline — a larger research program, not a knob-tune.
