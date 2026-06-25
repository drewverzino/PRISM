# PRISM — Dispersion Diagnostics, Pass 1: Summary & Presentation Call

**Date:** 2026-06-25 · **Branch:** `feature/ic-dispersion-diagnostics` · **Config:** `combined_e2_bv26`,
2019-11-01→2026-06-13, 18 assets, IS, costs netted. Raw: `docs/research/ic_dispersion_report.md`,
`analysis/ic_dispersion/stats.json`.

> Everything below is **in-sample, descriptive, single-run**. It *localizes* the dispersion; it does
> not yet demonstrate a fix that passes the gates. Numbers are not deflated for the trial count and the
> holdout was not touched.

---

## Executive summary

The failing gates (DSR, bootstrap-lower, WFCV-10) fail because **strategy performance is strongly
regime-dependent and the strategy loses money in stress.** Regime composition explains **~80% of the
cross-CPCV-path Sharpe variance** (R²=0.80, 15 paths), and per-regime Sharpe is **trending +1.64 / choppy
+0.65 / stress −0.58**. The damage in stress is concentrated in the **TF book, whose cross-sectional IC is
significantly *negative* in stress** (−0.109, NW t=−2.20 — the only individually-significant book×regime
cell in the whole battery, and it has the wrong sign). Two surprises fell out: (1) at the signal level the
**CT book is the strongest, not TF** — reversing the prior project record; and (2) the **transfer
coefficient exceeds 1**, meaning the strategy's Sharpe does *not* come from cross-sectional asset selection
(the books are weak rankers) but from **regime-timed directional exposure** that a cross-sectional IC lens
cannot see. Pass 2 (factor decomposition) is set up to test whether the stress damage is a time-varying
market beta.

---

## The six findings (with caveats)

**1. The dispersion is regime-driven — robust.**
Path-Sharpe R²=0.80 regressing the 15 CPCV path Sharpes on their regime-share mix; per-regime Sharpe
+1.64 / +0.65 / −0.58 (n=478 / 1677 / 162 days). *Caveat:* the path regression is 15 points on 3 params
(individual coefficients are fragile), but the conclusion is independently corroborated by the per-regime
Sharpe spread and the per-regime IC, so the qualitative result is solid. This is the mechanical cause of
the gate failures: paths/folds that oversample 2022-style stress collapse → path-Sharpe std 0.51 → DSR's
E[max] (≈1.9) exceeds the observed mean → fail.

**2. Stress is the killer, and TF is actively harmful there.**
Strategy Sharpe −0.58 in stress. **TF cross-sectional IC in stress: −0.109, ICIR −0.37, NW t=−2.20** — the
single statistically significant book×regime cell, with the *wrong* sign. CT partly offsets (stress IC
+0.089, ICIR +0.30) but not enough.

**3. Book signal structure is regime-complementary — but CT, not TF, is the strongest book.**
Full-sample ICIR(ann): **TF 0.13 (NW t −0.10 → noise), CT 0.45 (NW t 1.72 → best), FC 0.13 (NW t 1.25)**.
By regime: TF → trending(+) / stress(−−); CT → choppy(+) / stress(+); FC → weakly positive everywhere.
Per-asset IC corroborates: CT is positive for 17/18 assets (BTC +0.48, ETH +0.46…), TF is *negative* for
17/18 (only BTC +0.06), FC is mixed. **This reverses the prior record** (`autoresearch/notes/diagnostic.md`
ranked TF the biggest contributor and CT a "REMOVE_CANDIDATE" drag). Reconciliation: that note ran on
stale pre-remediation *lookahead* data **and** measured *portfolio marginal contribution*, a different axis
from *signal IC*. The two genuinely diverge here — CT has the best raw signal but a poor historical
portfolio contribution, which points at a **construction/transfer gap for CT** (the routing may be
under-capturing CT). *Caveat:* no book's full-sample IC is individually significant at 5% (all |NW t|<2);
the cross-sectional edge is weak and diffuse.

**4. The edge is substantially DIRECTIONAL/TIMING, not cross-sectional selection.**
Transfer coefficient **>1** (1.93 at ρ=0, rising to 5.96 at ρ=0.5). TC>1 is "impossible" under the
classical fundamental law (TC∈[0,1]); it means realized IR (0.85) *exceeds* the cross-sectional-IC-implied
IR (0.44). Reading: the Sharpe is not coming from ranking assets (IC≈0) — it's coming from **regime-timed
directional / market exposure** the cross-sectional lens doesn't measure. Applying a cross-sectional theory
to a directional strategy is a category mismatch, and TC>1 is the symptom. This is important and humbling.
It is *consistent* with the deck's "~94% idiosyncratic / −0.08 beta" only if the directionality is
regime-**timed** (an unconditional factor regression books timed-directional alpha as "idiosyncratic").
Pass 2's per-regime factor decomposition is exactly the test.

**5. Forecast→return is weakly predictive, unstable, and non-Gaussian.**
Pooled OLS: β=+0.018, **NW t=8.45** (highly significant), R²=0.003 (tiny, normal for returns), n=40,684.
Rolling β std 0.019, ranging ~−0.016→+0.060 and occasionally negative — **coefficient not stable across
time** (Alexei's stability criterion partially fails). Residual diagnostics: Jarque-Bera p≈0 (non-normal,
skew 1.25 / kurtosis 29.5), Breusch-Pagan p=0.003 (heteroscedastic), Ljung-Box p≈0 / Durbin-Watson 0.94
(strong serial correlation). **All three OLS assumptions are violated → HAC/Newey-West inference is
mandatory** (which the whole battery uses). Honest read: a real but tiny, unstable edge, correctly
inferred with robust SEs.

**6. High turnover.**
Annualized turnover ≈ 3,180% (implied hold ≈ 11 days) — above the CLAUDE.md >400% red-flag line. Costs are
already netted into the 0.85 Sharpe, but this is a cost-sensitive, high-churn strategy worth flagging.

---

## Implied next intervention

The dispersion is regime-driven and concentrated in **stress**, where TF is significantly harmful and the
TC>1 result says the at-risk exposure is **directional/beta**, not cross-sectional. Two causally-testable
levers, in priority order:

1. **Pass 2 — factor decomposition (do now).** Test whether the stress damage is the strategy's
   *time-varying market beta* (everything crashing together). If the stress loss is mostly factor-beta,
   factor-neutralizing the book in stress strips the dispersion while keeping the idiosyncratic edge.
2. **Stress de-risking via the existing (off-by-default) risk machinery,** evaluated against the
   *dispersion* objective (does cutting stress exposure raise bootstrap-lower / DSR even at a mean-Sharpe
   cost?). **Not** by re-optimizing the locked template weights (Rule 6).

Secondary open question for later: CT has the best signal IC but historically weak portfolio contribution —
is the IC routing under-weighting CT? A causal check is warranted (descriptive evidence only so far).

---

## Should this go in the presentation?

**Recommendation: yes — include the regime-dispersion diagnosis, framed as self-diagnosis, with the
honest caveats below. Hold the transfer-coefficient finding until Pass 2 reconciles it.**

**Include (strong, defensible, Alexei/Paleologo-aligned):**
- The **regime-dispersion diagnosis**: path-Sharpe R²=0.80 + per-regime Sharpe (1.64 / 0.65 / −0.58) +
  the **per-book×regime IC heatmap** (books are regime-complementary; TF significantly negative-IC in
  stress). This turns "our DSR fails" into "we diagnosed *precisely why* — 80% of the Sharpe dispersion is
  regime composition and we lose in stress." Catching and explaining your own weakness is the strongest
  signal you can send a systematic-trading interviewer (the audit doc makes the same point).
- The **OLS assumption battery** (normality / homoscedasticity / serial-correlation all fail → we use
  HAC) — frame as "we verified the inference," not as a performance claim.

**Hold for after Pass 2:**
- The **transfer coefficient / "edge is directional"** finding. TC>1 needs the Pass-2 conditional-factor
  decomposition to frame correctly; shown raw it reads as either a bug ("TC can't exceed 1") or an
  overclaim, and it's in apparent tension with the deck's idiosyncratic-alpha framing until reconciled.

**Do NOT claim:**
- **Cross-sectional stock-selection skill.** The data says the books are weak cross-sectional rankers (no
  individually-significant IC). If any current slide implies "our signals rank assets well," it is not
  supported — the edge is directional/timing. This is the one place the diagnostic could *contradict* the
  deck, so check the deck's wording.

**Always caveat:** IS / descriptive / single-run; CPCV path regression is small-sample (15 points); not
deflated for trials; holdout untouched.
