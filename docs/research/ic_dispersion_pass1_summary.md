# PRISM — Dispersion Diagnostics, Pass 1: Summary & Presentation Call

**Date:** 2026-06-25 · **Branch:** `feature/ic-dispersion-diagnostics` · **Config:** `combined_e2_bv26`,
2019-11-01→2026-06-13, **18 assets**, **SIMPLE returns** (realized arith Sharpe **0.952**, matching the
deck's 0.95), costs netted. Raw: `docs/research/ic_dispersion_report.md`, `analysis/ic_dispersion/stats.json`.

> **Return convention:** all return-level metrics (Sharpe, PnL, MCTR, path-Sharpe, OLS battery) use SIMPLE
> returns (`exp(log)−1`). IC/ICIR is rank-based and **provably invariant** to log-vs-simple, so the IC
> findings are identical either way. Everything below is **in-sample, descriptive, single-run**; not
> deflated for trials; holdout untouched.

---

## Executive summary

The failing gates (DSR, bootstrap-lower, WFCV-10) fail because performance is strongly **regime-dependent
and the strategy loses in stress.** Regime composition explains **~82% of cross-CPCV-path Sharpe variance**
(R²=0.817, 15 paths); per-regime Sharpe is **trending +1.77 / choppy +0.75 / stress −0.48**. The stress
damage is concentrated in **TF, whose cross-sectional IC is significantly *negative* in stress** (−0.109,
NW t=−2.20 — the only individually-significant book×regime cell). Two findings carry over from the IC layer:
(1) at the signal level **CT is the strongest book, not TF** — reversing the prior project record; and (2)
the **transfer coefficient >1**, meaning the Sharpe does not come from cross-sectional asset selection (the
books are weak rankers) but from regime-timed/idiosyncratic exposure the cross-sectional lens can't see
(Pass 2 sharpens this).

---

## The findings (with caveats)

**1. The dispersion is regime-driven — robust.** Path-Sharpe R²=0.817 (15 path Sharpes vs regime-share
mix); per-regime Sharpe +1.77 / +0.75 / −0.48 (n=478 / 1677 / 162 days). *Caveat:* the path regression is
15 points / 3 params (fragile coefficients), but the conclusion is independently corroborated by the
per-regime Sharpe spread and per-regime IC. Mechanically this is why the gates fail: paths/folds that
oversample stress collapse → path-Sharpe std 0.51 → DSR's E[max] exceeds the mean → fail.

**2. Stress is the killer, and TF is actively harmful there.** Strategy Sharpe −0.48 in stress. **TF
cross-sectional IC in stress: −0.109, ICIR −0.37, NW t=−2.20** — the single significant book×regime cell,
wrong sign. CT partly offsets (stress IC +0.089, ICIR +0.30) but not enough.

**3. Book signal structure is regime-complementary — but CT, not TF, is strongest (IC layer, unchanged).**
Full-sample ICIR(ann): **TF 0.13 (NW t −0.10 → noise), CT 0.45 (NW t 1.72 → best), FC 0.13 (NW t 1.25)**.
By regime: TF → trending(+) / stress(−−); CT → choppy(+) / stress(+); FC → weakly positive everywhere.
Per-asset IC: CT positive for 17/18 assets, TF negative for 17/18, FC mixed. **Reverses the old
`diagnostic.md`** (which ranked TF top / CT a "REMOVE_CANDIDATE" drag — that note ran on lookahead data and
measured *portfolio contribution*, a different axis from *signal IC*; CT has the best raw signal but weak
historical portfolio contribution → a construction/transfer gap). *Caveat:* no book's IC is individually
significant at 5% (all |NW t|<2); the cross-sectional edge is weak and diffuse.

**4. The edge is NOT cross-sectional selection.** Transfer coefficient **>1** (2.17 at ρ=0, up to 6.7 at
ρ=0.5): realized IR (0.95) *exceeds* the cross-sectional-IC-implied IR (0.44). The Sharpe doesn't come from
ranking assets (IC≈0). Pass 2 shows it is **idiosyncratic time-series alpha** (per-asset directional calls),
invisible to the cross-sectional/fundamental-law lens.

**5. Forecast→return is weakly predictive; residuals are fat-tailed.** Pooled OLS: β=+0.018, **NW t=6.35**
(significant), R²=0.0002 (tiny, normal for returns), n=40,684. Rolling-β std 0.020, occasionally negative —
not perfectly stable across time. Residual diagnostics on simple returns: **Jarque-Bera p≈0 → strongly
non-normal (fat tails, the dominant violation)**; Breusch-Pagan p=0.77 and Durbin-Watson 1.92 are
*benign* on simple returns (these flip on log returns and on the panel-raveling order, so they're
specification-sensitive and not load-bearing). Net: a tiny, real edge with fat-tailed residuals → **HAC /
Newey-West inference is the right choice** (used throughout). *(This corrects an earlier draft that said all
three OLS assumptions fail — under simple returns only normality clearly fails.)*

**6. High turnover.** ≈3,180%/yr (implied hold ≈11 days), above the CLAUDE.md >400% red-flag line. Costs
already netted into the 0.95 Sharpe, but it's a cost-sensitive, high-churn strategy.

---

## Implied next intervention

Dispersion is regime-driven and concentrated in **stress**, where TF is significantly harmful and (Pass 2)
the at-risk exposure is **directional/beta, not cross-sectional**. Lever: **Pass 2 factor decomposition →
a causal market-beta hedge** (see the Pass-2 summary). Secondary: CT has the best signal IC but weak
historical portfolio contribution — is the IC routing under-weighting it? A causal check is warranted.

---

## Should this go in the presentation? — Yes (the regime-dispersion diagnosis), with caveats

**Include:** the regime-dispersion diagnosis — path-Sharpe **R²=0.82** + per-regime Sharpe (1.77 / 0.75 /
−0.48) + the per-book×regime IC heatmap (books are regime-complementary; TF significantly negative-IC in
stress). It turns "our DSR fails" into "we diagnosed *precisely why* — ~82% of the Sharpe dispersion is
regime composition and we lose in stress." Plus the OLS battery, framed as "we verified the inference (fat
tails → HAC)," not as a strength claim.
**Hold for after Pass 2 reconciliation:** the transfer-coefficient/"edge is directional" point (Pass 2 frames
it correctly as idiosyncratic).
**Do NOT claim** cross-sectional stock-selection skill — the books are weak rankers; the edge is idiosyncratic
time-series alpha (Pass 2). Check the deck doesn't imply otherwise.
**Always caveat:** IS / descriptive / single-run; CPCV path regression is small-sample (15 points); not
deflated; holdout untouched.
