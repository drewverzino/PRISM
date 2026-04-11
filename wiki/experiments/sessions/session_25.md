# Session 25 — Pre-registered: Asset-conditional MSM activation in FC book

**Date pre-registered:** 2026-04-11
**Status:** PENDING (not yet run)
**Trial budget:** 1 experiment (S25-1)
**DSR trial count impact:** +1 (cumulative total: 26)
**Baseline:** S24-2 committed state (garch_std_residual=1.0 in TF, msm_carry_regime=1.0
  in FC, uniform 7-asset application). CPCV mean Sharpe=0.800 ± 0.509, 14/15 positive paths.

---

## Motivation

In S24-2 the MSM carry regime signal was activated at weight=1.0 across all 7 trading
symbols. Per-symbol IC measurements revealed strong heterogeneity:

| Symbol | MSM standalone IC (7d forward) | Interpretation |
|--------|-------------------------------|----------------|
| BTC    | +0.017  | Positive — carry regime detectable |
| ETH    | **-0.182** | Anti-predictive — MSM consistently wrong |
| SOL    | **-0.120** | Anti-predictive — MSM consistently wrong |
| AVAX   | +0.070  | Positive — strongest positive IC |
| DOGE   | +0.025  | Mildly positive |
| XRP    | +0.035  | Mildly positive |
| LTC    | +0.025  | Mildly positive |

Uniform application caused CPCV mean Sharpe to regress from S24-1's 0.957 to 0.800
(−0.157). The weighted composite of the FC book down-weights the MSM contribution via
James-Stein shrinkage, but it cannot zero it out entirely when the prior weight is 1.0.

**Root cause hypothesis:** ETH and SOL have more complex, idiosyncratic funding rate
dynamics (ETH: highly correlated with DEX activity and liquid staking demand; SOL: high
validator count / network congestion events drive bursts). A 2-state Gaussian HMM with
a 504d rolling window does not adequately capture multi-state funding dynamics for these
assets. The MSM signal's "stable carry" classification for ETH/SOL is statistically
uncorrelated or anti-correlated with actual next-7d returns, suggesting the model is
misfiring on their structural carry mechanics.

**For BTC, AVAX, DOGE, XRP, LTC**, the 2-state carry/non-carry structure is simpler
and more Gaussian, making the HMM a better fit. The positive ICs for these assets are
modest but directionally consistent.

---

## S25-1: Asset-conditional MSM — exclude ETH and SOL

### Hypothesis

Setting MSM output to NaN for ETH and SOL (equivalent to excluding them from the
msm_carry_regime feature) should recover the CPCV Sharpe regression caused by S24-2,
because the negative IC contribution from those assets is removed. The remaining
positive-IC assets (BTC, AVAX, DOGE, XRP, LTC) should sustain or improve the FC
book's predictive value.

The FC composite IC across all 7 assets should also improve modestly, because the
average is no longer dragged down by ETH (−0.182) and SOL (−0.120).

### Implementation

Two changes to `src/signals/books/fc.py`:

**1. Add module-level constant** (immediately after `_OPTIONS_SYMBOLS`):
```python
_MSM_ACTIVE_SYMBOLS: frozenset[str] = frozenset({
    "BTC", "AVAX", "DOGE", "XRP", "LTC",
})
# ETH excluded: S24 per-symbol MSM IC = -0.182 (anti-predictive).
# SOL excluded: S24 per-symbol MSM IC = -0.120 (anti-predictive).
# Re-evaluate at quarterly universe reviews or when rolling 252d IC flips sign.
```

**2. Add asset gate to the MSM compute guard** (line ~184 in current codebase):
```python
# Before:
if FC_PRIOR_WEIGHTS.get("msm_carry_regime", 0.0) > 0.0:

# After:
if FC_PRIOR_WEIGHTS.get("msm_carry_regime", 0.0) > 0.0 and sym in _MSM_ACTIVE_SYMBOLS:
```

No other changes. The NaN branch (the `else` block already present) handles ETH/SOL
— they receive `pd.Series(np.nan, index=funding.index)` as before when the gate is off.

**Scope of change:** 2 lines in 1 file. No parameter tuning, no new features, no
changes to weights, no changes to any other book or pipeline stage.

### Why hard exclusion and not a rolling IC gate

A rolling IC gate (dynamically exclude assets where MSM's rolling 252d IC < 0) would
be more adaptive but adds one implicit free parameter (the IC window length) that
is not pre-specified. Computing a rolling IC gate correctly in production also requires
careful handling of the IC estimation window to avoid look-ahead. The hard exclusion
approach:

- Is fully determined by S24 full-IS IC measurements already committed to the wiki
- Contributes exactly 1 trial to the DSR trial count
- Is verifiable by reading two lines of code
- Can be replaced by a rolling IC gate in a future session (S26) if warranted

### Acceptance criteria (all must pass)

1. **Sharpe recovery**: CPCV mean Sharpe > S24-2 baseline (0.800).
   Rationale: if excluding ETH/SOL from MSM doesn't improve Sharpe vs. uniform
   MSM, the asset-conditional structure is not providing value — revert.

2. **CPCV gate**: ≥ 60% positive paths (standard threshold).

3. **FC IC does not deteriorate**: FC composite IC ≥ S24-2 baseline (0.0509).
   Minimum floor: FC IC > 0.040.

4. **MSM IC on active assets is positive**: mean IC of MSM signal restricted to
   {BTC, AVAX, DOGE, XRP, LTC} > 0.0 (confirms the positive-IC sub-set is
   correctly identified and the signal is directionally predictive on those assets).

5. **Cross-book avg_corr**: full-portfolio avg_corr delta < +0.02 vs S24-2 baseline.

### Rejection criteria (any one triggers rejection)

- CPCV mean Sharpe ≤ 0.800 (no improvement over uniform MSM — revert to S24-2)
- CPCV positive path rate < 60%
- FC composite IC < 0.040
- MSM IC on {BTC, AVAX, DOGE, XRP, LTC} ≤ 0.0 (asset sub-set is also anti-predictive)
- avg_corr increases by ≥ +0.02

**On rejection:** Revert the two fc.py lines. MSM stays active (weight=1.0) but
uniform. Record why the sub-set restriction didn't help. Consider whether the
2-state HMM structure is appropriate for any assets in this universe, or whether
MSM should be fully reverted (separate decision, requires its own pre-registration).

---

## Expected outcome

If the hypothesis is correct:
- CPCV mean Sharpe should recover toward 0.900–0.960 (partial recovery from S24-2
  regression; not necessarily all the way back to S24-1's 0.957 because BTC MSM IC
  is also modest at +0.017)
- FC composite IC should rise modestly above 0.0509, as ETH/SOL's negative IC drag
  is removed from the 7-asset average
- Regime grid should remain 3/4 or improve to 4/4 (high_vol_neg_trend was −0.089
  in S24-2; the MSM exclusion for ETH/SOL might help or be neutral there)

The test is a calibration of "does the MSM signal's value come from the positive-IC
assets alone, or was the aggregate S24-2 result noise?" If S25 passes, the MSM signal
has a theoretically cleaner interpretation: it is a carry regime detector for assets
with simple carry dynamics, explicitly disabled for assets with complex carry structure.

---

## Run order

1. Write this document (done — pre-registration complete).
2. Make exactly the two code changes listed above to `src/signals/books/fc.py`.
3. Run `uv run python -m src validate cpcv` once.
4. Run IC diagnostic to verify criteria 3 and 4.
5. Check avg_corr from CPCV output for criterion 5.
6. Accept or reject based solely on the five criteria above.
7. Update this document's post-run record.
8. If accepted, commit and run `validate regime-grid`.

---

## Post-run record

### S25-1 (asset-conditional MSM) — REJECTED 2026-04-11

IC checks:
- FC composite IC (ETH/SOL MSM excluded): 0.0554  [≥ 0.0509 S24-2 baseline ✓]
- MSM IC on active assets {BTC, AVAX, DOGE, XRP, LTC}: +0.034  [> 0 ✓]
  Per-symbol: BTC=+0.017, AVAX=+0.070, DOGE=+0.025, XRP=+0.035, LTC=+0.025

Acceptance criteria check:
1. CPCV Sharpe > 0.800: **0.732 — FAIL** ← rejection triggered
2. CPCV ≥ 60% positive paths: 87% (13/15) ✓ PASS
3. FC composite IC ≥ 0.0509: 0.0554 ✓ PASS
4. MSM IC on active assets > 0: +0.034 ✓ PASS
5. avg_corr delta < +0.02: ✓ PASS (within normal range)

CPCV result: 13/15 positive (87%), Mean Sharpe = 0.732 ± 0.515
Baseline (S24-2, uniform MSM): 14/15 positive, Mean Sharpe = 0.800
Delta: Sharpe −0.068, paths −1 (worse on both metrics)

DECISION: REJECTED — primary criterion (CPCV Sharpe > 0.800) not met.
Two fc.py lines reverted. MSM stays at weight=1.0 applied uniformly to all 7 assets.

### Key finding — IC/Sharpe divergence

The FC composite IC *improved* when ETH/SOL were excluded from MSM (0.0509→0.0554),
yet CPCV Sharpe *degraded* (0.800→0.732). This is a real and important result:

**IC measures signal directional accuracy. CPCV Sharpe measures portfolio P&L.**
They can diverge when a "wrong direction" signal has beneficial portfolio effects
through size suppression or correlation structure.

Most likely mechanism: MSM was anti-predictive for ETH/SOL in IC terms (−0.182,
−0.120), meaning it often said "not stable carry" when carry actually persisted.
This negative signal *reduced* long FC positions on ETH/SOL at those moments.
Even though the IC was negative (wrong direction), the size reduction may have
coincidentally protected against drawdowns in high-risk ETH/SOL periods across
CPCV paths — functioning as an accidental risk gate.

Implication: the MSM signal's value in the FC book may not be purely predictive
(IC-based) but partially structural (position-suppression effect on the two most
volatile assets). Removing it broke that structure.

### Implications for next steps

1. Do NOT attempt further asset-conditional MSM variants without a new theoretical
   mechanism — the IC/Sharpe divergence suggests the signal's value is structural,
   not cleanly predictive, and further slicing will likely produce similar failures.

2. If the 0.800 CPCV Sharpe (S24-2 baseline) is the floor the strategy needs to
   beat for the next experiment, candidates must operate on a different dimension:
   - A new signal family (CT or TF book improvements)
   - A regime layer refinement
   - A position sizing or risk layer change

3. The current CPCV Sharpe progression (S23: 0.998 → S24-1: 0.957 → S24-2: 0.800)
   warrants review before adding further model-based signals. Consider whether the
   model-based signals (GARCH, MSM) are genuinely additive or are adding complexity
   without proportional benefit. If both were removed, the system would revert to
   S23's 0.998 — which was already 15/15 CPCV paths.

4. A legitimate next question: should S24-1 (GARCH) and S24-2 (MSM) be reverted
   to recover the 0.998 baseline, or accepted as part of the architecture? This
   requires a deliberate decision, not automatic acceptance because individual
   gates passed.

### Regime grid: not run (rejected before this step)
### DSR documented trial count: 26 (unchanged — S25 adds 1, same as pre-registered)
