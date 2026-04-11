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

## Post-run record (to be filled in after running)

- S25-1 (asset-conditional MSM): [PENDING]
- CPCV result: [PENDING]
- FC composite IC: [PENDING]
- MSM IC on active assets: [PENDING]
- Regime grid: [PENDING]
- Decision: [PENDING]
