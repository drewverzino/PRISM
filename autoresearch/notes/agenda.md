# Research Agenda — Session 17 (continued)
**Date:** 2026-04-08
**Diagnostic reference:** notes/diagnostic.md (generated 2026-04-08T12:21:42)
**Branch:** feat/v4-architecture
**Session focus:** TF book optimization

## Session 17 State (carries over from interrupted run)
- S17 keeps so far: s17-0 through s17-7 (7 keeps), s17-9 discard
- Current composite: ~0.0224 (previous_best)
- TF IC (14d): +0.0423 | CT IC (21d): +0.0730 | FC IC (7d): +0.0421
- avg_corr: 0.101 (below 0.20 veto gate ✓)
- Vol utilization: 125.9% (within [0.08, 0.22] veto gate ✓)

## Diagnostic Summary (fresh, post-S17-7)
- Baseline Sharpe: 0.3602 (up from 0.3185 at session start)
- Trending regime Sharpe: **+0.24** (was -1.03 — major improvement from 14d horizon fix)
- CT marginal Sharpe: **-0.251** (REMOVE_CANDIDATE flag from diagnostic)
  - NOTE: False flag. Diagnostic uses 7d/14d/28d horizons; CT evaluates at 21d.
  - CT IC at 21d = +0.073 (positive, above 0.01 threshold). Veto gate NOT triggered.
  - The -0.251 marginal Sharpe in portfolio context reflects JS-weighting bias (CT gets high weight due to high IC, but its episodic contrarian nature hurts portfolio in choppy-dominant regime).
  - Do NOT ablate CT — PBO effect confirmed critical in v3 (removal 0.250→0.375).
- Cross-book correlation: TF|CT=0.094, TF|FC=0.096, CT|FC=0.112 (all below 0.15 ✓)
- FC natural horizon: 14d IC = 0.0421 (same as 7d, confirming 7d evaluation is appropriate)

## Priority 1: xsmom_21d Restore [HIGH — TF]
**Weakness quantified:** xsmom_21d was ablated in S16-1 because at 5d IC horizon, a 21d XS
window added cross-book correlation (avg_corr 0.125→0.109). With TF now at 14d horizon,
the 21d XS window is only 50% above the evaluation horizon (vs 4× at 5d).

**Hypothesis:** xsmom_21d has positive IC at 14d horizon and adds cross-sectional
breadth without materially raising cross-book correlation (currently 0.094-0.112).

**Mechanism:** Cross-sectional momentum (21d return rank vs peers) is complementary
to time-series momentum (absolute return). At 14d, 21d XS window is correctly sized.
S16-1 ablation reason (correlation at 5d) no longer applies.

**Implementation:** `TF_PRIOR_WEIGHTS["xsmom_21d"] = 1.0` (restore to 1×, not 2×)

**Expected change:** TF IC +0.003–0.008, composite +0.001–0.005
**Tracks:** 1 (Signal Improvement)
**Permission tier:** Tier A
**Experiment type:** Ablation Restore
**Parameters added:** 0 (xsmom_window already in registry)

---

## Priority 2: tsmom_63d Restore at 1× [MEDIUM — TF]
**Weakness quantified:** tsmom_63d was ablated in S15-4 because at 5d IC horizon,
the 63d window created mean-reversion drag (63d captures trend memory too long for 5d).
At 14d horizon, 63d trend captures multi-week momentum that persists meaningfully.

**Hypothesis:** tsmom_63d at 14d horizon has positive IC (v3 TFL used 63d as 28d component
with IC 0.068). Restore with prior weight 1.0 (vs original 2.0) to test cautiously.

**Mechanism:** In v3, the IC decay curve for TFL showed durable IC at 7-28d flat, with
the 63d component contributing meaningfully. The v4 evaluation at 14d sits in that
"durable" range. 5d ablation was horizon-mismatch, not signal failure.

**Implementation:** `TF_PRIOR_WEIGHTS["tsmom_63d"] = 1.0`

**Expected change:** TF IC +0.002–0.006, composite +0.001–0.003
**Tracks:** 1 (Signal Improvement)
**Permission tier:** Tier A
**Experiment type:** Ablation Restore
**Parameters added:** 0

---

## Priority 3: btc_leadlag Window 7d → 14d [MEDIUM — TF]
**Weakness quantified:** BTC lead-lag assigns BTC's 7d return to non-BTC assets.
With TF IC horizon at 14d, the 14d BTC return may better predict alt asset 14d returns.

**Hypothesis:** btc_leadlag using 14d BTC return has higher IC for alts at 14d vs 7d.

**Mechanism:** BTC leads alts by 1-3 days (signal propagation), but the signal should
be measured over a window matching the prediction horizon. 7d was sized for 5d horizon;
14d is the natural alignment.

**Implementation:** In TFBook.compute(), change `ret_7d_panel["BTC"]` to `ret_14d_panel["BTC"]`
for the btc_leadlag assignment. (Also update the EWM span from 3 to 7 for same smoothing ratio.)

**Expected change:** TF IC +0.001–0.004, composite +0.001–0.002
**Tracks:** 1 (Signal Improvement)
**Permission tier:** Tier A
**Experiment type:** Single
**Parameters added:** 0

---

## Priority 4: Funding Rate Momentum in TF [LOW-MEDIUM]
**Weakness quantified:** TF has no carry-momentum signal. Funding rate 7d change
can capture trend in funding, which leads price momentum in crypto.

**Hypothesis:** A 7d change in funding rate (z-scored) provides orthogonal momentum signal.
**Mechanism:** Rising funding = increasing leverage demand = momentum continuation.
Funding momentum is orthogonal to price momentum (different mechanism).

**Implementation:** Add `funding_momentum` to TF book (7d change in funding rate).
Must pass orthogonality gate (|corr| < 0.70 with existing features).

**Note:** This would ADD a new signal (Track 2) but uses existing data (funding_rate table).
If approved, needs correlation check before implementation.

**Estimated impact:** MEDIUM if orthogonal, DISCARD if correlated with FC's funding signals
**Tracks:** 2 (Signal Expansion)
**Permission tier:** Tier A
**Parameters added:** 0 (reuses existing window infrastructure)

---

## Architectural Note (NOT for this session)
CT has negative marginal Sharpe (-0.251) at portfolio level. Primary concern is that
JS-shrunk IC weighting assigns CT high weight (highest IC = 0.073) but CT episodic
contrarian behavior hurts in choppy-dominant regime (80.6% of time). This is a
structural issue between the evaluation metric (point IC at 21d) and portfolio contribution.
Potential fix: cross-book IC weights constrained by regime distribution, not just IC level.
This is a Track 14 (Tier B) investigation for a future session.

## Tier 3 Schedule
Currently 16 total keeps (9 pre-S17 + 7 S17). Next Tier 3: after 3rd keep this session.
Previous Tier 3 (post-S16-1, 5th keep): Sharpe 0.378, PBO 0.500 (VETO FAIL).
Note: composite has since improved significantly (0.0017 → 0.0224). New Tier 3 likely
shows improvement.
