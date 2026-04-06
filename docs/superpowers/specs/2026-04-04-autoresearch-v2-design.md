# Autoresearch v2: Diagnostic-First Research Loop

**Date:** 2026-04-04
**Author:** Drew Verzino + Claude
**Status:** Design spec — awaiting approval before implementation

---

## Motivation

The autoresearch system ran 50 experiments across 4 sessions, improving the signal composite
from -0.174 to +0.012 (a +0.186 improvement). All three signal-relevant tracks hit the
5-consecutive-discard exhaustion criterion. The system worked as designed and stopped gracefully.

But the plateau reveals structural limitations in the current approach:

1. **Narrow search space.** The agent can only modify signal logic within 4 fixed books.
   Portfolio construction, regime parameters, template weights, and data pipeline are all
   immutable — even when the diagnostic evidence points to them as the binding constraint.

2. **Wrong evaluation function.** `composite = mean_ic - 0.5 * avg_corr` at a fixed 7d
   horizon is blind to CTS's natural 28d peak (losing 23% of its information), ignores
   portfolio-level effects entirely, and has a saturated diversity term (avg_corr = 0.082,
   penalty contributes only 0.041).

3. **Greedy single-step search.** Each experiment must beat the previous best or it's
   discarded. This prevents compound improvements where intermediate steps look neutral
   and ablation of dead-weight signals that accumulated over 20 keeps.

4. **No reasoning phase.** The agent spends ~5% of tokens thinking and ~95% doing. A senior
   quant researcher inverts that ratio — diagnosing weaknesses, building intuition, and only
   running experiments with strong theoretical backing.

## Design Overview

Replace the tight "hypothesize -> implement -> evaluate -> keep/discard" loop with a
phased research cycle:

```
PHASE 0: ORIENT     (10-15% of session)  -> Diagnose weaknesses, build agenda
PHASE 1: RESEARCH   (70-80% of session)  -> Hypothesize -> Experiment -> Interpret -> Decide
PHASE 2: CONSOLIDATE (5-10% of session)  -> Ablation pass, update understanding, morning report
```

Key changes:
- **Diagnostic-first:** Mandatory analysis phase before any code changes
- **Portfolio-level evaluation:** Geometric mean of Sharpe x Sortino x Calmar, multiplied by CPCV robustness
- **15 research tracks** spanning signals, data, portfolio, risk, and quantitative methods
- **Tiered permissions:** Autonomous for signals/data, Tier 3 gate for portfolio/regime, written rationale for template weights
- **Four experiment types:** Single, compound, ablation, held-for-compound
- **Cross-session continuity:** Living `understanding.md` document

---

## Section 1: The Research Loop

### Session Structure

```
+-----------------------------------------------------+
|  PHASE 0: ORIENT  (10-15% of session budget)        |
|  Read state -> Run diagnostics -> Build research     |
|  agenda                                              |
+-----------------------------------------------------+
|  PHASE 1: RESEARCH CYCLES  (70-80% of session)      |
|  For each agenda item:                               |
|    Hypothesize -> Experiment -> Interpret -> Decide   |
|    (may run 1-3 experiments per agenda item)          |
+-----------------------------------------------------+
|  PHASE 2: CONSOLIDATE  (5-10% of session)            |
|  Ablation pass -> Update understanding -> Morning    |
|  report                                              |
+-----------------------------------------------------+
```

### Phase 0: Orient

Before any code changes, the agent:

1. **Reads state** -- checkpoint.md, understanding.md, last morning report, results history.

2. **Runs diagnostics** -- `python autoresearch/diagnose.py` produces a structured report
   covering 7 analyses (see Section 5: Diagnostic Toolkit):
   - Vol utilization (realized vs target, by regime)
   - Drawdown attribution (which book/regime caused each DD > 5%)
   - Regime P&L decomposition (Sharpe/CAGR/MaxDD by regime)
   - Signal contribution (marginal Sharpe via leave-one-out ablation)
   - IC at natural horizons (per-book IC at peak horizon)
   - Dead weight detection (signals with marginal Sharpe <= 0 AND IC < 0.01)
   - Cross-book correlation (full-sample and regime-conditional)

3. **Builds research agenda** -- A ranked list of 3-5 diagnosed weaknesses, each with:
   - What the weakness is (specific, quantified from diagnostic)
   - Which track(s) could address it
   - Estimated impact (high/medium/low)
   - What permission tier is needed

The agent writes this agenda to `autoresearch/notes/agenda.md` before running any experiments.

### Phase 1: Research Cycles

For each agenda item (highest priority first), the agent runs a mini research cycle:

**Hypothesize.** Form a specific, falsifiable hypothesis targeting the diagnosed weakness:
- What it predicts will change (quantified)
- Why it should work (theory/mechanism, not "let's try it")
- Which track it belongs to
- What permission tier it requires
- What experiment type is appropriate (single/compound/ablation/held)

**Experiment.** Implement and evaluate. Four experiment types available (see Section 6).

**Interpret.** After EVERY experiment (not just keeps), write 3-5 sentences:
- What happened and why
- Whether the result matches the hypothesis
- What this implies for the research agenda
- Whether follow-up experiments are warranted

**Decide.** Four options:
- **Keep:** Improvement confirmed, commit
- **Discard:** No improvement or degradation, revert
- **Hold for compound:** Neutral alone but theoretically sound (max 2 held, expires after 5 experiments)
- **Investigate:** Unexpected result needs more analysis before deciding

### Phase 2: Consolidate

Before ending the session:

1. **Ablation pass** -- If session kept >= 3 experiments, remove the weakest-contributing
   kept change and verify remaining set still improves over session start.
2. **Update understanding.md** -- Living document with strengths, weaknesses, failed patterns,
   open questions (see Section 7).
3. **Morning report** -- Same format as current, plus agenda outcomes.

---

## Section 2: Evaluation Function

### Problem with Current Metric

`composite = mean_ic - 0.5 * avg_corr` (7d horizon, all books) has three blind spots:

1. **Horizon mismatch.** CTS peaks at 28d (0.097) but is measured at 7d (0.075). TFS peaks
   at 3d (0.066) but is measured at 7d (0.048).
2. **No portfolio awareness.** Signal IC improvements that worsen drawdowns are kept.
   Portfolio param changes that close the vol gap are invisible.
3. **Saturated diversity term.** avg_corr is 0.082; the 0.5 penalty is only 0.041.

### Two-Level Evaluation

**Level 1: Signal Scorecard** (for Tier A experiments -- fast, ~30 seconds)

```
signal_score = mean_book_ic_at_natural_horizon - 0.3 * avg_corr
```

Changes from current:
- Book-specific IC horizons: {tfl: 7, tfs: 3, ctl: 7, cts: 28}
  (derived from Tier 2 IC decay curves, not optimized)
  These horizons are FIXED from current data and treated like evaluation infrastructure --
  only changed between sessions with human approval, not during autoresearch runs.
  If the diagnostic (Section 5.5) shows peaks have shifted, the agent notes this in
  understanding.md for human review.
- Correlation penalty reduced from 0.5 to 0.3
  (avg_corr is 0.082; 0.5 over-dominates at this level)

Infrastructure (Spearman IC, pairwise correlation, overfitting flags, parameter budget)
stays identical.

**Level 2: Portfolio Scorecard** (for Tier B/C experiments -- ~3 minutes)

```
risk_quality = (sharpe * sortino * calmar) ^ (1/3)     # geometric mean
portfolio_score = risk_quality * (cpcv_pct_positive / 100)
```

Sortino uses MAR = 0% (downside deviation computed against zero return, not risk-free rate).
This is standard for absolute-return strategies with no benchmark.

The geometric mean requires ALL THREE risk metrics to be good -- high Sharpe with terrible
drawdowns gets caught by Calmar. High Calmar from a lucky recovery gets caught by Sortino.
The CPCV multiplier ensures OOS robustness.

**Veto gates (any failure blocks a keep):**
- PBO < 0.30
- No single book IC < 0 at its natural horizon
- avg_corr < 0.20
- Realized vol within [0.08, 0.22]
- Max drawdown > -40%

**When to use which level:**

| Experiment type              | Primary metric         | Required evaluation              |
|------------------------------|------------------------|----------------------------------|
| Signal logic change          | Level 1 (signal)       | Tier 1 always; Tier 3 every 3rd keep |
| Data pipeline change         | Level 1 (signal)       | Tier 1 always; Tier 3 every 3rd keep |
| Portfolio/regime param       | Level 2 (portfolio)    | Tier 3 immediately, every time   |
| Template weight change       | Level 2 (portfolio)    | Tier 3 immediately + regime grid |

### Keep/Discard Logic

**Level 1 experiments:** Keep if signal_score strictly improves AND no veto gates fail.

**Level 2 experiments:** Keep if portfolio_score strictly improves AND no veto gates fail
AND documented rationale logged to results_detail.jsonl.

**Ablation experiments:** Keep the removal if portfolio_score does not degrade by more
than 0.02.

---

## Section 3: Research Tracks

15 tracks in 4 groups. Each track has a permission tier controlling what evaluation is
required.

### Signal Space

**Track 1: Signal Improvement** (Tier A -- Autonomous)
- Modify existing signal components: gating logic, scaling formulas, multi-confirm thresholds
- Evaluated at Level 1 with natural-horizon ICs
- Reset from exhaustion due to new evaluation function

**Track 2: Signal Expansion** (Tier A -- Autonomous)
- Add new signal components or replace weak ones
- Orthogonality gate: |rolling 63d IC corr| < 0.70 with existing signals
- Marginal Sharpe contribution must be > 0 (from diagnostic)
- Reset from exhaustion due to new evaluation function

**Track 8: Feature Engineering** (Tier A -- Autonomous)
- New transformations of existing data (not new sources -- that's Track 3)
- Examples: fractional differentiation at different d values, wavelet decomposition,
  alternative vol estimators (Yang-Zhang vs Parkinson), entropy features, rolling PCA
- Orthogonality gate applies

**Track 11: Cross-Asset Dynamics** (Tier A -- Autonomous)
- Lead-lag relationships, contagion signals, pair-level effects
- Examples: BTC returns as 1-3 day leading indicator for alts, ETH/BTC ratio as risk
  appetite proxy, contagion detection (BTC DD > 10% -> suppress alt longs)
- These become signal inputs; orthogonality gate applies

**Track 12: Signal Interaction** (Tier A -- Autonomous)
- Non-linear signal combinations, conditional dependencies between books
- Examples: TFL x CTL suppression (trending + contrarian shouldn't agree),
  TFS strength conditional on CTS activation, regime-conditional interaction terms
- Must document theoretical mechanism (no black-box non-linearity)

### Data Space

**Track 3: Data Sources** (Tier A -- Autonomous)
- New features from existing or new data sources
- Examples: CoinGlass aggregate OI, leverage ratio, alternative MVRV computation
- Adding features can't overfit if signals still pass composite

### Portfolio Space

**Track 4: Portfolio Construction** (Tier B -- Tier 3 Gate)
- Modify: target_scale, conviction formula, CUSUM decay parameters, granularity filter,
  Ledoit-Wolf window, correlation cap, drawdown scaling, Kelly fraction
- Must run full Tier 3 immediately and document rationale
- Examples: calibrate target_scale to close vol gap, conviction v2 with tighter barriers

**Track 5: Regime Parameters** (Tier B -- Tier 3 Gate)
- Modify: exposure scalars, ADX/vol_ratio/breadth thresholds, HMM hyperparameters,
  blender fallback logic
- Must run Tier 3 immediately + regime stability grid (>= 3/4 cells positive)
- Examples: adjust Stress exposure scalar based on P&L decomposition

**Track 6: Template Weights** (Tier C -- Tier 3 + Written Rationale)
- Modify: the 3x4 regime-conditional weight matrix
- Highest permission tier. Requirements:
  1. Written first-principles rationale BEFORE implementing
  2. Full Tier 3 immediately
  3. Regime stability grid >= 3/4 cells positive
  4. No single regime Sharpe degrades > 0.10
  5. Max 2 template weight experiments per session
- Commit format: `autoresearch: TEMPLATE WEIGHT -- [desc] -- RATIONALE: [1-line]`

**Track 9: Cost & Execution** (Tier B -- Tier 3 Gate)
- Signal smoothing, rebalance threshold, cost-aware sizing, turnover penalties
- Must run Tier 3 because changes affect realized P&L directly

**Track 10: Risk Management** (Tier B -- Tier 3 Gate)
- Drawdown scaling curves, circuit breaker thresholds, dynamic correlation cap,
  regime-conditional risk limits
- Distinct from Track 4: risk is about PROTECTING capital, not DEPLOYING it

### Methods & Analysis

**Track 7: Ablation & Pruning** (Tier A -- Autonomous)
- Remove dead-weight signals (marginal Sharpe <= 0), simplify compound signals,
  merge signals correlated > 0.70
- Keep removal if portfolio_score doesn't degrade > 0.02
- Frees parameter budget

**Track 13: Stress Testing** (Split permissions)
- Analysis mode (Tier A): Diagnose specific stress periods, attribution reports. No code.
  Output to `notes/stress_[period].md`.
- Fix mode (Tier B): Targeted fix for diagnosed stress weakness. Must show fix improves
  target period without degrading overall portfolio_score > 0.01.

**Track 14: Quantitative Methods** (Tier B -- Tier 3 Gate)
- Apply advanced modeling techniques to any pipeline layer.
- De Prado-inspired methods available:

  | Method                      | Pipeline layer          | Current state                |
  |-----------------------------|-------------------------|------------------------------|
  | Meta-labeling (bet sizing)  | Conviction              | Built, falling back to 1.0   |
  | Triple-barrier labeling     | Signal eval, conviction | Built, barriers too wide     |
  | Fractional differentiation  | Feature stationarity    | Used for MVRV (d=0.4)       |
  | Sequential bootstrapping    | Validation              | Not implemented              |
  | Denoised correlation (M-P)  | Portfolio construction  | Not implemented              |
  | Entropy features            | Signal inputs           | Not implemented              |
  | Structural breaks (SADF)    | Regime, bubble detect   | Not implemented              |
  | Feature importance (MDA)    | Diagnostic, ablation    | Not implemented              |
  | VPIN / microstructure       | Signal inputs           | Not implemented              |
  | Sample uniqueness weights   | Training, evaluation    | Not implemented              |

- Beyond de Prado: mutual information IC, copula-based dependence, Bayesian changepoint
  detection, denoised PCA, online learning for adaptive weights
- Anti-overfitting: methods with learned parameters count against budget. Parameter-free
  methods (M-P denoising, entropy features) preferred.
- Novel methods must be validated on synthetic data first.

**Track 15: Benchmarking & Attribution** (Tier A -- Autonomous)
- Pure analysis, no code changes. Feeds back into diagnostic and agenda.
- Analyses: alpha decomposition (vs BTC/equal-weight/momentum factor), book-level
  attribution by regime, signal decay at portfolio level, turnover decomposition,
  drawdown anatomy.

### Track Rotation & Exhaustion

- No more than 3 consecutive experiments on the same track (unchanged)
- Diagnostic determines track priority (new)
- Cross-track compound experiments allowed (highest permission tier wins)
- Per-track exhaustion at 5 consecutive discards (unchanged)
- Tracks can be re-opened if diagnostic identifies new weakness AND evaluation function
  changed since exhaustion
- Session stops when all tracks with agenda items are exhausted

---

## Section 4: Agent Permissions & Escalation Protocol

### Three Permission Tiers

**Tier A: Autonomous**
- Tracks: 1, 2, 3, 7, 8, 11, 12, 13 (analysis mode), 15
- Standard hypothesis, no special justification
- Evaluated at Level 1; Level 2 every 3rd keep
- Commit: `autoresearch: [track] [description]`

**Tier B: Tier 3 Gate**
- Tracks: 4, 5, 9, 10, 13 (fix mode), 14
- Requirements:
  1. Full Tier 3 immediately (no waiting for Nth keep)
  2. 2-3 sentence rationale in experiment log
  3. All veto gates pass
- Commit: `autoresearch: [track] [description] -- RATIONALE: [1-line]`

**Tier C: Tier 3 + Written Rationale**
- Track: 6 (Template Weights) only
- Requirements:
  1. Structured justification BEFORE implementing (logged to results_detail.jsonl):
     - Which weight, from what to what
     - First-principles argument (market mechanism, not backtest result)
     - What diagnostic motivated this
     - Argument AGAINST the proposal (agent must steelman the opposing case)
  2. Full Tier 3 immediately
  3. Regime stability grid >= 3/4 cells positive
  4. No single regime Sharpe degrades > 0.10
  5. Max 2 per session
- Commit: `autoresearch: TEMPLATE WEIGHT -- [description] -- RATIONALE: [1-line]`

### Escalation Rules (Agent Must Stop & Flag)

1. **Parameter budget breach** -- Past 20 (soft cap): document removal trade. Past 25: full stop.
2. **Veto gate failure** -- Revert to last clean state, flag the issue.
3. **Portfolio score regression > 10%** -- Pause and diagnose before continuing.
4. **Conflicting diagnostics** -- Flag tension rather than choosing arbitrarily.
5. **Novel method (Track 14)** -- First-time methods validated on synthetic data first.

### Hard Prohibitions (Regardless of Tier)

- Touch the holdout (Rule 7 -- sacred)
- Modify evaluation harness code during a session (between-session only, human approval)
- Optimize template weights on IS results (must come from first principles)
- Add > 3 parameters in a single experiment
- Skip Phase 0 (diagnostic is mandatory)
- Claim "clearly profitable" or "strong alpha" without full checklist

---

## Section 5: Diagnostic Toolkit

### Implementation

`autoresearch/diagnose.py` -- standalone script, no arguments, uses IS data split.
Outputs: `autoresearch/notes/diagnostic.md` (human-readable) + JSON summary (machine-readable).
Runtime: ~5-8 minutes (1 full backtest + 16 leave-one-out ablations).
Called once at session start (Phase 0); optionally mid-session after major changes.

### Seven Diagnostic Analyses

**1. Vol Utilization Analysis**

```
Target vol: 15.0%
Realized vol: [X]%
Vol utilization: [X]%

By regime:
  Trending ([X]% of days): realized [X]%, utilization [X]%
  Choppy ([X]% of days):   realized [X]%, utilization [X]%
  Stress ([X]% of days):   realized [X]%, utilization [X]%

Sizing chain decomposition:
  Mean |net_forecast|:    [X]
  Mean conviction:        [X]
  Mean div_mult:          [X]
  Mean exposure_scalar:   [X]
  Mean |target_weight|:   [X] per asset
  Positions killed by granularity filter: [X]%
  Days fully CUSUM-zeroed (CTL+CTS): [X]%
```

Tells the agent WHERE capital is stuck. Primary input for Track 4 prioritization.

**2. Drawdown Attribution**

For each drawdown > 5%: which book caused it, which regime was active, whether regime
classification was correct, what recovered it. Each drawdown decomposed into per-book
P&L contribution.

Primary input for Tracks 5, 6, 10, 13.

**3. Regime P&L Decomposition**

Sharpe, CAGR, MaxDD, % of time, and % of P&L per regime (Trending/Choppy/Stress).
Identifies whether alpha is concentrated in one regime.

The single most important diagnostic for agenda prioritization.

**4. Signal Contribution (Marginal Sharpe)**

Leave-one-out ablation for each of ~16 signal components across 4 books.
Marginal Sharpe = (full portfolio Sharpe) - (portfolio Sharpe without this signal).

Signals with marginal Sharpe <= 0 are immediate ablation candidates (Track 7).
Signals with high contribution in only one regime are stress testing candidates (Track 13).

**5. IC at Natural Horizons**

Per-book Spearman IC at [1d, 3d, 7d, 14d, 28d]. Confirms the horizons used in
Level 1 evaluation. If peaks shift after experiments, agent updates understanding.

**6. Dead Weight Detection**

Signals with BOTH marginal Sharpe <= 0 AND IC < 0.01 at natural horizon.
Removing these frees parameter budget with no performance cost.
Direct input for Track 7.

**7. Cross-Book Correlation Matrix**

Full-sample AND regime-conditional pairwise correlations.
Regime-conditional may reveal hidden overlap masked by the full-sample number.
Flags any pair with correlation > 0.15 in a specific regime.

---

## Section 6: Experiment Types & Search Strategies

### Type 1: Single Experiment

One atomic change, evaluated, kept or discarded. Default for most Track 1/2/3/8 work.
Unchanged from current system.

### Type 2: Compound Experiment

2-3 coordinated changes addressing different aspects of the SAME diagnosed weakness.

Rules:
1. Each component independently justified in hypothesis
2. All components target the same diagnosed weakness
3. Maximum 3 components
4. After a compound keep, run decomposition check next cycle: temporarily revert each
   component to verify positive marginal contribution. Remove zero/negative components.
5. Permission tier = highest tier of any component
6. Commit lists all components

### Type 3: Ablation Experiment

Remove a previously kept change or signal component.

Triggers:
- Diagnostic-driven: marginal Sharpe <= 0 from diagnostic section 4
- Session-end mandatory: if session keeps >= 3, ablate weakest in Phase 2

Keep/discard (inverted):
- Keep removal if portfolio_score doesn't degrade > 0.02
- Discard removal (restore) if portfolio_score drops > 0.02

### Type 4: Held-for-Compound

Neutral/slightly negative in isolation but theoretically sound.

Rules:
1. Maximum 2 held at any time
2. Must be combined or discarded within 5 experiments
3. Hold decision must document: "neutral because [X], combining with [Y] will unlock [Z]"
4. Auto-discard on expiry, revert committed
5. Tracked in results.tsv with status `held`

### Choosing Experiment Type

| Diagnostic finding                                    | Recommended type    |
|-------------------------------------------------------|---------------------|
| Single signal has IC < 0 or marginal Sharpe <= 0      | Ablation (Type 3)   |
| One clear weakness with one clear fix                 | Single (Type 1)     |
| Systemic weakness with multiple contributing factors  | Compound (Type 2)   |
| Promising signal that doesn't improve current metric  | Hold (Type 4)       |
| Unknown -- need to explore                            | Single (Type 1)     |

### Stopping Criteria

1. Per-track exhaustion: 5 consecutive discards (unchanged)
2. Agenda completion: all agenda items addressed (new)
3. Parameter budget: hard cap 25, soft cap 20 (unchanged)
4. Portfolio score plateau: 3 consecutive experiments with change < 0.005 across
   different tracks
5. Full rotation failure: one pass through agenda-relevant tracks with zero keeps

---

## Section 7: Cross-Session Continuity & Infrastructure

### The "Current Understanding" Document

`autoresearch/notes/understanding.md` -- living document persisting across sessions.

Structure:
```
# Portfolio Understanding
**Last updated:** [date] (end of session [N])

## Known Strengths
[quantified, from diagnostics]

## Known Weaknesses
[quantified, with primary/secondary causes]

## Patterns That Don't Work (Don't Repeat)
[grows monotonically -- never removed, only refined]

## Open Questions
[can be promoted to agenda items or retired with evidence]

## Parameter Budget
[current count, dead weight candidates, net available]
```

Rules:
- Updated end of every session (Phase 2)
- Read at start of every session (Phase 0) before diagnostics
- Quantified claims must reference the diagnostic that produced them
- Initialized from existing morning reports and checkpoint failure patterns

### Infrastructure Changes

**New files:**

| File                                | Purpose                                           |
|-------------------------------------|---------------------------------------------------|
| `autoresearch/diagnose.py`          | Diagnostic toolkit -- 7 analyses                  |
| `autoresearch/notes/diagnostic.md`  | Diagnostic report (overwritten each session)       |
| `autoresearch/notes/agenda.md`      | Research agenda (overwritten each session)          |
| `autoresearch/notes/understanding.md` | Living cross-session knowledge                   |

**Modified files:**

| File                              | What changes                                          |
|-----------------------------------|-------------------------------------------------------|
| `autoresearch/evaluate.py`        | Book-specific IC horizons, correlation penalty 0.3     |
| `autoresearch/evaluate_portfolio.py` | Geometric mean of Sharpe x Sortino x Calmar x CPCV |
| `autoresearch/program.md`         | Full rewrite -- new loop, 15 tracks, permissions       |
| `autoresearch/results.tsv`        | New columns: experiment_type, permission_tier, rationale |

**Unchanged files:**

| File                              | Reason                                                |
|-----------------------------------|-------------------------------------------------------|
| `autoresearch/evaluate_robustness.py` | Tier 2 works as-is                               |
| `autoresearch/results_detail.jsonl` | Format works, gets richer content                   |
| `autoresearch/notes/checkpoint.md` | Same mechanism and format                            |
| `autoresearch/notes/morning_report_*.md` | Same format + agenda outcomes section           |

### Backwards Compatibility

- All existing 50 experiments in results.tsv remain valid
- New columns (experiment_type, permission_tier, rationale): old rows get `single`, `A`, empty
- Session numbering continues (next = session 5)
- understanding.md initialized from existing morning reports and checkpoint

### Expected Session Profile

| Metric                      | Current (sessions 1-4) | New system          |
|-----------------------------|------------------------|---------------------|
| Experiments per session     | 13-14                  | 8-12                |
| Keep rate                   | 38% (20/50)            | Target 40-50%       |
| Token budget on reasoning   | ~5%                    | ~25%                |
| Tracks explored per session | 1-2                    | 3-5                 |
| Cross-session coherence     | Morning reports only   | understanding.md    |
| Time to first experiment    | ~2 min                 | ~10-15 min          |
