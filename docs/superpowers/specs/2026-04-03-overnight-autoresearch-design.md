# Overnight Autoresearch — Design Spec

**Date:** 2026-04-03
**Author:** Drew Verzino + Claude
**Status:** Draft — awaiting approval

---

## Problem Statement

The PRISM autoresearch system (`autoresearch/program.md`) drives a Claude Code session
through an iterative signal research loop: hypothesize, implement, test, evaluate,
keep/discard, log. Currently, each experiment consumes ~15-20K tokens of context
(re-reading program.md, results.tsv, signal files, eval output). After ~8-12
experiments, the context window is exhausted and Claude loses the program instructions,
leading to degraded hypotheses, hallucinated results, or session failure.

**Goal:** Enable autoresearch to run unattended overnight in a single long Claude Code
session, maximizing experiment throughput while maintaining research rigor. Add tiered
evaluation and smart stopping criteria so the session produces a clean morning report.

---

## Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Session model | Single long-running session | User preference; simplest infra |
| Context management | Periodic self-summarization (checkpoint.md) | Preserves narrative hypothesis quality |
| Stopping criteria | Per-track exhaustion + parameter budget + rotation failure | Maximizes exploration across all 6 research tracks |
| Evaluation tiers | 3 tiers (signal quality → robustness → portfolio) | Fast gate for every experiment; heavy validation only on keeps |
| Parameter budget | 15 baseline / 20 soft cap / 25 hard cap | Gives overnight agent room to explore while maintaining discipline |
| Checkpoint frequency | Every 5 experiments | Balances context savings vs. overhead |

---

## 1. Context Management Protocol

### Problem
`program.md` is ~680 lines (~4K tokens). Each experiment re-reads it plus results.tsv,
signal book files, and eval output. This burns ~15-20K tokens per iteration, exhausting
the context window after ~10 experiments.

### Solution: Periodic Self-Summarization

**Checkpoint file:** `autoresearch/notes/checkpoint.md`

Every 5 experiments, the agent writes (overwrites) a compressed state document:

```markdown
# Autoresearch Checkpoint
**Updated:** YYYY-MM-DD HH:MM (after experiment N)
**Branch:** autoresearch/YYYYMMDD-HHMM

## Current State
- Best composite: [value] (experiment [N])
- IC breakdown: TFL=[x] TFS=[x] CTL=[x] CTS=[x]
- Avg pairwise corr: [x]
- Param count: [x]/25
- Experiments this session: [x] run, [x] kept, [x] discarded

## Last 5 Experiments
| # | Track | Status | Composite | Description |
|---|-------|--------|-----------|-------------|
| N | ... | keep/discard | ... | ... |

## Failure Patterns (do NOT repeat)
- [Pattern 1]: [why it failed]
- [Pattern 2]: [why it failed]

## Track Status
| Track | Experiments | Consecutive Discards | Status |
|-------|-------------|---------------------|--------|
| 1 | ... | .../5 | active/exhausted |
| 2 | ... | .../5 | active/exhausted |
| ...

## Next Hypotheses (ranked)
1. [Hypothesis]: [expected mechanism], [target book], [expected IC impact]
2. [Hypothesis]: ...
3. [Hypothesis]: ...
```

### Selective Re-reading Rules

On each iteration, the agent reads:
1. **Always:** `checkpoint.md` (compact state — ~1-2K tokens)
2. **Always:** The specific signal book file it plans to modify (1 of 4)
3. **Only if unsure about a constraint:** Full `program.md` reference sections
4. **Only if checkpoint seems stale:** Full `results.tsv`

This reduces per-iteration context from ~15-20K to ~5-8K tokens, enabling roughly
2-3x more experiments per session.

### Checkpoint Lifecycle

- Created after experiment 5, overwritten every 5 experiments thereafter.
- The checkpoint is a working document — not archival. Research summaries
  (every 10 experiments) remain the archival record.
- If the session ends between checkpoints, the morning report captures final state.

---

## 2. Smart Stopping Criteria

The session stops gracefully when further research is unlikely to yield improvements.
Three criteria — any one triggers a stop.

### Criterion 1: Per-Track Exhaustion (All Tracks Dead)

- Each of the 6 research tracks has an independent "consecutive discard" counter.
- After **5 consecutive discards** on a single track, that track is marked **exhausted**.
- The agent may also explicitly mark a track as exhausted if it determines (with
  documented reasoning) that no viable hypotheses remain.
- **Session stops when all 6 tracks are exhausted.**

This means: 5 discards on Track 1 does NOT stop the session — the agent rotates to
the next active track and keeps working. The session only stops when every track has
been tried and failed.

Track discard counters reset to 0 when a "keep" occurs on that track.

### Criterion 2: Parameter Budget Hard Cap

- **15 parameters:** Baseline budget (current state: 13/15).
- **15-20 parameters:** Soft cap. Agent can add parameters but must document the
  justification in the experiment log and checkpoint.
- **20-25 parameters:** 1-in-1-out zone. Adding a new parameter requires removing
  an existing one. The removal must be logged with rationale.
- **25 parameters:** Hard cap. No new parameters allowed. If the next hypothesis
  requires a new parameter and no removal candidate exists, stop.

### Criterion 3: Full Rotation Failure

If the agent completes a full rotation through all 6 tracks (at least one experiment
per active track) with zero keeps, the session stops. This catches the case where
no individual track has hit 5 discards yet but progress has stalled globally.

### Graceful Exit Procedure

When any stopping criterion fires:

1. Write final checkpoint
2. Generate morning report (see Section 5)
3. Commit all changes with message: `autoresearch: overnight session complete — [N] experiments, [K] kept`
4. Stop cleanly (do not attempt further experiments)

---

## 3. Tiered Evaluation System

Three evaluation tiers. Each higher tier runs less frequently and provides deeper
validation.

### Tier 1: Signal Quality (every experiment)

**File:** `autoresearch/evaluate.py` (existing, IMMUTABLE)

**Metrics:**
- Mean IC (7-day forward Spearman rank correlation)
- Average pairwise book-level signal correlation
- Composite score: `mean_ic - 0.5 * avg_pairwise_corr`
- Overfitting flags (max IC, IC jump ratio, max avg corr)

**Cost:** ~30-60 seconds
**Gate:** Hard. Must pass (composite improves, flags NONE) to be kept.

### Tier 2: Signal Robustness (every "keep")

**File:** `autoresearch/evaluate_robustness.py` (NEW)

**Metrics:**

1. **IC Decay Curve**
   - Compute Spearman rank IC at horizons: [1d, 3d, 7d, 14d, 28d]
   - A signal with IC only at the 7d eval horizon but zero elsewhere is suspicious
     (curve-fitted to the evaluation metric).
   - **Flag:** IC at 7d is >3x the average IC across other horizons.

2. **Rolling IC Stability**
   - 63-day rolling IC for each book.
   - Report: mean, std, % of windows with IC > 0.
   - **Flag:** IC std > 2x mean IC (unstable signal).
   - **Flag:** <40% of rolling windows have positive IC.

3. **Signal Turnover**
   - Average absolute week-to-week change in signal values per book.
   - **Flag:** Annualized turnover equivalent > 500%.

**Cost:** ~60-90 seconds additional
**Gate:** Advisory. Results logged to `results_detail.jsonl` with warning flags.
Does NOT auto-discard — the agent reviews flags and decides whether to investigate
or proceed. Persistent Tier 2 warnings across multiple keeps should trigger
investigation.

### Tier 3: Portfolio Validation (every 5th "keep")

**File:** `autoresearch/evaluate_portfolio.py` (NEW)

**Metrics:**

1. **Full IS Backtest**
   - Run the portfolio pipeline (regime conditioning, risk management, position
     sizing) on the IS data period.
   - Report: annualized Sharpe, CAGR, max drawdown, realized vol, Calmar ratio.
   - Compare to the last Tier 3 run's metrics.

2. **CPCV Snapshot**
   - Run CPCV with N=6, k=2 (15 paths).
   - Report: % positive paths, mean OOS Sharpe, PBO estimate.
   - Compare to last Tier 3 run.

**Cost:** ~3-5 minutes
**Gate:** Advisory with red flags. If any of these degrade vs. the previous Tier 3:
  - % positive CPCV paths drops by >10 percentage points
  - PBO increases by >0.10
  - Max drawdown worsens by >5 percentage points
  - Sharpe drops by >0.15

...then flag prominently in checkpoint and morning report. The agent should
investigate before continuing signal modifications.

### Tier Composition in the Loop

```
Experiment N
  → Run Tier 1 (always)
  → Discard? → log to results.tsv, increment track discard counter, next iteration
  → Keep? → reset track discard counter
    → Run Tier 2 (signal robustness)
    → Log all metrics to results_detail.jsonl
    → Is this the 5th keep this session?
      → Yes: Run Tier 3 (portfolio validation)
      → Log portfolio metrics, flag any degradation
    → Next iteration
```

### Results Logging

**Existing (unchanged):** `autoresearch/results.tsv`
- Tier 1 metrics only (backward compatible)
- Same 13-column format

**New:** `autoresearch/results_detail.jsonl`
- One JSON line per experiment
- Contains all tier results when available

```json
{
  "experiment": 25,
  "timestamp": "2026-04-04T02:15:00",
  "commit": "abc1234",
  "tier1": {
    "mean_ic": 0.015,
    "tfl_ic": 0.062,
    "tfs_ic": 0.018,
    "ctl_ic": 0.031,
    "cts_ic": -0.055,
    "avg_corr": 0.205,
    "composite": -0.088,
    "flags": "NONE",
    "test_status": "PASS",
    "tests": "430/430"
  },
  "status": "keep",
  "track": 2,
  "description": "...",
  "tier2": {
    "ic_decay": {"1d": 0.008, "3d": 0.012, "7d": 0.015, "14d": 0.010, "28d": 0.005},
    "rolling_ic_stability": {"mean": 0.014, "std": 0.022, "pct_positive": 0.58},
    "signal_turnover": {"tfl": 0.12, "tfs": 0.08, "ctl": 0.05, "cts": 0.04},
    "flags": ["NONE"]
  },
  "tier3": null
}
```

Tier 3 entry (when run):
```json
{
  "tier3": {
    "sharpe": 0.68,
    "cagr": 0.032,
    "max_dd": -0.058,
    "realized_vol": 0.052,
    "calmar": 0.55,
    "cpcv_pct_positive": 0.80,
    "cpcv_mean_sharpe": 0.695,
    "pbo": 0.125,
    "vs_previous": {
      "sharpe_delta": +0.05,
      "pbo_delta": -0.02,
      "dd_delta": -0.003
    },
    "flags": ["NONE"]
  }
}
```

---

## 4. Program.md Modifications

The existing `program.md` is augmented with three new sections. No existing sections
are removed or restructured — the new content is additive.

### New Section: "## Context Management Protocol"
**Location:** After the existing "## The Loop" section.

Contains:
- Checkpoint instructions (every 5 experiments, write `checkpoint.md`)
- Selective re-reading rules (checkpoint always; full reference sections only when unsure)
- Checkpoint file format specification
- What belongs in checkpoint vs. results.tsv vs. research summaries

### New Section: "## Stopping Criteria"
**Location:** After Step 5 (Keep or Discard).

Contains:
- Per-track exhaustion rules (5 consecutive discards → track dead)
- Parameter budget tiers (15/20/25)
- Full rotation failure rule
- Graceful exit procedure

### New Section: "## Tiered Evaluation Protocol"
**Location:** After Step 4 (Evaluate), before Step 5.

Contains:
- Tier 1/2/3 descriptions, when each fires, what metrics they produce
- How to parse and log each tier's output
- Advisory flags vs. hard gates
- `results_detail.jsonl` format specification

### Modified Step 5: Keep or Discard
Updated to include:
- After KEEP: run Tier 2 evaluation, log to results_detail.jsonl
- After every 5th KEEP in the session: run Tier 3 evaluation
- Track discard counters: increment on discard, reset on keep

### New Step 8: Morning Report
**Location:** After Step 7 (Periodic Research Notes).

A terminal step triggered by stopping criteria:
- Generate `autoresearch/notes/morning_report_YYYYMMDD.md`
- Session stats, composite progression, per-track results
- Tier 2/3 highlights and flags
- Key findings and failure patterns
- Recommended next actions for the next session
- Commit everything and stop cleanly

### Parameter Budget Update
The existing parameter registry section is updated:
- Baseline budget: 15 (unchanged)
- Soft cap: 20 (new — requires documented justification)
- 1-in-1-out zone: 20-25 (new — add one, remove one)
- Hard cap: 25 (new — absolute maximum)

---

## 5. Morning Report Format

Generated when any stopping criterion fires. Saved to
`autoresearch/notes/morning_report_YYYYMMDD.md`.

```markdown
# Overnight Autoresearch Report — YYYY-MM-DD

## Session Summary
- **Branch:** autoresearch/YYYYMMDD-HHMM
- **Duration:** ~Xh (experiments [start]-[end])
- **Experiments:** [total] run, [kept] kept, [discarded] discarded
- **Stop reason:** [which criterion fired]

## Composite Progression
- Start: [value] (experiment [N])
- End: [value] (experiment [M])
- Net change: [+/- value] ([%])

## IC Breakdown (start vs. end)
| Book | Start IC | End IC | Delta |
|------|----------|--------|-------|
| TFL | ... | ... | ... |
| TFS | ... | ... | ... |
| CTL | ... | ... | ... |
| CTS | ... | ... | ... |

## Experiments Summary
| # | Track | Status | Composite | Description |
|---|-------|--------|-----------|-------------|
| ... | ... | ... | ... | ... |

## Track Status
| Track | Experiments | Keeps | Status |
|-------|-------------|-------|--------|
| 1 | ... | ... | active/exhausted |
| ... | ... | ... | ... |

## Tier 2 Highlights
[Any robustness flags across kept experiments]

## Tier 3 Results (if run)
[Portfolio validation metrics, deltas vs. previous]

## Key Findings
1. [Finding 1]
2. [Finding 2]

## Failure Patterns
1. [Pattern 1]: [why it fails, what to avoid]
2. [Pattern 2]: ...

## Recommended Next Actions
1. [Priority 1]
2. [Priority 2]
3. [Priority 3]

## Parameter Budget
[current]/25 used. [List any parameters added/removed this session.]
```

---

## 6. New Files to Create

| File | Purpose | Immutable? |
|------|---------|-----------|
| `autoresearch/evaluate_robustness.py` | Tier 2: IC decay, rolling stability, turnover | Yes (after creation) |
| `autoresearch/evaluate_portfolio.py` | Tier 3: full backtest + CPCV snapshot | Yes (after creation) |
| `autoresearch/results_detail.jsonl` | Rich experiment log (all tiers) | Agent-writable (append only) |
| `autoresearch/notes/checkpoint.md` | Rolling context checkpoint | Agent-writable (overwrite) |
| `autoresearch/notes/morning_report_YYYYMMDD.md` | Per-session morning report | Agent-writable (create once) |

---

## 7. Files Modified

| File | Changes |
|------|---------|
| `autoresearch/program.md` | Add 3 new sections (context mgmt, stopping criteria, tiered eval), modify Step 5, add Step 8, update param budget |

---

## 8. Files NOT Modified

| File | Reason |
|------|--------|
| `autoresearch/evaluate.py` | Immutable Tier 1 evaluator |
| `autoresearch/results.tsv` | Format unchanged (backward compatible) |
| `src/signals/books/*.py` | Signal files — modified by the agent during experiments, not by this design |
| `src/regime/templates.py` | Locked template weights |
| `CLAUDE.md` | Updated separately if needed after implementation |

---

## 9. Risks and Mitigations

| Risk | Mitigation |
|------|-----------|
| Tier 3 takes 3-5 min, slowing the loop | Only runs every 5th keep — amortized cost is low |
| Checkpoint format drifts over time | Format is specified in program.md; agent follows spec |
| Agent ignores stopping criteria | Rules are explicit and checkable; morning report documents stop reason |
| results_detail.jsonl gets corrupted | Append-only; each line is independent JSON |
| Parameter budget expansion enables overfitting | Soft/hard caps with documentation requirements; DSR trial count still applies |
| Context still exhausts despite checkpoints | Checkpoint reduces per-iteration from ~15-20K to ~5-8K tokens; enables ~25-40 experiments |
