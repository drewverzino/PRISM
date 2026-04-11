# Pre-v5 Pipeline Baselines

**Frozen:** 2026-04-11 (before v5 pipeline refactor)
**Commit hash:** `ee27bab87ec9eb64ff8ab37668ff44003e62bcd0`
**Branch:** `feat/v5-pipeline` (at HEAD, before any Phase 2 changes)
**Signal state:** S23 baseline (composite 0.036047)

## Purpose

These numbers pin the behavior of the three pre-refactor v4 pipelines. The Phase 2
golden regression test in `tests/test_portfolio/test_pipeline_v4.py` asserts these
numbers match to 6 decimal places after the extraction, proving the refactor is
behavior-preserving.

## Tier 1 (`autoresearch/evaluate.py` — signal-level composite)

| Metric | Value |
|--------|-------|
| Composite | 0.036047 |
| TF IC (14d) | 0.052031 |
| CT IC (21d) | 0.099035 |
| FC IC (7d) | 0.043200 |
| Mean IC | 0.064755 |
| avg_pairwise_corr | 0.095695 |
| Param count | 25/25 |
| Signal count | 10 |
| IS period | 2020-01-01 to 2025-01-04 |
| pytest | PASS (920 passed, 3 skipped) |

## Tier 2 (`autoresearch/evaluate_portfolio.py` — portfolio-level)

| Metric | Value |
|--------|-------|
| IS Sharpe | 0.894409 |
| IS CAGR | 0.108108 (+10.8%) |
| IS Max DD | -0.118788 (-11.9%) |
| Realized vol (ann) | 0.114773 (11.5%) |
| Calmar | 0.910095 |
| Sortino | 1.279963 |
| Portfolio score | 1.013771 |
| CPCV % positive | 1.0000 (15/15) |
| CPCV mean Sharpe | 0.914431 |
| PBO | 0.500000 (failed at threshold 0.30) |
| n_weeks | 247 |
| IS period | 2020-01-01 to 2025-01-04 |

## Reproduction commands

```bash
uv run python autoresearch/evaluate.py
uv run python autoresearch/evaluate_portfolio.py
```

Both must produce the numbers above exactly.

## Verification requirement

After Phase 2 extraction is complete, both commands MUST produce the same numbers
(subject to the Phase 2→3 transition — see below). Any drift of more than 1e-6 in
any Tier 1 metric is a BUG.

**Important nuance:** Phase 2 is a pure extraction (behavior-preserving) for the
`cli.py._run_pipeline_v4` path. However, `evaluate_portfolio.py._run_pipeline`
runs a *different* (simpler) pipeline pre-refactor, so thin-wrapping it around
the unified `run_v4_pipeline` in Phase 2 is a **behavior change** from its
pre-v5 numbers. The Tier 2 numbers above represent the *old simpler pipeline*;
after Phase 2 Task 8, they will shift to match cli.py's numbers (see Task 4
`pre_v5_cli_run.log` / `cli.py._run_pipeline_v4` section below).

The golden regression test in Phase 2 pins against the cli.py numbers, not
these Tier 2 numbers. This table documents the pre-extraction state for
historical reference only.

## Known pipeline divergence (the reason for this refactor)

The pre-v5 codebase has three parallel v4 pipelines that produce different
numbers for the same signal state. This was the core motivation for the
refactor — see `docs/superpowers/specs/2026-04-11-v5-pipeline-refactor-design.md`
for the full analysis.

| Pipeline | Location | Sharpe | CAGR | PBO | CPCV |
|----------|----------|--------|------|-----|------|
| Autoresearch Tier 2 (simpler) | `evaluate_portfolio.py._run_pipeline` | 0.894 | +10.8% | 0.500 | 0.914 |
| Production v4 | `cli.py._run_pipeline_v4` | *captured in Task 4* | *Task 4* | *Task 4* | *Task 4* |
| Diagnostics | `autoresearch/_pipeline.py` | ~0.875 (from diagnose.py) | — | — | — |

Task 4 captures the cli.py IS-window numbers and appends them to this document.
