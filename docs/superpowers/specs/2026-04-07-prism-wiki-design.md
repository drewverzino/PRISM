# PRISM Wiki Design
**Date:** 2026-04-07  
**Status:** Approved  

---

## 1. Overview

PRISM accumulates knowledge across autoresearch sessions, analysis runs, and architectural decisions. This knowledge currently lives in three fragmented places: CLAUDE.md (~1,500 lines, goes stale), `~/.claude/projects/PRISM/memory/` (20 files, no cross-references), and `autoresearch/notes/` (unstructured session logs). None of these are queryable.

This design implements the Karpathy LLM Wiki pattern for PRISM: a `wiki/` directory of persistent, compounding markdown files that serve as the single source of truth for all research knowledge. A `src/wiki/` Python module handles structured ingest from `results.tsv`, `results_detail.jsonl`, and `analysis/` outputs. CLAUDE.md is slimmed to ~300-400 lines (behavioral rules + commands only). The memory system is replaced entirely.

**Core principle:** Markdown files are the source of truth — human-editable, version-controlled, always readable by Claude. The Python module is the machinery that produces high-quality pages from structured data, not a database layer.

---

## 2. Wiki Directory Structure

```
wiki/
├── index.md                        # Master catalog — one-line per page, by category
├── log.md                          # Append-only ingest history with timestamps
├── SCHEMA.md                       # Category definitions, page template, operation rules
│
├── experiments/
│   ├── sessions/
│   │   ├── session_01.md           # Autoresearch sessions 1-7 (retroactive)
│   │   ├── session_02.md
│   │   ├── ...
│   │   └── session_07.md
│   └── signals/
│       ├── tfl.md                  # TFL signal IC history + all experiments
│       ├── tfs.md
│       ├── ctl.md
│       └── cts.md
│
├── analysis/
│   ├── tail_risk.md                # ES99, GPD xi, worst weeks, stress replays
│   ├── temporal_stability.md       # 7 adversarial tests, walk-forward OOS
│   ├── factor_attribution.md       # 77.7% alpha finding
│   ├── holdout.md                  # Holdout result + contamination status
│   ├── monte_carlo.md              # Block bootstrap findings
│   ├── universe_expansion.md       # CONCLUDED: 5-asset retained
│   ├── parameter_sensitivity.md
│   ├── statistical_rigor.md
│   └── paper_trading_forward.md    # Forward test log + kill switch status
│
├── architecture/
│   ├── signal_books.md             # Book specs, multi-confirm, activation gates
│   ├── regime_layer.md             # HMM + rule-based, locked templates
│   ├── portfolio_layer.md          # Vol targeting, Kelly, CUSUM, sizing chain
│   ├── validation_framework.md     # CPCV, PBO, DSR, holdout rules
│   └── data_layer.md               # Sources, tiers, geo-blocks, known quirks
│
├── performance/
│   ├── v1_original.md              # Pre-IC-gating baseline
│   ├── v2_adaptive_ic.md           # Book-level IC gating
│   ├── v3_horizon_ic.md            # TSMOM horizon blend + adaptive vol
│   └── v4_current.md               # Active config — updated after every backtest
│
└── user/
    ├── profile.md                  # Drew's background, goals, collaboration style
    └── feedback.md                 # Corrections + confirmed approaches
```

---

## 3. Page Format

Each page uses a lightweight header — not full YAML frontmatter:

```markdown
# [Title]
**Type:** [experiments | analysis | architecture | performance | user]  
**Updated:** [YYYY-MM-DD]  
**Tags:** [#tfl #ic #momentum]

## Summary
One paragraph. What do we know? What is the current state?

## Findings / Details
Substantive content — synthesized by Claude from structured inputs.

## Cross-references
- [[experiments/sessions/session_01]]
- [[architecture/signal_books]]
```

Tags are free-form hashtags used to help Claude quickly identify relevant pages. No schema enforcement — pages are for humans and Claude to read, not machine parsing.

---

## 4. Python Module (`src/wiki/`)

```
src/wiki/
├── __init__.py
├── ingest.py               # Orchestrator: routes --source to the right ingester
├── lint.py                 # Validates pages: broken refs, orphaned entries, stale dates
├── updater.py              # Regenerates index.md + appends to log.md after any ingest
└── ingesters/
    ├── experiments.py      # Parses results.tsv + results_detail.jsonl → session + signal pages
    ├── analysis.py         # Parses analysis/*_summary.txt + CSVs → analysis pages
    ├── memory.py           # Migrates ~/.claude/projects/PRISM/memory/*.md → wiki pages
    └── claude_md.py        # Extracts research-findings sections from CLAUDE.md → wiki pages
```

### Ingester responsibilities

**`experiments.py`**
- Reads `autoresearch/results.tsv` (98 rows: commit, mean_ic, book ICs, avg_corr, composite, status, description, track)
- Reads `autoresearch/results_detail.jsonl` (fields: experiment, timestamp, commit, tier1, tier2, tier3, status, track, description)
- Groups by session (inferred from track ranges and timestamps)
- Reads `autoresearch/notes/morning_report_*.md` as narrative context
- Produces: `wiki/experiments/sessions/session_N.md` (one per session) + updates signal pages

**`analysis.py`**
- Each `analysis/<module>/` directory has a `*_summary.txt` and optional CSVs
- Reads the summary text + key CSVs for each module
- Produces: `wiki/analysis/<module>.md` with synthesized findings

**`memory.py`**
- Reads all files in `~/.claude/projects/PRISM/memory/`
- Routes: `project_*` → `wiki/architecture/` or `wiki/performance/` or `wiki/experiments/`
- Routes: `user_profile.md` → `wiki/user/profile.md`
- Routes: `feedback_*.md` → `wiki/user/feedback.md`
- After migration: overwrites `MEMORY.md` with a single pointer to `wiki/index.md`

**`claude_md.py`**
- Reads the current `CLAUDE.md`
- Identifies research-findings sections (session notes, config tables, analysis summaries, validation results)
- Routes content to appropriate wiki pages
- Produces a proposed slim CLAUDE.md (behavioral rules + commands + architecture overview + wiki pointer)
- Does NOT overwrite CLAUDE.md automatically — outputs a diff for manual review

**`updater.py`**
- After any ingest, regenerates `wiki/index.md` from all page headers
- Appends a timestamped entry to `wiki/log.md`

**`lint.py`**
- Checks `[[cross-references]]` resolve to real pages
- Flags pages not referenced in `index.md`
- Flags pages with `Updated:` older than 90 days that have related recent ingest activity
- Flags pages with no Summary section

---

## 5. CLI Commands

Wired into the existing `src/cli.py` argparse pattern under a `wiki` subcommand:

```bash
# Retroactive bulk ingest (run once at implementation)
uv run python -m src wiki ingest --all
uv run python -m src wiki ingest --source experiments
uv run python -m src wiki ingest --source analysis
uv run python -m src wiki ingest --source memory
uv run python -m src wiki ingest --source claude-md

# Targeted ongoing ingest
uv run python -m src wiki ingest --source experiments --session 8

# Maintenance
uv run python -m src wiki lint
uv run python -m src wiki status      # Print index summary (page count, last updated)
```

---

## 6. Auto-Integration Points

These hooks make wiki population the default for all research workflows:

| Trigger | Integration point | Wiki target |
|---|---|---|
| Autoresearch session exit | `autoresearch/_pipeline.py` (after morning report written) | `wiki/experiments/sessions/session_N.md` + signal pages |
| Analysis script completion | Each `analysis/*/run_*.py` (after outputs written) | `wiki/analysis/<module>.md` |
| Portfolio backtest | `src/cli.py` `_handle_portfolio_backtest()` | `wiki/performance/v4_current.md` |
| Validation full run | `src/cli.py` `_handle_validate_full()` | `wiki/performance/v4_current.md` validation section |
| Paper trading rebalance | `src/paper_trading/rebalance_engine.py` (weekly) | `wiki/analysis/paper_trading_forward.md` |

Integration pattern (same across all call sites):

```python
from src.wiki.ingest import ingest
ingest(source="experiments", session=session_num)
# or
ingest(source="analysis", module="tail_risk")
```

---

## 7. CLAUDE.md After Migration

Target: ~300-400 lines. Retains:

- **Behavioral rules** (Rules 1-10) — always loaded into session window, no change
- **Command reference** — all CLI commands, concise
- **Architecture overview** — structural description only (book names, layer names, file locations), no findings
- **Wiki pointer** — one prominent line: `For all research findings, experiment logs, and analysis results, see wiki/index.md`

Removes (migrates to wiki):
- All session/experiment summaries and notes
- All config version metric tables (v1/v2/v3/v4 comparisons)
- All analysis findings (tail risk, temporal stability, etc.)
- All "Research status" and "Validation results" sections
- All autoresearch session history

---

## 8. Memory System Migration

`~/.claude/projects/PRISM/memory/` is fully replaced:

| Memory file | Destination |
|---|---|
| `project_build_state.md` | `wiki/performance/v4_current.md` |
| `project_autoresearch_v2.md` | `wiki/experiments/sessions/` (all sessions) |
| `project_extended_backtest.md` | `wiki/architecture/data_layer.md` |
| `project_phase1_honest_numbers.md` | `wiki/performance/v4_current.md` |
| `project_ic_hierarchy.md` | `wiki/architecture/signal_books.md` |
| `project_validation_results.md` | `wiki/performance/v4_current.md` |
| `project_technical_decisions.md` | `wiki/architecture/` (split by topic) |
| `project_temporal_stability.md` | `wiki/analysis/temporal_stability.md` |
| `project_tail_risk.md` | `wiki/analysis/tail_risk.md` |
| `project_holdout_results.md` | `wiki/analysis/holdout.md` |
| `project_monte_carlo.md` | `wiki/analysis/monte_carlo.md` |
| `project_universe_expansion.md` | `wiki/analysis/universe_expansion.md` |
| `project_portfolio_allocation.md` | `wiki/analysis/factor_attribution.md` |
| `project_sensitivity_analysis.md` | `wiki/analysis/parameter_sensitivity.md` |
| `project_wave1_results.md` | `wiki/experiments/signals/tfl.md` + others |
| `project_future_enhancements.md` | `wiki/performance/v4_current.md` |
| `project_pbo_baseline_drift.md` | `wiki/performance/v4_current.md` |
| `project_deep_research_remediation.md` | `wiki/experiments/sessions/` |
| `project_v4_session.md` | `wiki/experiments/sessions/session_07.md` (or new) |
| `user_profile.md` | `wiki/user/profile.md` |
| `feedback_preferences.md` | `wiki/user/feedback.md` |
| `feedback_stale_docs.md` | `wiki/user/feedback.md` |
| `feedback_extended_period.md` | `wiki/user/feedback.md` |

After migration, `MEMORY.md` is overwritten with:
```markdown
# PRISM Memory
This memory system has been migrated to the project wiki.
See: wiki/index.md
```

---

## 9. Out of Scope

- Full YAML frontmatter / schema enforcement (Approach 3) — lightweight headers are sufficient
- A vector database or search index — Claude reads files directly
- Replacing `autoresearch/results.tsv` — the TSV remains the canonical experiment log; wiki pages are synthesized summaries, not raw data
- Automated CLAUDE.md overwrite — `claude_md.py` produces a proposed diff; manual review required before final edit
