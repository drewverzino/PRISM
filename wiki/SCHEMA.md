# PRISM Wiki Schema

## Categories

| Directory | Purpose |
|-----------|---------|
| `experiments/sessions/` | One page per autoresearch session. session_01.md through session_N.md. |
| `experiments/signals/` | Per-book signal IC history + experiment outcomes. tfl.md, tfs.md, ctl.md, cts.md. |
| `analysis/` | Synthesized findings from each analysis/ script run. |
| `architecture/` | Structural decisions and rationale. signal_books.md, regime_layer.md, portfolio_layer.md, validation_framework.md, data_layer.md. |
| `performance/` | Config version history and backtest metrics. v1_original.md through v4_current.md. |
| `user/` | User profile and feedback preferences. profile.md, feedback.md. |

## Page Format

Every page must start with this header block:

```
# [Title]
**Type:** [experiments | analysis | architecture | performance | user]
**Updated:** [YYYY-MM-DD]
**Tags:** [#tag1 #tag2]

## Summary
One paragraph. Current state of knowledge.

## Findings / Details
...

## Cross-references
- [[category/page]]
```

## Operations

**Ingest:** `uv run python -m src wiki ingest --source <source>` parses raw data sources
and writes/updates wiki pages. Always followed by index regeneration and log append.

**Lint:** `uv run python -m src wiki lint` validates cross-references, orphaned pages,
missing Summary sections.

**Status:** `uv run python -m src wiki status` prints page count and last-updated summary.

## Cross-reference syntax

Use `[[path/without/extension]]` relative to wiki/. Example: `[[experiments/sessions/session_01]]`.
