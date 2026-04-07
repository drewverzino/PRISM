# PRISM Wiki Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a `wiki/` knowledge base with a `src/wiki/` Python module that retroactively ingests 7 autoresearch sessions, 20+ analysis outputs, and 20 memory files into queryable markdown pages — then auto-wires into all research workflows going forward.

**Architecture:** Markdown files in `wiki/` are the source of truth (human-editable, version-controlled). The `src/wiki/` module handles structured parsing of `results.tsv`, `results_detail.jsonl`, analysis summary files, and memory files, formatting them into wiki pages. `updater.py` maintains `wiki/index.md` and `wiki/log.md` after every ingest. CLAUDE.md is slimmed to ~300 lines (rules + commands only).

**Tech Stack:** Python 3.10+, pathlib, csv, json, re, datetime. No external API calls — all synthesis happens at read time when Claude queries the wiki. Tests use pytest with `tmp_path`.

---

## Task 1: Wiki directory scaffold

**Files:**
- Create: `wiki/index.md`
- Create: `wiki/log.md`
- Create: `wiki/SCHEMA.md`
- Create: `wiki/experiments/sessions/.gitkeep`
- Create: `wiki/experiments/signals/.gitkeep`
- Create: `wiki/analysis/.gitkeep`
- Create: `wiki/architecture/.gitkeep`
- Create: `wiki/performance/.gitkeep`
- Create: `wiki/user/.gitkeep`

- [ ] **Step 1: Create wiki directory tree**

```bash
mkdir -p wiki/experiments/sessions wiki/experiments/signals wiki/analysis wiki/architecture wiki/performance wiki/user
```

- [ ] **Step 2: Write wiki/SCHEMA.md**

```markdown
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
```

- [ ] **Step 3: Write wiki/index.md (empty skeleton)**

```markdown
# PRISM Wiki Index

This is the master catalog of all wiki pages. Updated automatically by `uv run python -m src wiki ingest`.

For raw experiment data see: `autoresearch/results.tsv` and `autoresearch/results_detail.jsonl`.

---

## Experiments

### Sessions
*(pages will appear here after ingest)*

### Signals
*(pages will appear here after ingest)*

## Analysis
*(pages will appear here after ingest)*

## Architecture
*(pages will appear here after ingest)*

## Performance
*(pages will appear here after ingest)*

## User
*(pages will appear here after ingest)*
```

- [ ] **Step 4: Write wiki/log.md (empty skeleton)**

```markdown
# PRISM Wiki Ingest Log

Append-only record of all ingest operations.

---
```

- [ ] **Step 5: Add .gitkeep files and commit**

```bash
touch wiki/experiments/sessions/.gitkeep wiki/experiments/signals/.gitkeep wiki/analysis/.gitkeep wiki/architecture/.gitkeep wiki/performance/.gitkeep wiki/user/.gitkeep
git add wiki/
git commit -m "feat(wiki): scaffold wiki directory structure and SCHEMA.md"
```

---

## Task 2: `src/wiki/updater.py` — index regeneration and log management

**Files:**
- Create: `src/wiki/__init__.py`
- Create: `src/wiki/updater.py`
- Create: `tests/test_wiki/__init__.py`
- Create: `tests/test_wiki/test_updater.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_wiki/test_updater.py
from pathlib import Path
from datetime import datetime
import pytest
from src.wiki.updater import regenerate_index, append_log, scan_wiki_pages


def _make_page(wiki_dir: Path, rel_path: str, page_type: str, updated: str, tags: str, summary: str) -> None:
    p = wiki_dir / rel_path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        f"# {p.stem.replace('_', ' ').title()}\n"
        f"**Type:** {page_type}  **Updated:** {updated}  \n"
        f"**Tags:** {tags}\n\n"
        f"## Summary\n{summary}\n\n"
        f"## Cross-references\n",
        encoding="utf-8",
    )


def test_scan_wiki_pages_finds_pages(tmp_path):
    _make_page(tmp_path, "experiments/sessions/session_01.md", "experiments", "2026-04-01", "#session", "Session 1 summary.")
    _make_page(tmp_path, "analysis/tail_risk.md", "analysis", "2026-04-06", "#risk", "Tail risk summary.")
    (tmp_path / "index.md").write_text("", encoding="utf-8")
    (tmp_path / "log.md").write_text("", encoding="utf-8")
    (tmp_path / "SCHEMA.md").write_text("", encoding="utf-8")

    pages = scan_wiki_pages(tmp_path)
    paths = [p["rel_path"] for p in pages]
    assert "experiments/sessions/session_01.md" in paths
    assert "analysis/tail_risk.md" in paths
    # Root files excluded
    assert "index.md" not in paths
    assert "log.md" not in paths
    assert "SCHEMA.md" not in paths


def test_scan_wiki_pages_parses_header(tmp_path):
    _make_page(tmp_path, "analysis/tail_risk.md", "analysis", "2026-04-06", "#risk #evt", "Tail risk summary.")
    pages = scan_wiki_pages(tmp_path)
    page = next(p for p in pages if "tail_risk" in p["rel_path"])
    assert page["type"] == "analysis"
    assert page["updated"] == "2026-04-06"
    assert "#risk" in page["tags"]
    assert page["summary"] == "Tail risk summary."


def test_regenerate_index_writes_entries(tmp_path):
    (tmp_path / "log.md").write_text("# Log\n", encoding="utf-8")
    (tmp_path / "SCHEMA.md").write_text("", encoding="utf-8")
    _make_page(tmp_path, "experiments/sessions/session_01.md", "experiments", "2026-04-01", "#session", "Session 1.")
    _make_page(tmp_path, "analysis/tail_risk.md", "analysis", "2026-04-06", "#risk", "Tail risk.")
    regenerate_index(tmp_path)
    content = (tmp_path / "index.md").read_text(encoding="utf-8")
    assert "session_01" in content
    assert "tail_risk" in content
    assert "Session 1." in content
    assert "Tail risk." in content


def test_append_log_appends_entry(tmp_path):
    (tmp_path / "log.md").write_text("# PRISM Wiki Ingest Log\n\n---\n", encoding="utf-8")
    append_log(tmp_path, "Ingested experiments source: 7 sessions written.")
    content = (tmp_path / "log.md").read_text(encoding="utf-8")
    assert "Ingested experiments source" in content
    assert "2026" in content  # timestamp present


def test_append_log_is_truly_append_only(tmp_path):
    (tmp_path / "log.md").write_text("# PRISM Wiki Ingest Log\n\n---\n", encoding="utf-8")
    append_log(tmp_path, "First entry.")
    append_log(tmp_path, "Second entry.")
    content = (tmp_path / "log.md").read_text(encoding="utf-8")
    assert "First entry." in content
    assert "Second entry." in content
    assert content.index("First entry.") < content.index("Second entry.")
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
uv run pytest tests/test_wiki/test_updater.py -v
```
Expected: `ImportError` or `ModuleNotFoundError` — `src.wiki.updater` doesn't exist yet.

- [ ] **Step 3: Write `src/wiki/__init__.py`**

```python
# src/wiki/__init__.py
```

- [ ] **Step 4: Write `src/wiki/updater.py`**

```python
# src/wiki/updater.py
"""Regenerates wiki/index.md and appends to wiki/log.md after any ingest."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

_WIKI_ROOT_FILES = {"index.md", "log.md", "SCHEMA.md"}
_CATEGORY_ORDER = ["experiments", "analysis", "architecture", "performance", "user"]


def scan_wiki_pages(wiki_dir: Path) -> list[dict]:
    """Walk wiki_dir and parse page headers. Returns list of page metadata dicts.

    Each dict has keys: rel_path, title, type, updated, tags, summary.
    Skips root-level files (index.md, log.md, SCHEMA.md) and .gitkeep files.
    """
    pages = []
    for md_file in sorted(wiki_dir.rglob("*.md")):
        if md_file.name in _WIKI_ROOT_FILES:
            continue
        rel_path = md_file.relative_to(wiki_dir).as_posix()
        pages.append(_parse_page_header(md_file, rel_path))
    return pages


def _parse_page_header(path: Path, rel_path: str) -> dict:
    """Extract metadata from a wiki page's header block (first ~12 lines)."""
    lines = path.read_text(encoding="utf-8").splitlines()[:12]
    title = lines[0].lstrip("# ").strip() if lines else rel_path

    type_val = updated_val = tags_val = summary_val = ""
    for line in lines:
        m = re.search(r"\*\*Type:\*\*\s*(\S+)", line)
        if m:
            type_val = m.group(1)
        m = re.search(r"\*\*Updated:\*\*\s*([\d-]+)", line)
        if m:
            updated_val = m.group(1)
        m = re.search(r"\*\*Tags:\*\*\s*(.+)", line)
        if m:
            tags_val = m.group(1).strip()

    # Summary: first non-empty line after "## Summary"
    full_lines = path.read_text(encoding="utf-8").splitlines()
    in_summary = False
    for line in full_lines:
        if line.strip() == "## Summary":
            in_summary = True
            continue
        if in_summary and line.startswith("## "):
            break
        if in_summary and line.strip():
            summary_val = line.strip()
            break

    return {
        "rel_path": rel_path,
        "title": title,
        "type": type_val,
        "updated": updated_val,
        "tags": tags_val,
        "summary": summary_val,
    }


def regenerate_index(wiki_dir: Path) -> None:
    """Rebuild wiki/index.md from all page headers, grouped by category."""
    pages = scan_wiki_pages(wiki_dir)

    # Group by top-level category
    grouped: dict[str, list[dict]] = {cat: [] for cat in _CATEGORY_ORDER}
    other: list[dict] = []
    for page in pages:
        top = page["rel_path"].split("/")[0]
        if top in grouped:
            grouped[top].append(page)
        else:
            other.append(page)

    lines = [
        "# PRISM Wiki Index\n",
        "This is the master catalog of all wiki pages. "
        "Updated automatically by `uv run python -m src wiki ingest`.\n",
        "For raw experiment data see: `autoresearch/results.tsv` and "
        "`autoresearch/results_detail.jsonl`.\n",
        "---\n",
    ]

    _SECTION_LABELS = {
        "experiments": "## Experiments",
        "analysis": "## Analysis",
        "architecture": "## Architecture",
        "performance": "## Performance",
        "user": "## User",
    }

    for cat in _CATEGORY_ORDER:
        cat_pages = grouped.get(cat, [])
        if not cat_pages:
            continue
        lines.append(f"{_SECTION_LABELS[cat]}\n")
        # Sub-group by sub-directory
        sub_groups: dict[str, list[dict]] = {}
        for p in cat_pages:
            parts = p["rel_path"].split("/")
            sub = parts[1] if len(parts) > 2 else ""
            sub_groups.setdefault(sub, []).append(p)
        for sub, sub_pages in sorted(sub_groups.items()):
            if sub:
                lines.append(f"\n### {sub.replace('_', ' ').title()}\n")
            for p in sorted(sub_pages, key=lambda x: x["rel_path"]):
                link = p["rel_path"].replace(".md", "")
                summary = p["summary"] or "*(no summary)*"
                lines.append(f"- [[{link}]] — {summary}\n")
        lines.append("\n")

    if other:
        lines.append("## Other\n")
        for p in other:
            link = p["rel_path"].replace(".md", "")
            lines.append(f"- [[{link}]] — {p['summary'] or '*(no summary)*'}\n")

    (wiki_dir / "index.md").write_text("".join(lines), encoding="utf-8")


def append_log(wiki_dir: Path, message: str) -> None:
    """Append a timestamped entry to wiki/log.md."""
    log_path = wiki_dir / "log.md"
    if not log_path.exists():
        log_path.write_text("# PRISM Wiki Ingest Log\n\n---\n", encoding="utf-8")
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    entry = f"\n**{ts}** — {message}\n"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(entry)
```

- [ ] **Step 5: Run tests to confirm they pass**

```bash
uv run pytest tests/test_wiki/test_updater.py -v
```
Expected: All 5 tests PASS.

- [ ] **Step 6: Commit**

```bash
git add src/wiki/__init__.py src/wiki/updater.py tests/test_wiki/__init__.py tests/test_wiki/test_updater.py
git commit -m "feat(wiki): add updater.py for index regeneration and log management"
```

---

## Task 3: `src/wiki/lint.py` — page validation

**Files:**
- Create: `src/wiki/lint.py`
- Create: `tests/test_wiki/test_lint.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_wiki/test_lint.py
from pathlib import Path
import pytest
from src.wiki.lint import lint


def _make_page(wiki_dir: Path, rel_path: str, content: str) -> None:
    p = wiki_dir / rel_path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def _good_page(title: str = "Test Page", cross_refs: list[str] | None = None) -> str:
    refs = "\n".join(f"- [[{r}]]" for r in (cross_refs or []))
    return (
        f"# {title}\n"
        "**Type:** analysis  **Updated:** 2026-04-07  \n"
        "**Tags:** #test\n\n"
        "## Summary\nThis is the summary.\n\n"
        "## Findings\nDetails here.\n\n"
        f"## Cross-references\n{refs}\n"
    )


def test_lint_passes_clean_wiki(tmp_path):
    (tmp_path / "index.md").write_text("# Index\n", encoding="utf-8")
    (tmp_path / "log.md").write_text("# Log\n", encoding="utf-8")
    (tmp_path / "SCHEMA.md").write_text("", encoding="utf-8")
    _make_page(tmp_path, "analysis/tail_risk.md", _good_page("Tail Risk"))
    issues = lint(tmp_path)
    assert issues == []


def test_lint_detects_broken_cross_reference(tmp_path):
    (tmp_path / "index.md").write_text("# Index\n", encoding="utf-8")
    (tmp_path / "log.md").write_text("# Log\n", encoding="utf-8")
    (tmp_path / "SCHEMA.md").write_text("", encoding="utf-8")
    _make_page(
        tmp_path, "analysis/tail_risk.md",
        _good_page("Tail Risk", cross_refs=["architecture/nonexistent"])
    )
    issues = lint(tmp_path)
    assert any("nonexistent" in i for i in issues)
    assert any("broken" in i.lower() for i in issues)


def test_lint_detects_missing_summary(tmp_path):
    (tmp_path / "index.md").write_text("# Index\n", encoding="utf-8")
    (tmp_path / "log.md").write_text("# Log\n", encoding="utf-8")
    (tmp_path / "SCHEMA.md").write_text("", encoding="utf-8")
    _make_page(
        tmp_path, "analysis/tail_risk.md",
        "# Tail Risk\n**Type:** analysis  **Updated:** 2026-04-07  \n**Tags:** #risk\n\n## Findings\nno summary section\n"
    )
    issues = lint(tmp_path)
    assert any("summary" in i.lower() for i in issues)


def test_lint_detects_missing_type_header(tmp_path):
    (tmp_path / "index.md").write_text("# Index\n", encoding="utf-8")
    (tmp_path / "log.md").write_text("# Log\n", encoding="utf-8")
    (tmp_path / "SCHEMA.md").write_text("", encoding="utf-8")
    _make_page(
        tmp_path, "analysis/tail_risk.md",
        "# Tail Risk\n\n## Summary\nNo header block.\n"
    )
    issues = lint(tmp_path)
    assert any("type" in i.lower() or "header" in i.lower() for i in issues)
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
uv run pytest tests/test_wiki/test_lint.py -v
```
Expected: `ImportError` — `src.wiki.lint` doesn't exist yet.

- [ ] **Step 3: Write `src/wiki/lint.py`**

```python
# src/wiki/lint.py
"""Validates wiki page structure and cross-references."""

from __future__ import annotations

import re
from pathlib import Path

from src.wiki.updater import scan_wiki_pages, _WIKI_ROOT_FILES

_CROSS_REF_RE = re.compile(r"\[\[([^\]]+)\]\]")


def lint(wiki_dir: Path) -> list[str]:
    """Return list of issue strings found across all wiki pages.

    Checks:
    - Broken [[cross-references]] (target page doesn't exist)
    - Pages missing ## Summary section
    - Pages missing **Type:** header
    """
    issues: list[str] = []
    pages = scan_wiki_pages(wiki_dir)
    page_paths = {p["rel_path"].replace(".md", "") for p in pages}

    for page in pages:
        page_path = wiki_dir / page["rel_path"]
        content = page_path.read_text(encoding="utf-8")

        # Check Type header
        if not page["type"]:
            issues.append(
                f"[{page['rel_path']}] Missing **Type:** header in page header block."
            )

        # Check Summary section
        if "## Summary" not in content:
            issues.append(
                f"[{page['rel_path']}] Missing '## Summary' section."
            )

        # Check cross-references
        for match in _CROSS_REF_RE.finditer(content):
            ref = match.group(1).strip()
            if ref not in page_paths:
                issues.append(
                    f"[{page['rel_path']}] Broken cross-reference: [[{ref}]] — target page not found."
                )

    return issues
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
uv run pytest tests/test_wiki/test_lint.py -v
```
Expected: All 4 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/wiki/lint.py tests/test_wiki/test_lint.py
git commit -m "feat(wiki): add lint.py for page validation"
```

---

## Task 4: `src/wiki/ingesters/experiments.py` — session and signal pages

**Files:**
- Create: `src/wiki/ingesters/__init__.py`
- Create: `src/wiki/ingesters/experiments.py`
- Create: `tests/test_wiki/test_ingest_experiments.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_wiki/test_ingest_experiments.py
import csv, json, textwrap
from pathlib import Path
import pytest
from src.wiki.ingesters.experiments import (
    parse_results_tsv,
    assign_sessions,
    build_session_page,
    build_signal_page,
    ingest_experiments,
)


def _write_tsv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _make_tsv_row(exp_num: int, track: str, status: str, desc: str,
                  tfl_ic: float = 0.06, cts_ic: float = 0.10) -> dict:
    return {
        "commit": "abc1234",
        "mean_ic": 0.05,
        "tfl_ic": tfl_ic,
        "tfs_ic": 0.01,
        "ctl_ic": 0.02,
        "cts_ic": cts_ic,
        "avg_corr": 0.20,
        "composite": 0.03,
        "tests": "600/600",
        "params": "13",
        "signals": "5",
        "track": track,
        "status": status,
        "description": desc,
        "experiment_type": "single",
        "permission_tier": "A",
        "rationale": "test rationale",
    }


def test_parse_results_tsv_returns_rows(tmp_path):
    tsv = tmp_path / "results.tsv"
    _write_tsv(tsv, [
        _make_tsv_row(1, "1", "keep", "TFL signal test"),
        _make_tsv_row(2, "1", "discard", "Failed experiment"),
    ])
    rows = parse_results_tsv(tsv)
    assert len(rows) == 2
    assert rows[0]["description"] == "TFL signal test"
    assert rows[1]["status"] == "discard"


def test_assign_sessions_groups_by_session_id(tmp_path):
    tsv = tmp_path / "results.tsv"
    rows = [
        _make_tsv_row(1, "1", "keep", "Session 1 exp"),
        _make_tsv_row(2, "2", "discard", "Session 1 exp 2"),
        _make_tsv_row(3, "A1", "discard", "Session 7 exp"),
    ]
    _write_tsv(tsv, rows)
    tsv_rows = parse_results_tsv(tsv)
    session_map = assign_sessions(tsv_rows)
    # Session 7 should contain the A1 row
    assert 7 in session_map
    assert any("Session 7" in r["description"] for r in session_map[7])
    # Non-letter tracks should be in sessions 1-6
    non_s7 = [s for s in session_map if s != 7]
    assert len(non_s7) >= 1


def test_build_session_page_contains_key_fields(tmp_path):
    rows = [
        _make_tsv_row(1, "1", "keep", "TFL-1 TSMOM improvement", tfl_ic=0.071),
        _make_tsv_row(2, "1", "discard", "TFL-2 failed test"),
    ]
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    page = build_session_page(
        session_num=3,
        rows=rows,
        morning_report_text="Session 3 was about CTL improvements.",
        notes_dir=notes_dir,
    )
    assert "# Autoresearch Session 3" in page
    assert "**Type:** experiments" in page
    assert "## Summary" in page
    assert "TFL-1 TSMOM improvement" in page
    assert "TFL-2 failed test" in page
    assert "keep" in page.lower() or "kept" in page.lower()
    assert "## Cross-references" in page


def test_build_signal_page_contains_ic_history(tmp_path):
    all_rows = [
        _make_tsv_row(1, "1", "keep", "TFL-1 TSMOM", tfl_ic=0.063),
        _make_tsv_row(2, "2", "keep", "TFL-5 funding carry", tfl_ic=0.067),
        _make_tsv_row(3, "A1", "discard", "Alt TSMOM weights", tfl_ic=0.067),
    ]
    page = build_signal_page(book="tfl", all_rows=all_rows)
    assert "# TFL Signal History" in page
    assert "**Type:** experiments" in page
    assert "## Summary" in page
    assert "0.06" in page  # IC value present
    assert "## Cross-references" in page


def test_ingest_experiments_writes_pages(tmp_path):
    project_root = tmp_path
    ar_dir = project_root / "autoresearch"
    ar_dir.mkdir()
    notes_dir = ar_dir / "notes"
    notes_dir.mkdir()

    rows = [
        _make_tsv_row(1, "1", "keep", "CTL improvement"),
        _make_tsv_row(2, "A1", "discard", "Macro scaler failed"),
    ]
    _write_tsv(ar_dir / "results.tsv", rows)
    (ar_dir / "results_detail.jsonl").write_text("", encoding="utf-8")

    wiki_dir = project_root / "wiki"
    for subdir in ["experiments/sessions", "experiments/signals", "analysis",
                   "architecture", "performance", "user"]:
        (wiki_dir / subdir).mkdir(parents=True)
    (wiki_dir / "index.md").write_text("# Index\n", encoding="utf-8")
    (wiki_dir / "log.md").write_text("# Log\n", encoding="utf-8")
    (wiki_dir / "SCHEMA.md").write_text("", encoding="utf-8")

    ingest_experiments(wiki_dir=wiki_dir, project_root=project_root)

    # Session pages written
    session_pages = list((wiki_dir / "experiments/sessions").glob("session_*.md"))
    assert len(session_pages) >= 1

    # Signal pages written
    for book in ["tfl", "tfs", "ctl", "cts"]:
        assert (wiki_dir / f"experiments/signals/{book}.md").exists()
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
uv run pytest tests/test_wiki/test_ingest_experiments.py -v
```
Expected: `ImportError`.

- [ ] **Step 3: Write `src/wiki/ingesters/__init__.py`**

```python
# src/wiki/ingesters/__init__.py
```

- [ ] **Step 4: Write `src/wiki/ingesters/experiments.py`**

```python
# src/wiki/ingesters/experiments.py
"""Parse autoresearch/results.tsv + results_detail.jsonl → session and signal wiki pages."""

from __future__ import annotations

import csv
import json
import re
from datetime import date
from pathlib import Path

_LETTER_TRACK_RE = re.compile(r"^[A-Z]\d*$")
_BOOKS = ["tfl", "tfs", "ctl", "cts"]

# Session 7 uses letter-prefixed tracks; sessions 1-6 use numeric tracks.
# Session boundaries for numeric tracks (tracks per session based on CLAUDE.md):
#   Sessions 1-2: tracks 0-4 (24 experiments)
#   Session 3: tracks 1-4 continuation
#   Session 4: track 5
#   Session 5: tracks 1, 5, 11, 14
#   Session 6: tracks 1, 7, 8, 9, 10
# We use a simple heuristic: letter tracks → session 7; numeric tracks →
# distributed across sessions 1-6 in experiment-number order.
_S7_TRACK_RE = re.compile(r"^[A-Z]")

_SESSION_TOTALS = {1: 10, 2: 14, 3: 13, 4: 13, 5: 16, 6: 17, 7: 8}


def parse_results_tsv(tsv_path: Path) -> list[dict]:
    """Read results.tsv into a list of row dicts."""
    with tsv_path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def assign_sessions(rows: list[dict]) -> dict[int, list[dict]]:
    """Group TSV rows into sessions.

    Session 7 = rows with letter-prefixed tracks (A1, B2, etc.).
    Sessions 1-6 = remaining rows distributed in order using known experiment counts.
    """
    session_map: dict[int, list[dict]] = {i: [] for i in range(1, 8)}

    s7_rows = [r for r in rows if _S7_TRACK_RE.match(r.get("track", ""))]
    numeric_rows = [r for r in rows if not _S7_TRACK_RE.match(r.get("track", ""))]

    session_map[7] = s7_rows

    # Distribute numeric rows into sessions 1-6 by cumulative count
    idx = 0
    for session_num in range(1, 7):
        count = _SESSION_TOTALS.get(session_num, len(numeric_rows))
        session_map[session_num] = numeric_rows[idx: idx + count]
        idx += count
        if idx >= len(numeric_rows):
            break

    return {k: v for k, v in session_map.items() if v}


def _find_morning_report(notes_dir: Path, session_num: int) -> str:
    """Return content of the morning report for a session, or empty string."""
    if not notes_dir.exists():
        return ""
    # Try explicit _sN suffix first
    for f in sorted(notes_dir.glob(f"*_s{session_num}.md")):
        return f.read_text(encoding="utf-8")
    # Fall back: session 7 → the 2026-04-06 report; others → date-ordered
    reports = sorted(notes_dir.glob("morning_report*.md"))
    if not reports:
        return ""
    idx = min(session_num - 1, len(reports) - 1)
    return reports[idx].read_text(encoding="utf-8")


def build_session_page(
    session_num: int,
    rows: list[dict],
    morning_report_text: str,
    notes_dir: Path,
) -> str:
    """Generate markdown for one autoresearch session page."""
    today = date.today().isoformat()
    kept = [r for r in rows if r.get("status") == "keep"]
    discarded = [r for r in rows if r.get("status") == "discard"]

    # IC snapshot from last kept row (or last row)
    last = kept[-1] if kept else (rows[-1] if rows else {})
    tfl_ic = last.get("tfl_ic", "N/A")
    tfs_ic = last.get("tfs_ic", "N/A")
    ctl_ic = last.get("ctl_ic", "N/A")
    cts_ic = last.get("cts_ic", "N/A")
    composite = last.get("composite", "N/A")

    # Extract summary paragraph from morning report (first non-header paragraph)
    mr_summary = ""
    if morning_report_text:
        for line in morning_report_text.splitlines():
            line = line.strip()
            if line and not line.startswith("#") and not line.startswith("**"):
                mr_summary = line
                break

    lines = [
        f"# Autoresearch Session {session_num}",
        f"**Type:** experiments  **Updated:** {today}  ",
        f"**Tags:** #session #autoresearch #session{session_num}",
        "",
        "## Summary",
        (
            f"{len(rows)} experiments run, {len(kept)} kept, {len(discarded)} discarded. "
            + (mr_summary or f"Session {session_num} autoresearch results.")
        ),
        "",
        "## IC Metrics at Session End",
        "",
        "| Book | IC |",
        "|------|----|",
        f"| TFL  | {tfl_ic} |",
        f"| TFS  | {tfs_ic} |",
        f"| CTL  | {ctl_ic} |",
        f"| CTS  | {cts_ic} |",
        f"| Composite | {composite} |",
        "",
        "## Experiments",
        "",
        f"### Kept ({len(kept)})",
        "",
    ]

    if kept:
        lines += ["| Description | Track | TFL IC | CTS IC |",
                  "|-------------|-------|--------|--------|"]
        for r in kept:
            lines.append(
                f"| {r.get('description', '')} | {r.get('track', '')} "
                f"| {r.get('tfl_ic', '')} | {r.get('cts_ic', '')} |"
            )
    else:
        lines.append("No experiments kept this session.")

    lines += ["", f"### Discarded ({len(discarded)})", ""]
    if discarded:
        lines += ["| Description | Track | Rationale |",
                  "|-------------|-------|-----------|"]
        for r in discarded:
            rationale = r.get("rationale", r.get("description", ""))[:80]
            lines.append(
                f"| {r.get('description', '')} | {r.get('track', '')} | {rationale} |"
            )

    if morning_report_text:
        lines += [
            "",
            "## Morning Report (excerpt)",
            "",
            "```",
            morning_report_text[:1500],
            "```",
        ]

    lines += [
        "",
        "## Cross-references",
        "- [[experiments/signals/tfl]]",
        "- [[experiments/signals/tfs]]",
        "- [[experiments/signals/ctl]]",
        "- [[experiments/signals/cts]]",
        "- [[performance/v4_current]]",
    ]

    return "\n".join(lines)


def build_signal_page(book: str, all_rows: list[dict]) -> str:
    """Generate markdown for one signal book's IC history page."""
    today = date.today().isoformat()
    book_ic_col = f"{book}_ic"

    kept_rows = [r for r in all_rows if r.get("status") == "keep"]
    book_experiments = [r for r in all_rows if book.lower() in r.get("description", "").lower()]

    # IC progression from kept rows
    ic_values = []
    for r in kept_rows:
        try:
            ic_values.append(float(r.get(book_ic_col, 0) or 0))
        except (ValueError, TypeError):
            pass
    ic_start = ic_values[0] if ic_values else 0.0
    ic_end = ic_values[-1] if ic_values else 0.0

    lines = [
        f"# {book.upper()} Signal History",
        f"**Type:** experiments  **Updated:** {today}  ",
        f"**Tags:** #{book} #ic #signal #experiments",
        "",
        "## Summary",
        (
            f"{book.upper()} book IC history across all autoresearch sessions. "
            f"IC range over kept experiments: {ic_start:.4f} → {ic_end:.4f}. "
            f"{len(book_experiments)} experiments specifically targeted this book."
        ),
        "",
        "## IC Progression (kept experiments)",
        "",
        "| Experiment | Description | IC |",
        "|------------|-------------|----|",
    ]

    for r in kept_rows:
        ic = r.get(book_ic_col, "")
        lines.append(f"| {r.get('track','')} | {r.get('description','')[:60]} | {ic} |")

    lines += [
        "",
        f"## {book.upper()}-Targeted Experiments",
        "",
        "| Description | Status | Rationale |",
        "|-------------|--------|-----------|",
    ]
    for r in book_experiments:
        rationale = r.get("rationale", r.get("description", ""))[:80]
        lines.append(
            f"| {r.get('description','')[:60]} | {r.get('status','')} | {rationale} |"
        )

    lines += [
        "",
        "## Cross-references",
        "- [[architecture/signal_books]]",
    ]
    for i in range(1, 8):
        lines.append(f"- [[experiments/sessions/session_0{i}]]")

    return "\n".join(lines)


def ingest_experiments(
    wiki_dir: Path,
    project_root: Path,
    session: int | None = None,
) -> None:
    """Write session pages and signal pages from autoresearch data.

    Args:
        wiki_dir: Path to wiki/ directory.
        project_root: Path to PRISM project root (contains autoresearch/).
        session: If given, only ingest that session number.
    """
    ar_dir = project_root / "autoresearch"
    tsv_path = ar_dir / "results.tsv"
    notes_dir = ar_dir / "notes"

    if not tsv_path.exists():
        return

    rows = parse_results_tsv(tsv_path)
    session_map = assign_sessions(rows)

    sessions_dir = wiki_dir / "experiments" / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    signals_dir = wiki_dir / "experiments" / "signals"
    signals_dir.mkdir(parents=True, exist_ok=True)

    # Write session pages
    for snum, srows in sorted(session_map.items()):
        if session is not None and snum != session:
            continue
        morning_report = _find_morning_report(notes_dir, snum)
        page_content = build_session_page(
            session_num=snum,
            rows=srows,
            morning_report_text=morning_report,
            notes_dir=notes_dir,
        )
        page_path = sessions_dir / f"session_{snum:02d}.md"
        page_path.write_text(page_content, encoding="utf-8")

    # Write signal pages (always regenerate all 4)
    for book in _BOOKS:
        page_content = build_signal_page(book=book, all_rows=rows)
        (signals_dir / f"{book}.md").write_text(page_content, encoding="utf-8")
```

- [ ] **Step 5: Run tests to confirm they pass**

```bash
uv run pytest tests/test_wiki/test_ingest_experiments.py -v
```
Expected: All 5 tests PASS.

- [ ] **Step 6: Commit**

```bash
git add src/wiki/ingesters/__init__.py src/wiki/ingesters/experiments.py tests/test_wiki/test_ingest_experiments.py
git commit -m "feat(wiki): add experiments ingester for session and signal pages"
```

---

## Task 5: `src/wiki/ingesters/analysis.py` — analysis output pages

**Files:**
- Create: `src/wiki/ingesters/analysis.py`
- Create: `tests/test_wiki/test_ingest_analysis.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_wiki/test_ingest_analysis.py
from pathlib import Path
import json
import pytest
from src.wiki.ingesters.analysis import (
    ANALYSIS_MODULES,
    read_analysis_outputs,
    build_analysis_page,
    ingest_analysis,
)


def _make_analysis_dir(project_root: Path, module: str, summary_txt: str = "",
                       summary_json: dict | None = None) -> None:
    d = project_root / "analysis" / module
    d.mkdir(parents=True, exist_ok=True)
    if summary_txt:
        # Use the filename pattern defined in ANALYSIS_MODULES
        fname = ANALYSIS_MODULES.get(module, {}).get("summary_file", f"{module}_summary.txt")
        (d / fname).write_text(summary_txt, encoding="utf-8")
    if summary_json is not None:
        (d / "summary_statistics.json").write_text(
            json.dumps(summary_json), encoding="utf-8"
        )


def test_analysis_modules_registry_has_expected_keys():
    expected = {
        "tail_risk", "temporal_stability", "factor_attribution",
        "holdout_deep_dive", "monte_carlo", "universe_expansion",
        "parameter_sensitivity", "statistical_rigor",
    }
    assert expected.issubset(set(ANALYSIS_MODULES.keys()))


def test_read_analysis_outputs_reads_txt(tmp_path):
    _make_analysis_dir(tmp_path, "tail_risk", summary_txt="ES99: -11.74%\nGPD xi: 0.709\n")
    result = read_analysis_outputs(tmp_path, "tail_risk")
    assert result["summary_text"] is not None
    assert "ES99" in result["summary_text"]


def test_read_analysis_outputs_reads_json(tmp_path):
    _make_analysis_dir(tmp_path, "monte_carlo", summary_json={"p5_sharpe": 0.52, "max_dd_p95": 0.32})
    result = read_analysis_outputs(tmp_path, "monte_carlo")
    assert result["summary_json"] is not None
    assert result["summary_json"]["p5_sharpe"] == 0.52


def test_read_analysis_outputs_returns_none_when_missing(tmp_path):
    (tmp_path / "analysis" / "tail_risk").mkdir(parents=True)
    result = read_analysis_outputs(tmp_path, "tail_risk")
    assert result["summary_text"] is None
    assert result["summary_json"] is None


def test_build_analysis_page_structure(tmp_path):
    _make_analysis_dir(tmp_path, "tail_risk", summary_txt="ES99: -11.74%\nGPD xi=0.709\n")
    outputs = read_analysis_outputs(tmp_path, "tail_risk")
    page = build_analysis_page("tail_risk", outputs)
    assert "# Tail Risk Analysis" in page
    assert "**Type:** analysis" in page
    assert "## Summary" in page
    assert "ES99" in page
    assert "## Cross-references" in page


def test_ingest_analysis_writes_pages(tmp_path):
    _make_analysis_dir(tmp_path, "tail_risk", summary_txt="ES99: -11.74%\n")
    _make_analysis_dir(tmp_path, "temporal_stability", summary_txt="All 7 tests pass.\n")

    wiki_dir = tmp_path / "wiki"
    (wiki_dir / "analysis").mkdir(parents=True)
    (wiki_dir / "index.md").write_text("# Index\n", encoding="utf-8")
    (wiki_dir / "log.md").write_text("# Log\n", encoding="utf-8")
    (wiki_dir / "SCHEMA.md").write_text("", encoding="utf-8")

    ingest_analysis(wiki_dir=wiki_dir, project_root=tmp_path)

    assert (wiki_dir / "analysis" / "tail_risk.md").exists()
    assert (wiki_dir / "analysis" / "temporal_stability.md").exists()


def test_ingest_analysis_single_module(tmp_path):
    _make_analysis_dir(tmp_path, "tail_risk", summary_txt="ES99: -11.74%\n")
    _make_analysis_dir(tmp_path, "temporal_stability", summary_txt="All 7 pass.\n")

    wiki_dir = tmp_path / "wiki"
    (wiki_dir / "analysis").mkdir(parents=True)
    (wiki_dir / "index.md").write_text("# Index\n", encoding="utf-8")
    (wiki_dir / "log.md").write_text("# Log\n", encoding="utf-8")
    (wiki_dir / "SCHEMA.md").write_text("", encoding="utf-8")

    ingest_analysis(wiki_dir=wiki_dir, project_root=tmp_path, module="tail_risk")

    assert (wiki_dir / "analysis" / "tail_risk.md").exists()
    assert not (wiki_dir / "analysis" / "temporal_stability.md").exists()
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
uv run pytest tests/test_wiki/test_ingest_analysis.py -v
```
Expected: `ImportError`.

- [ ] **Step 3: Write `src/wiki/ingesters/analysis.py`**

```python
# src/wiki/ingesters/analysis.py
"""Parse analysis/ script outputs → wiki/analysis/ pages."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

# Registry: module_name → file config
ANALYSIS_MODULES: dict[str, dict] = {
    "tail_risk": {
        "title": "Tail Risk Analysis",
        "summary_file": "tail_risk_summary.txt",
        "tags": "#tail-risk #evt #cvar #risk",
        "description": "CVaR/ES, GPD extreme value theory, correlation stress, worst weeks.",
    },
    "temporal_stability": {
        "title": "Temporal Stability Analysis",
        "summary_file": "temporal_stability_report.txt",
        "tags": "#temporal #stability #walk-forward #structural-break",
        "description": "7 adversarial tests: rolling Sharpe, walk-forward OOS, CUSUM breaks, seasonality.",
    },
    "factor_attribution": {
        "title": "Factor Attribution Analysis",
        "summary_file": None,
        "summary_csv": "multi_factor_summary.csv",
        "tags": "#factor #attribution #alpha #beta",
        "description": "Jensen alpha, factor regressions, rolling betas vs BTC/ETH/SPY.",
    },
    "holdout_deep_dive": {
        "title": "Holdout Deep Dive",
        "summary_file": "metrics_table.txt",
        "tags": "#holdout #oos #sharpe",
        "description": "Final holdout evaluation — touched once. See contamination status.",
    },
    "monte_carlo": {
        "title": "Monte Carlo Simulation",
        "summary_file": None,
        "summary_json": "summary_statistics.json",
        "tags": "#monte-carlo #bootstrap #fan-chart",
        "description": "Block bootstrap fan chart, metric distributions, drawdown/return probabilities.",
    },
    "universe_expansion": {
        "title": "Universe Expansion Research",
        "summary_file": "summary.txt",
        "tags": "#universe #expansion #5-asset",
        "description": "CONCLUDED: 5-asset universe retained. IC diagnostics + full pipeline results for 10 candidates.",
    },
    "parameter_sensitivity": {
        "title": "Parameter Sensitivity Analysis",
        "summary_file": None,
        "summary_csv": "sensitivity_results.csv",
        "tags": "#sensitivity #parameters #robustness",
        "description": "6-dimensional sensitivity: vol target, DD scale, CUSUM threshold, etc.",
    },
    "statistical_rigor": {
        "title": "Statistical Rigor Analysis",
        "summary_file": "summary.txt",
        "tags": "#statistics #dsr #spa #monte-carlo",
        "description": "8/13 MT tests pass. SPA vs zero PASS (p=0.0007). DSR fails at empirical sigma_SR.",
    },
    "paper_trading_forward": {
        "title": "Paper Trading Forward Test",
        "summary_file": None,
        "tags": "#paper-trading #forward-test #live",
        "description": "Jan-Apr 2026 forward test log. Kill switch status. Regime composition.",
    },
}


def read_analysis_outputs(project_root: Path, module: str) -> dict:
    """Read available output files for an analysis module.

    Returns dict with keys: summary_text (str|None), summary_json (dict|None),
    summary_csv_text (str|None), analysis_dir (Path).
    """
    cfg = ANALYSIS_MODULES.get(module, {})
    analysis_dir = project_root / "analysis" / module

    summary_text = None
    if cfg.get("summary_file") and (analysis_dir / cfg["summary_file"]).exists():
        summary_text = (analysis_dir / cfg["summary_file"]).read_text(encoding="utf-8")

    summary_json = None
    json_file = cfg.get("summary_json", "summary_statistics.json")
    if (analysis_dir / json_file).exists():
        try:
            summary_json = json.loads((analysis_dir / json_file).read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    summary_csv_text = None
    csv_file = cfg.get("summary_csv")
    if csv_file and (analysis_dir / csv_file).exists():
        summary_csv_text = (analysis_dir / csv_file).read_text(encoding="utf-8")

    return {
        "summary_text": summary_text,
        "summary_json": summary_json,
        "summary_csv_text": summary_csv_text,
        "analysis_dir": analysis_dir,
    }


def build_analysis_page(module: str, outputs: dict) -> str:
    """Generate markdown for one analysis page."""
    cfg = ANALYSIS_MODULES.get(module, {
        "title": module.replace("_", " ").title(),
        "tags": f"#{module}",
        "description": f"Analysis output for {module}.",
    })
    today = date.today().isoformat()
    title = cfg["title"]
    tags = cfg["tags"]
    description = cfg["description"]

    summary_text = outputs.get("summary_text") or ""
    summary_json = outputs.get("summary_json")
    summary_csv_text = outputs.get("summary_csv_text") or ""

    # Build summary: first 3 lines of summary_text, or JSON keys, or description
    summary_para = description
    if summary_text:
        first_lines = [l.strip() for l in summary_text.splitlines() if l.strip()][:3]
        if first_lines:
            summary_para = " | ".join(first_lines[:2])
    elif summary_json:
        summary_para = f"{description} Key metrics: " + ", ".join(
            f"{k}={v}" for k, v in list(summary_json.items())[:4]
        )

    lines = [
        f"# {title}",
        f"**Type:** analysis  **Updated:** {today}  ",
        f"**Tags:** {tags}",
        "",
        "## Summary",
        summary_para,
        "",
    ]

    if summary_text:
        lines += [
            "## Full Output",
            "",
            "```",
            summary_text[:3000],
            "```",
            "",
        ]
    elif summary_json:
        lines += [
            "## Key Metrics",
            "",
            "```json",
            json.dumps(summary_json, indent=2)[:2000],
            "```",
            "",
        ]
    elif summary_csv_text:
        lines += [
            "## Data (CSV excerpt)",
            "",
            "```",
            summary_csv_text[:2000],
            "```",
            "",
        ]
    else:
        lines += [
            "## Findings",
            "",
            f"*Run `analysis/{module}/run_*.py` to generate outputs.*",
            "",
        ]

    lines += [
        "## Cross-references",
        "- [[performance/v4_current]]",
        "- [[architecture/validation_framework]]",
    ]

    return "\n".join(lines)


def ingest_analysis(
    wiki_dir: Path,
    project_root: Path,
    module: str | None = None,
) -> None:
    """Write analysis wiki pages from analysis/ script outputs.

    Args:
        wiki_dir: Path to wiki/ directory.
        project_root: Path to PRISM project root.
        module: If given, only ingest that module. Otherwise ingest all.
    """
    analysis_wiki_dir = wiki_dir / "analysis"
    analysis_wiki_dir.mkdir(parents=True, exist_ok=True)

    modules_to_ingest = [module] if module else list(ANALYSIS_MODULES.keys())

    for mod in modules_to_ingest:
        outputs = read_analysis_outputs(project_root, mod)
        page = build_analysis_page(mod, outputs)
        (analysis_wiki_dir / f"{mod}.md").write_text(page, encoding="utf-8")
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
uv run pytest tests/test_wiki/test_ingest_analysis.py -v
```
Expected: All 6 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/wiki/ingesters/analysis.py tests/test_wiki/test_ingest_analysis.py
git commit -m "feat(wiki): add analysis ingester for analysis/ output pages"
```

---

## Task 6: `src/wiki/ingesters/memory.py` — migrate memory files

**Files:**
- Create: `src/wiki/ingesters/memory.py`
- Create: `tests/test_wiki/test_ingest_memory.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_wiki/test_ingest_memory.py
from pathlib import Path
import pytest
from src.wiki.ingesters.memory import (
    MEMORY_ROUTING,
    ingest_memory,
)


def _make_memory_file(memory_dir: Path, filename: str, content: str) -> None:
    memory_dir.mkdir(parents=True, exist_ok=True)
    (memory_dir / filename).write_text(content, encoding="utf-8")


def test_memory_routing_covers_all_known_files():
    expected = {
        "project_build_state.md",
        "project_tail_risk.md",
        "project_temporal_stability.md",
        "project_holdout_results.md",
        "project_monte_carlo.md",
        "project_universe_expansion.md",
        "user_profile.md",
        "feedback_preferences.md",
    }
    assert expected.issubset(set(MEMORY_ROUTING.keys()))


def test_ingest_memory_writes_project_file_to_performance(tmp_path):
    memory_dir = tmp_path / "memory"
    _make_memory_file(
        memory_dir, "project_build_state.md",
        "---\nname: Project Build State\ntype: project\n---\nConfig v4 is active.\n"
    )
    wiki_dir = tmp_path / "wiki"
    for d in ["performance", "analysis", "architecture", "experiments/sessions",
              "experiments/signals", "user"]:
        (wiki_dir / d).mkdir(parents=True)
    (wiki_dir / "index.md").write_text("# Index\n", encoding="utf-8")
    (wiki_dir / "log.md").write_text("# Log\n", encoding="utf-8")
    (wiki_dir / "SCHEMA.md").write_text("", encoding="utf-8")

    ingest_memory(wiki_dir=wiki_dir, memory_dir=memory_dir)

    assert (wiki_dir / "performance" / "v4_current.md").exists()
    content = (wiki_dir / "performance" / "v4_current.md").read_text(encoding="utf-8")
    assert "Config v4 is active." in content


def test_ingest_memory_writes_user_profile(tmp_path):
    memory_dir = tmp_path / "memory"
    _make_memory_file(
        memory_dir, "user_profile.md",
        "---\nname: User Profile\ntype: user\n---\nDrew is a CS student at Georgia Tech.\n"
    )
    wiki_dir = tmp_path / "wiki"
    for d in ["performance", "analysis", "architecture", "user",
              "experiments/sessions", "experiments/signals"]:
        (wiki_dir / d).mkdir(parents=True)
    (wiki_dir / "index.md").write_text("# Index\n", encoding="utf-8")
    (wiki_dir / "log.md").write_text("# Log\n", encoding="utf-8")
    (wiki_dir / "SCHEMA.md").write_text("", encoding="utf-8")

    ingest_memory(wiki_dir=wiki_dir, memory_dir=memory_dir)

    assert (wiki_dir / "user" / "profile.md").exists()
    content = (wiki_dir / "user" / "profile.md").read_text(encoding="utf-8")
    assert "Georgia Tech" in content


def test_ingest_memory_writes_memory_md_pointer(tmp_path):
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()
    (memory_dir / "MEMORY.md").write_text("# PRISM Memory Index\n- Old entry\n", encoding="utf-8")

    wiki_dir = tmp_path / "wiki"
    for d in ["performance", "analysis", "architecture", "user",
              "experiments/sessions", "experiments/signals"]:
        (wiki_dir / d).mkdir(parents=True)
    (wiki_dir / "index.md").write_text("# Index\n", encoding="utf-8")
    (wiki_dir / "log.md").write_text("# Log\n", encoding="utf-8")
    (wiki_dir / "SCHEMA.md").write_text("", encoding="utf-8")

    ingest_memory(wiki_dir=wiki_dir, memory_dir=memory_dir)

    content = (memory_dir / "MEMORY.md").read_text(encoding="utf-8")
    assert "wiki/index.md" in content
    # Old entries removed
    assert "Old entry" not in content
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
uv run pytest tests/test_wiki/test_ingest_memory.py -v
```
Expected: `ImportError`.

- [ ] **Step 3: Write `src/wiki/ingesters/memory.py`**

```python
# src/wiki/ingesters/memory.py
"""Migrate ~/.claude/projects/PRISM/memory/*.md files to wiki pages."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

# Maps memory filename → (wiki_relative_path, append_or_create)
# "append" = content appended to existing page if it exists; "create" = new page
MEMORY_ROUTING: dict[str, tuple[str, str]] = {
    "project_build_state.md":              ("performance/v4_current.md", "append"),
    "project_phase1_honest_numbers.md":    ("performance/v4_current.md", "append"),
    "project_ic_hierarchy.md":             ("architecture/signal_books.md", "append"),
    "project_validation_results.md":       ("performance/v4_current.md", "append"),
    "project_pbo_baseline_drift.md":       ("performance/v4_current.md", "append"),
    "project_future_enhancements.md":      ("performance/v4_current.md", "append"),
    "project_extended_backtest.md":        ("architecture/data_layer.md", "append"),
    "project_technical_decisions.md":      ("architecture/signal_books.md", "append"),
    "project_temporal_stability.md":       ("analysis/temporal_stability.md", "append"),
    "project_tail_risk.md":                ("analysis/tail_risk.md", "append"),
    "project_holdout_results.md":          ("analysis/holdout_deep_dive.md", "create"),
    "project_monte_carlo.md":              ("analysis/monte_carlo.md", "append"),
    "project_universe_expansion.md":       ("analysis/universe_expansion.md", "append"),
    "project_portfolio_allocation.md":     ("analysis/factor_attribution.md", "append"),
    "project_sensitivity_analysis.md":     ("analysis/parameter_sensitivity.md", "append"),
    "project_wave1_results.md":            ("experiments/signals/tfl.md", "append"),
    "project_autoresearch_v2.md":          ("experiments/sessions/session_07.md", "append"),
    "project_deep_research_remediation.md":("experiments/sessions/session_07.md", "append"),
    "project_v4_session.md":               ("experiments/sessions/session_07.md", "append"),
    "project_statistical_rigor.md":        ("analysis/statistical_rigor.md", "append"),
    "user_profile.md":                     ("user/profile.md", "create"),
    "feedback_preferences.md":             ("user/feedback.md", "append"),
    "feedback_stale_docs.md":              ("user/feedback.md", "append"),
    "feedback_extended_period.md":         ("user/feedback.md", "append"),
}

_FRONTMATTER_RE = re.compile(r"^---\n.*?\n---\n", re.DOTALL)


def _strip_frontmatter(content: str) -> str:
    """Remove YAML frontmatter from memory file content."""
    return _FRONTMATTER_RE.sub("", content).strip()


def _ensure_page(wiki_dir: Path, rel_path: str, title: str, page_type: str, tags: str) -> Path:
    """Create a page with header if it doesn't exist, return its path."""
    page_path = wiki_dir / rel_path
    page_path.parent.mkdir(parents=True, exist_ok=True)
    if not page_path.exists():
        today = date.today().isoformat()
        page_path.write_text(
            f"# {title}\n"
            f"**Type:** {page_type}  **Updated:** {today}  \n"
            f"**Tags:** {tags}\n\n"
            "## Summary\n*(Populated from memory migration)*\n\n"
            "## Findings\n\n"
            "## Cross-references\n",
            encoding="utf-8",
        )
    return page_path


_PAGE_DEFAULTS: dict[str, tuple[str, str, str]] = {
    "performance/v4_current.md":               ("PRISM v4 — Current Config", "performance", "#v4 #config #backtest #cpcv #pbo"),
    "performance/v1_original.md":              ("PRISM v1 — Original Config", "performance", "#v1 #config"),
    "performance/v2_adaptive_ic.md":           ("PRISM v2 — Adaptive IC", "performance", "#v2 #config #adaptive-ic"),
    "performance/v3_horizon_ic.md":            ("PRISM v3 — Horizon IC + Adaptive Vol", "performance", "#v3 #config #horizon"),
    "architecture/signal_books.md":            ("Signal Books Architecture", "architecture", "#signal #books #tfl #tfs #ctl #cts"),
    "architecture/data_layer.md":              ("Data Layer Architecture", "architecture", "#data #sources #gate #coinmetrics"),
    "architecture/regime_layer.md":            ("Regime Layer Architecture", "architecture", "#regime #hmm #rule-based #templates"),
    "architecture/portfolio_layer.md":         ("Portfolio Layer Architecture", "architecture", "#portfolio #vol-target #kelly #cusum"),
    "architecture/validation_framework.md":    ("Validation Framework", "architecture", "#cpcv #pbo #dsr #holdout"),
    "analysis/temporal_stability.md":          ("Temporal Stability Analysis", "analysis", "#temporal #stability #walk-forward"),
    "analysis/tail_risk.md":                   ("Tail Risk Analysis", "analysis", "#tail-risk #evt #cvar"),
    "analysis/holdout_deep_dive.md":           ("Holdout Deep Dive", "analysis", "#holdout #oos"),
    "analysis/monte_carlo.md":                 ("Monte Carlo Simulation", "analysis", "#monte-carlo #bootstrap"),
    "analysis/universe_expansion.md":          ("Universe Expansion Research", "analysis", "#universe #expansion"),
    "analysis/factor_attribution.md":          ("Factor Attribution Analysis", "analysis", "#factor #attribution #alpha"),
    "analysis/parameter_sensitivity.md":       ("Parameter Sensitivity Analysis", "analysis", "#sensitivity #parameters"),
    "analysis/statistical_rigor.md":           ("Statistical Rigor Analysis", "analysis", "#statistics #dsr #spa"),
    "experiments/signals/tfl.md":              ("TFL Signal History", "experiments", "#tfl #signal #ic"),
    "experiments/sessions/session_07.md":      ("Autoresearch Session 7", "experiments", "#session #autoresearch #session7"),
    "user/profile.md":                         ("User Profile", "user", "#user #profile"),
    "user/feedback.md":                        ("Feedback & Preferences", "user", "#user #feedback #preferences"),
}


def ingest_memory(wiki_dir: Path, memory_dir: Path) -> None:
    """Migrate all memory files to wiki pages.

    Args:
        wiki_dir: Path to wiki/ directory.
        memory_dir: Path to memory/ directory (~/.claude/projects/PRISM/memory/).
    """
    if not memory_dir.exists():
        return

    for memory_filename, (wiki_rel_path, mode) in MEMORY_ROUTING.items():
        memory_path = memory_dir / memory_filename
        if not memory_path.exists():
            continue

        content = _strip_frontmatter(memory_path.read_text(encoding="utf-8"))
        if not content.strip():
            continue

        defaults = _PAGE_DEFAULTS.get(wiki_rel_path, (
            wiki_rel_path.split("/")[-1].replace(".md", "").replace("_", " ").title(),
            wiki_rel_path.split("/")[0],
            f"#{wiki_rel_path.split('/')[-1].replace('.md', '')}",
        ))
        title, page_type, tags = defaults

        page_path = _ensure_page(wiki_dir, wiki_rel_path, title, page_type, tags)

        if mode == "create":
            # Overwrite with header + content
            today = date.today().isoformat()
            page_path.write_text(
                f"# {title}\n"
                f"**Type:** {page_type}  **Updated:** {today}  \n"
                f"**Tags:** {tags}\n\n"
                "## Summary\n*(Migrated from memory system)*\n\n"
                f"## Findings\n\n{content}\n\n"
                "## Cross-references\n",
                encoding="utf-8",
            )
        else:
            # Append content under a migration section
            existing = page_path.read_text(encoding="utf-8")
            section_header = f"\n## From: {memory_filename}\n\n"
            if section_header not in existing:
                with page_path.open("a", encoding="utf-8") as f:
                    f.write(section_header + content + "\n")

    # Overwrite MEMORY.md with pointer
    memory_md = memory_dir / "MEMORY.md"
    if memory_md.exists() or memory_dir.exists():
        memory_md.write_text(
            "# PRISM Memory\n\n"
            "This memory system has been migrated to the project wiki.\n\n"
            "See: `wiki/index.md` in the PRISM project directory.\n",
            encoding="utf-8",
        )
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
uv run pytest tests/test_wiki/test_ingest_memory.py -v
```
Expected: All 4 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/wiki/ingesters/memory.py tests/test_wiki/test_ingest_memory.py
git commit -m "feat(wiki): add memory ingester to migrate memory/ files to wiki"
```

---

## Task 7: `src/wiki/ingesters/claude_md.py` — proposed CLAUDE.md slim

**Files:**
- Create: `src/wiki/ingesters/claude_md.py`
- Create: `tests/test_wiki/test_ingest_claude_md.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_wiki/test_ingest_claude_md.py
from pathlib import Path
import pytest
from src.wiki.ingesters.claude_md import (
    RETAINED_HEADERS,
    parse_claude_md_sections,
    classify_sections,
    build_proposed_claude_md,
    ingest_claude_md,
)

_SAMPLE_CLAUDE_MD = """# Claude Code — Project Context

## About Me
Drew is a CS student.

## Behavioral protocol — epistemic standards

### Core identity for this project
You are a disciplined researcher.

### Rule 1: Read files before making any claims
Never speculate.

## Research status
Config v3 active. CPCV 1.405.

## Autoresearch session history
Session 7: 8 experiments, 0 kept.

## Known technical decisions
Binance blocked. Gate.io works.

## Commands
uv run pytest tests/ -v

## Architecture
Three layers: Data -> Signals -> Validation.
"""


def test_parse_claude_md_sections_extracts_all(tmp_path):
    f = tmp_path / "CLAUDE.md"
    f.write_text(_SAMPLE_CLAUDE_MD, encoding="utf-8")
    sections = parse_claude_md_sections(f)
    headers = [s["header"] for s in sections]
    assert "About Me" in headers
    assert "Research status" in headers
    assert "Commands" in headers


def test_classify_sections_keeps_behavioral_rules(tmp_path):
    f = tmp_path / "CLAUDE.md"
    f.write_text(_SAMPLE_CLAUDE_MD, encoding="utf-8")
    sections = parse_claude_md_sections(f)
    classified = classify_sections(sections)
    keep = [s for s in classified if s["action"] == "keep"]
    headers_kept = [s["header"] for s in keep]
    assert any("Behavioral" in h or "Rule" in h or "epistemic" in h for h in headers_kept)
    assert "Commands" in headers_kept


def test_classify_sections_migrates_research_findings(tmp_path):
    f = tmp_path / "CLAUDE.md"
    f.write_text(_SAMPLE_CLAUDE_MD, encoding="utf-8")
    sections = parse_claude_md_sections(f)
    classified = classify_sections(sections)
    migrate = [s for s in classified if s["action"] == "migrate"]
    headers_migrated = [s["header"] for s in migrate]
    assert "Research status" in headers_migrated
    assert "Autoresearch session history" in headers_migrated


def test_build_proposed_claude_md_only_has_retained_sections(tmp_path):
    f = tmp_path / "CLAUDE.md"
    f.write_text(_SAMPLE_CLAUDE_MD, encoding="utf-8")
    sections = parse_claude_md_sections(f)
    classified = classify_sections(sections)
    proposed = build_proposed_claude_md(classified)
    assert "wiki/index.md" in proposed
    assert "Research status" not in proposed
    assert "Session 7" not in proposed


def test_ingest_claude_md_writes_proposed_file(tmp_path):
    (tmp_path / "CLAUDE.md").write_text(_SAMPLE_CLAUDE_MD, encoding="utf-8")
    wiki_dir = tmp_path / "wiki"
    wiki_dir.mkdir()
    (wiki_dir / "index.md").write_text("# Index\n", encoding="utf-8")
    (wiki_dir / "log.md").write_text("# Log\n", encoding="utf-8")
    (wiki_dir / "SCHEMA.md").write_text("", encoding="utf-8")

    ingest_claude_md(wiki_dir=wiki_dir, project_root=tmp_path)

    proposed = tmp_path / "CLAUDE.md.proposed"
    assert proposed.exists()
    content = proposed.read_text(encoding="utf-8")
    assert "wiki/index.md" in content
    # Original CLAUDE.md must NOT be modified
    original = (tmp_path / "CLAUDE.md").read_text(encoding="utf-8")
    assert "Research status" in original  # unchanged
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
uv run pytest tests/test_wiki/test_ingest_claude_md.py -v
```
Expected: `ImportError`.

- [ ] **Step 3: Write `src/wiki/ingesters/claude_md.py`**

```python
# src/wiki/ingesters/claude_md.py
"""Extract research sections from CLAUDE.md → propose a slimmed version.

Does NOT overwrite CLAUDE.md. Writes CLAUDE.md.proposed for manual review.
"""

from __future__ import annotations

import re
from pathlib import Path

# Section header substrings that should be RETAINED in the slim CLAUDE.md.
# Matching is case-insensitive substring match on the header text.
RETAINED_HEADERS: list[str] = [
    "behavioral protocol",
    "epistemic",
    "core identity",
    "rule 1",
    "rule 2",
    "rule 3",
    "rule 4",
    "rule 5",
    "rule 6",
    "rule 7",
    "rule 8",
    "rule 9",
    "rule 10",
    "about me",
    "machine & environment",
    "commands",
    "architecture",
    "active projects",
    "general preferences",
    "mcp servers",
    "key paths",
    "external references",
    "behavioral protocol",
    "quick reference",
]

# Section headers whose content moves to the wiki
MIGRATE_HEADERS: list[str] = [
    "research status",
    "autoresearch",
    "known technical decisions",
    "validation results",
    "performance",
    "backtest",
    "session",
    "temporal stability",
    "tail risk",
    "holdout",
    "monte carlo",
    "universe expansion",
    "paper trading",
    "wave 1",
    "deep research",
    "extended backtest",
    "full simulation",
    "config v",
    "tier 3",
    "full pipeline",
]

_H2_RE = re.compile(r"^## (.+)$", re.MULTILINE)
_H3_RE = re.compile(r"^### (.+)$", re.MULTILINE)


def parse_claude_md_sections(claude_md_path: Path) -> list[dict]:
    """Split CLAUDE.md into sections by ## headings.

    Returns list of dicts with keys: header (str), content (str), level (int).
    """
    content = claude_md_path.read_text(encoding="utf-8")
    sections = []

    # Split on ## headings (level 2), preserving h3+ inside them
    parts = re.split(r"^(## .+)$", content, flags=re.MULTILINE)
    # parts[0] is preamble before first ##
    if parts[0].strip():
        sections.append({"header": "__preamble__", "content": parts[0], "level": 1})

    for i in range(1, len(parts), 2):
        header_line = parts[i]
        body = parts[i + 1] if i + 1 < len(parts) else ""
        header = header_line.lstrip("# ").strip()
        sections.append({"header": header, "content": header_line + "\n" + body, "level": 2})

    return sections


def _header_matches(header: str, patterns: list[str]) -> bool:
    h_lower = header.lower()
    return any(p in h_lower for p in patterns)


def classify_sections(sections: list[dict]) -> list[dict]:
    """Classify each section as 'keep' or 'migrate'."""
    classified = []
    for s in sections:
        if s["header"] == "__preamble__":
            classified.append({**s, "action": "keep"})
        elif _header_matches(s["header"], [h.lower() for h in RETAINED_HEADERS]):
            classified.append({**s, "action": "keep"})
        elif _header_matches(s["header"], [h.lower() for h in MIGRATE_HEADERS]):
            classified.append({**s, "action": "migrate"})
        else:
            # Default: keep if not explicitly in migrate list
            classified.append({**s, "action": "keep"})
    return classified


def build_proposed_claude_md(classified: list[dict]) -> str:
    """Build the proposed slim CLAUDE.md from kept sections."""
    lines = []
    for s in classified:
        if s["action"] == "keep":
            lines.append(s["content"])

    wiki_pointer = (
        "\n---\n\n"
        "## Research Knowledge Base\n\n"
        "All research findings, experiment logs, analysis results, config version history,\n"
        "and architectural decisions live in `wiki/index.md`.\n\n"
        "```bash\n"
        "# Update wiki after a research session:\n"
        "uv run python -m src wiki ingest --source experiments\n\n"
        "# Query the wiki:\n"
        "# Open wiki/index.md and navigate to the relevant page.\n"
        "```\n"
    )
    lines.append(wiki_pointer)
    return "\n".join(lines)


def ingest_claude_md(wiki_dir: Path, project_root: Path) -> None:
    """Produce a proposed slim CLAUDE.md. Does NOT overwrite the original.

    Writes CLAUDE.md.proposed to project_root for manual review.
    Also writes extracted research content to wiki/architecture/ pages.
    """
    # Try project-level CLAUDE.md first, then parent
    claude_md_path = project_root / "CLAUDE.md"
    if not claude_md_path.exists():
        return

    sections = parse_claude_md_sections(claude_md_path)
    classified = classify_sections(sections)
    proposed = build_proposed_claude_md(classified)

    # Write proposed file (never overwrites original)
    proposed_path = project_root / "CLAUDE.md.proposed"
    proposed_path.write_text(proposed, encoding="utf-8")

    # Write migrated sections to wiki/architecture/claude_md_research.md
    migrate_sections = [s for s in classified if s["action"] == "migrate"]
    if migrate_sections:
        arch_dir = wiki_dir / "architecture"
        arch_dir.mkdir(parents=True, exist_ok=True)
        research_page = arch_dir / "claude_md_research.md"
        content_lines = [
            "# CLAUDE.md Research Findings (Migrated)",
            "**Type:** architecture  **Updated:** " + __import__("datetime").date.today().isoformat() + "  ",
            "**Tags:** #claude-md #migration #research",
            "",
            "## Summary",
            "Research findings extracted from CLAUDE.md during wiki migration. "
            "See individual wiki pages for canonical versions.",
            "",
        ]
        for s in migrate_sections:
            content_lines.append(s["content"])
        content_lines += ["", "## Cross-references", "- [[performance/v4_current]]"]
        research_page.write_text("\n".join(content_lines), encoding="utf-8")
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
uv run pytest tests/test_wiki/test_ingest_claude_md.py -v
```
Expected: All 5 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/wiki/ingesters/claude_md.py tests/test_wiki/test_ingest_claude_md.py
git commit -m "feat(wiki): add claude_md ingester for proposed CLAUDE.md slim"
```

---

## Task 8: `src/wiki/ingest.py` — orchestrator

**Files:**
- Create: `src/wiki/ingest.py`
- Create: `tests/test_wiki/test_ingest_orchestrator.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_wiki/test_ingest_orchestrator.py
from pathlib import Path
import pytest
from src.wiki.ingest import ingest


def _make_minimal_wiki(wiki_dir: Path) -> None:
    for d in ["experiments/sessions", "experiments/signals", "analysis",
              "architecture", "performance", "user"]:
        (wiki_dir / d).mkdir(parents=True)
    (wiki_dir / "index.md").write_text("# Index\n", encoding="utf-8")
    (wiki_dir / "log.md").write_text("# Log\n", encoding="utf-8")
    (wiki_dir / "SCHEMA.md").write_text("", encoding="utf-8")


def _make_minimal_project(project_root: Path) -> None:
    ar_dir = project_root / "autoresearch"
    ar_dir.mkdir()
    (ar_dir / "notes").mkdir()
    # Minimal TSV
    (ar_dir / "results.tsv").write_text(
        "commit\tmean_ic\ttfl_ic\ttfs_ic\tctl_ic\tcts_ic\tavg_corr\tcomposite\t"
        "tests\tparams\tsignals\ttrack\tstatus\tdescription\texperiment_type\tpermission_tier\trationale\n"
        "abc1234\t0.05\t0.06\t0.01\t0.02\t0.10\t0.20\t0.03\t600/600\t13\t5\t"
        "1\tkeep\tTest experiment\tsingle\tA\ttest\n",
        encoding="utf-8",
    )
    (ar_dir / "results_detail.jsonl").write_text("", encoding="utf-8")
    # Minimal analysis output
    tail_dir = project_root / "analysis" / "tail_risk"
    tail_dir.mkdir(parents=True)
    (tail_dir / "tail_risk_summary.txt").write_text("ES99: -11.74%\n", encoding="utf-8")


def test_ingest_experiments_source(tmp_path):
    wiki_dir = tmp_path / "wiki"
    _make_minimal_wiki(wiki_dir)
    _make_minimal_project(tmp_path)

    ingest(source="experiments", wiki_dir=wiki_dir, project_root=tmp_path)

    assert any((wiki_dir / "experiments/sessions").glob("session_*.md"))
    for book in ["tfl", "tfs", "ctl", "cts"]:
        assert (wiki_dir / f"experiments/signals/{book}.md").exists()


def test_ingest_analysis_source(tmp_path):
    wiki_dir = tmp_path / "wiki"
    _make_minimal_wiki(wiki_dir)
    _make_minimal_project(tmp_path)

    ingest(source="analysis", wiki_dir=wiki_dir, project_root=tmp_path)

    assert (wiki_dir / "analysis" / "tail_risk.md").exists()


def test_ingest_updates_index_and_log(tmp_path):
    wiki_dir = tmp_path / "wiki"
    _make_minimal_wiki(wiki_dir)
    _make_minimal_project(tmp_path)

    ingest(source="experiments", wiki_dir=wiki_dir, project_root=tmp_path)

    index = (wiki_dir / "index.md").read_text(encoding="utf-8")
    assert "session_" in index  # index regenerated
    log = (wiki_dir / "log.md").read_text(encoding="utf-8")
    assert "experiments" in log  # log appended


def test_ingest_invalid_source_raises(tmp_path):
    wiki_dir = tmp_path / "wiki"
    _make_minimal_wiki(wiki_dir)
    with pytest.raises(ValueError, match="Unknown source"):
        ingest(source="bogus_source", wiki_dir=wiki_dir, project_root=tmp_path)
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
uv run pytest tests/test_wiki/test_ingest_orchestrator.py -v
```
Expected: `ImportError`.

- [ ] **Step 3: Write `src/wiki/ingest.py`**

```python
# src/wiki/ingest.py
"""Orchestrator: routes ingest --source to the correct ingester, then updates index + log."""

from __future__ import annotations

from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_WIKI_DIR = _PROJECT_ROOT / "wiki"
_MEMORY_DIR = Path.home() / ".claude" / "projects" / "C--Users-drewv-Desktop-PRISM" / "memory"


def ingest(
    source: str,
    session: int | None = None,
    module: str | None = None,
    wiki_dir: Path | None = None,
    project_root: Path | None = None,
    memory_dir: Path | None = None,
) -> None:
    """Route ingest request to the correct ingester(s), then update index + log.

    Args:
        source: One of "experiments", "analysis", "memory", "claude-md", "all".
        session: For source="experiments", limit to a specific session number.
        module: For source="analysis", limit to a specific module name.
        wiki_dir: Override wiki directory (default: <project_root>/wiki/).
        project_root: Override project root (default: PRISM project root).
        memory_dir: Override memory directory (default: ~/.claude/projects/PRISM/memory/).
    """
    wiki_dir = wiki_dir or _WIKI_DIR
    project_root = project_root or _PROJECT_ROOT
    memory_dir = memory_dir or _MEMORY_DIR

    valid_sources = {"experiments", "analysis", "memory", "claude-md", "all"}
    if source not in valid_sources:
        raise ValueError(f"Unknown source: {source!r}. Must be one of {valid_sources}.")

    from src.wiki.updater import regenerate_index, append_log

    if source in ("experiments", "all"):
        from src.wiki.ingesters.experiments import ingest_experiments
        ingest_experiments(wiki_dir=wiki_dir, project_root=project_root, session=session)

    if source in ("analysis", "all"):
        from src.wiki.ingesters.analysis import ingest_analysis
        ingest_analysis(wiki_dir=wiki_dir, project_root=project_root, module=module)

    if source in ("memory", "all"):
        from src.wiki.ingesters.memory import ingest_memory
        ingest_memory(wiki_dir=wiki_dir, memory_dir=memory_dir)

    if source in ("claude-md", "all"):
        from src.wiki.ingesters.claude_md import ingest_claude_md
        ingest_claude_md(wiki_dir=wiki_dir, project_root=project_root)

    regenerate_index(wiki_dir)
    append_log(wiki_dir, f"Ingested source={source!r}" + (f" session={session}" if session else "") + (f" module={module}" if module else "") + ".")
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
uv run pytest tests/test_wiki/test_ingest_orchestrator.py -v
```
Expected: All 4 tests PASS.

- [ ] **Step 5: Run all wiki tests together**

```bash
uv run pytest tests/test_wiki/ -v
```
Expected: All tests PASS.

- [ ] **Step 6: Commit**

```bash
git add src/wiki/ingest.py tests/test_wiki/test_ingest_orchestrator.py
git commit -m "feat(wiki): add ingest.py orchestrator and complete src/wiki module"
```

---

## Task 9: CLI wiring — `wiki` subcommand in `src/cli.py`

**Files:**
- Modify: `src/cli.py`

- [ ] **Step 1: Add handler functions to `src/cli.py`**

Add these three handler functions in `src/cli.py` immediately before the `_build_parser()` function:

```python
# --- wiki handlers ---

def _handle_wiki_ingest(args: argparse.Namespace) -> int:
    """Handle: uv run python -m src wiki ingest --source <source> [options]"""
    from src.wiki.ingest import ingest
    from pathlib import Path
    try:
        ingest(
            source=args.source,
            session=getattr(args, "session", None),
            module=getattr(args, "module", None),
        )
        log.info("Wiki ingest complete: source=%s", args.source)
        return 0
    except Exception as exc:
        log.error("Wiki ingest failed: %s", exc)
        return 1


def _handle_wiki_lint(args: argparse.Namespace) -> int:
    """Handle: uv run python -m src wiki lint"""
    from src.wiki.lint import lint
    from pathlib import Path
    wiki_dir = Path(__file__).resolve().parent.parent / "wiki"
    issues = lint(wiki_dir)
    if not issues:
        print("Wiki lint: no issues found.")
        return 0
    print(f"Wiki lint: {len(issues)} issue(s) found:")
    for issue in issues:
        print(f"  {issue}")
    return 1


def _handle_wiki_status(args: argparse.Namespace) -> int:
    """Handle: uv run python -m src wiki status"""
    from src.wiki.updater import scan_wiki_pages
    from pathlib import Path
    from collections import Counter
    wiki_dir = Path(__file__).resolve().parent.parent / "wiki"
    if not wiki_dir.exists():
        print("Wiki directory not found. Run: uv run python -m src wiki ingest --all")
        return 1
    pages = scan_wiki_pages(wiki_dir)
    type_counts = Counter(p["type"] for p in pages)
    print(f"Wiki status: {len(pages)} pages")
    for page_type, count in sorted(type_counts.items()):
        print(f"  {page_type}: {count} pages")
    latest = sorted(pages, key=lambda p: p["updated"], reverse=True)[:3]
    print("Recently updated:")
    for p in latest:
        print(f"  [{p['updated']}] {p['rel_path']}")
    return 0
```

- [ ] **Step 2: Register the `wiki` subparser in `_build_parser()`**

In `_build_parser()`, add the following block after the `live` subparser section (before `return parser`):

```python
    # --- wiki ---
    wiki_p = subparsers.add_parser("wiki", help="Knowledge base management")
    wiki_sub = wiki_p.add_subparsers(dest="subcommand", metavar="SUB")
    wiki_sub.required = True

    wi = wiki_sub.add_parser("ingest", help="Ingest data sources into wiki")
    wi.add_argument(
        "--source",
        choices=["experiments", "analysis", "memory", "claude-md", "all"],
        default="all",
        help="Data source to ingest (default: all)",
    )
    wi.add_argument("--session", type=int, default=None,
                    help="Limit experiment ingest to a specific session number")
    wi.add_argument("--module", default=None,
                    help="Limit analysis ingest to a specific module name")
    wi.set_defaults(handler=_handle_wiki_ingest)

    wl = wiki_sub.add_parser("lint", help="Validate wiki page structure and cross-references")
    wl.set_defaults(handler=_handle_wiki_lint)

    ws = wiki_sub.add_parser("status", help="Print wiki page count and recent updates")
    ws.set_defaults(handler=_handle_wiki_status)
```

- [ ] **Step 3: Verify CLI wiring is correct**

```bash
uv run python -m src wiki --help
```
Expected output includes: `ingest`, `lint`, `status` subcommands.

```bash
uv run python -m src wiki status
```
Expected: prints current wiki page count (or "Wiki directory not found" if wiki/ is empty).

- [ ] **Step 4: Run all tests to confirm nothing broken**

```bash
uv run pytest tests/ -v --tb=short -q
```
Expected: all existing tests still pass.

- [ ] **Step 5: Commit**

```bash
git add src/cli.py
git commit -m "feat(wiki): add wiki subcommand to CLI (ingest, lint, status)"
```

---

## Task 10: Retroactive bulk ingest

This task runs the actual bulk ingest of all existing knowledge into the wiki.

- [ ] **Step 1: Run full bulk ingest**

```bash
uv run python -m src wiki ingest --source experiments
uv run python -m src wiki ingest --source analysis
uv run python -m src wiki ingest --source memory
uv run python -m src wiki ingest --source claude-md
```

- [ ] **Step 2: Verify session pages exist**

```bash
ls wiki/experiments/sessions/
```
Expected: `session_01.md` through `session_07.md` (7 files).

- [ ] **Step 3: Verify signal pages exist**

```bash
ls wiki/experiments/signals/
```
Expected: `tfl.md`, `tfs.md`, `ctl.md`, `cts.md`.

- [ ] **Step 4: Verify analysis pages exist**

```bash
ls wiki/analysis/
```
Expected: `tail_risk.md`, `temporal_stability.md`, `holdout_deep_dive.md`, `monte_carlo.md`, `universe_expansion.md`, `factor_attribution.md`, `parameter_sensitivity.md`, `statistical_rigor.md`, `paper_trading_forward.md`.

- [ ] **Step 5: Run wiki lint**

```bash
uv run python -m src wiki lint
```
Expected: zero or few issues (broken cross-refs are expected until architecture pages are filled).

- [ ] **Step 6: Run wiki status**

```bash
uv run python -m src wiki status
```
Expected: 25+ pages, all categories represented.

- [ ] **Step 7: Review CLAUDE.md.proposed**

Open `CLAUDE.md.proposed` and review the proposed slim version. It should contain:
- Behavioral rules (Rules 1-10)
- Commands reference
- Architecture overview
- The wiki pointer block

If the proposed content looks correct, apply it:
```bash
cp CLAUDE.md CLAUDE.md.backup
cp CLAUDE.md.proposed CLAUDE.md
```
If anything is missing, edit `CLAUDE.md` manually to add it back.

- [ ] **Step 8: Commit all generated wiki pages and slim CLAUDE.md**

```bash
git add wiki/
git add CLAUDE.md
git rm --cached CLAUDE.md.proposed CLAUDE.md.backup 2>/dev/null; git add -f CLAUDE.md.proposed CLAUDE.md.backup
echo "CLAUDE.md.proposed" >> .gitignore
echo "CLAUDE.md.backup" >> .gitignore
git add .gitignore
git commit -m "feat(wiki): retroactive bulk ingest — 7 sessions, 9 analysis modules, memory migration, slim CLAUDE.md"
```

---

## Task 11: Auto-integration hooks

Wire `ingest()` calls into existing research workflows so wiki population is automatic.

**Files:**
- Modify: `autoresearch/_pipeline.py` (or `autoresearch/evaluate_portfolio.py`)
- Modify: `analysis/tail_risk/run_tail_analysis.py`
- Modify: `analysis/temporal_stability/run_temporal_stability.py`
- Modify: `src/cli.py` — `_handle_portfolio_backtest()` and `_handle_validate_full()`
- Modify: `src/paper_trading/rebalance_engine.py`

- [ ] **Step 1: Wire into autoresearch session exit**

In `autoresearch/evaluate_portfolio.py`, at the very end of the `main()` function (after the morning report is printed to stdout), add:

```python
# Wiki ingest — update session and signal pages after each session
try:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.wiki.ingest import ingest
    ingest(source="experiments")
except Exception as _wiki_exc:  # noqa: BLE001
    print(f"[wiki] ingest skipped: {_wiki_exc}", file=sys.stderr)
```

Note: wrap in try/except so a wiki failure never blocks autoresearch output.

- [ ] **Step 2: Wire into tail risk analysis**

In `analysis/tail_risk/run_tail_analysis.py`, at the end of the `main()` block (after `tail_risk_summary.txt` is written), add:

```python
# Wiki ingest
try:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from src.wiki.ingest import ingest
    ingest(source="analysis", module="tail_risk")
except Exception as _e:
    print(f"[wiki] ingest skipped: {_e}", file=sys.stderr)
```

- [ ] **Step 3: Wire into temporal stability analysis**

In `analysis/temporal_stability/run_temporal_stability.py`, at the end of the `main()` block (after `temporal_stability_report.txt` is written), add:

```python
# Wiki ingest
try:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from src.wiki.ingest import ingest
    ingest(source="analysis", module="temporal_stability")
except Exception as _e:
    print(f"[wiki] ingest skipped: {_e}", file=sys.stderr)
```

- [ ] **Step 4: Wire into portfolio backtest CLI handler**

In `src/cli.py`, at the end of `_handle_portfolio_backtest()` (just before `return 0`), add:

```python
    # Wiki ingest — update performance page after every backtest
    try:
        from src.wiki.ingest import ingest
        ingest(source="analysis", module="paper_trading_forward")
    except Exception as _wiki_exc:  # noqa: BLE001
        log.debug("Wiki ingest skipped: %s", _wiki_exc)
```

- [ ] **Step 5: Wire into validate full CLI handler**

In `src/cli.py`, at the end of `_handle_validate_full()` (just before `return 0`), add:

```python
    # Wiki ingest — update performance page after validation runs
    try:
        from src.wiki.ingest import ingest
        ingest(source="experiments")
    except Exception as _wiki_exc:  # noqa: BLE001
        log.debug("Wiki ingest skipped: %s", _wiki_exc)
```

- [ ] **Step 6: Wire into paper trading rebalance engine**

In `src/paper_trading/rebalance_engine.py`, find the function that writes the weekly rebalance result. After it completes writing the position update, add:

```python
    # Wiki ingest — update paper trading forward test page weekly
    try:
        from src.wiki.ingest import ingest
        ingest(source="analysis", module="paper_trading_forward")
    except Exception as _wiki_exc:  # noqa: BLE001
        pass  # never block rebalance on wiki failure
```

- [ ] **Step 7: Run all tests to confirm hooks don't break anything**

```bash
uv run pytest tests/ -v --tb=short -q
```
Expected: all tests pass (wiki ingest calls in except-wrapped hooks won't cause test failures).

- [ ] **Step 8: Commit all integration hooks**

```bash
git add autoresearch/evaluate_portfolio.py
git add analysis/tail_risk/run_tail_analysis.py
git add analysis/temporal_stability/run_temporal_stability.py
git add src/cli.py
git add src/paper_trading/rebalance_engine.py
git commit -m "feat(wiki): wire auto-ingest hooks into autoresearch, analysis, backtest, and paper trading"
```

---

## Task 12: Architecture wiki pages — manual authoring

The architecture pages (`signal_books.md`, `regime_layer.md`, `portfolio_layer.md`, `validation_framework.md`, `data_layer.md`) and performance pages (`v1_original.md` through `v4_current.md`) were partially populated by the memory migration. This task verifies their quality and fills any gaps.

**Files:**
- Verify/edit: `wiki/architecture/signal_books.md`
- Verify/edit: `wiki/architecture/regime_layer.md`
- Verify/edit: `wiki/architecture/portfolio_layer.md`
- Verify/edit: `wiki/architecture/validation_framework.md`
- Verify/edit: `wiki/architecture/data_layer.md`
- Verify/edit: `wiki/performance/v4_current.md`

- [ ] **Step 1: Verify each architecture page has required sections**

For each of the 5 architecture pages, confirm it has:
1. Header block with `**Type:** architecture`, `**Updated:**`, `**Tags:**`
2. `## Summary` paragraph
3. `## Cross-references` section

Run:
```bash
uv run python -m src wiki lint
```
Address any issues reported.

- [ ] **Step 2: Verify v4_current.md has key metrics**

Open `wiki/performance/v4_current.md` and confirm it contains:
- Current config: CPCV mean 1.405, PBO 0.125, MaxDD -16.0%, Sharpe 1.330
- Active signals count (13/25 parameters)
- Decay slope status (FAIL, structural)

If metrics are missing, add them manually from CLAUDE.md (before it's slimmed) or from the memory files.

- [ ] **Step 3: Final lint and status check**

```bash
uv run python -m src wiki lint
uv run python -m src wiki status
```
Expected: lint has 0–5 issues (minor broken refs are acceptable), status shows 25+ pages.

- [ ] **Step 4: Commit finalized wiki pages**

```bash
git add wiki/
git commit -m "feat(wiki): finalize architecture and performance pages, complete wiki build"
```
