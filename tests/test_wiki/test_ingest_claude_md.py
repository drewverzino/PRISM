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
