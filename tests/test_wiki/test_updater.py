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


def test_scan_wiki_pages_does_not_exclude_subdirectory_named_index(tmp_path):
    _make_page(tmp_path, "performance/index.md", "performance", "2026-04-07", "#perf", "Perf index page.")
    (tmp_path / "index.md").write_text("", encoding="utf-8")
    (tmp_path / "log.md").write_text("", encoding="utf-8")
    (tmp_path / "SCHEMA.md").write_text("", encoding="utf-8")
    pages = scan_wiki_pages(tmp_path)
    paths = [p["rel_path"] for p in pages]
    assert "performance/index.md" in paths
