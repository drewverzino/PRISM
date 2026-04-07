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
