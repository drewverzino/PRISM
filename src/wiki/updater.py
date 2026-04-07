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
