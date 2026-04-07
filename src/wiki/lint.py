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
    page_paths = {p["rel_path"].removesuffix(".md") for p in pages}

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
