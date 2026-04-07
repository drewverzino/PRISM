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
        header = re.sub(r"^#+\s*", "", header_line).strip()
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
    import datetime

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
        today = datetime.date.today().isoformat()
        content_lines = [
            "# CLAUDE.md Research Findings (Migrated)",
            f"**Type:** architecture  **Updated:** {today}  ",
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
