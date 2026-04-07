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
    msg = f"Ingested source={source!r}"
    if session:
        msg += f" session={session}"
    if module:
        msg += f" module={module}"
    msg += "."
    append_log(wiki_dir, msg)
