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
