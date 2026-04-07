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
