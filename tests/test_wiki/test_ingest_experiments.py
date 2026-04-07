import csv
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
    # Both numeric rows land in session 1 (budget is 10, we only passed 2 rows)
    assert 1 in session_map
    assert len(session_map[1]) == 2
    # Session 7 contains exactly the A1 row
    assert len(session_map[7]) == 1
    assert session_map[7][0]["track"] == "A1"


def test_build_session_page_contains_key_fields(tmp_path):
    rows = [
        _make_tsv_row(1, "1", "keep", "TFL-1 TSMOM improvement", tfl_ic=0.071),
        _make_tsv_row(2, "1", "discard", "TFL-2 failed test"),
    ]
    page = build_session_page(
        session_num=3,
        rows=rows,
        morning_report_text="Session 3 was about CTL improvements.",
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
