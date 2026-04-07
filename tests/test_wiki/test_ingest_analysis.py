# tests/test_wiki/test_ingest_analysis.py
from pathlib import Path
import json
import pytest
from src.wiki.ingesters.analysis import (
    ANALYSIS_MODULES,
    read_analysis_outputs,
    build_analysis_page,
    ingest_analysis,
)


def _make_analysis_dir(project_root: Path, module: str, summary_txt: str = "",
                       summary_json: dict | None = None) -> None:
    d = project_root / "analysis" / module
    d.mkdir(parents=True, exist_ok=True)
    if summary_txt:
        # Use the filename pattern defined in ANALYSIS_MODULES
        fname = ANALYSIS_MODULES.get(module, {}).get("summary_file", f"{module}_summary.txt")
        (d / fname).write_text(summary_txt, encoding="utf-8")
    if summary_json is not None:
        (d / "summary_statistics.json").write_text(
            json.dumps(summary_json), encoding="utf-8"
        )


def test_analysis_modules_registry_has_expected_keys():
    expected = {
        "tail_risk", "temporal_stability", "factor_attribution",
        "holdout_deep_dive", "monte_carlo", "universe_expansion",
        "parameter_sensitivity", "statistical_rigor",
    }
    assert expected.issubset(set(ANALYSIS_MODULES.keys()))


def test_read_analysis_outputs_reads_txt(tmp_path):
    _make_analysis_dir(tmp_path, "tail_risk", summary_txt="ES99: -11.74%\nGPD xi: 0.709\n")
    result = read_analysis_outputs(tmp_path, "tail_risk")
    assert result["summary_text"] is not None
    assert "ES99" in result["summary_text"]


def test_read_analysis_outputs_reads_json(tmp_path):
    _make_analysis_dir(tmp_path, "monte_carlo", summary_json={"p5_sharpe": 0.52, "max_dd_p95": 0.32})
    result = read_analysis_outputs(tmp_path, "monte_carlo")
    assert result["summary_json"] is not None
    assert result["summary_json"]["p5_sharpe"] == 0.52


def test_read_analysis_outputs_returns_none_when_missing(tmp_path):
    (tmp_path / "analysis" / "tail_risk").mkdir(parents=True)
    result = read_analysis_outputs(tmp_path, "tail_risk")
    assert result["summary_text"] is None
    assert result["summary_json"] is None


def test_build_analysis_page_structure(tmp_path):
    _make_analysis_dir(tmp_path, "tail_risk", summary_txt="ES99: -11.74%\nGPD xi=0.709\n")
    outputs = read_analysis_outputs(tmp_path, "tail_risk")
    page = build_analysis_page("tail_risk", outputs)
    assert "# Tail Risk Analysis" in page
    assert "**Type:** analysis" in page
    assert "## Summary" in page
    assert "ES99" in page
    assert "## Cross-references" in page


def test_ingest_analysis_writes_pages(tmp_path):
    _make_analysis_dir(tmp_path, "tail_risk", summary_txt="ES99: -11.74%\n")
    _make_analysis_dir(tmp_path, "temporal_stability", summary_txt="All 7 tests pass.\n")

    wiki_dir = tmp_path / "wiki"
    (wiki_dir / "analysis").mkdir(parents=True)
    (wiki_dir / "index.md").write_text("# Index\n", encoding="utf-8")
    (wiki_dir / "log.md").write_text("# Log\n", encoding="utf-8")
    (wiki_dir / "SCHEMA.md").write_text("", encoding="utf-8")

    ingest_analysis(wiki_dir=wiki_dir, project_root=tmp_path)

    assert (wiki_dir / "analysis" / "tail_risk.md").exists()
    assert (wiki_dir / "analysis" / "temporal_stability.md").exists()


def test_ingest_analysis_single_module(tmp_path):
    _make_analysis_dir(tmp_path, "tail_risk", summary_txt="ES99: -11.74%\n")
    _make_analysis_dir(tmp_path, "temporal_stability", summary_txt="All 7 pass.\n")

    wiki_dir = tmp_path / "wiki"
    (wiki_dir / "analysis").mkdir(parents=True)
    (wiki_dir / "index.md").write_text("# Index\n", encoding="utf-8")
    (wiki_dir / "log.md").write_text("# Log\n", encoding="utf-8")
    (wiki_dir / "SCHEMA.md").write_text("", encoding="utf-8")

    ingest_analysis(wiki_dir=wiki_dir, project_root=tmp_path, module="tail_risk")

    assert (wiki_dir / "analysis" / "tail_risk.md").exists()
    assert not (wiki_dir / "analysis" / "temporal_stability.md").exists()
