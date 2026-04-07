# src/wiki/ingesters/memory.py
"""Migrate ~/.claude/projects/PRISM/memory/*.md files to wiki pages."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

# Maps memory filename → (wiki_relative_path, append_or_create)
# "append" = content appended to existing page if it exists; "create" = new page
MEMORY_ROUTING: dict[str, tuple[str, str]] = {
    "project_build_state.md":              ("performance/v4_current.md", "append"),
    "project_phase1_honest_numbers.md":    ("performance/v4_current.md", "append"),
    "project_ic_hierarchy.md":             ("architecture/signal_books.md", "append"),
    "project_validation_results.md":       ("performance/v4_current.md", "append"),
    "project_pbo_baseline_drift.md":       ("performance/v4_current.md", "append"),
    "project_future_enhancements.md":      ("performance/v4_current.md", "append"),
    "project_extended_backtest.md":        ("architecture/data_layer.md", "append"),
    "project_technical_decisions.md":      ("architecture/signal_books.md", "append"),
    "project_temporal_stability.md":       ("analysis/temporal_stability.md", "append"),
    "project_tail_risk.md":                ("analysis/tail_risk.md", "append"),
    "project_holdout_results.md":          ("analysis/holdout_deep_dive.md", "create"),
    "project_monte_carlo.md":              ("analysis/monte_carlo.md", "append"),
    "project_universe_expansion.md":       ("analysis/universe_expansion.md", "append"),
    "project_portfolio_allocation.md":     ("analysis/factor_attribution.md", "append"),
    "project_sensitivity_analysis.md":     ("analysis/parameter_sensitivity.md", "append"),
    "project_wave1_results.md":            ("experiments/signals/tfl.md", "append"),
    "project_autoresearch_v2.md":          ("experiments/sessions/session_07.md", "append"),
    "project_deep_research_remediation.md":("experiments/sessions/session_07.md", "append"),
    "project_v4_session.md":               ("experiments/sessions/session_07.md", "append"),
    "project_statistical_rigor.md":        ("analysis/statistical_rigor.md", "append"),
    "user_profile.md":                     ("user/profile.md", "create"),
    "feedback_preferences.md":             ("user/feedback.md", "append"),
    "feedback_stale_docs.md":              ("user/feedback.md", "append"),
    "feedback_extended_period.md":         ("user/feedback.md", "append"),
}

_FRONTMATTER_RE = re.compile(r"^---\n.*?\n---\n", re.DOTALL)


def _strip_frontmatter(content: str) -> str:
    """Remove YAML frontmatter from memory file content."""
    return _FRONTMATTER_RE.sub("", content).strip()


def _ensure_page(wiki_dir: Path, rel_path: str, title: str, page_type: str, tags: str) -> Path:
    """Create a page with header if it doesn't exist, return its path."""
    page_path = wiki_dir / rel_path
    page_path.parent.mkdir(parents=True, exist_ok=True)
    if not page_path.exists():
        today = date.today().isoformat()
        page_path.write_text(
            f"# {title}\n"
            f"**Type:** {page_type}  **Updated:** {today}  \n"
            f"**Tags:** {tags}\n\n"
            "## Summary\n*(Populated from memory migration)*\n\n"
            "## Findings\n\n"
            "## Cross-references\n",
            encoding="utf-8",
        )
    return page_path


_PAGE_DEFAULTS: dict[str, tuple[str, str, str]] = {
    "performance/v4_current.md":               ("PRISM v4 — Current Config", "performance", "#v4 #config #backtest #cpcv #pbo"),
    "performance/v1_original.md":              ("PRISM v1 — Original Config", "performance", "#v1 #config"),
    "performance/v2_adaptive_ic.md":           ("PRISM v2 — Adaptive IC", "performance", "#v2 #config #adaptive-ic"),
    "performance/v3_horizon_ic.md":            ("PRISM v3 — Horizon IC + Adaptive Vol", "performance", "#v3 #config #horizon"),
    "architecture/signal_books.md":            ("Signal Books Architecture", "architecture", "#signal #books #tfl #tfs #ctl #cts"),
    "architecture/data_layer.md":              ("Data Layer Architecture", "architecture", "#data #sources #gate #coinmetrics"),
    "architecture/regime_layer.md":            ("Regime Layer Architecture", "architecture", "#regime #hmm #rule-based #templates"),
    "architecture/portfolio_layer.md":         ("Portfolio Layer Architecture", "architecture", "#portfolio #vol-target #kelly #cusum"),
    "architecture/validation_framework.md":    ("Validation Framework", "architecture", "#cpcv #pbo #dsr #holdout"),
    "analysis/temporal_stability.md":          ("Temporal Stability Analysis", "analysis", "#temporal #stability #walk-forward"),
    "analysis/tail_risk.md":                   ("Tail Risk Analysis", "analysis", "#tail-risk #evt #cvar"),
    "analysis/holdout_deep_dive.md":           ("Holdout Deep Dive", "analysis", "#holdout #oos"),
    "analysis/monte_carlo.md":                 ("Monte Carlo Simulation", "analysis", "#monte-carlo #bootstrap"),
    "analysis/universe_expansion.md":          ("Universe Expansion Research", "analysis", "#universe #expansion"),
    "analysis/factor_attribution.md":          ("Factor Attribution Analysis", "analysis", "#factor #attribution #alpha"),
    "analysis/parameter_sensitivity.md":       ("Parameter Sensitivity Analysis", "analysis", "#sensitivity #parameters"),
    "analysis/statistical_rigor.md":           ("Statistical Rigor Analysis", "analysis", "#statistics #dsr #spa"),
    "experiments/signals/tfl.md":              ("TFL Signal History", "experiments", "#tfl #signal #ic"),
    "experiments/sessions/session_07.md":      ("Autoresearch Session 7", "experiments", "#session #autoresearch #session7"),
    "user/profile.md":                         ("User Profile", "user", "#user #profile"),
    "user/feedback.md":                        ("Feedback & Preferences", "user", "#user #feedback #preferences"),
}


def ingest_memory(wiki_dir: Path, memory_dir: Path) -> None:
    """Migrate all memory files to wiki pages.

    Args:
        wiki_dir: Path to wiki/ directory.
        memory_dir: Path to memory/ directory (~/.claude/projects/PRISM/memory/).
    """
    if not memory_dir.exists():
        return

    for memory_filename, (wiki_rel_path, mode) in MEMORY_ROUTING.items():
        memory_path = memory_dir / memory_filename
        if not memory_path.exists():
            continue

        content = _strip_frontmatter(memory_path.read_text(encoding="utf-8"))
        if not content.strip():
            continue

        defaults = _PAGE_DEFAULTS.get(wiki_rel_path, (
            wiki_rel_path.split("/")[-1].removesuffix(".md").replace("_", " ").title(),
            wiki_rel_path.split("/")[0],
            f"#{wiki_rel_path.split('/')[-1].removesuffix('.md')}",
        ))
        title, page_type, tags = defaults

        page_path = _ensure_page(wiki_dir, wiki_rel_path, title, page_type, tags)

        if mode == "create":
            # Overwrite with header + content
            today = date.today().isoformat()
            page_path.write_text(
                f"# {title}\n"
                f"**Type:** {page_type}  **Updated:** {today}  \n"
                f"**Tags:** {tags}\n\n"
                "## Summary\n*(Migrated from memory system)*\n\n"
                f"## Findings\n\n{content}\n\n"
                "## Cross-references\n",
                encoding="utf-8",
            )
        else:
            # Append content under a migration section
            existing = page_path.read_text(encoding="utf-8")
            section_header = f"\n## From: {memory_filename}\n\n"
            if section_header not in existing:
                with page_path.open("a", encoding="utf-8") as f:
                    f.write(section_header + content + "\n")

    # Overwrite MEMORY.md with pointer
    memory_md = memory_dir / "MEMORY.md"
    if memory_md.exists() or memory_dir.exists():
        memory_md.write_text(
            "# PRISM Memory\n\n"
            "This memory system has been migrated to the project wiki.\n\n"
            "See: `wiki/index.md` in the PRISM project directory.\n",
            encoding="utf-8",
        )
