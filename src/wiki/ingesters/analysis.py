# src/wiki/ingesters/analysis.py
"""Parse analysis/ script outputs → wiki/analysis/ pages."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

# Registry: module_name → file config
ANALYSIS_MODULES: dict[str, dict] = {
    "tail_risk": {
        "title": "Tail Risk Analysis",
        "summary_file": "tail_risk_summary.txt",
        "tags": "#tail-risk #evt #cvar #risk",
        "description": "CVaR/ES, GPD extreme value theory, correlation stress, worst weeks.",
    },
    "temporal_stability": {
        "title": "Temporal Stability Analysis",
        "summary_file": "temporal_stability_report.txt",
        "tags": "#temporal #stability #walk-forward #structural-break",
        "description": "7 adversarial tests: rolling Sharpe, walk-forward OOS, CUSUM breaks, seasonality.",
    },
    "factor_attribution": {
        "title": "Factor Attribution Analysis",
        "summary_file": None,
        "summary_csv": "multi_factor_summary.csv",
        "tags": "#factor #attribution #alpha #beta",
        "description": "Jensen alpha, factor regressions, rolling betas vs BTC/ETH/SPY.",
    },
    "holdout_deep_dive": {
        "title": "Holdout Deep Dive",
        "summary_file": "metrics_table.txt",
        "tags": "#holdout #oos #sharpe",
        "description": "Final holdout evaluation — touched once. See contamination status.",
    },
    "monte_carlo": {
        "title": "Monte Carlo Simulation",
        "summary_file": None,
        "summary_json": "summary_statistics.json",
        "tags": "#monte-carlo #bootstrap #fan-chart",
        "description": "Block bootstrap fan chart, metric distributions, drawdown/return probabilities.",
    },
    "universe_expansion": {
        "title": "Universe Expansion Research",
        "summary_file": "summary.txt",
        "tags": "#universe #expansion #5-asset",
        "description": "CONCLUDED: 5-asset universe retained. IC diagnostics + full pipeline results for 10 candidates.",
    },
    "parameter_sensitivity": {
        "title": "Parameter Sensitivity Analysis",
        "summary_file": None,
        "summary_csv": "sensitivity_results.csv",
        "tags": "#sensitivity #parameters #robustness",
        "description": "6-dimensional sensitivity: vol target, DD scale, CUSUM threshold, etc.",
    },
    "statistical_rigor": {
        "title": "Statistical Rigor Analysis",
        "summary_file": "summary.txt",
        "tags": "#statistics #dsr #spa #monte-carlo",
        "description": "8/13 MT tests pass. SPA vs zero PASS (p=0.0007). DSR fails at empirical sigma_SR.",
    },
    "paper_trading_forward": {
        "title": "Paper Trading Forward Test",
        "summary_file": None,
        "tags": "#paper-trading #forward-test #live",
        "description": "Jan-Apr 2026 forward test log. Kill switch status. Regime composition.",
    },
}


def read_analysis_outputs(project_root: Path, module: str) -> dict:
    """Read available output files for an analysis module.

    Returns dict with keys: summary_text (str|None), summary_json (dict|None),
    summary_csv_text (str|None), analysis_dir (Path).
    """
    cfg = ANALYSIS_MODULES.get(module, {})
    analysis_dir = project_root / "analysis" / module

    summary_text = None
    if cfg.get("summary_file") and (analysis_dir / cfg["summary_file"]).exists():
        summary_text = (analysis_dir / cfg["summary_file"]).read_text(encoding="utf-8", errors="replace")

    summary_json = None
    json_file = cfg.get("summary_json")
    if json_file and (analysis_dir / json_file).exists():
        try:
            summary_json = json.loads((analysis_dir / json_file).read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    summary_csv_text = None
    csv_file = cfg.get("summary_csv")
    if csv_file and (analysis_dir / csv_file).exists():
        summary_csv_text = (analysis_dir / csv_file).read_text(encoding="utf-8")

    return {
        "summary_text": summary_text,
        "summary_json": summary_json,
        "summary_csv_text": summary_csv_text,
        "analysis_dir": analysis_dir,
    }


def build_analysis_page(module: str, outputs: dict) -> str:
    """Generate markdown for one analysis page."""
    cfg = ANALYSIS_MODULES.get(module, {
        "title": module.replace("_", " ").title(),
        "tags": f"#{module}",
        "description": f"Analysis output for {module}.",
    })
    today = date.today().isoformat()
    title = cfg["title"]
    tags = cfg["tags"]
    description = cfg["description"]

    summary_text = outputs.get("summary_text") or ""
    summary_json = outputs.get("summary_json")
    summary_csv_text = outputs.get("summary_csv_text") or ""

    # Build summary: first 2 lines of summary_text, or JSON keys, or description
    summary_para = description
    if summary_text:
        first_lines = [line.strip() for line in summary_text.splitlines() if line.strip()][:3]
        if first_lines:
            summary_para = " | ".join(first_lines[:2])
    elif summary_json:
        summary_para = f"{description} Key metrics: " + ", ".join(
            f"{k}={v}" for k, v in list(summary_json.items())[:4]
        )

    lines = [
        f"# {title}",
        f"**Type:** analysis  **Updated:** {today}  ",
        f"**Tags:** {tags}",
        "",
        "## Summary",
        summary_para,
        "",
    ]

    if summary_text:
        lines += [
            "## Full Output",
            "",
            "```",
            summary_text[:3000],
            "```",
            "",
        ]
    elif summary_json:
        lines += [
            "## Key Metrics",
            "",
            "```json",
            json.dumps(summary_json, indent=2)[:2000],
            "```",
            "",
        ]
    elif summary_csv_text:
        lines += [
            "## Data (CSV excerpt)",
            "",
            "```",
            summary_csv_text[:2000],
            "```",
            "",
        ]
    else:
        lines += [
            "## Findings",
            "",
            f"*Run `analysis/{module}/run_*.py` to generate outputs.*",
            "",
        ]

    lines += [
        "## Cross-references",
        "- [[performance/v4_current]]",
        "- [[architecture/validation_framework]]",
    ]

    return "\n".join(lines)


def ingest_analysis(
    wiki_dir: Path,
    project_root: Path,
    module: str | None = None,
) -> None:
    """Write analysis wiki pages from analysis/ script outputs.

    Args:
        wiki_dir: Path to wiki/ directory.
        project_root: Path to PRISM project root.
        module: If given, only ingest that module. Otherwise ingest all.
    """
    analysis_wiki_dir = wiki_dir / "analysis"
    analysis_wiki_dir.mkdir(parents=True, exist_ok=True)

    modules_to_ingest = [module] if module else list(ANALYSIS_MODULES.keys())

    for mod in modules_to_ingest:
        outputs = read_analysis_outputs(project_root, mod)
        page = build_analysis_page(mod, outputs)
        (analysis_wiki_dir / f"{mod}.md").write_text(page, encoding="utf-8")
