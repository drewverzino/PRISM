# src/wiki/ingesters/experiments.py
"""Parse autoresearch/results.tsv + results_detail.jsonl → session and signal wiki pages."""

from __future__ import annotations

import csv
import re
from datetime import date
from pathlib import Path

_BOOKS = ["tfl", "tfs", "ctl", "cts"]

# Session 7 uses letter-prefixed tracks; sessions 1-6 use numeric tracks.
# Session boundaries for numeric tracks (tracks per session based on CLAUDE.md):
#   Sessions 1-2: tracks 0-4 (24 experiments)
#   Session 3: tracks 1-4 continuation
#   Session 4: track 5
#   Session 5: tracks 1, 5, 11, 14
#   Session 6: tracks 1, 7, 8, 9, 10
# We use a simple heuristic: letter tracks → session 7; numeric tracks →
# distributed across sessions 1-6 in experiment-number order.
_S7_TRACK_RE = re.compile(r"^[A-Z]")

_SESSION_TOTALS = {1: 10, 2: 14, 3: 13, 4: 13, 5: 16, 6: 17, 7: 8}


def parse_results_tsv(tsv_path: Path) -> list[dict]:
    """Read results.tsv into a list of row dicts."""
    with tsv_path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def assign_sessions(rows: list[dict]) -> dict[int, list[dict]]:
    """Group TSV rows into sessions.

    Session 7 = rows with letter-prefixed tracks (A1, B2, etc.).
    Sessions 1-6 = remaining rows distributed in order using known experiment counts.
    """
    session_map: dict[int, list[dict]] = {i: [] for i in range(1, 8)}

    s7_rows = [r for r in rows if _S7_TRACK_RE.match(r.get("track", ""))]
    numeric_rows = [r for r in rows if not _S7_TRACK_RE.match(r.get("track", ""))]

    session_map[7] = s7_rows

    # Distribute numeric rows into sessions 1-6 by cumulative count.
    # Session 6 (the last numeric session) captures all remaining rows so no
    # rows are silently dropped when the actual TSV has more rows than the budget.
    idx = 0
    for session_num in range(1, 7):
        if session_num == 6:
            session_map[session_num] = numeric_rows[idx:]
            break
        count = _SESSION_TOTALS.get(session_num, len(numeric_rows))
        session_map[session_num] = numeric_rows[idx: idx + count]
        idx += count
        if idx >= len(numeric_rows):
            break

    return {k: v for k, v in session_map.items() if v}


def _find_morning_report(notes_dir: Path, session_num: int) -> str:
    """Return content of the morning report for a session, or empty string."""
    if not notes_dir.exists():
        return ""
    # Try explicit _sN suffix first
    for f in sorted(notes_dir.glob(f"*_s{session_num}.md")):
        return f.read_text(encoding="utf-8")
    # Fall back: session 7 → the 2026-04-06 report; others → date-ordered
    reports = sorted(notes_dir.glob("morning_report*.md"))
    if not reports:
        return ""
    idx = min(session_num - 1, len(reports) - 1)
    return reports[idx].read_text(encoding="utf-8")


def build_session_page(
    session_num: int,
    rows: list[dict],
    morning_report_text: str,
) -> str:
    """Generate markdown for one autoresearch session page."""
    today = date.today().isoformat()
    kept = [r for r in rows if r.get("status") == "keep"]
    discarded = [r for r in rows if r.get("status") == "discard"]

    # IC snapshot from last kept row (or last row)
    last = kept[-1] if kept else (rows[-1] if rows else {})
    tfl_ic = last.get("tfl_ic", "N/A")
    tfs_ic = last.get("tfs_ic", "N/A")
    ctl_ic = last.get("ctl_ic", "N/A")
    cts_ic = last.get("cts_ic", "N/A")
    composite = last.get("composite", "N/A")

    # Extract summary paragraph from morning report (first non-header paragraph)
    mr_summary = ""
    if morning_report_text:
        for line in morning_report_text.splitlines():
            line = line.strip()
            if line and not line.startswith("#") and not line.startswith("**"):
                mr_summary = line
                break

    lines = [
        f"# Autoresearch Session {session_num}",
        f"**Type:** experiments  **Updated:** {today}  ",
        f"**Tags:** #session #autoresearch #session{session_num}",
        "",
        "## Summary",
        (
            f"{len(rows)} experiments run, {len(kept)} kept, {len(discarded)} discarded. "
            + (mr_summary or f"Session {session_num} autoresearch results.")
        ),
        "",
        "## IC Metrics at Session End",
        "",
        "| Book | IC |",
        "|------|----|",
        f"| TFL  | {tfl_ic} |",
        f"| TFS  | {tfs_ic} |",
        f"| CTL  | {ctl_ic} |",
        f"| CTS  | {cts_ic} |",
        f"| Composite | {composite} |",
        "",
        "## Experiments",
        "",
        f"### Kept ({len(kept)})",
        "",
    ]

    if kept:
        lines += ["| Description | Track | TFL IC | CTS IC |",
                  "|-------------|-------|--------|--------|"]
        for r in kept:
            lines.append(
                f"| {r.get('description', '')} | {r.get('track', '')} "
                f"| {r.get('tfl_ic', '')} | {r.get('cts_ic', '')} |"
            )
    else:
        lines.append("No experiments kept this session.")

    lines += ["", f"### Discarded ({len(discarded)})", ""]
    if discarded:
        lines += ["| Description | Track | Rationale |",
                  "|-------------|-------|-----------|"]
        for r in discarded:
            rationale = (r.get("rationale") or r.get("description") or "")[:80]
            lines.append(
                f"| {r.get('description', '')} | {r.get('track', '')} | {rationale} |"
            )

    if morning_report_text:
        lines += [
            "",
            "## Morning Report (excerpt)",
            "",
            "```",
            morning_report_text[:1500],
            "```",
        ]

    lines += [
        "",
        "## Cross-references",
        "- [[experiments/signals/tfl]]",
        "- [[experiments/signals/tfs]]",
        "- [[experiments/signals/ctl]]",
        "- [[experiments/signals/cts]]",
        "- [[performance/v4_current]]",
    ]

    return "\n".join(lines)


def build_signal_page(book: str, all_rows: list[dict]) -> str:
    """Generate markdown for one signal book's IC history page."""
    today = date.today().isoformat()
    book_ic_col = f"{book}_ic"

    kept_rows = [r for r in all_rows if r.get("status") == "keep"]
    book_experiments = [r for r in all_rows if book.lower() in (r.get("description") or "").lower()]

    # IC progression from kept rows
    ic_values = []
    for r in kept_rows:
        try:
            ic_values.append(float(r.get(book_ic_col, 0) or 0))
        except (ValueError, TypeError):
            pass
    ic_start = ic_values[0] if ic_values else 0.0
    ic_end = ic_values[-1] if ic_values else 0.0

    lines = [
        f"# {book.upper()} Signal History",
        f"**Type:** experiments  **Updated:** {today}  ",
        f"**Tags:** #{book} #ic #signal #experiments",
        "",
        "## Summary",
        (
            f"{book.upper()} book IC history across all autoresearch sessions. "
            f"IC range over kept experiments: {ic_start:.4f} → {ic_end:.4f}. "
            f"{len(book_experiments)} experiments specifically targeted this book."
        ),
        "",
        "## IC Progression (kept experiments)",
        "",
        "| Experiment | Description | IC |",
        "|------------|-------------|----|",
    ]

    for r in kept_rows:
        ic = r.get(book_ic_col, "")
        lines.append(f"| {r.get('track','')} | {r.get('description','')[:60]} | {ic} |")

    lines += [
        "",
        f"## {book.upper()}-Targeted Experiments",
        "",
        "| Description | Status | Rationale |",
        "|-------------|--------|-----------|",
    ]
    for r in book_experiments:
        rationale = (r.get("rationale") or r.get("description") or "")[:80]
        lines.append(
            f"| {r.get('description','')[:60]} | {r.get('status','')} | {rationale} |"
        )

    lines += [
        "",
        "## Cross-references",
        "- [[architecture/signal_books]]",
    ]
    for i in range(1, 8):
        lines.append(f"- [[experiments/sessions/session_{i:02d}]]")

    return "\n".join(lines)


def ingest_experiments(
    wiki_dir: Path,
    project_root: Path,
    session: int | None = None,
) -> None:
    """Write session pages and signal pages from autoresearch data.

    Args:
        wiki_dir: Path to wiki/ directory.
        project_root: Path to PRISM project root (contains autoresearch/).
        session: If given, only ingest that session number.
    """
    ar_dir = project_root / "autoresearch"
    tsv_path = ar_dir / "results.tsv"
    notes_dir = ar_dir / "notes"

    if not tsv_path.exists():
        return

    rows = parse_results_tsv(tsv_path)
    session_map = assign_sessions(rows)

    sessions_dir = wiki_dir / "experiments" / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    signals_dir = wiki_dir / "experiments" / "signals"
    signals_dir.mkdir(parents=True, exist_ok=True)

    # Write session pages
    for snum, srows in sorted(session_map.items()):
        if session is not None and snum != session:
            continue
        morning_report = _find_morning_report(notes_dir, snum)
        page_content = build_session_page(
            session_num=snum,
            rows=srows,
            morning_report_text=morning_report,
        )
        page_path = sessions_dir / f"session_{snum:02d}.md"
        page_path.write_text(page_content, encoding="utf-8")

    # Write signal pages (always regenerate all 4)
    for book in _BOOKS:
        page_content = build_signal_page(book=book, all_rows=rows)
        (signals_dir / f"{book}.md").write_text(page_content, encoding="utf-8")
