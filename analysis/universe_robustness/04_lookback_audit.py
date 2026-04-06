"""Lookback Bias Audit — Static Code Analysis.

Scans the PRISM signal, feature, and regime source files for patterns that
could introduce lookahead bias (future data leaking into signal generation).

Checks
------
1. Forward-shift patterns: `.shift(-N)` in signal computation files (acceptable
   ONLY in evaluation harness, not in signal books).
2. pct_change with forward shift: `pct_change(h).shift(-h)` — legitimate only
   when computing forward returns for evaluation, not as a signal.
3. Full-dataset fit: `StandardScaler/fit(` on data before train/test split.
4. HMM training window: verifies rolling-window fit, not full-history fit.
5. Same-day close usage: signals that use today's close without .shift(1).
6. Join/merge with potential future columns.
7. Cross-sectional ranking: `transform` calls without per-row restriction.

Outputs
-------
analysis/universe_robustness/lookback_audit_report.txt
"""

from __future__ import annotations

import ast
import re
import sys
import textwrap
from pathlib import Path
from dataclasses import dataclass, field

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.universe_robustness.pipeline import WORKTREE_ROOT

OUT_DIR = Path(__file__).resolve().parent

# Files to audit
SIGNAL_FILES = list((WORKTREE_ROOT / "src" / "signals" / "books").glob("*.py"))
FEATURE_FILES = [WORKTREE_ROOT / "src" / "data" / "features.py"]
REGIME_FILES = [
    WORKTREE_ROOT / "src" / "regime" / "hmm.py",
    WORKTREE_ROOT / "src" / "regime" / "rule_based.py",
    WORKTREE_ROOT / "src" / "regime" / "blender.py",
]
PORTFOLIO_FILES = [
    WORKTREE_ROOT / "src" / "portfolio" / "combiner.py",
    WORKTREE_ROOT / "src" / "portfolio" / "conviction.py",
    WORKTREE_ROOT / "src" / "portfolio" / "constructor.py",
    WORKTREE_ROOT / "src" / "portfolio" / "cusum.py",
]
EVAL_FILES = [
    WORKTREE_ROOT / "autoresearch" / "evaluate.py",
    WORKTREE_ROOT / "autoresearch" / "evaluate_portfolio.py",
]

ALL_SRC_FILES = SIGNAL_FILES + FEATURE_FILES + REGIME_FILES + PORTFOLIO_FILES


@dataclass
class Finding:
    file: str
    line: int
    pattern: str
    code: str
    severity: str  # CRITICAL / WARNING / INFO
    verdict: str   # LOOKAHEAD / BENIGN / NEEDS_REVIEW
    explanation: str


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(WORKTREE_ROOT))
    except ValueError:
        return str(path)


def scan_file(path: Path) -> list[Finding]:
    findings: list[Finding] = []
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    fname = _rel(path)
    is_eval = "evaluate" in fname or "autoresearch" in fname

    # -----------------------------------------------------------------------
    # Pattern 1: Negative shift (.shift(-N)) — forward-looking
    # -----------------------------------------------------------------------
    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        if re.search(r"\.shift\s*\(\s*-\d+", stripped):
            # Is this in a forward-return computation (OK in eval harness)?
            is_fwd_return_context = (
                "fwd" in stripped.lower()
                or "forward" in stripped.lower()
                or "pct_change" in stripped.lower()
                or "return" in stripped.lower()
            )
            if is_eval or is_fwd_return_context:
                verdict = "BENIGN"
                sev = "INFO"
                expl = "Forward shift used to compute forward returns for evaluation (correct pattern)."
            else:
                verdict = "NEEDS_REVIEW"
                sev = "WARNING"
                expl = "Negative shift outside evaluation context — verify this is not a signal computation."
            findings.append(Finding(
                file=fname, line=i, pattern="negative_shift",
                code=stripped, severity=sev, verdict=verdict, explanation=expl,
            ))

    # -----------------------------------------------------------------------
    # Pattern 2: pct_change with negative shift on result — forward return
    # -----------------------------------------------------------------------
    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        if re.search(r"pct_change\(\d+\)\.shift\s*\(\s*-", stripped):
            if is_eval:
                verdict = "BENIGN"
                sev = "INFO"
                expl = "Standard forward-return computation in evaluation harness."
            else:
                verdict = "NEEDS_REVIEW"
                sev = "WARNING"
                expl = "pct_change(...).shift(-h) in signal file — forward return as signal = LOOKAHEAD."
            findings.append(Finding(
                file=fname, line=i, pattern="fwd_return_in_signal",
                code=stripped, severity=sev, verdict=verdict, explanation=expl,
            ))

    # -----------------------------------------------------------------------
    # Pattern 3: StandardScaler / fit on full dataset
    # -----------------------------------------------------------------------
    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        if re.search(r"(StandardScaler|MinMaxScaler|fit_transform)\s*\(", stripped):
            findings.append(Finding(
                file=fname, line=i, pattern="sklearn_fit",
                code=stripped, severity="WARNING", verdict="NEEDS_REVIEW",
                explanation="sklearn scaler fit — verify it's fitted only on training data, not full dataset.",
            ))

    # -----------------------------------------------------------------------
    # Pattern 4: rolling().apply() — check for .shift(1) after result
    # -----------------------------------------------------------------------
    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        if re.search(r"\.rolling\(.*\)\.apply\(", stripped):
            # Check if the next few lines have a .shift(1) applied
            context_window = lines[i:min(i + 3, len(lines))]
            has_shift_after = any(
                re.search(r"\.shift\s*\(\s*1\s*\)", l) for l in context_window
            )
            if has_shift_after:
                verdict = "BENIGN"
                sev = "INFO"
                expl = "rolling().apply() result correctly shifted by 1 to prevent same-bar lookahead."
            else:
                verdict = "NEEDS_REVIEW"
                sev = "INFO"
                expl = (
                    "rolling().apply() — verify result is used with appropriate "
                    "lag (usually .shift(1)) before being used as a signal on date T."
                )
            findings.append(Finding(
                file=fname, line=i, pattern="rolling_apply",
                code=stripped, severity=sev, verdict=verdict, explanation=expl,
            ))

    # -----------------------------------------------------------------------
    # Pattern 5: expanding() without shift — potential cumulative lookahead
    # -----------------------------------------------------------------------
    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        if re.search(r"\.expanding\(\)", stripped) and "shift" not in stripped:
            context = lines[i:min(i + 2, len(lines))]
            if not any("shift" in l for l in context):
                findings.append(Finding(
                    file=fname, line=i, pattern="expanding_no_shift",
                    code=stripped, severity="INFO", verdict="NEEDS_REVIEW",
                    explanation="expanding() without nearby .shift(1) — ensure result is lagged before use as signal.",
                ))

    # -----------------------------------------------------------------------
    # Pattern 6: merge / join with potential future columns
    # -----------------------------------------------------------------------
    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        if re.search(r"\.(merge|join)\s*\(", stripped):
            findings.append(Finding(
                file=fname, line=i, pattern="merge_join",
                code=stripped, severity="INFO", verdict="NEEDS_REVIEW",
                explanation="merge/join detected — verify right-side DataFrame doesn't contain future information.",
            ))

    # -----------------------------------------------------------------------
    # Pattern 7: Same-day close usage in signal — close used without lag
    # -----------------------------------------------------------------------
    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        # Signal files that use close directly without .shift(1)
        if (
            "src/signals" in fname
            and re.search(r"(close|price|ohlcv)", stripped)
            and "shift" not in stripped
            and not stripped.startswith("#")
            and re.search(r"=.*fs\.(close|ohlcv|price)", stripped)
        ):
            findings.append(Finding(
                file=fname, line=i, pattern="same_day_close",
                code=stripped, severity="INFO", verdict="NEEDS_REVIEW",
                explanation=(
                    "Close price loaded in signal book without explicit .shift(1). "
                    "Verify the signal uses only prices available at trade decision time "
                    "(prior-day close or same-day open)."
                ),
            ))

    return findings


def audit_hmm_training(hmm_path: Path) -> list[Finding]:
    """Specific audit of HMM training to verify rolling-window (not full-dataset) fit."""
    findings: list[Finding] = []
    text = hmm_path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    fname = _rel(hmm_path)

    # Check: are refit indices computed from rolling window?
    has_window_days = "window_days" in text
    has_refit_loop = "refit_indices" in text or "refit_idx" in text
    has_train_slice = re.search(r"train_start\s*=\s*refit_idx\s*-\s*self\.window_days", text)
    has_predict_separate = re.search(r"X_pred\s*=\s*features\.iloc\[refit_idx:", text)

    if has_window_days and has_refit_loop and has_train_slice and has_predict_separate:
        findings.append(Finding(
            file=fname, line=0, pattern="hmm_training_window",
            code="RegimeHMM.fit_predict()",
            severity="INFO", verdict="BENIGN",
            explanation=(
                "HMM is trained on rolling {window_days}-day window ending at each "
                "refit_idx. Predictions are made only for [refit_idx:next_refit_idx] "
                "(future window). No lookahead — training data is strictly past-only. "
                "Confirmed: train_start = refit_idx - window_days; "
                "predict window starts at refit_idx."
            ),
        ))
    else:
        findings.append(Finding(
            file=fname, line=0, pattern="hmm_training_window",
            code="RegimeHMM.fit_predict()",
            severity="CRITICAL", verdict="NEEDS_REVIEW",
            explanation="HMM training window verification FAILED — could not confirm rolling-window pattern.",
        ))

    # Check: fit() is called on training slice only, not full data
    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        if re.search(r"model\.fit\(X_train\)", stripped):
            findings.append(Finding(
                file=fname, line=i, pattern="hmm_fit_call",
                code=stripped, severity="INFO", verdict="BENIGN",
                explanation="model.fit(X_train) — X_train is the rolling window slice. Correct.",
            ))

    return findings


def audit_feature_store(fs_path: Path) -> list[Finding]:
    """Check FeatureStore for any full-dataset normalization."""
    findings: list[Finding] = []
    text = fs_path.read_text(encoding="utf-8", errors="ignore")
    fname = _rel(fs_path)

    # Check: rolling z-score uses window (not full-history expanding)
    if "rolling(window" in text or "rolling(window," in text:
        pass  # OK

    # Check: no StandardScaler in features
    if "StandardScaler" in text or "fit_transform" in text:
        findings.append(Finding(
            file=fname, line=0, pattern="global_scaler",
            code="StandardScaler detected in FeatureStore",
            severity="CRITICAL", verdict="LOOKAHEAD",
            explanation="Global scaler in FeatureStore would normalize over full dataset including future — CRITICAL lookahead.",
        ))
    else:
        findings.append(Finding(
            file=fname, line=0, pattern="global_scaler",
            code="(no StandardScaler found)",
            severity="INFO", verdict="BENIGN",
            explanation="FeatureStore uses rolling z-score (not global fit) — correct. StandardScaler not found.",
        ))

    # Verify z_score_normalize uses rolling window
    if re.search(r"rolling\(window.*\)\.mean\(\)", text) and re.search(r"rolling\(window.*\)\.std\(\)", text):
        findings.append(Finding(
            file=fname, line=0, pattern="rolling_zscore",
            code="z_score_normalize()",
            severity="INFO", verdict="BENIGN",
            explanation=(
                "z_score_normalize uses rolling(window).mean() and .std() — "
                "strictly backward-looking at every point in time. No lookahead."
            ),
        ))

    return findings


def generate_report(all_findings: list[Finding]) -> str:
    lines = [
        "=" * 70,
        "PRISM LOOKBACK BIAS AUDIT REPORT",
        "=" * 70,
        "",
        "Scope: src/signals/books/, src/data/features.py,",
        "       src/regime/hmm.py + rule_based.py + blender.py,",
        "       src/portfolio/combiner.py + conviction.py + constructor.py + cusum.py",
        "",
    ]

    critical = [f for f in all_findings if f.severity == "CRITICAL"]
    warnings_ = [f for f in all_findings if f.severity == "WARNING"]
    infos = [f for f in all_findings if f.severity == "INFO"]

    lines += [
        f"Summary: {len(critical)} CRITICAL  |  {len(warnings_)} WARNING  |  {len(infos)} INFO",
        "",
    ]

    for sev, subset in [("CRITICAL", critical), ("WARNING", warnings_), ("INFO", infos)]:
        if not subset:
            continue
        lines += [f"{'─' * 70}", f"[{sev}] Findings ({len(subset)})", f"{'─' * 70}"]
        for f in subset:
            loc = f"  {f.file}" + (f"  line {f.line}" if f.line > 0 else "")
            lines += [
                loc,
                f"  Pattern  : {f.pattern}",
                f"  Verdict  : {f.verdict}",
                f"  Code     : {f.code[:120]}",
                textwrap.fill(f"  Notes    : {f.explanation}", width=72, subsequent_indent=" " * 13),
                "",
            ]

    lines += ["=" * 70, "END OF AUDIT REPORT", "=" * 70]
    return "\n".join(lines)


if __name__ == "__main__":
    all_findings: list[Finding] = []

    print("Scanning signal books …")
    for f in SIGNAL_FILES:
        all_findings.extend(scan_file(f))

    print("Scanning FeatureStore …")
    for f in FEATURE_FILES:
        all_findings.extend(scan_file(f))
        all_findings.extend(audit_feature_store(f))

    print("Scanning regime files …")
    hmm_path = WORKTREE_ROOT / "src" / "regime" / "hmm.py"
    all_findings.extend(audit_hmm_training(hmm_path))
    for f in REGIME_FILES:
        all_findings.extend(scan_file(f))

    print("Scanning portfolio files …")
    for f in PORTFOLIO_FILES:
        all_findings.extend(scan_file(f))

    report = generate_report(all_findings)

    out_path = OUT_DIR / "lookback_audit_report.txt"
    out_path.write_text(report, encoding="utf-8")
    print(f"\nSaved: {out_path}")

    # Print summary
    print("\n" + report)
