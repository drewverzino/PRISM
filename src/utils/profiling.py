"""Pipeline profiling utilities for tracking phase-level execution times.

Usage
-----
    from src.utils.profiling import PipelineTimer

    timer = PipelineTimer()
    with timer.phase("book_compute"):
        # ... expensive work ...
    with timer.phase("regime"):
        # ...
    timer.report()              # logs a summary
    timer.to_jsonl(path)        # appends a line to a JSONL file
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path

log = logging.getLogger(__name__)


class PipelineTimer:
    """Lightweight phase timer for pipeline profiling."""

    def __init__(self, label: str = "pipeline") -> None:
        self.label = label
        self._phases: list[tuple[str, float]] = []
        self._start = time.perf_counter()

    @contextmanager
    def phase(self, name: str):
        """Context manager that records wall-clock time for a named phase."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - t0
            self._phases.append((name, elapsed))

    @property
    def total_seconds(self) -> float:
        return time.perf_counter() - self._start

    def summary(self) -> dict:
        """Return a dict summarizing all phase timings."""
        phases = {name: round(t, 4) for name, t in self._phases}
        return {
            "label": self.label,
            "total_s": round(self.total_seconds, 4),
            "phases": phases,
        }

    def report(self) -> None:
        """Log a human-readable timing report."""
        total = self.total_seconds
        lines = [f"[{self.label}] total={total:.2f}s"]
        for name, t in self._phases:
            pct = (t / total * 100) if total > 0 else 0
            lines.append(f"  {name}: {t:.3f}s ({pct:.1f}%)")
        log.info("\n".join(lines))

    def to_jsonl(self, path: str | Path) -> None:
        """Append a JSON line to the given file."""
        import datetime
        record = self.summary()
        record["timestamp"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")
