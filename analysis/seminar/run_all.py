"""Orchestrate the full seminar statistical-analysis battery.

Builds the cached pipeline state once, then runs all nine analysis scripts (each
writes its JSON to out/). Pipeline-re-running scripts (pnl_decomposition,
cost_in_sharpe) are the slow ones; the rest load the cache and finish in seconds.

Run: uv run python analysis/seminar/run_all.py
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from analysis.seminar._common import load_state  # noqa: E402

# Order: cache-loading (fast) first, pipeline-re-running (slow) last.
SCRIPTS = [
    "risk_model",
    "factor_orthogonalization",
    "diversification",
    "trading_analytics",
    "conditional_performance",
    "tail_risk",
    "return_distribution",
    "pnl_decomposition",   # re-runs pipeline (ablation)
    "cost_in_sharpe",      # re-runs pipeline (frictionless + cost sweep)
]

NOISE = "not converging|RuntimeWarning|raw_w|sanity FAIL|retaining|ConstantInput|spearmanr"


def main() -> None:
    print("Building cached pipeline state…", flush=True)
    load_state()  # idempotent; builds out/_pipeline_state.pkl if missing
    results: dict[str, str] = {}
    for name in SCRIPTS:
        t0 = time.time()
        print(f"\n=== {name} ===", flush=True)
        proc = subprocess.run(
            [sys.executable, str(HERE / f"{name}.py")],
            capture_output=True, text=True,
        )
        # Echo the script's own table (filtering pipeline log noise).
        import re
        for line in proc.stdout.splitlines():
            if not re.search(NOISE, line):
                print(line)
        status = "ok" if proc.returncode == 0 else f"FAILED(rc={proc.returncode})"
        if proc.returncode != 0:
            print(proc.stderr[-1500:])
        results[name] = status
        print(f"[{name}: {status}, {time.time() - t0:.0f}s]", flush=True)

    print("\n================ SUMMARY ================")
    for name, status in results.items():
        print(f"  {name:26s} {status}")
    print(f"\nJSON outputs in {HERE / 'out'}")


if __name__ == "__main__":
    main()
