"""Cross-tier book score cache for autoresearch evaluations.

Saves book scores (TF/CT/FC DataFrames) after Tier 1 computation so that
Tier 2 (evaluate_robustness) can skip the ~5-10s book recomputation.

Cache key: hash of (symbols, is_start, is_end, git HEAD sha).
Cache location: data/autoresearch_book_cache.pkl (ignored by git).
"""

from __future__ import annotations

import hashlib
import logging
import pickle
import subprocess
from pathlib import Path
from typing import Optional

import pandas as pd

log = logging.getLogger(__name__)

_CACHE_PATH = Path("data/autoresearch_book_cache.pkl")


def _cache_key(symbols: list[str], is_start: str, is_end: str) -> str:
    """Deterministic key incorporating code version (git HEAD)."""
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()[:12]
    except Exception:
        head = "unknown"
    raw = f"{sorted(symbols)}|{is_start}|{is_end}|{head}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def save_book_scores(
    book_outputs: dict[str, pd.DataFrame],
    symbols: list[str],
    is_start: str,
    is_end: str,
) -> None:
    """Persist book scores for cross-tier reuse."""
    key = _cache_key(symbols, is_start, is_end)
    try:
        _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(_CACHE_PATH, "wb") as f:
            pickle.dump({"key": key, "book_outputs": book_outputs}, f)
        log.debug("Book score cache saved (key=%s)", key)
    except Exception as e:
        log.warning("Failed to save book score cache: %s", e)


def load_book_scores(
    symbols: list[str],
    is_start: str,
    is_end: str,
) -> Optional[dict[str, pd.DataFrame]]:
    """Load cached book scores if the cache key matches."""
    if not _CACHE_PATH.exists():
        return None
    key = _cache_key(symbols, is_start, is_end)
    try:
        with open(_CACHE_PATH, "rb") as f:
            data = pickle.load(f)
        if data.get("key") == key:
            log.info("Book score cache HIT (key=%s)", key)
            return data["book_outputs"]
        log.debug("Book score cache MISS (stale key)")
        return None
    except Exception as e:
        log.warning("Failed to load book score cache: %s", e)
        return None
