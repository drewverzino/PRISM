"""Allocated-panels provider: the book's design matrix for the nested-WF panel_source seam."""
from __future__ import annotations

import pandas as pd

from src.signals.ml.partition import Partition


def allocated_panels(
    library: dict[str, pd.DataFrame],
    partition: Partition,
    book_name: str,
) -> dict[str, pd.DataFrame]:
    """{name: panel} for the features partition allocates to *book_name*.

    Raises ValueError if the book has no allocated features (a dead book must fail loudly,
    not silently feed an empty design matrix to the ML pipeline).
    """
    feats = partition.allocation.get(book_name, [])
    if not feats:
        raise ValueError(f"no features allocated to book {book_name!r}")
    return {f: library[f] for f in feats if f in library}
