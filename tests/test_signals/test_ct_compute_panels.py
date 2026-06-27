import numpy as np
import pandas as pd

from src.signals.books.ct import CTBook, CT_PRIOR_WEIGHTS


class TestCTComputePanels:
    def test_compute_panels_returns_all_prior_weight_keys(self, fs):
        panels = CTBook().compute_panels(fs)
        assert isinstance(panels, dict)
        for name in CT_PRIOR_WEIGHTS:
            assert name in panels, f"missing panel {name}"
            assert isinstance(panels[name], pd.DataFrame)

    def test_panels_share_index_and_columns(self, fs):
        panels = CTBook().compute_panels(fs)
        ref = next(iter(panels.values()))
        for name, p in panels.items():
            assert list(p.columns) == list(ref.columns), name
            assert p.index.equals(ref.index), name

    def test_compute_is_bit_exact_after_refactor(self, fs):
        from src.signals.signal_processing import weighted_composite
        book = CTBook()
        out = book.compute(fs)
        panels = book.compute_panels(fs)
        expected = np.tanh(weighted_composite(panels, CT_PRIOR_WEIGHTS) / 2).clip(-1.0, 1.0)
        # This proves compute() and compute_panels() stay in sync (the extraction
        # seam). Byte-for-byte equivalence vs the pre-refactor compute() is covered
        # by the existing CT golden regression tests in test_ct_book.py, which
        # remained green after this refactor.
        pd.testing.assert_frame_equal(out, expected)
