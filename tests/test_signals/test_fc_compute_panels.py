import numpy as np
import pandas as pd

from src.signals.books.fc import FCBook, FC_PRIOR_WEIGHTS
from src.signals.signal_processing import weighted_composite


class TestFCComputePanels:
    def test_compute_panels_returns_all_prior_weight_keys(self, fs):
        panels = FCBook().compute_panels(fs)
        assert isinstance(panels, dict)
        for name in FC_PRIOR_WEIGHTS:
            assert name in panels, f"missing panel {name}"
            assert isinstance(panels[name], pd.DataFrame)

    def test_compute_is_bit_exact_after_refactor(self, fs):
        # FC has no multiplicative scalers, so compute() == the CT-style derivation
        # of compute_panels (proves the extraction left compute() output unchanged).
        book = FCBook()
        out = book.compute(fs)
        panels = book.compute_panels(fs)
        expected = np.tanh(weighted_composite(panels, FC_PRIOR_WEIGHTS) / 2).clip(-1.0, 1.0)
        pd.testing.assert_frame_equal(out, expected)
