import numpy as np  # noqa: F401  (kept for parity / future assertions)

from src.signals.books.tf import TFBook, TF_PRIOR_WEIGHTS


class TestTFComputePanelsSanity:
    # TFBook.compute_panels already existed (tf.py); these confirm it works and that
    # compute() still produces a shaped forecast. TF applies multiplicative scalers
    # between weighted_composite and tanh, so compute() is NOT a plain re-derivation
    # of compute_panels — hence a shape sanity check rather than a bit-exact golden.
    def test_compute_panels_returns_all_prior_weight_keys(self, fs):
        panels = TFBook().compute_panels(fs)
        for name in TF_PRIOR_WEIGHTS:
            assert name in panels

    def test_compute_runs_and_is_shaped(self, fs):
        out = TFBook().compute(fs)
        assert out.shape[1] == len(fs._symbols)
