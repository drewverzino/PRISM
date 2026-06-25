import numpy as np
import pandas as pd
import pytest
from src.regime.hmm import RegimeHMM


def test_regimehmm_stores_prior_params():
    m = RegimeHMM(
        covars_prior=0.5, covars_weight=2.0,
        means_prior=0.0, means_weight=1e-3,
        sticky_kappa=10.0,
    )
    assert m.covars_prior == 0.5
    assert m.covars_weight == 2.0
    assert m.means_prior == 0.0
    assert m.means_weight == 1e-3
    assert m.sticky_kappa == 10.0


def test_regimehmm_prior_defaults_are_robust():
    # Defaults must be MAP-on (non-trivial regularization), not MLE.
    m = RegimeHMM()
    assert m.covars_prior > 0.0
    assert m.covars_weight >= 1.0
    assert m.sticky_kappa > 0.0
