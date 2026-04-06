"""Regime blender: merges rule-based hard states with HMM soft posteriors.

Blending logic (per date)
-------------------------
1. Get the HMM primary state = argmax(posteriors).
2. If HMM primary state **agrees** with the rule-based state:
   - Blend: ``alpha × rule_one_hot + (1-alpha) × HMM_posteriors`` (default alpha=0.5).
   - Blended weight for book B:
       ``w_B = alpha × BOOK_WEIGHTS[rule_state][B] + (1-alpha) × Σ_r posterior[r] × BOOK_WEIGHTS[r][B]``
   - Blended exposure:
       ``exposure = alpha × EXPOSURE_SCALAR[rule_state] + (1-alpha) × Σ_r posterior[r] × EXPOSURE_SCALAR[r]``
3. If they **disagree** and HMM posteriors are available:
   - Confidence-discounted blend using ``beta`` (default 0.3):
   - ``w_B = (1-beta) × BOOK_WEIGHTS[rule_state][B] + beta × Σ_r posterior[r] × BOOK_WEIGHTS[r][B]``
   - ``exposure = (1-beta) × EXPOSURE_SCALAR[rule_state] + beta × Σ_r posterior[r] × EXPOSURE_SCALAR[r]``
   - Nystrup et al. (2016): linear interpolation with any reasonable weight
     is near-optimal for disagreement blending.
4. If HMM is NaN (burn-in period):
   - Fall back to the rule-based state as a one-hot weight vector.
   - ``w_B = BOOK_WEIGHTS[rule_state][B]``
   - ``exposure = EXPOSURE_SCALAR[rule_state]``

Output
------
A DataFrame indexed by date with columns
``["tfl", "tfs", "ctl", "cts", "exposure_scalar"]``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.regime.templates import BOOK_WEIGHTS, BOOKS, EXPOSURE_SCALAR, TRENDING


class RegimeBlender:
    """Blend rule-based and HMM regime signals into portfolio allocation weights.

    Parameters
    ----------
    alpha:
        Mixing weight for rule-based vs HMM when they agree.
        ``alpha=0.5`` means equal blend of rule-based one-hot and HMM posteriors.
        Default 0.5 (v2 spec §6.3).
    beta:
        Mixing weight for HMM posteriors when HMM and rule-based disagree.
        ``beta=0.3`` means 30% HMM influence even on disagreement, discounted
        from the full ``(1-alpha)`` influence used when they agree.
        Nystrup et al. (2016): linear interpolation with any reasonable weight
        is near-optimal. Default 0.3.
    """

    def __init__(self, alpha: float = 0.5, beta: float = 0.3) -> None:
        self.alpha = alpha
        self.beta = beta

    def blend(
        self,
        rule_states: pd.Series,
        hmm_posteriors: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compute per-date blended book weights and exposure scalars.

        Parameters
        ----------
        rule_states:
            Integer state series (0=TRENDING, 1=CHOPPY, 2=STRESS), output of
            :class:`~src.regime.rule_based.RuleBasedClassifier`.
        hmm_posteriors:
            Soft posterior probabilities from :class:`~src.regime.hmm.RegimeHMM`,
            columns ``[0, 1, 2]``, same index as ``rule_states``.
            NaN rows (burn-in) trigger fall-back to rule-based.

        Returns
        -------
        pd.DataFrame
            Columns: ``["tfl", "tfs", "ctl", "cts", "exposure_scalar"]``.
            Values are non-negative; book weight columns sum to ~1.0 per row.
        """
        # Pre-compute lookup arrays for vectorised operations
        # weight_matrix[regime, book_idx] = template weight
        n_regimes = len(BOOK_WEIGHTS)
        weight_matrix = np.array(
            [[BOOK_WEIGHTS[r][b] for b in BOOKS] for r in range(n_regimes)]
        )  # shape (3, 4)
        scalar_vec = np.array([EXPOSURE_SCALAR[r] for r in range(n_regimes)])  # (3,)

        records: list[dict] = []

        for date in rule_states.index:
            rule_state = rule_states.loc[date]

            # Determine if HMM data is available and primary state agrees
            if date in hmm_posteriors.index:
                post_row = hmm_posteriors.loc[date]
            else:
                post_row = pd.Series([np.nan] * 3, index=[0, 1, 2])

            hmm_available = not post_row.isna().any()

            if hmm_available:
                hmm_primary = int(post_row.values.argmax())
                agree = (hmm_primary == int(rule_state))
            else:
                agree = False

            # Rule-based one-hot vector
            r = int(rule_state) if not pd.isna(rule_state) else TRENDING
            rule_weights = weight_matrix[r]       # (4,)
            rule_exposure = scalar_vec[r]

            if hmm_available and agree:
                # Blend: alpha × rule-based + (1-alpha) × HMM posteriors
                post = post_row.values.astype(float)  # (3,)
                hmm_weights = post @ weight_matrix     # (4,)
                hmm_exposure = float(post @ scalar_vec)
                book_weights = self.alpha * rule_weights + (1 - self.alpha) * hmm_weights
                exposure = self.alpha * rule_exposure + (1 - self.alpha) * hmm_exposure
            elif hmm_available and not agree:
                # Confidence-discounted blend: HMM disagrees, reduce its
                # influence by beta.  Nystrup et al. (2016): linear
                # interpolation with any reasonable weight is near-optimal.
                post = post_row.values.astype(float)
                hmm_weights = post @ weight_matrix
                hmm_exposure = float(post @ scalar_vec)
                book_weights = (1 - self.beta) * rule_weights + self.beta * hmm_weights
                exposure = (1 - self.beta) * rule_exposure + self.beta * hmm_exposure
            else:
                # HMM unavailable (burn-in) — pure rule-based
                book_weights = rule_weights
                exposure = rule_exposure

            row = {b: float(book_weights[i]) for i, b in enumerate(BOOKS)}
            row["exposure_scalar"] = exposure
            records.append(row)

        return pd.DataFrame(records, index=rule_states.index)
