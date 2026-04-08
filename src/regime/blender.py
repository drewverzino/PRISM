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
   - Confidence-discounted blend using ``beta`` (default 0.0):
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

from src.regime.templates import BOOK_WEIGHTS, BOOKS, EXPOSURE_SCALAR, TRENDING, V4_BOOKS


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
        ``beta=0.0`` means pure rule-based fallback on disagreement (proven
        behavior).  Kept as a parameter for future experimentation.
        Nystrup et al. (2016): linear interpolation with any reasonable weight
        is near-optimal. Default 0.0.
    transition_pctile:
        Rolling percentile lookback (in days) for transition probability
        early warning. When P(Trending→Choppy) exceeds its trailing
        ``transition_pctile``-th percentile, the Trending exposure scalar
        is reduced by ``transition_discount``. Default 252 (1 year).
    transition_discount:
        Multiplicative discount on Trending exposure when transition
        probability is elevated. Default 0.85.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.0,
        transition_pctile: int = 252,
        transition_discount: float = 0.85,
    ) -> None:
        self.alpha = alpha
        self.beta = beta
        self.transition_pctile = transition_pctile
        self.transition_discount = transition_discount

    def blend(
        self,
        rule_states: pd.Series,
        hmm_posteriors: pd.DataFrame,
        transition_probs: pd.DataFrame | None = None,
        bocpd_probs: pd.Series | None = None,
        bocpd_threshold: float = 0.8,
        bocpd_hold_days: int = 5,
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
        transition_probs:
            Optional DataFrame of HMM transition probabilities with columns
            ``["t2c", "t2s", "c2t", "c2s"]``.  When provided, the blender
            applies an early-warning discount: if P(Trending→Choppy) exceeds
            its trailing 75th percentile (rolling 252-day window), the
            Trending exposure scalar is multiplied by ``transition_discount``
            (default 0.85).  This pre-emptively derisks before regime switches.
            Default None (no transition-based adjustment).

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

        result = pd.DataFrame(records, index=rule_states.index)

        # Transition probability early warning: when P(Trending→Choppy) is
        # elevated relative to its rolling history, reduce Trending exposure.
        # This provides pre-emptive derisking before regime switches.
        if transition_probs is not None and "t2c" in transition_probs.columns:
            t2c = transition_probs["t2c"].reindex(rule_states.index)
            t2c_pctile = t2c.rolling(
                self.transition_pctile, min_periods=63,
            ).quantile(0.75)
            # Apply discount when current t2c exceeds its trailing 75th pctile
            # AND the current regime is Trending (only discount Trending exposure)
            elevated = (t2c > t2c_pctile) & t2c.notna() & t2c_pctile.notna()
            is_trending = rule_states == TRENDING
            discount_mask = elevated & is_trending
            result.loc[discount_mask, "exposure_scalar"] *= self.transition_discount

        # BOCPD supplementary alarm: when P(changepoint) exceeds threshold,
        # force Stress-level book weights and exposure for bocpd_hold_days.
        # Adams & MacKay (2007).  This provides fast reaction to structural
        # breaks — much faster than the HMM's 21-day refit + 2-day persistence.
        if bocpd_probs is not None:
            from src.regime.templates import STRESS as _STRESS
            stress_weights = np.array(
                [BOOK_WEIGHTS[_STRESS][b] for b in BOOKS]
            )
            stress_exposure = EXPOSURE_SCALAR[_STRESS]

            cp_above = bocpd_probs.reindex(rule_states.index) > bocpd_threshold
            # Expand: hold Stress override for bocpd_hold_days after each trigger
            override_mask = cp_above.rolling(
                bocpd_hold_days, min_periods=1,
            ).max().fillna(0).astype(bool)

            for i, b in enumerate(BOOKS):
                result.loc[override_mask, b] = float(stress_weights[i])
            result.loc[override_mask, "exposure_scalar"] = stress_exposure

        return result

    def blend_v4(
        self,
        rule_states: pd.Series,
        hmm_posteriors: pd.DataFrame,
        transition_probs: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Compute blended regime posterior for the v4 3-book architecture.

        Returns the blended probability vector over [Trending, Choppy, Stress]
        per date, plus the exposure scalar. The posterior is passed to
        ``compute_regime_scalar()`` in templates.py to derive phi = M @ posterior.

        Unlike ``blend()``, this does NOT apply BOCPD override — that is handled
        by ``apply_bocpd_override()`` in ``combiner.py`` using the BOCPD pi_t series.

        Returns
        -------
        pd.DataFrame
            Columns: ``["p_trending", "p_choppy", "p_stress", "exposure_scalar"]``.
            posterior columns sum to 1.0 per row.
        """
        scalar_vec = np.array([EXPOSURE_SCALAR[r] for r in range(3)])  # (3,)

        records: list[dict] = []
        for date in rule_states.index:
            rule_state = rule_states.loc[date]
            r = int(rule_state) if not pd.isna(rule_state) else TRENDING

            # Rule-based one-hot posterior
            rule_post = np.zeros(3)
            rule_post[r] = 1.0
            rule_exposure = scalar_vec[r]

            # HMM posterior
            if date in hmm_posteriors.index:
                post_row = hmm_posteriors.loc[date]
            else:
                post_row = pd.Series([np.nan] * 3, index=[0, 1, 2])

            hmm_available = not post_row.isna().any()

            if hmm_available:
                hmm_primary = int(post_row.values.argmax())
                agree = (hmm_primary == r)
                post = post_row.values.astype(float)
                hmm_exposure = float(post @ scalar_vec)

                if agree:
                    blended_post = self.alpha * rule_post + (1 - self.alpha) * post
                    exposure = self.alpha * rule_exposure + (1 - self.alpha) * hmm_exposure
                else:
                    blended_post = (1 - self.beta) * rule_post + self.beta * post
                    exposure = (1 - self.beta) * rule_exposure + self.beta * hmm_exposure
            else:
                blended_post = rule_post
                exposure = rule_exposure

            # Renormalize posterior to handle floating-point drift
            blended_post = blended_post / (blended_post.sum() + 1e-12)

            records.append({
                "p_trending": float(blended_post[0]),
                "p_choppy":   float(blended_post[1]),
                "p_stress":   float(blended_post[2]),
                "exposure_scalar": float(exposure),
            })

        result = pd.DataFrame(records, index=rule_states.index)

        # Transition probability early warning (same as v3 blend)
        if transition_probs is not None and "t2c" in transition_probs.columns:
            t2c = transition_probs["t2c"].reindex(rule_states.index)
            t2c_pctile = t2c.rolling(
                self.transition_pctile, min_periods=63,
            ).quantile(0.75)
            elevated = (t2c > t2c_pctile) & t2c.notna() & t2c_pctile.notna()
            is_trending = rule_states == TRENDING
            discount_mask = elevated & is_trending
            result.loc[discount_mask, "exposure_scalar"] *= self.transition_discount

        return result
