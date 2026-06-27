"""Gaussian HMM regime classifier.

Fits a 3-state diagonal Gaussian HMM on five cross-sectional market features,
with a rolling-window monthly refit scheme that is lookahead-free: the model
at refit date T is only trained on data prior to T, then used to predict states
for the next ``refit_freq`` days.

Features (cross-sectional — all symbols, not BTC-only)
--------
1. ``apmem_innovation``  — unexpected vol: log(Parkinson_vol / EWM(Parkinson_vol, 21)),
                           averaged across all assets.  APMEM(1,1) EWM approximation.
                           Near-zero = vol in line with model; positive spike = vol surprise.
2. ``autocorr_lag5``     — 20-day rolling lag-5 autocorrelation of daily returns, averaged
                           across all assets.  Positive = persistent momentum; negative =
                           mean-reverting; near-zero = choppy/random.
3. ``xs_dispersion``     — cross-sectional std of daily log returns across all assets.
                           High = regime disagreement or stress; low = coordinated movement.
4. ``funding_level``     — cross-sectional mean of funding rates across all assets.
                           Positive = aggregate long bias (crowded); negative = short bias.
5. ``signed_breadth``    — fraction of assets with positive 14-day return, rescaled to [-1,+1].
                           +1 = all assets in uptrend; -1 = all in downtrend.

State sorting
-------------
After every refit, states are re-sorted by emission variance (ascending):
  State 0 = lowest variance  → Trending  (consistent, directional)
  State 1 = medium variance  → Choppy
  State 2 = highest variance → Stress    (chaotic, high dispersion)

This prevents the label-switching problem that makes multi-refit HMMs uninterpretable.

Warm-start
----------
Each refit initializes from the previous model's parameters (``init_params=""``).
The first refit uses random initialization across ``n_restarts`` random seeds.

Observation thinning
--------------------
EM fitting uses every ``thin_factor``-th observation (default 5) to reduce the
autocorrelation in the training data.  Prediction still uses the full daily sequence.
"""

from __future__ import annotations

import logging
import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.decomposition import PCA

from src.regime.templates import CHOPPY, STRESS, TRENDING

log = logging.getLogger(__name__)


@contextmanager
def _quiet_hmmlearn():
    """Silence hmmlearn's internal ConvergenceMonitor logging during fitting.

    hmmlearn logs "Model is not converging" via the ``hmmlearn`` logger on tiny
    *negative* EM log-likelihood deltas. With MAP priors the EM monotonicity
    guarantee is no longer exact, so these fire benignly on most of the ~20
    random restarts × ~90 monthly refits (≈1,800 fits → hundreds of messages).
    They are cosmetic: ``_fit_single`` selects the best-of-N model by score, so a
    single non-converged restart is discarded. This suppresses ONLY the
    ``hmmlearn`` logger; our own degeneracy diagnostics (occupancy sanity check,
    logged via ``src.regime.hmm``) remain visible. Numerically inert.
    """
    lg = logging.getLogger("hmmlearn")
    prev = lg.level
    lg.setLevel(logging.ERROR)
    try:
        yield
    finally:
        lg.setLevel(prev)


# ---------------------------------------------------------------------------
# Feature construction
# ---------------------------------------------------------------------------

_KNOWN_EXTRA_EMISSIONS = ("vol_of_vol", "order_flow_imbalance", "cross_asset_corr", "vix_stress")


def build_hmm_features(
    fs, symbols: list[str] | None = None, vol_feature: str = "parkinson",
    extra_features: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Build the 5-column feature DataFrame for HMM fitting.

    Parameters
    ----------
    fs:
        :class:`~src.data.features.FeatureStore` for the desired date range.
    symbols:
        Universe of asset tickers.  Defaults to ``fs._symbols`` (all assets
        registered with the FeatureStore).
    vol_feature:
        Vol source for the APMEM innovation feature: ``"parkinson"`` (default,
        bit-exact) or ``"realized"`` (5m realized vol from the ``realized_vol``
        table). Only the APMEM column changes; the other four are unaffected.
    extra_features:
        Optional extra emission columns to append, from
        ``("vol_of_vol", "order_flow_imbalance", "cross_asset_corr")``. Default ``()``
        = base 5 columns (bit-exact). Appended in that order, before the final dropna.
        ``cross_asset_corr`` is the cross-book systemic co-movement axis (mean
        off-diagonal of the 63d rolling return-correlation matrix). ``vix_stress`` is a
        macro fear-surprise (``log(VIX/EWM(VIX,21))``), VIX ffilled onto the crypto clock.

    Returns
    -------
    pd.DataFrame
        Columns: ``["apmem_innovation", "autocorr_lag5", "xs_dispersion",
        "funding_level", "signed_breadth"]``.
        Index: date strings.  Rows with any NaN dropped.
    """
    if vol_feature not in ("parkinson", "realized"):
        raise ValueError(
            f"vol_feature must be 'parkinson' or 'realized', got {vol_feature!r}"
        )
    for _ef in extra_features:
        if _ef not in _KNOWN_EXTRA_EMISSIONS:
            raise ValueError(
                f"extra_features entries must be in {_KNOWN_EXTRA_EMISSIONS}, got {_ef!r}"
            )
    if symbols is None:
        symbols = list(fs._symbols)

    # --- Feature 1: APMEM innovation (cross-asset mean) ---
    # log(Parkinson_vol / EWM(Parkinson_vol, span=21)) — symmetric around 0;
    # positive = vol surprise; negative = vol below expectation.
    apmem_cols: list[pd.Series] = []
    for sym in symbols:
        vol = (
            fs.realized_vol(sym, window=21)
            if vol_feature == "realized"
            else fs.parkinson_vol(sym, window=21)
        )
        if vol.empty:
            continue
        ewm_vol = vol.ewm(span=21, min_periods=10).mean()
        innovation = np.log((vol / ewm_vol).clip(lower=1e-6))
        apmem_cols.append(innovation.rename(sym))
    apmem_innovation = (
        pd.concat(apmem_cols, axis=1).mean(axis=1)
        if apmem_cols
        else pd.Series(dtype=float)
    )

    # --- Feature 2: Lag-5 autocorrelation (cross-asset mean) ---
    # 20-day rolling autocorrelation at lag 5.  Positive = momentum persists
    # over 5 days; negative = mean-reverting; near-zero = choppy.
    autocorr_cols: list[pd.Series] = []
    for sym in symbols:
        ret = fs.log_returns(sym, horizon=1)
        if ret.empty:
            continue
        ac5 = ret.rolling(20).apply(
            lambda x: (
                np.corrcoef(x[:-5], x[5:])[0, 1]
                if np.std(x) > 1e-10
                else np.nan
            ),
            raw=True,
        )
        autocorr_cols.append(ac5.rename(sym))
    autocorr_lag5 = (
        pd.concat(autocorr_cols, axis=1).mean(axis=1)
        if autocorr_cols
        else pd.Series(dtype=float)
    )

    # --- Feature 3: Cross-sectional dispersion of daily returns ---
    # High dispersion = regime disagreement (trending assets vs. laggards) or stress.
    # Low dispersion = coordinated movement (market-wide shock or dull chop).
    ret_panel = fs.log_returns_panel(horizon=1)
    xs_dispersion = ret_panel.std(axis=1)

    # --- Feature 4: Funding level (cross-asset mean) ---
    # Positive = crowded long / aggregate leverage; negative = short bias or de-risking.
    funding_cols: list[pd.Series] = []
    for sym in symbols:
        fr = fs.funding_rate(sym)
        if not fr.empty:
            funding_cols.append(fr.rename(sym))
    funding_level = (
        pd.concat(funding_cols, axis=1).mean(axis=1)
        if funding_cols
        else pd.Series(dtype=float)
    )

    # --- Feature 5: Signed breadth (14d) ---
    # Fraction of assets with positive 14d return, rescaled [-1, +1].
    # +1 = all assets trending up; -1 = all trending down; 0 = mixed.
    ret_14d_panel = fs.log_returns_panel(horizon=14)
    pos_fraction = (ret_14d_panel > 0).mean(axis=1)
    signed_breadth = 2.0 * pos_fraction - 1.0

    cols = {
        "apmem_innovation": apmem_innovation,
        "autocorr_lag5": autocorr_lag5,
        "xs_dispersion": xs_dispersion,
        "funding_level": funding_level,
        "signed_breadth": signed_breadth,
    }

    if "vol_of_vol" in extra_features:
        # Regime instability: cross-asset mean coefficient-of-variation of 21d RV.
        # Causal (trailing windows). Orthogonal to apmem (vol LEVEL innovation).
        vov_cols: list[pd.Series] = []
        for sym in symbols:
            rv = fs.realized_vol(sym, window=21)
            if rv.empty:
                continue
            roll = rv.rolling(21, min_periods=10)
            vov = (roll.std() / roll.mean().clip(lower=1e-6)).rename(sym)
            vov_cols.append(vov)
        cols["vol_of_vol"] = (
            pd.concat(vov_cols, axis=1).mean(axis=1) if vov_cols else pd.Series(dtype=float)
        )

    if "order_flow_imbalance" in extra_features:
        # Aggressive-flow regime: cross-asset mean ewm-smoothed signed taker imbalance.
        ofi_cols: list[pd.Series] = []
        for sym in symbols:
            of = fs.order_flow(sym)
            if of.empty or "taker_buy_ratio" not in of.columns:
                continue
            imb = (of["taker_buy_ratio"] - 0.5).ewm(span=3, min_periods=2).mean().rename(sym)
            ofi_cols.append(imb)
        cols["order_flow_imbalance"] = (
            pd.concat(ofi_cols, axis=1).mean(axis=1) if ofi_cols else pd.Series(dtype=float)
        )

    if "cross_asset_corr" in extra_features:
        # Cross-book systemic co-movement (contagion regime): mean off-diagonal of the
        # 63d rolling pairwise correlation matrix of daily log returns. High = assets
        # move together (stress / de-risking); low = idiosyncratic / healthy. This is
        # the one axis none of the existing emissions capture (correlation STRUCTURE).
        # Price-only -> full history; market-wide scalar (no XS-mean). Causal: trailing
        # window through t, NaN-aware so pre-2021 it averages over the assets that exist.
        rets = fs.log_returns_panel(horizon=1)
        w = 63
        rc = rets.rolling(w, min_periods=w // 2).corr()

        def _mean_offdiag(block: pd.DataFrame) -> float:
            a = block.to_numpy()
            m = a.shape[0]
            off = a[~np.eye(m, dtype=bool)]
            off = off[np.isfinite(off)]
            return float(off.mean()) if off.size else np.nan

        cols["cross_asset_corr"] = rc.groupby(level=0).apply(_mean_offdiag)

    if "vix_stress" in extra_features:
        # Macro stress framing (TradFi fear surprise): log(VIX / EWM(VIX, 21)) — same
        # innovation form as the crypto apmem vol-surprise but from an ORTHOGONAL source
        # (equity-vol / risk-off). VIX is weekday-only; reindex onto the 24/7 crypto
        # clock and forward-fill (causal: weekend/holiday = last known close, never a
        # future value; limit=5 bridges weekends/holidays without staling indefinitely).
        vix = fs.vix()
        crypto_idx = fs.log_returns_panel(horizon=1).index
        if vix.empty:
            cols["vix_stress"] = pd.Series(dtype=float)
        else:
            vix_innov = np.log(
                (vix / vix.ewm(span=21, min_periods=10).mean()).clip(lower=1e-6)
            )
            cols["vix_stress"] = vix_innov.reindex(crypto_idx).ffill(limit=5)

    return pd.DataFrame(cols).dropna()


# ---------------------------------------------------------------------------
# HMM classifier
# ---------------------------------------------------------------------------

class RegimeHMM:
    """Rolling-window Gaussian HMM regime classifier.

    Parameters
    ----------
    n_states:
        Number of hidden states (default 3: Trending, Choppy, Stress).
    n_restarts:
        Number of random-init restarts on the first fit. The best log-likelihood
        model wins. Default 20.
    window_days:
        Training window length in calendar days. Default 504 (~2 years).
    refit_freq:
        How often (in calendar days) to refit the model. Default 21 (~monthly).
    covars_prior:
        Inverse-Gamma scale parameter for the emission covariance prior. Floors
        variance above zero, preventing singular covariances. Default 2.0 (MAP on).
    covars_weight:
        Strength (pseudo-count) of the covariance prior. Default 6.0 (MAP on).
    means_prior:
        Prior mean for emission means. Appropriate for standardized features. Default 0.0.
    means_weight:
        Strength of the means prior. Kept weak (1e-3) so the data dominates. Default 1e-3.
    sticky_kappa:
        Extra Dirichlet pseudo-counts added to self-transition entries, encouraging
        state persistence. Default 10.0.
    """

    def __init__(
        self,
        n_states: int = 3,
        n_restarts: int = 20,
        n_restarts_subsequent: int | None = None,
        window_days: int = 504,
        refit_freq: int = 21,
        thin_factor: int = 5,
        n_iter: int = 1000,
        # --- MAP priors (robustness): defaults turn MAP on. ---
        covars_prior: float = 2.0,    # Inverse-Gamma scale; floors emission variance > 0
        covars_weight: float = 6.0,   # prior strength on covariance
        means_prior: float = 0.0,     # standardized features -> 0 mean prior
        means_weight: float = 1e-3,   # weak prior on means (don't over-shrink)
        sticky_kappa: float = 10.0,   # extra Dirichlet pseudo-counts on self-transitions
        pca_components: int | None = None,  # if set, per-fold PCA reduces emissions to k PCs
    ) -> None:
        self.n_states = n_states
        self.n_restarts = n_restarts
        self.n_restarts_subsequent = n_restarts_subsequent if n_restarts_subsequent is not None else n_restarts
        self.window_days = window_days
        self.refit_freq = refit_freq
        self.thin_factor = thin_factor
        self.n_iter = n_iter
        self.covars_prior = covars_prior
        self.covars_weight = covars_weight
        self.means_prior = means_prior
        self.means_weight = means_weight
        self.sticky_kappa = sticky_kappa
        self.pca_components = pca_components
        self._last_params: dict | None = None

    # ------------------------------------------------------------------
    def _sticky_transmat_prior(self) -> np.ndarray:
        """Dirichlet prior for the transition matrix with sticky self-transitions.

        hmmlearn's M-step uses (transmat_prior - 1) as pseudo-counts. A uniform
        prior of 1.0 adds nothing; boosting the diagonal by ``sticky_kappa`` adds
        self-transition pseudo-counts so regimes persist and the rare state is not
        starved by rapid switching.
        """
        prior = np.ones((self.n_states, self.n_states), dtype=float)
        prior += self.sticky_kappa * np.eye(self.n_states)
        return prior

    # ------------------------------------------------------------------
    def fit_predict(
        self, features: pd.DataFrame
    ) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
        """Fit the HMM rolling-monthly and return state predictions.

        Parameters
        ----------
        features:
            DataFrame from :func:`build_hmm_features` (or any DataFrame with
            numeric columns indexed by date string).  Rows are assumed to be
            daily and in chronological order.

        Returns
        -------
        states : pd.Series
            Hard state (0/1/2) per date.  NaN during burn-in.
        posteriors : pd.DataFrame
            Soft posterior probabilities, columns [0, 1, 2].  NaN during burn-in.
        transition_probs : pd.DataFrame
            Transition probabilities from each refit, columns
            ``["t2c", "t2s", "c2t", "c2s"]`` (Trending→Choppy, Trending→Stress,
            Choppy→Trending, Choppy→Stress).  Step function (constant between
            refits).  NaN during burn-in.
        """
        dates = features.index
        n = len(dates)

        states_out = pd.Series(pd.NA, index=dates, dtype="Int64")
        post_out = pd.DataFrame(
            np.nan, index=dates, columns=[0, 1, 2], dtype=float
        )
        # Transition probability tracking
        trans_cols = ["t2c", "t2s", "c2t", "c2s"]
        trans_out = pd.DataFrame(np.nan, index=dates, columns=trans_cols)

        if n < self.window_days:
            log.warning(
                "RegimeHMM: only %d rows available, need %d for first window — "
                "returning all NaN states",
                n, self.window_days,
            )
            return states_out, post_out, trans_out

        # Refit dates: indices at which the training window ends
        refit_indices = list(range(self.window_days, n, self.refit_freq))
        if not refit_indices:
            return states_out, post_out, trans_out

        self._last_params = None  # reset across fit_predict calls

        feature_names = list(features.columns)
        accepted_model = None  # last model that passed sanity checks

        for k, refit_idx in enumerate(refit_indices):
            train_start = refit_idx - self.window_days
            # Standardize using full training window statistics (no lookahead).
            X_train_full = self._standardize(features.iloc[train_start:refit_idx].values)
            # Optional per-fold PCA: fit on the standardized TRAIN window ONLY (causal),
            # reducing the emissions to k orthogonal PCs — a better match for the
            # diagonal-covariance HMM than correlated hand-built features. The fitted
            # loadings transform the prediction block below. In PC space the named-feature
            # labeling no longer applies, so fall back to variance-sort (feature_names=None).
            pca = None
            fit_feature_names = feature_names
            if self.pca_components is not None:
                pca = PCA(n_components=self.pca_components, random_state=0)
                X_train_full = pca.fit_transform(X_train_full)
                fit_feature_names = None
            # Thin to every thin_factor-th observation for EM fitting.
            # Reduces autocorrelation in the observation sequence; EM convergence
            # assumes approximately i.i.d. observations within each state.
            X_train = X_train_full[:: self.thin_factor]

            new_model = self._fit_single(X_train, feature_names=fit_feature_names)
            if new_model is None:
                model = accepted_model  # fall back to last valid model
            elif accepted_model is not None and not self._post_refit_sanity_checks(
                new_model, feature_names, X_train
            ):
                # Sanity check failed and we have a fallback — retain previous model.
                # On the very first refit (no accepted_model yet), accept unconditionally
                # since there is no alternative.
                log.warning(
                    "RegimeHMM: refit %d failed sanity checks — retaining previous model",
                    k,
                )
                model = accepted_model
            else:
                model = new_model
                accepted_model = new_model

            if model is None:
                continue

            # Extract transition probabilities.
            # State indices: TRENDING=0, CHOPPY=1, STRESS=2 after _label_states_by_means.
            next_refit_idx = refit_indices[k + 1] if k + 1 < len(refit_indices) else n
            try:
                A = model.transmat_  # (3, 3) transition matrix
                trans_out.iloc[refit_idx:next_refit_idx] = [
                    A[0, 1],  # t2c: Trending → Choppy
                    A[0, 2],  # t2s: Trending → Stress
                    A[1, 0],  # c2t: Choppy → Trending
                    A[1, 2],  # c2s: Choppy → Stress
                ]
            except Exception:
                pass

            # Prediction window: [refit_idx : next_refit_idx)
            X_pred = features.iloc[refit_idx:next_refit_idx].values
            if len(X_pred) == 0:
                continue

            X_pred_std = self._standardize_with(
                X_pred,
                features.iloc[train_start:refit_idx].values,
            )
            if pca is not None:
                X_pred_std = pca.transform(X_pred_std)

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    raw_states = model.predict(X_pred_std)
                    raw_post = model.predict_proba(X_pred_std)
            except Exception as exc:
                log.warning("RegimeHMM: predict failed at refit %d: %s", k, exc)
                continue

            states_out.iloc[refit_idx:next_refit_idx] = raw_states
            post_out.iloc[refit_idx:next_refit_idx] = raw_post

        return states_out, post_out, trans_out

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _kmeans_init_means(X: np.ndarray, n_states: int, seed: int) -> np.ndarray:
        """K-means++ initialization to generate well-spread emission means.

        Returns an (n_states, n_features) array of initial means chosen by the
        k-means++ seeding algorithm.  This distributes starting means away from
        each other, preventing EM from collapsing all states to the data centroid
        in the first iteration — the primary cause of 1-sample degenerate states.

        K-means++ guarantee: expected initialization cost ≤ O(log k) × OPT,
        so the starting means are much better spread than uniformly random.

        Reference: Arthur & Vassilvitskii (2007), "k-means++: The Advantages of
        Careful Seeding", SODA '07.
        """
        rng = np.random.default_rng(seed)
        n = len(X)
        # Pick first center uniformly at random.
        centers = [X[rng.integers(n)]]
        for _ in range(n_states - 1):
            # Squared distance from each point to nearest existing center.
            dists = np.array([min(np.sum((x - c) ** 2) for c in centers) for x in X])
            probs = dists / (dists.sum() + 1e-12)
            idx = rng.choice(n, p=probs)
            centers.append(X[idx])
        return np.array(centers)

    def _fit_single(
        self,
        X: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> GaussianHMM | None:
        """Fit with n_restarts random seeds + k-means++ inits + optional warm-start; pick best.

        Parameters
        ----------
        X:
            Standardized training data, shape ``(n_obs, n_features)``.
        feature_names:
            Column names in order.  When provided, states are labeled using
            economic mean-based scoring (:meth:`_label_states_by_means`).
            When ``None``, falls back to emission-variance ordering.
        """
        best_score = -np.inf
        best_model: GaussianHMM | None = None

        # Use fewer restarts when we have warm-start params from a prior refit.
        _n_restarts = (
            self.n_restarts_subsequent if self._last_params is not None
            else self.n_restarts
        )

        # Random restarts + k-means++ seeded restarts (alternating every other seed).
        # K-means++ initialization distributes initial means across the data manifold,
        # preventing the 1-sample degenerate local optima that random init falls into
        # when one state "steals" a single outlier point and collapses there.
        for seed in range(_n_restarts):
            # Alternate: even seeds use hmmlearn's built-in random init;
            # odd seeds inject k-means++ means to provide well-spread starting points.
            use_kmeans = (seed % 2 == 1)
            if use_kmeans:
                model = GaussianHMM(
                    n_components=self.n_states,
                    covariance_type="diag",
                    n_iter=self.n_iter,
                    init_params="stc",   # skip means ("m") — we inject them below
                    random_state=seed,
                    tol=1e-4,
                    covars_prior=self.covars_prior,
                    covars_weight=self.covars_weight,
                    means_prior=self.means_prior,
                    means_weight=self.means_weight,
                    transmat_prior=self._sticky_transmat_prior(),
                )
                try:
                    model.means_ = self._kmeans_init_means(X, self.n_states, seed)
                except Exception:
                    use_kmeans = False  # fall through to plain random init below
            if not use_kmeans:
                model = GaussianHMM(
                    n_components=self.n_states,
                    covariance_type="diag",
                    n_iter=self.n_iter,
                    random_state=seed,
                    tol=1e-4,
                    covars_prior=self.covars_prior,
                    covars_weight=self.covars_weight,
                    means_prior=self.means_prior,
                    means_weight=self.means_weight,
                    transmat_prior=self._sticky_transmat_prior(),
                )
            try:
                with warnings.catch_warnings(), _quiet_hmmlearn():
                    warnings.simplefilter("ignore")
                    model.fit(X)
                    score = model.score(X)
                if np.isfinite(score) and score > best_score:
                    best_score = score
                    best_model = model
            except Exception:
                continue

        # Warm-start from previous parameters
        if self._last_params is not None:
            try:
                model_w = GaussianHMM(
                    n_components=self.n_states,
                    covariance_type="diag",
                    n_iter=self.n_iter,
                    init_params="",
                    tol=1e-4,
                    covars_prior=self.covars_prior,
                    covars_weight=self.covars_weight,
                    means_prior=self.means_prior,
                    means_weight=self.means_weight,
                    transmat_prior=self._sticky_transmat_prior(),
                )
                p = self._last_params
                model_w.startprob_ = p["startprob_"]
                model_w.transmat_ = p["transmat_"]
                model_w.means_ = p["means_"]
                model_w.covars_ = p["covars_"]
                with warnings.catch_warnings(), _quiet_hmmlearn():
                    warnings.simplefilter("ignore")
                    model_w.fit(X)
                    score_w = model_w.score(X)
                if np.isfinite(score_w) and score_w > best_score:
                    best_score = score_w
                    best_model = model_w
            except Exception:
                pass

        if best_model is None:
            return None

        # Label states using economic mean-based scoring when feature names are
        # available.  Fall back to emission-variance ordering otherwise.
        if feature_names is not None:
            best_model = self._label_states_by_means(best_model, feature_names)
        else:
            best_model = self._sort_states_by_variance(best_model)

        # Save parameters in canonical order for next warm-start.
        # hmmlearn 0.3+ stores covars_ as (n_states, n_features, n_features)
        # internally but the setter validates (n_states, n_features) for "diag".
        # Save in diagonal form so the next warm-start assignment succeeds.
        diag_covars = np.array(
            [np.diag(best_model.covars_[i]) for i in range(best_model.n_components)]
        )
        self._last_params = {
            "startprob_": best_model.startprob_.copy(),
            "transmat_": best_model.transmat_.copy(),
            "means_": best_model.means_.copy(),
            "covars_": diag_covars,  # (n_states, n_features) diagonal form
        }
        return best_model

    def _label_states_by_means(
        self, model: GaussianHMM, feature_names: list[str]
    ) -> GaussianHMM:
        """Reorder HMM states so labels match their economic interpretation.

        Uses a **hierarchical two-step** assignment that guarantees the sanity
        check orderings are satisfied by construction:

        Step 1 — STRESS: the state with the highest mean ``apmem_innovation``.
            In stress periods, realized vol spikes well above the model's expectation
            → log(vol / EWM_vol) >> 0.  This is the single most reliable indicator
            of a volatility-shock regime.  No other feature is used here; combining
            breadth or dispersion into the stress score allows them to override the
            APMEM signal when they shouldn't (e.g., a capitulation state with negative
            breadth but moderate vol is not the same as a vol-shock state).

        Step 2 — TRENDING vs CHOPPY: of the two remaining states, the one with
            the higher mean ``autocorr_lag5`` is labeled TRENDING (momentum persists
            at the weekly lag), the other is labeled CHOPPY (no lag-5 persistence).

        Fallbacks if a feature is missing:
            STRESS  → highest total emission variance (original heuristic)
            TRENDING → highest mean ``signed_breadth`` (directional breadth)
            CHOPPY  → residual

        After reordering: state 0 = TRENDING, state 1 = CHOPPY, state 2 = STRESS,
        matching the constants in :mod:`src.regime.templates`.

        **Why hierarchical beats composite scoring:**
        A composite stress score (apmem − breadth + |funding| − dispersion) fails
        when breadth or dispersion terms overpower the APMEM term.  For example,
        a capitulation state (negative breadth, low dispersion) can outscore a
        genuine vol-shock state on the composite even when the vol-shock state has
        higher APMEM.  The hierarchical approach uses each feature only for the
        decision it most clearly informs.
        """
        fi = {name: i for i, name in enumerate(feature_names)}
        means = model.means_  # (n_states, n_features) in current order
        all_states = list(range(model.n_components))

        # Step 1: STRESS = state with highest apmem_innovation mean
        if "apmem_innovation" in fi:
            idx = fi["apmem_innovation"]
            stress_state = int(np.argmax(means[:, idx]))
        else:
            diag_vars = np.array(
                [np.diag(model.covars_[s]) for s in all_states]
            )
            stress_state = int(np.argmax(diag_vars.mean(axis=1)))

        remaining = [s for s in all_states if s != stress_state]

        # Step 2: TRENDING = of remaining, highest autocorr_lag5 mean
        if "autocorr_lag5" in fi:
            idx = fi["autocorr_lag5"]
            trending_state = max(remaining, key=lambda s: means[s, idx])
        elif "signed_breadth" in fi:
            idx = fi["signed_breadth"]
            trending_state = max(remaining, key=lambda s: means[s, idx])
        else:
            trending_state = remaining[0]

        choppy_state = next(s for s in remaining if s != trending_state)

        # Canonical order: TRENDING=0, CHOPPY=1, STRESS=2
        order = [trending_state, choppy_state, stress_state]

        diag_covars = np.array(
            [np.diag(model.covars_[i]) for i in range(model.n_components)]
        )
        model.startprob_ = model.startprob_[order]
        model.transmat_  = model.transmat_[np.ix_(order, order)]
        model.means_     = model.means_[order]
        model.covars_    = diag_covars[order]
        return model

    @staticmethod
    def _sort_states_by_variance(model: GaussianHMM) -> GaussianHMM:
        """Reorder states so state 0 = lowest emission variance.

        Retained as fallback when feature_names are not passed to _fit_single.
        With the 5-feature cross-sectional design, prefer _label_states_by_means.

        hmmlearn 0.3+ stores covars_ as (n_states, n_features, n_features)
        regardless of covariance_type; extract the diagonal for variance.
        """
        diag_vars = np.array(
            [np.diag(model.covars_[i]) for i in range(model.n_components)]
        )
        mean_var = diag_vars.mean(axis=1)
        order = np.argsort(mean_var)
        model.startprob_ = model.startprob_[order]
        model.transmat_  = model.transmat_[np.ix_(order, order)]
        model.means_     = model.means_[order]
        model.covars_    = diag_vars[order]
        return model

    def _post_refit_sanity_checks(
        self,
        model: GaussianHMM,
        feature_names: list[str],
        X_thin: np.ndarray,
    ) -> bool:
        """Return True if the refit passes the occupancy sanity check; False to reject.

        The APMEM and autocorr ordering checks are satisfied by construction after
        :meth:`_label_states_by_means` (hierarchical assignment guarantees them).
        The only meaningful runtime check is state occupancy.

        Check: each state must account for ≥ 5% of the thinned training sequence.
        Guards against degenerate solutions where EM collapses to one dominant state
        — typically a sign of a local optimum with a near-singular covariance.

        Parameters
        ----------
        model:
            Fitted and labeled model (canonical order: 0=Trending, 1=Choppy, 2=Stress).
        feature_names:
            Column names (unused; retained for API consistency).
        X_thin:
            Thinned standardized training data used to fit the model.
        """
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                predicted = model.predict(X_thin)
            counts = np.bincount(predicted, minlength=model.n_components)
            occupancy = counts / max(len(predicted), 1)
            if occupancy.min() < 0.05:
                log.warning(
                    "RegimeHMM sanity FAIL: min state occupancy %.1f%% < 5%% — "
                    "degenerate solution, retaining previous model",
                    occupancy.min() * 100,
                )
                return False
        except Exception:
            pass  # don't block on predict errors within sanity check
        return True

    @staticmethod
    def _standardize(X: np.ndarray, clip_sigma: float = 5.0) -> np.ndarray:
        """Zero-mean, unit-variance standardization with outlier clipping.

        After z-scoring, values are clipped to ±``clip_sigma`` standard deviations.
        This prevents a single extreme observation (e.g. a one-day liquidation cascade
        driving ``xs_dispersion`` to 18σ) from dominating one HMM state and causing
        the EM to collapse that state to 1 sample.  Clipping at ±5σ retains the
        ordinal information (the event was a large outlier) while preventing the
        Gaussian log-likelihood from being overwhelmed by the squared deviation.

        Parameters
        ----------
        X:
            Raw 2-D feature array, shape (n_obs, n_features).
        clip_sigma:
            Symmetric clip bound in standardized units.  Default 5.0.
        """
        mu = X.mean(axis=0)
        sig = X.std(axis=0) + 1e-8
        return np.clip((X - mu) / sig, -clip_sigma, clip_sigma)

    @staticmethod
    def _standardize_with(
        X_new: np.ndarray, X_ref: np.ndarray, clip_sigma: float = 5.0
    ) -> np.ndarray:
        """Standardize X_new using statistics from X_ref (no data leakage).

        Clips to ±``clip_sigma`` to match :meth:`_standardize`.
        """
        mu = X_ref.mean(axis=0)
        sig = X_ref.std(axis=0) + 1e-8
        return np.clip((X_new - mu) / sig, -clip_sigma, clip_sigma)


def regime_scorecard(
    states: pd.Series,
    n_states: int = 3,
    crisis_windows: list[tuple[str, str]] | None = None,
    stress_state: int = 2,
) -> dict:
    """Robustness diagnostics for a fitted regime sequence.

    Returns a dict with:
      flip_count       — number of state changes between consecutive non-NaN days
      flip_rate        — flip_count / (#transitions)
      min_occupancy    — smallest fraction of days held by any state
      occupancy        — per-state occupancy fractions
      crisis_alignment — {"start:end": bool} whether STRESS appears in each window
    """
    s = states.dropna().astype(int)
    arr = s.to_numpy()
    flip_count = int(np.sum(arr[1:] != arr[:-1])) if len(arr) > 1 else 0
    flip_rate = flip_count / max(len(arr) - 1, 1)
    counts = np.bincount(arr, minlength=n_states)
    occupancy = counts / max(len(arr), 1)
    crisis = {}
    for start, end in (crisis_windows or []):
        window = s.loc[(s.index >= start) & (s.index <= end)]
        crisis[f"{start}:{end}"] = bool((window == stress_state).any())
    return {
        "flip_count": flip_count,
        "flip_rate": flip_rate,
        "min_occupancy": float(occupancy.min()),
        "occupancy": occupancy.tolist(),
        "crisis_alignment": crisis,
    }
