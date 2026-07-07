"""Book: FC (Funding Carry) — PRISM v4.

Answers: which direction does carry favor for this asset right now?

10 features (8 TS + 2 XS), all prior weight = 1.0 (symmetric carry — no
long/short directional bias in priors).
Feature-screen IC horizon: 7 trading days (fixed from theory; see
BOOK_IC_HORIZONS in autoresearch/evaluate.py). This numerically matches the
pipeline's uniform 7d cross-book ROUTING IC horizon
(src/portfolio/pipeline_v4.py, ic_horizon=7), but they are separate layers —
the match is coincidence, not coupling.

Prior weights for IC weighting (Step 7 — ic_weighting.py; spec-only, the
module currently has no callers — see its banner. compute() applies static
FC_PRIOR_WEIGHTS via weighted_composite):
    All features receive prior weight 1.0.
    Equal-weight baseline w̄ = 1/10 = 0.10.
    James-Stein shrinkage λ = 0.30 (within-book).
    Floor δ = 0.05 (no feature can be zeroed below half w̄).

Orthogonality check (completed 2026-04-07):
    funding_carry × funding_magnitude IC correlation: r = -0.951 > threshold 0.70.
    funding_magnitude removed (lower IC: -0.045 vs funding_carry +0.058).
    All remaining pairs: |r| < 0.70. See analysis/v4_ic_diagnostics/fc_orthogonality.txt.
    FC book now has 9 features. Equal-weight baseline w̄ = 1/9 ≈ 0.111.
    Floor δ = 0.05 retained (conservative, below w̄/2 at 9 features).

S15-3 dead-weight ablation (2026-04-07):
    funding_carry: prior_weight 1.0→0.0. IC=-0.036 at 7d. Structurally identical to CT
    funding_extreme (-ts_standardize(funding_14d_avg)) — source of CT|FC cross-book
    correlation (0.236, above 0.15 flag). Ablation removes drag AND cross-book redundancy.
    oi_carry_pressure: prior_weight 1.0→0.0. IC=-0.042 at 7d. OI×sign interaction
    anti-predictive at 7d horizon (OI level doesn't predict 7d funding direction).
    cme_basis: prior_weight 1.0→0.0. IC=-0.053 at 7d. BTC-only with weekday data gaps.
    Active features: funding_persistence (+0.049), relative_funding (XS), funding_momentum
    (XS), funding_stability (+0.014), vrp (+0.070), options_term_structure.

Sign conventions (all features: positive z-score = long carry signal):
    funding_carry:       z = -ts_standardize(14d_avg)       — negative avg → long earns carry
    funding_persistence: z = ts_standardize(persist_frac)   — stable sign → durable carry
    funding_magnitude:   z = ts_standardize(|14d_avg|)       — larger premium → stronger signal
    oi_carry_pressure:   z = -ts_standardize(oi_z × sign)   — high OI + pos funding = short carry
    relative_funding:    xs_standardize(-funding_14d_panel)  — most-negative-funding asset = best long
    funding_momentum:    xs_standardize(Δfunding_4wk_panel)  — rising funding = building short carry
    cme_basis:           z = -ts_standardize(basis)          — contango = institutional short carry
    funding_stability:   z = ts_standardize(1/rolling_std)  — stable carry = reliable signal
    vrp:                 z = ts_standardize(DVOL - RealVol)  — high VRP = options-enriched carry
    options_term_structure: z = -ts_standardize(near - far) — normal term structure = durable carry
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.data.features import FeatureStore
from src.signals.base import BaseBook, validate_forecast
from src.signals.signal_processing import ts_standardize, xs_standardize, weighted_composite

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prior weights — all 1.0 (symmetric carry, no directional bias).
# Consumed as static weights by weighted_composite (Step-7 IC refit is not wired).
# ---------------------------------------------------------------------------

FC_PRIOR_WEIGHTS: dict[str, float] = {
    "funding_carry":          0.0,  # ABLATED: IC=-0.036 at 7d; identical to CT funding_extreme (cross-book redundancy + drag)
    "funding_persistence":    1.0,
    "oi_carry_pressure":      0.0,  # ABLATED: IC=-0.042 at 7d; OI×sign interaction anti-predictive at 7d horizon
    "relative_funding":       1.0,
    "funding_momentum":       1.0,
    "cme_basis":              0.0,  # ABLATED: IC=-0.053 at 7d; BTC-only weekday data with negative IC
    "funding_stability":      1.0,
    "vrp":                    1.0,
    "options_term_structure": 1.0,
    "msm_carry_regime":       0.0,  # MODEL-BASED STUB: 2-state HMM on funding rate.
                                     # Monthly-refit 504d window, 5 restarts.
                                     # Signal = P(stable carry) × sign(stable state mean).
                                     # Activate by setting weight=1.0.
}

# Assets with MVRV / DVOL data (Deribit options available)
_OPTIONS_SYMBOLS: frozenset[str] = frozenset({"BTC", "ETH"})


# ---------------------------------------------------------------------------
# Book class
# ---------------------------------------------------------------------------

class FCBook(BaseBook):
    """Funding Carry signal book — PRISM v4."""

    name: str = "fc"

    def compute_panels(self, fs: FeatureStore) -> dict[str, pd.DataFrame]:
        """Build the per-feature signal panels without combining them.

        Returns
        -------
        dict[str, pd.DataFrame]
            Keys are the names in ``FC_PRIOR_WEIGHTS``; each value is a
            ``(dates × symbols)`` DataFrame of standardized (pre-tanh) signal values.
            This is the exact dict ``compute()`` collapses via ``weighted_composite``,
            exposed so the per-book ML pipeline can learn the aggregation.
        """
        symbols = fs._symbols

        # ── Build funding panel (needed for XS features) ──────────────────
        funding_panel = pd.DataFrame(
            {sym: fs.funding_rate(sym) for sym in symbols}
        )
        funding_14d_panel = funding_panel.rolling(14, min_periods=7).mean()

        # XS feature 5: relative_funding — most-negative-funding asset = strongest long carry
        # Negate so that most-negative → highest rank → positive XS z-score
        relative_funding_panel = xs_standardize(-funding_14d_panel)

        # XS feature 6: funding_momentum — rising funding = building short carry opportunity
        # S18-15: EWM-smooth 14d panel (span=3) before taking 28d diff to reduce noise
        # in the momentum signal while preserving directionality.
        funding_14d_smooth = funding_14d_panel.ewm(span=3, min_periods=2).mean()
        funding_mom_raw = funding_14d_smooth.diff(28)  # 4 weeks = 28 days
        # S18-70: EWM smooth the diff result (span=3) before XS standardization
        funding_mom_raw = funding_mom_raw.ewm(span=3, min_periods=2).mean()
        funding_momentum_panel = xs_standardize(funding_mom_raw)

        # ── CME basis (BTC only, weekday data — load once) ────────────────
        cme_basis_raw = fs.cme_basis()  # empty if no data

        # ── Per-symbol TS features ─────────────────────────────────────────
        feature_frames: dict[str, pd.DataFrame] = {name: {} for name in FC_PRIOR_WEIGHTS}

        for sym in symbols:
            funding = fs.funding_rate(sym)
            oi = fs.open_interest(sym)

            # Common intermediate: 14d trailing average funding
            funding_14d = funding.rolling(14, min_periods=7).mean()

            # ── Feature 1: funding_carry ──────────────────────────────────
            # Negative avg funding → positive signal (long earns carry)
            feature_frames["funding_carry"][sym] = -ts_standardize(funding_14d)

            # ── Feature 2: funding_persistence ───────────────────────────
            # Fraction of past 21 days where daily funding sign == 14d avg sign
            # Higher persistence = carry is more durable = amplify signal
            same_sign = (np.sign(funding) == np.sign(funding_14d)).astype(float)
            # NaN propagation: if either is NaN, same_sign is 0 (neutral)
            same_sign[funding.isna() | funding_14d.isna()] = np.nan
            persist_frac = same_sign.rolling(21, min_periods=11).mean()
            # S18-42: EWM smooth the persistence fraction (span=3) before standardization
            # Reduces noise in daily sign-match fraction (binary signal at each date)
            persist_frac = persist_frac.ewm(span=3, min_periods=2).mean()
            feature_frames["funding_persistence"][sym] = ts_standardize(persist_frac)

            # ── Feature 3: oi_carry_pressure ─────────────────────────────
            # High OI + positive funding = crowded longs = strong short carry
            # High OI + negative funding = crowded shorts = strong long carry
            oi_z = ts_standardize(oi)                              # TS z-score of OI level
            oi_cp_raw = oi_z * np.sign(funding_14d)               # signed interaction term
            feature_frames["oi_carry_pressure"][sym] = -ts_standardize(oi_cp_raw)

            # ── Feature 7: cme_basis ─────────────────────────────────────
            # BTC only: positive CME basis (contango) = institutional short carry
            # Sign-inverted: contango → sell carry signal → negative for longs
            if sym == "BTC" and not cme_basis_raw.empty:
                # CME data is weekday-only; forward-fill gaps for daily alignment
                basis_aligned = cme_basis_raw.reindex(funding.index, method="ffill")
                feature_frames["cme_basis"][sym] = -ts_standardize(basis_aligned)
            else:
                feature_frames["cme_basis"][sym] = pd.Series(
                    np.nan, index=funding.index
                )

            # ── Feature 8: funding_stability ─────────────────────────────
            # Inverse of 28d rolling std of funding rate
            # Low volatility in funding = carry is stable = more reliable signal
            # S18-64/65/66 ALL REVERTED: FC stability EWM consistently causes PBO regression
            # regardless of smoothing span (spans 3/5/7 all push PBO to 0.375)
            funding_std = funding.rolling(28, min_periods=14).std().clip(lower=1e-8)
            stability_raw = 1.0 / funding_std
            feature_frames["funding_stability"][sym] = ts_standardize(stability_raw)

            # ── Feature (STUB): msm_carry_regime ─────────────────────────
            # 2-state HMM on funding rate. P(stable carry) × sign(stable mean).
            # Monthly-refit 504d window. Activate by setting weight=1.0.
            # Guard: skip MSM fitting when weight=0.0 to avoid O(n_assets × n_refits)
            # HMM fitting overhead in evaluate.py tests (each fit ~0.1s; 5 assets × 10
            # refits × 6 starts = 300 fits ≈ 30 seconds per book.compute() call).
            if FC_PRIOR_WEIGHTS.get("msm_carry_regime", 0.0) > 0.0:
                msm_raw = _compute_msm_carry_regime(funding)
                feature_frames["msm_carry_regime"][sym] = ts_standardize(
                    msm_raw.reindex(funding.index)
                )
            else:
                feature_frames["msm_carry_regime"][sym] = pd.Series(
                    np.nan, index=funding.index
                )

            # ── Feature 9: VRP (options — BTC/ETH only) ──────────────────
            # VRP = DVOL_30d (implied vol in %) - Parkinson_30d (realized vol in %)
            # High VRP = options overpriced = vol selling environment = carry supported
            if sym in _OPTIONS_SYMBOLS:
                dvol = fs.dvol(sym)           # annualized IV in percent (e.g. 80 = 80%)
                park = fs.parkinson_vol(sym, window=30)   # decimal fraction (e.g. 0.80)
                if not dvol.empty and not park.empty:
                    park_pct = park * 100     # convert to percent for unit consistency
                    vrp_raw = dvol.reindex(funding.index) - park_pct.reindex(funding.index)
                    # S18-13: frac_diff VRP (d=0.4) for stationarity; VRP is persistent like MVRV
                    from src.data.features import frac_diff
                    vrp_fd = frac_diff(vrp_raw.dropna(), d=0.4).reindex(funding.index)
                    # S18-46: clip frac_diff output at ±5 to remove extreme outlier VRP values
                    # post-frac_diff which can have extreme jumps during vol regime changes
                    vrp_fd = vrp_fd.clip(-5.0, 5.0)
                    feature_frames["vrp"][sym] = ts_standardize(vrp_fd)  # stationary → default span=252
                else:
                    feature_frames["vrp"][sym] = pd.Series(np.nan, index=funding.index)
            else:
                feature_frames["vrp"][sym] = pd.Series(np.nan, index=funding.index)

            # ── Feature 10: options_term_structure (BTC/ETH only) ─────────
            # Near ATM IV (7–14 DTE) minus far ATM IV (60–90 DTE)
            # Normal term structure (near < far) = calm market = carry durable → positive signal
            if sym in _OPTIONS_SYMBOLS:
                ts_series = _options_term_structure(fs, sym, funding.index)
                feature_frames["options_term_structure"][sym] = ts_series
            else:
                feature_frames["options_term_structure"][sym] = pd.Series(
                    np.nan, index=funding.index
                )

        # ── Assign XS features ────────────────────────────────────────────
        for sym in symbols:
            feature_frames["relative_funding"][sym] = relative_funding_panel[sym]
            feature_frames["funding_momentum"][sym] = funding_momentum_panel[sym]

        # ── Convert to DataFrames ─────────────────────────────────────────
        panels: dict[str, pd.DataFrame] = {}
        for fname, sym_dict in feature_frames.items():
            panels[fname] = pd.DataFrame(sym_dict)
        return panels

    def compute(self, fs: FeatureStore) -> pd.DataFrame:
        """Compute FC book scores for all symbols in *fs*.

        Returns
        -------
        pd.DataFrame
            Shape ``(dates × symbols)``, values in ``(-1, +1)``.
            NaN for dates before burn-in (~252 days) or where all features are NaN.
        """
        panels = self.compute_panels(fs)
        # ── Weighted composite with NaN-aware renormalization ─────────────
        composite = weighted_composite(panels, FC_PRIOR_WEIGHTS)
        # Squash to (-1, +1) using tanh — consistent with v3 book convention
        result = np.tanh(composite / 2)
        result = result.clip(-1.0, 1.0)
        validate_forecast(result, book_name="fc")
        return result


# ---------------------------------------------------------------------------
# Feature 10: Options term structure (BTC/ETH only — requires options_chain table)
# ---------------------------------------------------------------------------

def _options_term_structure(
    fs: FeatureStore,
    symbol: str,
    date_index: pd.Index,
    near_dte: tuple[int, int] = (7, 14),
    far_dte: tuple[int, int] = (60, 90),
    min_oi_usd: float = 10e6,
) -> pd.Series:
    """Near-term ATM IV minus far-term ATM IV, TS-standardized and sign-inverted.

    Normal term structure (near_iv < far_iv) → negative raw → sign-inverted z-score
    → positive signal → carry is durable (calm market).

    Returns NaN Series if options_chain table is empty or has insufficient data.
    Data is expected to be backfilled via deribit_options.fetch_historical_options().
    """
    try:
        df = fs._store.query(
            "options_chain", start=fs._start, end=fs._end
        )
    except Exception:
        return pd.Series(np.nan, index=date_index)

    if df.empty:
        return pd.Series(np.nan, index=date_index)

    currency = symbol.lower()
    required_cols = {"currency", "dte", "delta", "mid_iv", "open_interest", "option_type"}
    if not required_cols.issubset(df.columns):
        return pd.Series(np.nan, index=date_index)

    df_sym = df[df["currency"] == currency].copy()
    if df_sym.empty:
        return pd.Series(np.nan, index=date_index)

    df_sym["date"] = pd.to_datetime(df_sym["date"])
    df_sym["delta"] = pd.to_numeric(df_sym["delta"], errors="coerce").abs()
    df_sym["mid_iv"] = pd.to_numeric(df_sym["mid_iv"], errors="coerce")
    df_sym["open_interest"] = pd.to_numeric(df_sym["open_interest"], errors="coerce")
    df_sym["dte"] = pd.to_numeric(df_sym["dte"], errors="coerce")

    results = {}
    for date, group in df_sym.groupby("date"):
        total_oi = group["open_interest"].sum()
        if total_oi < min_oi_usd:
            continue

        # Near bucket: 7-14 DTE, ATM = |delta| closest to 0.50
        near = group[(group["dte"] >= near_dte[0]) & (group["dte"] <= near_dte[1])]
        near_oi = near["open_interest"].sum()

        # Far bucket: 60-90 DTE
        far = group[(group["dte"] >= far_dte[0]) & (group["dte"] <= far_dte[1])]
        far_oi = far["open_interest"].sum()

        if near_oi < min_oi_usd or far_oi < min_oi_usd:
            continue

        near_atm = _bucket_atm_iv(near)
        far_atm = _bucket_atm_iv(far)

        if np.isnan(near_atm) or np.isnan(far_atm):
            continue

        results[date] = near_atm - far_atm

    if not results:
        return pd.Series(np.nan, index=date_index)

    raw = pd.Series(results).reindex(date_index)
    return -ts_standardize(raw)   # sign-inversion: normal term structure → positive signal


def _bucket_atm_iv(bucket: pd.DataFrame) -> float:
    """Median IV of the options in *bucket* closest to ATM (|delta| ≈ 0.50)."""
    if bucket.empty:
        return np.nan
    bucket = bucket.dropna(subset=["delta", "mid_iv"])
    if bucket.empty:
        return np.nan
    # Find the ATM option (|delta| closest to 0.50)
    bucket = bucket.copy()
    bucket["atm_dist"] = (bucket["delta"] - 0.50).abs()
    atm_options = bucket.nsmallest(3, "atm_dist")
    return float(atm_options["mid_iv"].median())


# ---------------------------------------------------------------------------
# MSM carry regime signal (MODEL-BASED STUB — weight=0.0)
# ---------------------------------------------------------------------------

def _compute_msm_carry_regime(
    funding_rate: pd.Series,
    train_window: int = 504,
    refit_freq: int = 21,
    n_restarts: int = 5,
) -> pd.Series:
    """Monthly-refit 2-state HMM on funding rates — carry regime probability.

    Rolling loop (mirrors RegimeHMM.fit_predict):
      - Fit 2-state GaussianHMM on funding_rate[t-train_window:t]
      - Identify stable state: state with lower emission variance
      - Predict filtered posteriors on [t:t+refit_freq]
      - Warm-start from previous model parameters

    Signal = P(stable_state) × sign(stable_state_mean)
      +1.0 = stable positive carry regime (harvest short carry)
      -1.0 = stable negative carry regime (harvest long carry)
       0.0 = chaotic/oscillating regime (no reliable carry signal)

    This is fundamentally different from funding_stability (which measures
    backward-looking rolling variance) because it estimates the PROBABILITY
    of being in a persistent-carry regime using the full transition dynamics.

    Returns
    -------
    pd.Series
        Values in [-1, +1].  NaN during burn-in (first train_window bars).
    """
    import warnings
    from hmmlearn.hmm import GaussianHMM

    n = len(funding_rate)
    signal = pd.Series(np.nan, index=funding_rate.index, dtype=float)

    if n < train_window:
        return signal

    refit_indices = list(range(train_window, n, refit_freq))
    prev_params: dict | None = None  # {startprob_, transmat_, means_, covars_}

    for k, refit_idx in enumerate(refit_indices):
        train_start = refit_idx - train_window
        X_raw = funding_rate.iloc[train_start:refit_idx].values.astype(float)

        valid_mask = ~np.isnan(X_raw)
        if valid_mask.sum() < 60:
            continue

        X_fit = X_raw[valid_mask]

        # Standardise for numerical stability
        X_mu = float(X_fit.mean())
        X_std = float(X_fit.std()) + 1e-8
        X_std_arr = ((X_fit - X_mu) / X_std).reshape(-1, 1)

        # Fit with random restarts; optionally warm-start
        best_model: GaussianHMM | None = None
        best_score = -np.inf

        for seed in range(n_restarts):
            try:
                model = GaussianHMM(
                    n_components=2,
                    covariance_type="full",
                    n_iter=100,
                    random_state=seed,
                    tol=1e-3,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(X_std_arr)
                    score = model.score(X_std_arr)
                if np.isfinite(score) and score > best_score:
                    best_score = score
                    best_model = model
            except Exception:
                continue

        # Warm-start attempt
        if prev_params is not None:
            try:
                model_w = GaussianHMM(
                    n_components=2,
                    covariance_type="full",
                    n_iter=100,
                    init_params="",
                    tol=1e-3,
                )
                model_w.startprob_ = prev_params["startprob_"]
                model_w.transmat_ = prev_params["transmat_"]
                model_w.means_ = prev_params["means_"]
                model_w.covars_ = prev_params["covars_"]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model_w.fit(X_std_arr)
                    score_w = model_w.score(X_std_arr)
                if np.isfinite(score_w) and score_w > best_score:
                    best_score = score_w
                    best_model = model_w
            except Exception:
                pass

        if best_model is None:
            continue

        # Identify stable state: lower emission variance
        vars_ = np.array([float(best_model.covars_[i][0, 0]) for i in range(2)])
        stable_state = int(np.argmin(vars_))

        # Stable state mean in original (un-standardised) units for sign
        stable_mean_std = float(best_model.means_[stable_state][0])
        stable_mean_orig = stable_mean_std * X_std + X_mu

        # Save warm-start params
        prev_params = {
            "startprob_": best_model.startprob_.copy(),
            "transmat_": best_model.transmat_.copy(),
            "means_": best_model.means_.copy(),
            "covars_": best_model.covars_.copy(),
        }

        # Predict posteriors on forward window
        next_refit_idx = refit_indices[k + 1] if k + 1 < len(refit_indices) else n
        X_pred_raw = funding_rate.iloc[refit_idx:next_refit_idx].values.astype(float)
        X_pred_std = ((X_pred_raw - X_mu) / X_std).reshape(-1, 1)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                posteriors = best_model.predict_proba(X_pred_std)
        except Exception:
            continue

        p_stable = posteriors[:, stable_state]
        direction = float(np.sign(stable_mean_orig)) if abs(stable_mean_orig) > 1e-7 else 1.0

        signal.iloc[refit_idx:next_refit_idx] = p_stable * direction

    return signal
