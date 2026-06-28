"""OVERNIGHT INFRA (3/3) — the standing Layer-3 judge + experiment runner.

Loads cached per-family x per-target signals + books + causal regime posteriors, then for each config
(target var x families x combine method x forecast-vol incorporation) runs the COST-AWARE cvx backtest
with CAUSAL REGIME exposure (blended_posterior.exposure_scalar) over 2020-present, walk-forward, and
appends metrics to the leaderboard. Books net_forecast is the benchmark (run once per process).

Config schema (JSON list):
  {"exp": str, "target": one of build_signals TARGETS, "families": [..], "combine": "naive"|"ic_weight",
   "vol_opt": "none"|"vol_neutral"|"highvol_shortcap"|"confidence", "sizing": "cvx_regime"|"cvx"|"carver"}

Metrics: gate(2022-24) Sharpe, whole(2021-present & 2020-present) Sharpe, per-year, CAGR, maxDD,
turnover, vol_tilt(combined signal vs vol). Comparison is WITHIN this standalone weekly bt (gotcha #1).
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import cvxpy as cp
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf

from src.portfolio.costs import DEFAULT_COST_BPS

SCRATCH = Path("/private/tmp/claude-501/-Users-amv10802-Desktop-PRISM/"
               "4b2b88eb-077c-4170-89f3-547ba42da09c/scratchpad")
# Output leaderboard path. Override via AUTO_LB to regenerate into a fresh file (re-runs / tests)
# without appending to the canonical leaderboard.
LB = Path(os.environ.get("AUTO_LB", str(SCRATCH / "auto_leaderboard.jsonl")))
OOS_START, OOS_END = "2020-01-01", "2026-06-30"
GATE = [2022, 2023, 2024]; ALL_Y = [2020, 2021, 2022, 2023, 2024, 2025, 2026]
H, EMBARGO = 7, 14
IC_ASSUMED = 0.05
VOL_TGT_WK = 0.15 / math.sqrt(52)
GROSS_CAP = 1.0     # realistic gross leverage (was 2.0 -> caused >100% weekly blowups)
POS_CAP = 0.20      # per-asset cap
LIQ_FLOOR = 0.02    # intra-week liquidation floor (margin-call proxy): NAV can't go below 2% in a week


def _to_grid(df, grid):
    out = df.copy(); out.index = pd.Index([str(d)[:10] for d in out.index], name="date"); return out.reindex(grid)


def _xs_z(P):
    return P.sub(P.mean(axis=1), axis=0).div(P.std(axis=1).replace(0, np.nan) + 1e-9, axis=0)


def _sharpe(s):
    return float(s.mean() / s.std() * math.sqrt(52)) if len(s) > 2 and s.std() else 0.0


def _cagr(s):
    if len(s) < 5: return float("nan")
    nav = (1 + s).cumprod(); n = len(s)
    return float(nav.iloc[-1] ** (52.0 / n) - 1) if nav.iloc[-1] > 0 else -1.0


def _maxdd(s):
    nav = (1 + s).cumprod(); return float((nav / nav.cummax() - 1).min())


# --- leaderboard label hygiene (so each overlay pairs to its MATCHED books baseline, and the
#     lambda sweep grid stays unambiguous across batches). See scripts/auto/relabel_leaderboard.py. ---
_KEY_METRICS = ("gate", "whole21", "whole20", "cagr", "maxdd", "turn")
_LAMBDA_RE = re.compile(r"_l(\d+)(?=$|_)")


def books_exp(sizing: str, neutralize) -> str:
    """Unique baseline name per backtest-distinguishing config. Every batch logs a books
    benchmark, but its sizing (cvx_regime/cvx/carver) and neutralize differ — logging them all
    as the bare "__books__" silently pairs overlays to the wrong baseline. neutralize True/None
    (demeaned, market-neutral book) is canonical; neutralize False (direction-preserving net-tilt
    sizing) is a SEPARATE baseline of the same net_forecast and gets the _dirpres suffix."""
    tag = f"__books__{sizing}"
    if neutralize is False:
        tag += "_dirpres"
    return tag


def _canon_overlay_exp(exp: str, lam) -> str:
    """Normalize the lambda token to the x100 convention (l30 == lambda 0.30) so a coarse early
    name (_l3) and a fine later name (_l30) for the same lambda no longer diverge into two rows."""
    if lam is None:
        return exp
    return _LAMBDA_RE.sub(f"_l{int(round(lam * 100))}", exp)


def _row_identity(row: dict) -> tuple:
    """exp + config + stable-core-metric fingerprint. The stable core is present in every harness
    version (vol/calmar/lambda were added later). Used as the write-time dedup key."""
    neut = row.get("neutralize") is not False  # absent (old harness) or True both mean neutralized
    return (row.get("exp"), row.get("sizing"), neut, row.get("target"), row.get("families"),
            row.get("combine"), row.get("vol_opt"), bool(row.get("placebo")),
            *(row.get(m) for m in _KEY_METRICS))


class Harness:
    def __init__(self):
        sig = pd.read_parquet(SCRATCH / "auto_family_signals.parquet")
        self.panels = {c: sig[c].unstack() for c in sig.columns}
        logret = pd.read_parquet(SCRATCH / "auto_logrets.parquet")
        logret.index = pd.Index([str(d)[:10] for d in logret.index], name="date")
        self.grid = logret.index; self.cols = list(logret.columns)
        self.fwd_dm = (logret.rolling(H).sum().shift(-H)).pipe(lambda x: x.sub(x.mean(axis=1), axis=0))
        self.vol = pd.read_parquet(SCRATCH / "auto_volpanel.parquet").reindex(index=self.grid, columns=self.cols)
        self.books = _to_grid(pd.read_parquet(SCRATCH / "auto_books_netfc.parquet"), self.grid)
        post = pd.read_parquet(SCRATCH / "auto_blended_post.parquet")
        post.index = pd.Index([str(d)[:10] for d in post.index], name="date")
        self.post = post
        # weekly panels
        self.daily_simple = np.expm1(logret)  # daily simple returns, indexed by grid (date strings)
        ds = np.expm1(logret); ds.index = pd.to_datetime(ds.index)
        self.wk_rets = (1 + ds).resample("W-FRI").prod() - 1; self.wk_rets.index = self.wk_rets.index.strftime("%Y-%m-%d")
        self.fri = list(self.wk_rets.index)
        self.wk_vol = (ds.rolling(28).std() * math.sqrt(7))
        self.wk_vol.index = self.wk_vol.index.strftime("%Y-%m-%d") if hasattr(self.wk_vol.index, "strftime") else self.wk_vol.index
        self.wk_vol = (np.expm1(logret).rolling(28).std() * math.sqrt(7)).reindex(self.fri).ffill()
        self.oos_fri = [d for d in self.fri if OOS_START <= d <= OOS_END]
        # causal regime exposure (weekly, ffill)
        exp = self.post["exposure_scalar"].reindex(self.grid).ffill()
        self.exposure = exp.reindex(self.fri).ffill().fillna(0.7)
        # dominant regime per Friday (for the regime-switched sizer)
        dom = self.post[["p_trending", "p_choppy", "p_stress"]].idxmax(axis=1).str.replace("p_", "")
        self.dom = dom.reindex(self.grid).ffill().reindex(self.fri).ffill().fillna("choppy")
        # LW cov per Friday on trailing 52w
        self.lw = {}; wr = self.wk_rets.fillna(0.0)
        for i, d in enumerate(self.fri):
            if d < OOS_START or i < 52: continue
            try: self.lw[d] = LedoitWolf().fit(wr.iloc[i - 52:i].to_numpy()).covariance_
            except Exception: pass
        self.cvec = np.array([DEFAULT_COST_BPS.get(a, 0.005) for a in self.cols])

    # ---------- combine ----------
    def combine(self, target, families, method):
        ps = []
        for fam in families:
            key = f"{fam}__{target}"
            if key in self.panels:
                ps.append(self.panels[key].reindex(index=self.grid, columns=self.cols))
        if method == "regime_switch":
            return self._regime_switch(target, families)
        if not ps:
            return None
        if method == "naive":
            layers = np.stack([_xs_z(p).values for p in ps])
            with np.errstate(invalid="ignore"):
                return pd.DataFrame(np.nanmean(layers, axis=0), index=self.grid, columns=self.cols)
        if method == "ic_weight":
            # causal rolling per-family IC weight: trailing 63d mean per-date IC (signal vs fwd_dm),
            # lagged H+EMBARGO, clipped >=0, normalized; applied to xs_z panels.
            wts = []
            for p in ps:
                ic = self._daily_ic(p).rolling(63, min_periods=20).mean().shift(H + EMBARGO)
                wts.append(ic.clip(lower=0.0))
            W = pd.concat(wts, axis=1).reindex(self.grid)  # date x family
            Wn = W.div(W.sum(axis=1).replace(0, np.nan), axis=0).fillna(1.0 / len(ps))
            acc = np.zeros((len(self.grid), len(self.cols)))
            for j, p in enumerate(ps):
                z = _xs_z(p).reindex(index=self.grid, columns=self.cols).fillna(0.0).values
                acc += z * Wn.iloc[:, j].values[:, None]
            return pd.DataFrame(acc, index=self.grid, columns=self.cols).replace(0.0, np.nan)
        raise ValueError(method)

    def _regime_switch(self, target, families):
        # weight families by causal regime posterior; affinities from the Layer-1.5 IC pattern
        # (momentum/funding/micro lean trending; vol_risk leans choppy/stress). Documented, NOT
        # tuned on the net-of-cost gate.
        AFF = {"momentum": [1.0, 0.2, 0.2], "funding_carry": [0.8, 0.4, 0.3],
               "vol_risk": [0.2, 1.0, 0.5], "microstructure": [0.7, 0.5, 0.3]}
        post = self.post[["p_trending", "p_choppy", "p_stress"]].reindex(self.grid).ffill().fillna(0.34)
        acc = np.zeros((len(self.grid), len(self.cols)))
        used = 0
        for fam in families:
            key = f"{fam}__{target}"
            if key not in self.panels:
                continue
            aff = np.array(AFF.get(fam, [0.5, 0.5, 0.5]))
            w_fam = (post.values * aff).sum(axis=1)
            z = _xs_z(self.panels[key].reindex(index=self.grid, columns=self.cols)).fillna(0.0).values
            acc += z * w_fam[:, None]; used += 1
        return pd.DataFrame(acc, index=self.grid, columns=self.cols).replace(0.0, np.nan) if used else None

    def _residualize(self, sig, factor):
        # cross-sectional per-date residual of sig on factor (remove the component along factor)
        out = sig.copy()
        for d in sig.index:
            s = sig.loc[d]; x = factor.loc[d] if d in factor.index else None
            if x is None:
                continue
            m = s.notna() & x.notna()
            if m.sum() < 5:
                continue
            xx = x[m] - x[m].mean(); yy = s[m] - s[m].mean()
            beta = (xx * yy).sum() / ((xx ** 2).sum() + 1e-12)
            out.loc[d, m.index[m]] = (yy - beta * xx).values
        return out

    def _daily_ic(self, p):
        a = p.rank(axis=1); b = self.fwd_dm.rank(axis=1)
        an = a.sub(a.mean(axis=1), axis=0); bn = b.sub(b.mean(axis=1), axis=0)
        num = (an * bn).sum(axis=1); den = np.sqrt((an ** 2).sum(axis=1) * (bn ** 2).sum(axis=1))
        return (num / den.replace(0, np.nan)).rename(0).to_frame()

    # ---------- forecast-vol incorporation (signal transforms) ----------
    def apply_vol_opt(self, sig, vol_opt):
        if sig is None or vol_opt in (None, "none"):
            return sig
        if vol_opt == "vol_neutral":
            # residualize signal on vol cross-sectionally per date (remove the low-vol tilt by construction)
            v = self.vol.reindex(index=self.grid, columns=self.cols)
            out = sig.copy()
            for d in sig.index:
                s = sig.loc[d]; x = v.loc[d]
                m = s.notna() & x.notna()
                if m.sum() < 5: continue
                xx = x[m] - x[m].mean(); yy = s[m] - s[m].mean()
                beta = (xx * yy).sum() / ((xx ** 2).sum() + 1e-12)
                out.loc[d, m.index[m]] = (yy - beta * xx).values
            return out
        if vol_opt == "confidence":
            # scale by cross-sectional conviction magnitude (|z|) — emphasize high-confidence dates
            z = _xs_z(sig)
            return sig * (z.abs())
        return sig  # highvol_shortcap handled in backtest

    # ---------- sizing ----------
    def _carver_w(self, az, vol):
        n = (~az.isna()).sum()
        div = math.sqrt(n / (1 + (n - 1) * 0.5)) if n > 1 else 1.0
        w = (az * VOL_TGT_WK / (vol.replace(0, np.nan) * div)).fillna(0.0).clip(-POS_CAP, POS_CAP)
        g = w.abs().sum()
        if g > GROSS_CAP: w *= GROSS_CAP / g
        net = w.sum()
        if abs(net) > 0.20:
            side = w > 0 if net > 0 else w < 0; tot = w[side].abs().sum()
            if tot > 1e-8: w[side] *= 1 - (abs(net) - 0.20) / tot
        return w

    def _cvx_w(self, alpha, Sigma, w_prev, vol_tgt, short_cap_vec=None):
        n = len(alpha); w = cp.Variable(n)
        obj = cp.Maximize(alpha @ w - self.cvec @ cp.abs(w - w_prev))
        cons = [cp.quad_form(w, cp.psd_wrap(Sigma)) <= vol_tgt ** 2,
                cp.norm1(w) <= GROSS_CAP, cp.abs(w) <= POS_CAP, cp.sum(w) <= 0.20, cp.sum(w) >= -0.20]
        if short_cap_vec is not None:
            cons.append(w >= short_cap_vec)  # asymmetric: limit shorts on flagged (high-vol) assets
        try:
            cp.Problem(obj, cons).solve(solver=cp.CLARABEL)
            return np.nan_to_num(w.value) if w.value is not None else w_prev
        except Exception:
            return w_prev

    def backtest(self, sig, sizing, vol_opt="none", neutralize=True):
        """Weekly rebalance, DAILY mark-to-market (fixed weights compounded over the week with an
        intra-week liquidation floor). Realistic: a levered book can't lose >100% in a week as a
        math artifact — extreme weeks compound daily and hit the margin-call floor instead.

        neutralize=True (default): cross-sectionally demean+standardize the signal (market-neutral
        book — the original behavior). neutralize=False: DIRECTION-PRESERVING — scale by avg |signal|
        only, keeping sign/magnitude/net-tilt (mirrors the production Carver which sizes by
        net_forecast directly). The audit showed demeaning understates the books and lets pure-noise
        overlays 'beat' them; direction-preserving removes that artifact."""
        sig = sig.reindex(index=self.grid, columns=self.cols)
        aw = sig.reindex(self.fri).ffill().reindex(self.oos_fri)
        wk_vol = self.wk_vol.reindex(self.oos_fri)
        cols = self.cols; w_prev = pd.Series(0.0, index=cols); pnl = []; turn = []; idx = []
        dates = list(aw.index)
        gidx = self.grid  # date strings
        for t in range(len(dates) - 1):
            d, dn = dates[t], dates[t + 1]
            a = aw.loc[d].reindex(cols)
            if neutralize:
                az = (a - a.mean()) / (a.std() + 1e-9)
            else:
                az = a / (a.abs().mean() + 1e-9)  # preserve sign + magnitude + net tilt
            vol = wk_vol.loc[d].reindex(cols).fillna(wk_vol.loc[d].median())
            scv = None
            if vol_opt == "highvol_shortcap":
                hv = vol >= vol.quantile(0.75)
                scv = np.where(hv.values, -0.10, -POS_CAP)  # limit shorts on top-vol-quartile assets
            # regime-switched sizer: carver in trending (rides bulls), cvx_regime in choppy/stress
            eff_sizing = sizing
            if sizing == "regime_sizer":
                eff_sizing = "carver" if self.dom.get(d, "choppy") == "trending" else "cvx_regime"
            if eff_sizing == "carver":
                w = self._carver_w(az, vol) * self.exposure.get(d, 1.0)
                if scv is not None: w = w.clip(lower=pd.Series(scv, index=cols))
            else:
                alpha_ret = (IC_ASSUMED * vol * az).fillna(0.0).to_numpy(); Sig = self.lw.get(d)
                if Sig is None: w = w_prev.copy()
                else:
                    vt = VOL_TGT_WK * (self.exposure.get(d, 1.0) if eff_sizing == "cvx_regime" else 1.0)
                    w = pd.Series(self._cvx_w(alpha_ret, Sig, w_prev.to_numpy(), vt, scv), index=cols)
            # daily mark-to-market over (d, dn], fixed weights, liquidation floor
            days = gidx[(gidx > d) & (gidx <= dn)]
            navmult = 1.0
            wv = w.reindex(cols).fillna(0.0).to_numpy()
            for day in days:
                if day not in self.daily_simple.index:
                    continue
                rday = self.daily_simple.loc[day].reindex(cols).fillna(0.0).to_numpy()
                navmult *= (1.0 + float((wv * rday).sum()))
                if navmult <= LIQ_FLOOR:
                    navmult = LIQ_FLOOR; break
            c = float((self.cvec * (w - w_prev).abs()).sum())
            pnl.append(navmult - 1.0 - c); turn.append(float((w - w_prev).abs().sum())); idx.append(dn); w_prev = w
        s = pd.Series(pnl, index=pd.to_datetime(idx))
        return s, float(np.mean(turn))

    def vol_tilt(self, sig):
        cs = []
        for d in self.fri:
            if d not in sig.index or d not in self.vol.index: continue
            a, b = sig.loc[d], self.vol.loc[d]; m = a.notna() & b.notna()
            if m.sum() > 3 and a[m].nunique() > 2 and b[m].nunique() > 2:
                cs.append(spearmanr(a[m], b[m]).statistic)
        return float(np.nanmean(cs)) if cs else float("nan")

    def evaluate(self, cfg):
        if cfg.get("noise_signal"):  # sizing placebo: a pure random signal (no books) sized by each sizer
            rng = np.random.default_rng(int(cfg.get("seed", 0)))
            bk = self.books.reindex(index=self.grid, columns=self.cols)
            sig = pd.DataFrame(rng.standard_normal((len(self.grid), len(self.cols))),
                               index=self.grid, columns=self.cols).where(bk.notna())
            vt = "none"
        elif cfg.get("exp") == "__books__":
            sig = self.books; vt = "none"
        elif cfg.get("overlay"):
            bk = self.books.reindex(index=self.grid, columns=self.cols)
            if cfg.get("noise_placebo"):
                rng = np.random.default_rng(int(cfg.get("seed", 0)))
                noise = pd.DataFrame(rng.standard_normal((len(self.grid), len(self.cols))),
                                     index=self.grid, columns=self.cols).where(bk.notna())
                resid = self._residualize(noise, bk)  # noise floor: orthogonalized random panel
            else:
                ml = self.combine(cfg["target"], cfg["families"], cfg.get("combine", "naive"))
                ml = self.apply_vol_opt(ml, cfg.get("vol_opt", "none"))
                if ml is None:
                    return {**cfg, "error": "no_signal"}
                resid = self._residualize(ml.reindex(index=self.grid, columns=self.cols), bk)
            lam = cfg.get("lambda", 0.5)
            sig = _xs_z(bk).add(lam * _xs_z(resid), fill_value=0.0)
            vt = "none"
        else:
            sig = self.combine(cfg["target"], cfg["families"], cfg.get("combine", "naive"))
            sig = self.apply_vol_opt(sig, cfg.get("vol_opt", "none"))
            vt = cfg.get("vol_opt", "none")
        if sig is None:
            return {**cfg, "error": "no_signal"}
        s, tn = self.backtest(sig, cfg.get("sizing", "cvx_regime"), vt, cfg.get("neutralize", True))
        g = lambda yrs: _sharpe(s[s.index.year.isin(yrs)])
        # tag the output exp so readers pair each row to its matched baseline / unambiguous lambda
        if cfg.get("exp") == "__books__":
            out_exp = books_exp(cfg.get("sizing", "cvx_regime"), cfg.get("neutralize"))
        else:
            out_exp = _canon_overlay_exp(cfg.get("exp", ""), cfg.get("lambda"))
        row = {"exp": out_exp, "target": cfg.get("target"), "families": ",".join(cfg.get("families", [])),
               "combine": cfg.get("combine", "naive"), "vol_opt": cfg.get("vol_opt", "none"),
               "sizing": cfg.get("sizing", "cvx_regime"),
               "neutralize": cfg.get("neutralize", True), "placebo": bool(cfg.get("noise_placebo")),
               "lambda": cfg.get("lambda"),
               "gate": round(g(GATE), 3), "whole21": round(_sharpe(s[s.index.year >= 2021]), 3),
               "whole20": round(_sharpe(s), 3), "cagr": round(_cagr(s), 3), "maxdd": round(_maxdd(s), 3),
               "vol": round(float(s.std() * math.sqrt(52)), 3),
               "calmar": round(float(_cagr(s) / abs(_maxdd(s))) if _maxdd(s) else float("nan"), 3),
               "turn": round(tn, 3), "vol_tilt": round(self.vol_tilt(sig), 3) if cfg.get("exp") != "__books__" else None,
               "per_year": {str(y): round(g([y]), 2) for y in ALL_Y}}
        return row


def run_configs_file(path):
    H = Harness()
    rows = [H.evaluate({"exp": "__books__", "sizing": "cvx_regime"})]  # benchmark every batch
    cfgs = json.loads(Path(path).read_text())
    for cfg in cfgs:
        try:
            rows.append(H.evaluate(cfg))
        except Exception as e:
            rows.append({**cfg, "error": str(e)[:200]})
        print("done", cfg.get("exp"), flush=True)
    # dedup-on-write: skip rows whose (exp + config + stable-core metrics) already exist in the
    # leaderboard or earlier in this batch (e.g. the per-batch books benchmark re-logged each run).
    # Error rows (no metrics) are always kept.
    existing = set()
    if LB.exists():
        for line in LB.read_text().splitlines():
            if line.strip():
                try:
                    existing.add(_row_identity(json.loads(line)))
                except Exception:
                    pass
    written = 0
    with open(LB, "a") as f:
        for r in rows:
            if "gate" in r:
                ident = _row_identity(r)
                if ident in existing:
                    continue
                existing.add(ident)
            f.write(json.dumps(r) + "\n"); written += 1
    print(f"appended {written}/{len(rows)} rows ({len(rows) - written} deduped)", flush=True)
    # sorted view — rank by CAGR (blow-up aware); flag blow-ups (maxdd < -0.5) as untrustworthy Sharpe
    valid = [r for r in rows if "cagr" in r]
    valid.sort(key=lambda r: -(r.get("cagr") if r.get("cagr") is not None else -9))
    print("\n=== BATCH RESULTS (sorted by CAGR; ** = blow-up maxdd<-0.5, Sharpe untrustworthy) ===")
    print(f"{'exp':28} {'cagr':>6} {'maxdd':>6} {'whole21':>7} {'whole20':>7} {'gate':>6} {'turn':>5} {'tilt':>6}")
    for r in valid:
        flag = "**" if (r.get("maxdd") is not None and r["maxdd"] < -0.5) else "  "
        print(f"{flag}{r['exp'][:26]:26} {r.get('cagr'):>6} {r.get('maxdd'):>6} {r['whole21']:>7} "
              f"{r['whole20']:>7} {r['gate']:>6} {r.get('turn'):>5} {str(r.get('vol_tilt')):>6}")


if __name__ == "__main__":
    run_configs_file(sys.argv[1])
