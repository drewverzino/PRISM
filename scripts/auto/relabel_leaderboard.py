"""One-time leaderboard relabel + dedup (companion to eval.py).

Fixes two label-hygiene bugs that accumulated in auto_leaderboard.jsonl while the overnight
ML loop evolved its harness:

  BUG 1 — collided __books__ baselines. Every batch logs a books benchmark under the SAME exp
  name "__books__", but the row's actual config (sizing in {cvx_regime, cvx, carver} x neutralize
  in {True/None, False}) varies. A reader keying on exp alone silently pairs an overlay to the
  WRONG baseline (e.g. a cvx overlay vs the cvx_regime books, or a direction-preserving overlay
  vs the demeaned books). There are SIX distinct (sizing, neutralize) baselines in the log, not
  the three the casual reading suggests — neutralize=False (direction-preserving, batches 5-7)
  is a separate baseline from the default neutralize=True.

  BUG 2 — duplicate / inconsistently-named sweep points. Early batches named lambda=0.3 as
  "_l3" (lambda x10); later batches named the same point "_l30" (lambda x100). The rows are
  bit-identical (same lambda => same backtest), so the sweep grid looks denser than it is.
  Confirmed pairs: ov_vs4_l3==l30, ov_vs4_l5==l50, ov_vsMom_l3==l30, ov_vsMom_l5==l50,
  ov_rsVS_l5==l50. Smoke-test rows (smoke_ov, smoke_volscaled, smoke_rs) also duplicate the
  corresponding real runs bit-for-bit.

Fix: (1) retag every books row exp -> "__books__<sizing>[_dirpres]" so each overlay pairs to
its matched baseline by constructing the same key; (2) collapse rows that are identical in
(config + metrics) to a single canonical row (preferring the real over the smoke name and the
fine 2-digit lambda token over the coarse 1-digit), recording the collapsed names in `aliases`
and the count in `n_logged`; (3) backfill the `lambda` field from the canonical name suffix.
NO genuinely-distinct experiment is dropped — only bit-identical re-logs are merged, and the
merge is recorded, so the transform is lossless and auditable. Idempotent. Atomic replace.
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import OrderedDict
from pathlib import Path

SCRATCH = Path("/private/tmp/claude-501/-Users-amv10802-Desktop-PRISM/"
               "4b2b88eb-077c-4170-89f3-547ba42da09c/scratchpad")
LB = SCRATCH / "auto_leaderboard.jsonl"

# Stable core metrics present in EVERY harness version. The early loop logged a reduced schema
# (no vol/calmar/neutralize/lambda); those were added later. Keying the merge on the stable core
# lets logically-identical baselines from different harness versions collapse correctly. Two
# distinct experiments matching all six to 3 decimals is effectively impossible.
_KEY_METRICS = ("gate", "whole21", "whole20", "cagr", "maxdd", "turn")
_LAMBDA_RE = re.compile(r"_l(\d+)(?=$|_)")


def _eff_neutralize(row: dict) -> bool:
    """neutralize defaults to True; the old harness omitted the field entirely (-> None)."""
    return row.get("neutralize") is not False


def books_exp(sizing: str, neutralize) -> str:
    """Unique baseline name per backtest-distinguishing config.

    neutralize=True/None (demeaned, market-neutral book) is the canonical baseline; neutralize=False
    (direction-preserving / Carver-style net-tilt sizing) is a SEPARATE baseline of the same
    net_forecast and gets the _dirpres suffix so the two never collide.
    """
    tag = f"__books__{sizing}"
    if neutralize is False:
        tag += "_dirpres"
    return tag


def _lambda_from_name(exp: str):
    """Recover lambda from the exp suffix. 1-digit token = coarse (x 1/10), 2+-digit token =
    fine (x 1/100). e.g. l3 -> 0.30, l30 -> 0.30, l70 -> 0.70, l100 -> 1.00."""
    m = _LAMBDA_RE.search(exp)
    if not m:
        return None
    tok = m.group(1)
    return round(float(tok) / (10.0 if len(tok) == 1 else 100.0), 4)


def _canon_lambda_name(exp: str) -> str:
    """Normalize a coarse lambda token to the x100 convention (l3 -> l30), matching the emitter's
    _canon_overlay_exp. Collision-free after dedup (no family retains both l3 and l30), and keeps
    the artifact consistent with what the fixed eval.py would write on a re-run."""
    lam = _lambda_from_name(exp)
    if lam is None:
        return exp
    return _LAMBDA_RE.sub(f"_l{int(round(lam * 100))}", exp)


def _canonical_name(names: list[str]) -> str:
    """Pick the canonical exp among bit-identical rows: prefer real over smoke, then the
    fine (longer-digit) lambda token, then lexicographically for determinism."""
    def rank(exp: str):
        m = _LAMBDA_RE.search(exp)
        ltok = len(m.group(1)) if m else 0
        return (exp.startswith("smoke"), -ltok, exp)
    return min(names, key=rank)


def _identity_key(row: dict) -> tuple:
    """Config + metric fingerprint (exp deliberately excluded) — identical => same experiment."""
    return (
        row.get("sizing"), _eff_neutralize(row), row.get("target"), row.get("families"),
        row.get("combine"), row.get("vol_opt"), bool(row.get("placebo")),
        *(row.get(m) for m in _KEY_METRICS),
    )


def relabel(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Return (clean_rows, dropped_rows). Books retag is applied first so books variants
    fingerprint distinctly; then bit-identical rows collapse to one canonical row."""
    staged = []
    renamed = []
    for r in rows:
        r = dict(r)
        orig = r.get("exp")
        if orig == "__books__":
            r["exp"] = books_exp(r.get("sizing", "cvx_regime"), r.get("neutralize"))
        else:
            r["exp"] = _canon_lambda_name(orig)
            if r["exp"] != orig:
                renamed.append((orig, r["exp"]))
        staged.append(r)
    if renamed:
        for o, n in sorted(set(renamed)):
            print(f"[rename] {o} -> {n}")

    groups: "OrderedDict[tuple, list[dict]]" = OrderedDict()
    for r in staged:
        if "gate" not in r:  # error/degenerate rows: pass through untouched, never merged
            groups[("__passthrough__", id(r))] = [r]
            continue
        groups.setdefault(_identity_key(r), []).append(r)

    clean, dropped = [], []
    for key, members in groups.items():
        if key[0] == "__passthrough__":
            clean.append(members[0])
            continue
        names = [m["exp"] for m in members]
        canon = _canonical_name(names)
        # Among members that carry the canonical name, keep the richest (full-schema) row so a
        # baseline merged across harness versions retains vol/calmar/neutralize/lambda.
        rep_member = max((m for m in members if m["exp"] == canon),
                         key=lambda m: sum(1 for v in m.values() if v is not None))
        rep = dict(rep_member)
        rep["exp"] = canon
        if rep.get("lambda") is None:
            lam = _lambda_from_name(canon)
            if lam is not None:
                rep["lambda"] = lam
        if len(members) > 1:
            aliases = sorted({n for n in names if n != canon})
            rep["n_logged"] = len(members)
            if aliases:
                rep["aliases"] = aliases
            dropped.extend(m for m in members if m is not rep_member)
        clean.append(rep)
    return clean, dropped


def verify(clean: list[dict]) -> None:
    """Post-conditions: unique books name per (sizing,neut); no two rows share (config+metrics);
    every books config resolves to exactly one row."""
    books = [r for r in clean if r.get("exp", "").startswith("__books__")]
    by_cfg = {}
    for r in books:
        by_cfg.setdefault((r.get("sizing"), _eff_neutralize(r)), set()).add(r["exp"])
    for cfg, names in by_cfg.items():
        assert len(names) == 1, f"books config {cfg} maps to multiple names {names}"
    names = [r["exp"] for r in books]
    assert len(names) == len(set(names)), f"duplicate books exp names: {names}"
    seen = {}
    for r in clean:
        if "gate" not in r:
            continue
        k = _identity_key(r)
        assert k not in seen, f"residual duplicate (config+metrics): {r['exp']} == {seen[k]}"
        seen[k] = r["exp"]
    print(f"[verify] OK — {len(books)} unique books baselines, {len(clean)} total rows, no residual dups")


def main() -> None:
    apply = "--apply" in sys.argv
    rows = [json.loads(l) for l in LB.read_text().splitlines() if l.strip()]
    clean, dropped = relabel(rows)
    verify(clean)

    print(f"\n=== RELABEL SUMMARY ===  {len(rows)} rows -> {len(clean)} rows ({len(dropped)} merged away)")
    print("\nbooks baselines (canonical):")
    for r in sorted([r for r in clean if r["exp"].startswith("__books__")], key=lambda r: r["exp"]):
        print(f"  {r['exp']:28} gate={r.get('gate'):>6} whole21={r.get('whole21'):>6} "
              f"cagr={r.get('cagr'):>6} maxdd={r.get('maxdd'):>6} turn={r.get('turn'):>6} "
              f"(n_logged={r.get('n_logged', 1)})")
    collapsed = [r for r in clean if r.get("aliases")]
    if collapsed:
        print("\ncollapsed duplicate experiments (canonical <- aliases):")
        for r in collapsed:
            print(f"  {r['exp']:20} <- {r['aliases']}  (lambda={r.get('lambda')})")

    if not apply:
        print("\n(dry-run) re-run with --apply to atomically replace the leaderboard.")
        return
    tmp = LB.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in clean))
    os.replace(tmp, LB)  # atomic on POSIX
    print(f"\n[applied] wrote {len(clean)} rows -> {LB}")


if __name__ == "__main__":
    main()
