# ML Research Coda — Deck Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a 3-slide, formal ML-enhancement coda to `docs/presentation/deck.html` (books stay the headline; ML framed as a systematically-evaluated near-orthogonal diversifier with a forward plan), plus one new figure.

**Architecture:** One data JSON (committed experiment numbers + provenance) → one matplotlib figure script (grouped bars) → three slides edited into `deck.html` (reframe the existing roadmap slide into Slide A; add Slides B and C) → re-render the PDF. No new ML runs; numbers come from the committed E2/E11 results.

**Tech Stack:** Python (matplotlib) via `scripts/presentation/{dataload,style}.py`; static HTML/CSS deck; `render_pdf.mjs` (Playwright chromium).

## Global Constraints
- Tone: formal, measured, **not zingy**; descriptive slide titles.
- **Minimal citations** in the coda (report this strategy's measured results, not literature).
- **Every number and every design choice shown on a slide carries its justification** (metric + window + sample + cost basis; one-line reason per choice).
- Never imply the ML beats the books. ML = near-orthogonal diversifier; magnitude to be confirmed by forward test.
- All figures/slides match existing `deck.html` markup (`.slide/.hdr/.kicker/.t/.context/.fig/.card/.col/.cols/.accent-row/.subkick/.footer`) and `style.py` palette. No new CSS unless required.
- Numbers (all: $25k scale, empirical size-aware cost, nested walk-forward, 1,764 trading days 2021-08→2026-06):
  books overall 0.74 / BTC-up 1.01 / BTC-down 0.34; ML sleeve 0.64 / 1.46 / −0.55;
  regime-routed blend 1.00 / 1.67 / +0.04; regime-shuffle placebo 0.86; ML↔books ρ≈0.02; noise-overlay placebo blend ≈0.30.

---

### Task 1: Figure data JSON (committed experiment numbers + provenance)

**Files:**
- Create: `docs/presentation/data/ml_regime_blend.json`

**Interfaces:**
- Produces: JSON consumed by `dataload.load("ml_regime_blend")` in Task 2. Shape:
  `{"basis": str, "series": {"books": {...}, "ml_sleeve": {...}, "regime_blend": {...}}, "controls": {...}, "provenance": str}`
  where each series has keys `overall`, `btc_up`, `btc_down` (floats).

- [ ] **Step 1: Write the JSON**

```json
{
  "basis": "OOS 1,764 trading days (2021-08-28 to 2026-06-26), net of empirical size-aware cost @ $25k, nested walk-forward",
  "series": {
    "books":        {"overall": 0.742, "btc_up": 1.013, "btc_down": 0.336},
    "ml_sleeve":    {"overall": 0.642, "btc_up": 1.458, "btc_down": -0.545},
    "regime_blend": {"overall": 1.003, "btc_up": 1.674, "btc_down": 0.041}
  },
  "controls": {
    "ml_books_corr": 0.02,
    "noise_overlay_blend_sharpe": 0.30,
    "regime_shuffle_placebo_blend_sharpe": 0.863
  },
  "regime_schedule": {"trending": 0.75, "choppy": 0.50, "stress": 0.25},
  "provenance": "scripts/exp_regime_blend.py (E11), scripts/exp_blend_by_model.py (E2); merged master be32cb7"
}
```

- [ ] **Step 2: Verify it loads**

Run: `cd /Users/amv10802/Desktop/PRISM/scripts/presentation && python -c "import dataload; d=dataload.load('ml_regime_blend'); print(d['series']['ml_sleeve']['btc_down'])"`
Expected: `-0.545`

- [ ] **Step 3: Commit**

```bash
cd /Users/amv10802/Desktop/PRISM
git add docs/presentation/data/ml_regime_blend.json
git commit -m "data(deck): ML regime-blend figure data (E2/E11 numbers + provenance)"
```

---

### Task 2: Figure script — grouped bars (books / ML / regime-blend × regime)

**Files:**
- Create: `scripts/presentation/f_ml_regime_blend.py`
- Output: `docs/presentation/figures/f_ml_regime_blend.png`

**Interfaces:**
- Consumes: `dataload.load("ml_regime_blend")` (Task 1), `style.{apply_style,save,ACCENT,BTC,POS,MUTED,GRID,INK,FIGSIZE_FULL}`.
- Produces: `figures/f_ml_regime_blend.png` (referenced by Slide B in Task 3).

- [ ] **Step 1: Write the figure script**

```python
"""ML coda figure — net OOS Sharpe by BTC regime: books vs ML sleeve vs regime-routed blend.

Shows the books are all-weather (positive in both BTC-up and BTC-down), the ML sleeve is
fair-weather (negative in BTC-down), and a regime-routed books+ML blend is positive in both.
Reads ml_regime_blend.json (committed E2/E11 numbers). Formal, no zingers.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

import dataload
import style


def main() -> None:
    style.apply_style()
    d = dataload.load("ml_regime_blend")
    s = d["series"]

    groups = ["Overall", "BTC up-trend", "BTC down-trend"]
    keys = ["overall", "btc_up", "btc_down"]
    bars = [
        ("Books", s["books"], style.MUTED),
        ("ML sleeve", s["ml_sleeve"], style.BTC),
        ("Regime-routed blend", s["regime_blend"], style.ACCENT),
    ]
    x = np.arange(len(groups))
    w = 0.26

    fig, ax = plt.subplots(figsize=style.FIGSIZE_FULL)
    for i, (label, series, color) in enumerate(bars):
        vals = [series[k] for k in keys]
        ax.bar(x + (i - 1) * w, vals, w, label=label, color=color, zorder=3)
    ax.axhline(0.0, color=style.MUTED, lw=1.0, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("Net OOS Sharpe (annualised)")
    ax.legend(loc="upper right", frameon=False)
    ax.grid(axis="y", color=style.GRID, lw=0.6, zorder=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    # value labels (rounded — avoid float artifacts)
    for i, (_, series, _) in enumerate(bars):
        for j, k in enumerate(keys):
            v = series[k]
            ax.annotate(f"{v:.2f}", (x[j] + (i - 1) * w, v),
                        ha="center", va="bottom" if v >= 0 else "top",
                        fontsize=8, color=style.INK,
                        xytext=(0, 2 if v >= 0 else -2), textcoords="offset points")
    fig.tight_layout()
    style.save(fig, "f_ml_regime_blend")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Generate the figure**

Run: `cd /Users/amv10802/Desktop/PRISM/scripts/presentation && python f_ml_regime_blend.py`
Expected: no error; file `docs/presentation/figures/f_ml_regime_blend.png` created.

- [ ] **Step 3: Verify the PNG exists and is non-trivial**

Run: `cd /Users/amv10802/Desktop/PRISM && python -c "from pathlib import Path; p=Path('docs/presentation/figures/f_ml_regime_blend.png'); print(p.exists(), p.stat().st_size>10000)"`
Expected: `True True`

- [ ] **Step 4: Commit**

```bash
cd /Users/amv10802/Desktop/PRISM
git add scripts/presentation/f_ml_regime_blend.py docs/presentation/figures/f_ml_regime_blend.png
git commit -m "fig(deck): ML coda — net Sharpe by BTC regime (books/ML/regime-blend)"
```

---

### Task 3: The three coda slides in deck.html

**Files:**
- Modify: `docs/presentation/deck.html` (replace the roadmap slide block, currently `<section class="slide">` titled "From a proven edge to a robust one" at ~line 637–680, with Slide A; insert Slides B and C immediately after).

**Interfaces:**
- Consumes: `figures/f_ml_regime_blend.png` (Task 2).
- Produces: three `<section class="slide">` blocks; consumed by Task 4 (render).

- [ ] **Step 1: Replace the roadmap slide with Slide A**

Find the existing block beginning `<h1 class="t">From a proven edge to a robust one</h1>` and replace the whole `<section>…</section>` with:

```html
<section class="slide roomy-rows">
  <div class="hdr">
    <div class="kicker">05 · CLOSE · ML ENHANCEMENT</div>
    <h1 class="t">An ML enhancement layer: systematic evaluation</h1>
    <div class="context">Evaluated end to end, net of cost, on a nested walk-forward — does an ML layer add to the books?</div>
  </div>
  <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 0.24in; margin-top: 0.18in;">
    <div class="col">
      <div class="accent-row"><b>Feature creation &amp; selection</b><br><span>374-feature daily pool (price, funding, on-chain, 5-min microstructure); causal per-fold ICIR selection.</span></div>
      <div class="accent-row" style="margin-top:0.14in;"><b>Model &amp; target</b><br><span>Ridge vs gradient-boosting vs elastic-net; vol-scaled forward-return vs triple-barrier target.</span></div>
    </div>
    <div class="col">
      <div class="accent-row"><b>Sizing &amp; optimisation</b><br><span>Cost-aware convex sizing; regime-conditioned exposure through the production cost model.</span></div>
      <div class="accent-row" style="margin-top:0.14in;"><b>AFML methods</b><br><span>Meta-labeling and triple-barrier labeling, each gated net-of-cost with placebo controls.</span></div>
    </div>
    <div class="col">
      <div class="accent-row" style="border-left-color: var(--pos);"><b>Conclusion</b><br><span>The structural alpha resides in the books. An ML layer functions as a near-orthogonal diversifier, not a replacement.</span></div>
      <div class="accent-row" style="margin-top:0.14in;"><b>Evidence</b><br><span>Best ML config (regime-augmented, IC-filtered ridge): OOS Sharpe 0.64 vs books 0.74 — identical basis: 1,764 days, net of cost @ $25k, nested walk-forward.</span></div>
    </div>
  </div>
  <div class="footer">PRISM · 15</div>
</section>
<section class="slide">
  <div class="hdr">
    <div class="kicker">05 · CLOSE · ML ENHANCEMENT</div>
    <h1 class="t">ML as a near-orthogonal, regime-routed diversifier</h1>
    <div class="context">Net OOS Sharpe by BTC regime — books all-weather, ML fair-weather, the regime-routed blend positive in both</div>
  </div>
  <div class="fig" style="height: 4.0in;"><img src="figures/f_ml_regime_blend.png"></div>
  <div class="cols" style="margin-top: 0.14in;">
    <div class="col"><div class="accent-row"><b>Orthogonal — and real</b><br><span>ML↔books correlation ρ ≈ 0.02 (overlapping OOS days). A shuffled-noise overlay degrades the blend (Sharpe ≈ 0.30), so the diversification is signal, not a sizing effect.</span></div></div>
    <div class="col"><div class="accent-row"><b>Routed by regime</b><br><span>ML weight set by the HMM posterior (favoured in trend, reduced in stress; fixed schedule 0.75/0.50/0.25, not optimised) — the same regime-authority principle the books use. Beats a regime-shuffle placebo (0.86).</span></div></div>
    <div class="col"><div class="accent-row" style="border-left-color: var(--amber);"><b>Bound, stated</b><br><span>Single out-of-sample path with wide confidence bounds; the magnitude is for the forward test to establish. The orthogonality is placebo-validated.</span></div></div>
  </div>
  <div class="footer">PRISM · 16</div>
</section>
<section class="slide roomy-rows">
  <div class="hdr">
    <div class="kicker">05 · CLOSE · NEXT STEPS</div>
    <h1 class="t">Next steps</h1>
    <div class="context">The forward path: a live gate, then the one information lever not yet pulled</div>
  </div>
  <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.3in; margin-top: 0.22in;">
    <div class="col">
      <div class="card pos" style="padding: 0.18in 0.2in;">
        <b>1 · Paper forward test</b>
        <div class="body" style="font-size: 11pt; line-height: 1.45;">The predetermined gate before any capital — the books and the regime-routed blend evaluated live on unseen data. An out-of-sample backtest is necessary but not sufficient.</div>
      </div>
    </div>
    <div class="col">
      <div class="card amber" style="padding: 0.18in 0.2in;">
        <b>2 · Options / implied-volatility data</b>
        <div class="body" style="font-size: 11pt; line-height: 1.45;">Deribit skew and term structure — the one information lever not yet pulled. It targets the regime where the overlay is weakest (downside transitions); IV skew and term structure are forward-looking downside-risk signals the current feature set lacks.</div>
      </div>
    </div>
  </div>
  <div style="margin-top: 0.3in; text-align: center; font-size: 11pt; color: var(--muted);"><b>Drew Verzino · drew.verzino@gmail.com</b></div>
  <div class="footer">PRISM · 17</div>
</section>
```

- [ ] **Step 2: Renumber all footers sequentially (insertion shifted them)**

Run:
```bash
cd /Users/amv10802/Desktop/PRISM
python - <<'PY'
import re
p="docs/presentation/deck.html"; s=open(p).read()
n=[0]
def repl(m):
    n[0]+=1; return f'PRISM · {n[0]}'
s=re.sub(r'PRISM · \d+', repl, s)
open(p,"w").write(s); print("renumbered", n[0], "footers")
PY
```
Expected: prints a footer count (≈ number of `PRISM · N` footers); footers now sequential.

- [ ] **Step 3: Sanity-check the HTML (slide count + figure ref + no stray old title)**

Run:
```bash
cd /Users/amv10802/Desktop/PRISM
grep -c 'class="slide' docs/presentation/deck.html
grep -c 'f_ml_regime_blend.png' docs/presentation/deck.html
grep -c 'From a proven edge to a robust one' docs/presentation/deck.html
```
Expected: slide count increased by 2 vs before (37); `1` figure ref; `0` occurrences of the old roadmap title.

- [ ] **Step 4: Commit**

```bash
cd /Users/amv10802/Desktop/PRISM
git add docs/presentation/deck.html
git commit -m "deck(ml-coda): reframe roadmap into systematic-evaluation slide + add overlay + next-steps slides"
```

---

### Task 4: Re-render the PDF and verify

**Files:**
- Output: `docs/presentation/PRISM_alpha_research.pdf`

- [ ] **Step 1: Render**

Run: `cd /Users/amv10802/Desktop/PRISM/docs/presentation && node render_pdf.mjs`
Expected: no error; `PRISM_alpha_research.pdf` rewritten.

- [ ] **Step 2: Verify page count increased**

Run: `cd /Users/amv10802/Desktop/PRISM && python -c "import pypdf,sys; print(len(pypdf.PdfReader('docs/presentation/PRISM_alpha_research.pdf').pages))" 2>/dev/null || (echo 'pypdf missing; check file mtime/size'; ls -l docs/presentation/PRISM_alpha_research.pdf)`
Expected: page count equals the slide count from Task 3 Step 3 (or, fallback, a freshly-updated non-trivial PDF).

- [ ] **Step 3: Visual check the three coda slides**

Read the rendered coda pages (use the Read tool on `PRISM_alpha_research.pdf` with the relevant page range) and confirm: titles formal and correct, the regime figure renders with readable bars/labels, every number has its basis text, no overflow/clipping.

- [ ] **Step 4: Commit**

```bash
cd /Users/amv10802/Desktop/PRISM
git add docs/presentation/PRISM_alpha_research.pdf
git commit -m "deck(ml-coda): re-render PDF with ML enhancement coda"
```

---

## Self-Review
- **Spec coverage:** Slide A (systematic-evaluation/conclusion) ✓ Task 3; Slide B (orthogonal regime-routed diversifier + figure) ✓ Tasks 2–3; Slide C (next steps) ✓ Task 3; formal/low-citation/every-number-justified ✓ baked into slide copy + Global Constraints; placement main-flow close ✓; figure from committed results ✓ Tasks 1–2; no existing slides changed except roadmap ✓.
- **Placeholder scan:** none — JSON, figure code, and slide HTML are complete.
- **Type/name consistency:** `dataload.load("ml_regime_blend")` ↔ JSON filename; `style.save(fig,"f_ml_regime_blend")` ↔ `figures/f_ml_regime_blend.png` ↔ Slide B `<img src>`; series keys (`books/ml_sleeve/regime_blend` × `overall/btc_up/btc_down`) consistent JSON↔script.
- **Honesty:** no slide claims ML beats books; ML 0.64 < books 0.74 shown; blend bound stated; placebo controls shown.
