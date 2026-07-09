"""Generate docs/presentation/cue_deck.pdf — print version of the PRISM cue deck.

Run: uv run --with reportlab python scripts/presentation/make_cue_deck_pdf.py

Mirrors the interactive cue deck (talking-points voice): 2 prep pages, 15 talk
cards (one per page: point / beats / SAY / SEGUE), Q&A index, 16 landmines,
1 backup page. Light print theme in the PRISM deck identity.
"""
from __future__ import annotations

import re
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, KeepTogether, HRFlowable,
)

# ---------- palette (PRISM deck identity, print-adapted) ----------
INK = HexColor("#0B0D0F")
BLUE = HexColor("#004280")
GOLD = "#8A6A10"          # spoken-number highlight (inline markup)
RED = HexColor("#B0483A")
GREY = HexColor("#5B6770")
LINE = HexColor("#C7CBD1")
POINT_BG = HexColor("#FAF6EA")
KV_BG = HexColor("#EFF3F8")

# ---------- fonts ----------
# Built-in Helvetica covers WinAnsi; Greek/math symbols come from Arial Unicode.
pdfmetrics.registerFont(TTFont("ArialU", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"))
registerFontFamily("ArialU", normal="ArialU", bold="ArialU", italic="ArialU", boldItalic="ArialU")

_SYM = "βραηφπλσ≈→≤≥⅓√−"  # chars missing from WinAnsi -> route to ArialU

def sym(text: str) -> str:
    return re.sub(f"([{_SYM}]+)", r'<font face="ArialU">\1</font>', text)

def n(s: str) -> str:
    """Inline markup for a number the presenter should say aloud (kept unbreakable)."""
    return f'<b><font color="{GOLD}">{s.replace(" ", "&nbsp;")}</font></b>'

# ---------- styles ----------
def st(name, **kw):
    base = dict(fontName="Helvetica", fontSize=10.5, leading=14.5, textColor=INK)
    base.update(kw)
    return ParagraphStyle(name, **base)

S_TAG    = st("tag", fontName="Helvetica-Bold", fontSize=10.5, textColor=BLUE)
S_TIME   = st("time", fontName="Helvetica-Bold", fontSize=10.5, textColor=GREY, alignment=2)
S_H1     = st("h1", fontName="Helvetica-Bold", fontSize=28, leading=32, spaceAfter=6)
S_POINT  = st("point", fontName="Helvetica-Bold", fontSize=16.5, leading=22)
S_BEAT   = st("beat", fontSize=15.5, leading=21, leftIndent=20, firstLineIndent=-20, spaceAfter=12)
S_BEAT_P = st("beatp", fontSize=13, leading=18, leftIndent=16, firstLineIndent=-16, spaceAfter=10)
S_LABEL  = st("label", fontName="Helvetica-Bold", fontSize=9.5, textColor=GREY)
S_SAY    = st("say", fontSize=14.5, leading=19.5)
S_SEGUE  = st("segue", fontName="Helvetica-Bold", fontSize=14.5, leading=19.5, textColor=BLUE)
S_QA_Q   = st("qaq", fontName="Helvetica-Bold", fontSize=16, leading=20, spaceAfter=7)
S_QA_B   = st("qab", fontSize=12.5, leading=17, leftIndent=16, firstLineIndent=-16, spaceAfter=7)
S_KV_K   = st("kvk", fontName="Helvetica-Bold", fontSize=9.5, textColor=GREY)
S_KV_V   = st("kvv", fontSize=12, leading=16.5)
S_KV_VC  = st("kvvc", fontSize=10.5, leading=14.5)   # compact variant for the dense backup page
S_NOTE   = st("note", fontSize=11, leading=15, textColor=GREY)
S_IDX    = st("idx", fontSize=14, leading=20, spaceAfter=4)

W = letter[0] - 100  # frame width at 50pt margins


def P(text, style):
    return Paragraph(sym(text), style)


def header(left: str, right: str):
    t = Table([[P(left, S_TAG), P(right, S_TIME)]], colWidths=[W * 0.62, W * 0.38])
    t.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, LINE),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
    ]))
    return [t, Spacer(1, 12)]


def point_box(text: str):
    t = Table([[P(text, S_POINT)]], colWidths=[W])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), POINT_BG),
        ("LINEBEFORE", (0, 0), (0, -1), 2.5, HexColor(GOLD)),
        ("BOX", (0, 0), (-1, -1), 0.5, LINE),
        ("TOPPADDING", (0, 0), (-1, -1), 12),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
        ("LEFTPADDING", (0, 0), (-1, -1), 14),
        ("RIGHTPADDING", (0, 0), (-1, -1), 14),
    ]))
    return [t, Spacer(1, 16)]


def beat(text: str, warn: bool = False, style=None):
    color = "#B0483A" if warn else "#004280"
    return Paragraph(sym(f'<font color="{color}">•</font>&nbsp;&nbsp;{text}'), style or S_BEAT)


def fmt(sec: int) -> str:
    return f"{sec // 60}:{sec % 60:02d}"


# =====================================================================
# CONTENT — mirrors the interactive cue deck (talking-points voice)
# =====================================================================
TALK = [
    dict(no=1, tag="SLIDE 1 · TITLE", title="Title", t=0,
         point="Set the contract: credibility in one breath, then promise a validation talk. “Built alone, end to end” is the capability claim — say it.",
         beats=[
             ("Who you are — one breath, don't linger: incoming Baruch MFE, CS from Georgia Tech.", False),
             ("PRISM in one sentence: regime-routed, three-book crypto long-short — designed, built, and validated <b>end to end, working alone</b>: data lake to validation suite.", False),
             ("Set expectations out loud: <b>most of the time goes to how it was tested</b>. That's the hook for this room.", False),
         ],
         say=None,
         segue="“It trades three documented behaviors…”"),
    dict(no=2, tag="SLIDE 2 · THREE BOOKS", title="The three books", t=20,
         point="Borrowed edges, honestly credited — your contribution is the combination, and you measured why it works.",
         beats=[
             ("Tell the three behaviors as human stories: people <b>under-react</b> to news (trend rides it) · <b>over-react</b> at extremes (contrarian fades it) · longs <b>pay to hold</b> (carry collects it).", False),
             ("Credit the literature explicitly — “not my discoveries” buys trust for everything after.", False),
             ("The measured fact, not assumed: the books barely correlate — that's what makes combining them worthwhile.", False),
             ("Land the identity early: <b>a diversifier by construction</b> — it frames every number later.", False),
         ],
         say=f"ρ ≈ {n('0.10')} between books · each weak alone, IC ≈ {n('0.05')}",
         segue="Zoom out — “the whole machine in one view.”"),
    dict(no=3, tag="SLIDE 3 · SYSTEM MAP", title="The system, end to end", t=65,
         point="One idea to land: strict causality. Everything else on this slide is just a map.",
         beats=[
             ("Trace the flow left to right in one breath — data → books + regime → combine → size → weekly weights. Don't dwell.", False),
             ("Then stop and plant the flag: <b>nothing in the pipeline ever sees the future</b>. Slow down for this sentence.", True),
             ("Don't unpack the invariant here — the data slide proves it; keep this slide under 30 seconds.", False),
         ],
         say=f"{n('25')}-asset universe · roughly dollar-neutral · gross ≤ {n('2×')}",
         segue="Open the first box — “Before any signal, the data.”"),
    dict(no=4, tag="SLIDE 4 · DATA ESTATE", title="The data estate", t=105,
         point="Hypothesis-driven collection — every dataset answers a question a book asks. Deliver as reasoning, not a vendor list.",
         beats=[
             ("Walk the table top to bottom as requirement → source: trend confirmation (exchange feeds) · dislocation evidence (Coin Metrics, Deribit) · carry (funding cross-section) · execution (in-house lake).", False),
             ("The capability beat: execution required its own collection — <b>a 5-minute lake with order-book depth, built in-house</b>, because realistic cost data at this scale is not commercially available. The pending row (options surface) shows the process is live.", False),
             ("Then the rules, one breath: point-in-time store, every pull logged and dated · <b>exclusion, not repair</b> · nothing derived stored.", False),
             ("Point at the disclosed-gaps line — stated limitations buy trust for every number after.", False),
         ],
         say=f"{n('12')} sources · every pull logged &amp; dated · full inventory in the appendix",
         segue="“On top of that store, every feature runs a gauntlet…”"),
    dict(no=5, tag="SLIDE 5 · FEATURE ENGINEERING", title="Feature engineering", t=155,
         point="Open with the uncomfortable fact — ~330 observations vs hundreds of candidates makes self-deception the default. Everything on the slide follows from it.",
         beats=[
             ("The design logic, one line each: one normalization · <b>lookbacks literature-fixed, never searched</b> — a parameter never optimized can't be overfit · causal by construction.", False),
             ("The admission logic: gates <b>fixed in advance</b> — corr-penalized IC screen, orthogonality at 0.70 — never “does it improve the backtest.”", False),
             ("Say the target line (boxed on-slide): forward <b>cross-sectional returns, 7-day horizons</b>, weekly rebalance — rank IC, <b>no fitted regressions</b> in the books.", False),
             ("Close on the discipline: a candidate that fails any gate is a <b>documented rejection, never retried</b> — the full experiment ledger lives in the repository.", False),
             ("If probed on the 24: <b>5 are options-wired awaiting history</b> (TF 2 / CT 2 / FC 1) — conservative priors, zero weight until data arrives; the backtest edge comes from the other 19.", False),
                      ],
         say=f"orthogonality {n('0.70')} · corr-penalized IC screen · {n('24')} book features",
         segue="“The router in the middle of the map is the regime layer…”"),
    dict(no=6, tag="SLIDE 6 · REGIME", title="Regime classification", t=195,
         point="Kill the “you fit the regime weights” objection before anyone forms it. That's this slide's whole job.",
         beats=[
             ("The HMM in one sentence: reads the market daily, resolves it into trending / choppy / stress.", False),
             ("Say the causality details like they matter, because they do: states <b>self-label</b> (no label switching), posterior uses <b>only past data</b>.", False),
             ("The authority matrix story: <b>fixed from first principles, never fitted</b> — so it's not a searched parameter.", False),
             ("Immediately balance it: the data can still overrule the prior — every cell is gated by causal per-asset skill.", False),
             ("Close with the check, framed as a check: IC ordering independently agrees; trend-in-stress is the one significantly <b>negative</b> cell; <b>the matrix predates this check</b> — say that sentence.", False),
         ],
         say=f"{n('3')} states · matrix never fitted · the one significant cell is negative",
         segue="“So how do three weak books become one portfolio?”"),
    dict(no=7, tag="SLIDE 7 · COMBINATION &amp; SIZING", title="Combination &amp; sizing", t=250,
         point="The core mechanism. SLOW DOWN — if the room remembers one slide, make it this one.",
         beats=[
             ("Start from weakness, plainly: each book alone is near-useless. That honesty sets up the punchline.", False),
             ("The multiplication, as a sentence: regime says <b>who may speak</b> · track record says <b>how loudly</b> · the signal says <b>what</b>.", False),
             ("The punchline is the Fundamental Law: a weak edge taken <b>over a thousand times a year</b> compounds into a real ceiling — then say the honest half: correlated bets shrink the effective count, so realized gross is 1.03.", False),
             ("Sizing philosophy in one line: positions are sized to <b>risk</b>, not conviction — and stress de-risks automatically.", False),
         ],
         say=f"IC ≈ {n('0.05')} · ~{n('1,300')} bets/yr · ceiling ≈ {n('1.8')} → realized gross {n('1.03')}",
         segue="“And every number you'll see is net of costs — here's the model.”"),
    dict(no=8, tag="SLIDE 8 · COSTS", title="Cost model", t=335,
         point="Two messages: the costs are calibrated, not assumed — and you chose the worse number as the headline.",
         beats=[
             ("The impact coefficient came from walking a <b>real order book</b> — say that; it separates you from papers that assume flat bps.", False),
             ("The property that matters: cost grows with size → <b>the Sharpe depends on the capital</b>.", False),
             ("The ladder is one sentence: 1.03 frictionless → 0.80 at $1MM → retail keeps nearly all of it.", False),
             ("Land it: “I headline the $1MM number <b>because it's the conservative one</b>.”", True),
             ("The on-slide note answers the volume objection: fills instant at the close, impact vs daily ADV; re-charged on a realistic <b>8h chunked execution</b> (29% of ADV) → 0.80 → 0.70, 8h VWAP drift ≈ 0 — know the η-convention argument cold (landmine); 2h burst floor 0.51 if pressed.", True),
         ],
         say=f"gross {n('1.03')} → {n('0.80')} at $1MM · η ≈ {n('0.54')}",
         segue="“The only real lever on cost is turnover…”"),
    dict(no=9, tag="SLIDE 9 · OPTIMIZATION", title="Optimization layer", t=375,
         point="The strategy trades when it's paid to, and de-risks by holding less — not by trading more.",
         beats=[
             ("Event-driven cadence: the no-trade band only acts when the signal has moved enough to <b>pay for the trade</b>.", False),
             ("Own the cost rather than defending it: the gross-to-net gap <b>is</b> the trading, and it's inside every number already shown.", False),
             ("Exposure light in stress, heavy in trends — <b>on the slide's card, cut from the script</b>; point, don't read.", False),
             ("The VWAP replay is <b>cut from the talk</b> — it's Q&amp;A-only now (landmine Q8); don't raise it unprompted.", True),
         ],
         say=f"~{n('15×')} one-way/yr · ~{n('24-day')} hold · VWAP replay ≈ {n('−0.06')}",
         segue="Breathe. “So what did all of this produce?”"),
    dict(no=10, tag="SLIDE 10 · HEADLINE", title="Headline", t=400,
         point="The slide the talk is judged on: a statistical tie on Sharpe, a clear win on character. Deliver without flinching.",
         beats=[
             ("Say the three Sharpes plainly, then <b>immediately defuse</b>: at this sample size they're indistinguishable — “I'm not claiming to beat the benchmarks.”", False),
             ("The 0.88 exists — call it what it is (idle-cash carry, not alpha) and lead with 0.80. Volunteering this buys enormous credibility.", False),
             ("<b>PAUSE.</b> Then pivot: the claim is the <b>character</b> — near-zero beta, a third of the drawdown, earned <b>through</b> the 2022 bear, not around it.", True),
             ("The say-once line lives here and nowhere else: “beta-neutral diversifier, <b>not a Sharpe-beating alpha</b>.”", True),
         ],
         say=f"{n('0.80')} vs BTC {n('0.82')} / SPY {n('0.85')} (SE ≈ {n('0.4')}) · MaxDD {n('−25%')} vs {n('−77%')} · β&nbsp;{n('&lt;&nbsp;0.1')}",
         segue="“Here's the strictest test of that claim…”"),
    dict(no=11, tag="SLIDE 11 · WALK-FORWARD", title="Out-of-sample walk-forward", t=455,
         point="2022 is the whole story: the diversification claim met its real test out of sample and held.",
         beats=[
             ("Protocol in one breath: train on the past, trade the next year <b>blind</b>, roll forward. Don't over-explain.", False),
             ("Go straight to 2022 and slow down: <b>positive while bitcoin collapsed</b> — the year the claim had to hold, and it did.", False),
             ("Volunteer the failures before anyone asks — the 2026 stub is negative, and it <b>trails bitcoin in bull years</b>. Unprompted honesty here defuses the whole Q&amp;A.", True),
             ("Frame the takeaway: consistency of <b>sign</b> and bear behavior — not the level of any single fold.", False),
         ],
         say=f"{n('4/5')} folds positive, mean {n('0.64')} · 2022: {n('+0.92')} vs BTC {n('−1.51')} · 2026 YTD {n('−0.17')}",
         segue="“So what in all this is statistically real?”"),
    dict(no=12, tag="SLIDE 12 · PREDICTIVE STATS", title="Predictive statistics", t=515,
         point="Be the strictest critic in the room — lead with what is NOT significant, then give the one thing that is.",
         beats=[
             ("Call the Sharpe marginal yourself, first — before anyone else can.", False),
             ("Alpha is positive but <b>not significant</b> — and R² ≈ 0 means whatever edge exists isn't hidden beta.", False),
             ("Then the real result, delivered with weight: the forecasts <b>rank assets reliably</b> — the quintile spread is the significant, defensible claim.", False),
             ("Bounce-robustness is on-slide now: next-open / 2h-VWAP targets <b>raise</b> the t-stat (3.16 / 3.44) — control and nuance live on the landmine page.", False),
             ("Fat tails / VaR-CVaR: printed on the table, <b>cut from the script</b> — Q&amp;A only.", False),
         ],
         say=f"t ≈ {n('2.0')} marginal · α p ≈ {n('0.11')} n.s. · Q5−Q1 {n('+1.30%/7d')}, t ≈ {n('2.96')} sig. · bounce-robust",
         segue="“And outside crypto's own weather?”"),
    dict(no=13, tag="SLIDE 13 · DIVERSIFICATION", title="Diversifier across macro regimes", t=555,
         point="Switch to the allocator's chair: how does this behave in environments it never trained on?",
         beats=[
             ("Macro buckets: positive everywhere — and <b>name the flat one yourself</b> (rising real yields) before someone finds it.", False),
             ("Resampling survives — but say “marginal, not overwhelming” in your own words. Don't oversell a thin lower tail.", False),
             ("The line that matters for a portfolio person: the return is almost entirely <b>idiosyncratic</b> — it has room next to a 60/40.", False),
         ],
         say=f"bootstrap 95% <b>above zero</b> · CPCV {n('13/15')} · {n('99.8%')} idiosyncratic",
         segue="“The question every modern desk asks: why not ML?” — behind schedule? compress 13–14."),
    dict(no=14, tag="SLIDE 14 · CLOSE", title="Where it goes + the claim", t=595,
         point="Land the claim, show the frontier, and get to “questions” on time. End strong, not rushed.",
         beats=[
             ("Restate the one-line claim from the dark band, slowly — it's the sentence they should leave with.", False),
             ("Three directions, one line each. The interesting confession: <b>the ceiling is data, not technique</b> — that's why richer information is direction #1.", False),
             ("Discipline to the last sentence: the live paper forward test is <b>the gate before any capital</b>.", False),
             ("The pitch line, once: <b>“how I do research — causal by construction, costed honestly, validated before believed.”</b>", False),
             ("“Thank you — I'm happy to take questions” by ~10:50. Don't add material — early is the plan.", True),
         ],
         say=f"comparable return · {n('⅓')} the drawdown · positive through the bear",
         segue="[advance] to the thank-you slide — it stays up through Q&amp;A."),
    dict(no=15, tag="SLIDE 15 · THANK YOU", title="Thank you", t=660,
         point="Advance on the final sentence and stop talking. The slide holds the room through Q&A.",
         beats=[
             ("Contact line and appendix pointers are on screen — nothing to present.", False),
             ("If asked about ML, flip to the appendix learned-layer slides; books and source inventory are also one flip away.", False),
         ],
         say=None,
         segue="Q&A to 15:00 — landmine pages follow."),
]

QA = [
    ("Lookahead?", "“Where's the lookahead?”", [
        f"<b>I caught one myself</b> — universe-selection lookahead (end-of-sample IC curation). Fix + proper alt costs roughly halved the inflated Sharpe (~{n('1.7 → 0.80')} net).",
        f"CPCV {n('13/15')}, bootstrap above zero — but I flag it's a <b>marginal edge</b>.",
        "Further check: ML net-of-cost on all books <b>doesn't replace them</b> — a curve fit would have shown up there.",
        "Paper-only before the forward test."]),
    ("Only 0.80?", "“Only a 0.80 Sharpe?”", [
        f"Net of real $1MM costs, market-neutral, <b>near-zero beta, through a −77% bitcoin bear</b> — comparable to BTC {n('0.82')} / SPY {n('0.85')}, statistically indistinguishable.",
        "The point is the <b>diversification character</b>, not the ratio.",
        "A materially higher figure at this sample size would likely reflect <b>overfitting</b>.",
        f"Not a short-vol profile: weekly skew {n('+6.4')} (positive), tails via VaR/CVaR — the opposite of a carry-blowup shape."]),
    ("0.88 / idle cash?", "“What's the 0.88 / idle-cash carry?”", [
        "Margin positions leave most NAV idle → it can earn the short risk-free rate instead of zero. <b>Cash-accounting overlay, not signal alpha</b> — computed outside the P&amp;L so the core backtest stays a pure trading-edge measure.",
        f"Lifts Sharpe {n('0.80 → 0.88')}, CAGR {n('+19.2% → +22.4%')}.",
        f"I lead with 0.80: ~{n('0.08')} of it is risk-free carry — “we beat BTC on Sharpe” does not survive that adjustment."]),
    ("Significant?", "“Is it actually significant?”", [
        f"Time-series Sharpe <b>borderline</b> (t ≈ {n('2.0')}); alpha <b>not</b> (p ≈ {n('0.11')}).",
        f"The significant result is <b>cross-sectional</b>: Q5−Q1, t ≈ {n('2.96')} — the forecasts rank assets reliably, and the spread is <b>bounce-robust</b> (next-open t {n('3.16')} · 2h-VWAP t {n('3.44')}). <b>That's the defensible claim.</b>"]),
    ("Universe cherry-picked?", "“Why these assets — cherry-picked universe? How many actually trade?”", [
        "<b>Candidate set is instrument-defined:</b> a perp tradable from a US retail account (Coinbase CFM + Kraken Futures) — that's what makes the book long-short-able at all.",
        "<b>A per-asset IC screen admits 18 of the 25 to trade — in-sample at selection time, disclosed.</b>",
        "Why it isn't fatal: membership is <b>soft</b> — expanding-window causal IC curation re-decides every book-asset weight weekly, floored at zero, so a wrong admit de-weights itself out (the audit made this point-in-time).",
        "No-screen wider set degraded on the old basis (IC dilution) — I quote the direction, not the level. Rerunning it on the honest basis is a fair ask; it's on my list."]),
    ("Impact vs ADV?", "“Impact divides by daily ADV but you fill at the close — understated?”", [
        f"<b>ADV is the calibration's normalization, not a liquidity assumption</b> — η = {n('0.543')} back-solved from <b>instantaneous walks of real book depth</b>, which is harsher than working the order.",
        f"Re-charged on the realistic mode: impact vs realized <b>8h chunked-execution volume</b> (median {n('29%')} of ADV), η held fixed — still conservative (a window-calibrated η would be smaller by construction).",
        f"Result: +{n('10')} bps/trade |dw|-wtd (majors ~{n('1.5')}, alts ~{n('13')}) → Sharpe {n('0.80 → 0.70')}, CAGR {n('19.5% → 15.8%')} (replay basis). 2h burst double-penalty floor: {n('0.51')}. Honest bracket: truth between {n('0.80')} and {n('0.70')}.",
        "Volunteer if probed: the measured window is the post-close UTC session (live rebalances run Fri 16–18 ET), and at these cost levels the no-trade band would trade less — the overlay overstates the drag. Real message: <b>impact bites on the alt legs</b>, consistent with the capacity story."]),
    ("Bounce?", "“Couldn't the Q5−Q1 spread just be bid-ask bounce?”", [
        f"No — it gets <b>stronger</b> under bounce-robust targets: close→close {n('+1.30%')} (t {n('2.96')}) · next-open {n('+1.50')} (t {n('3.16')}) · 2h-VWAP on real 5m data {n('+1.55')} (t {n('3.44')}), all monotone.",
        f"Matched-coverage control: close→close on exactly the VWAP-covered cells = {n('+1.60')} (t {n('3.49')}) — the pure price-definition effect is ~{n('0.05')} pts, negligible. Bounce would predict the <b>opposite</b>.",
        "Nuance if pushed: the cross-sectional edge is in ranking the <b>alts</b> — BTC/ETH/SOL among themselves ≈ 0 under every definition; also why impact-at-size falls on the alt legs."]),
    ("Survivorship?", "“How did you handle survivorship bias?”", [
        "<b>Two clean layers:</b> universe enters <b>point-in-time by listing date</b> (staggered), and selection is <b>causal</b> (IC curation past-only — the audit fix).",
        "<b>Honest caveat:</b> candidate set = names liquid enough to trade today → mid-sample total failures (<b>LUNA, FTT</b>) aren't in it. Residual survivorship bias, acknowledged directly.",
        "Impact limited: book is <b>long-short, beta-neutral</b> — a short leg would have <b>benefited</b> from those collapses, so excluding them isn't a clean tailwind.",
        "Delisting-inclusive crypto universe isn't retail-available — documented limitation, not hidden."]),
    ("Did you try ML?", "“Did you try ML?”", [
        f"Yes. Net-of-cost on a nested walk-forward it <b>does not replace the books</b> — earns its place only as a near-orthogonal diversifier (ρ ≈ {n('0.02')}), and even that is {n('3/5')} folds, not holdout-ready.",
        "<b>The null is informative:</b> the books' edge is structural, not a hidden curve fit."]),
    ("Turnover huge?", "“Turnover looks huge.”", [
        f"~{n('15×')} one-way, ~{n('24d')} hold. The {n('1.03 → 0.80')} gap is that cost, already inside every number.",
        "Cost-aware optimization = <b>#1 roadmap item</b>."]),
    ("Fill price?", "“What fill price do you assume?”", [
        "Baseline marks at daily close; ½-spread + √-impact already price the deviation from that close.",
        f"<b>Timing replay (window VWAP, real 5m data, 99% coverage):</b> realistic <b>8h chunked window</b> → drift statistically zero ({n('−0.02')} Sharpe); tight <b>2h window</b> → ~{n('6 bps')}/trade adverse (~{n('183 bps')}/yr, {n('−0.06')}).",
        "Short-window slippage consistently <b>adverse</b> (momentum continues during execution) → confirms the window is causally placed. Full-day lag ≈ −0.07 upper bound.",
        "No extra σ-buffer stacked: the 5m replay already embeds vol-driven adverse selection (κ·σ would double-count; implied an absurd ~24%/yr).",
        "<b>Bottom line: edge doesn't hinge on catching the exact print.</b>"]),
    ("β &lt; 0.1 every year?", "“Is beta really under 0.1 in every year?”", [
        f"<b>No</b> — that's the full-sample number. Year-by-year it's noisier: BTC beta {n('&lt; 0.1')} in every fold; SPY beta similarly small but reaches {n('0.17')} in 2023 on one fold's worth of data."]),
    ("DSR / PBO?", "“Deflated Sharpe / PBO?”", [
        "<b>Retired as gates</b> — DSR was mis-specified (used CPCV path dispersion as the SE); PBO sat at a structural floor. Both uninformative.",
        f"<b>Walk-forward is the trust anchor:</b> {n('4/5')} folds positive, mean {n('0.64')}, 2026 stub negative — reported as-is."]),
    ("Matrix fit to data?", "“Is the regime matrix fit to the data?”", [
        "First-principles structure is <b>fixed</b>; per-cell weights are <b>causal per-asset IC</b>, expanding-window, floored at 0 → can't over-fit the full backtest. Matrix only sets a ceiling; a wrong prior self-corrects.",
        "<b>If pushed on the ordering:</b> the on-slide descriptive check — each book's IS IC by regime independently follows its authority ordering; TF's stress IC (the one sig. cell) is negative. <b>A check, not the fitting procedure.</b>",
        "I don't fit it: that would reintroduce the free-parameter risk this design exists to avoid."]),
    ("Parameter tuning?", "“How did you choose these parameters — why 7 &amp; 21-day?”", [
        "<b>Almost none are free, by design.</b>",
        "<b>1 — Literature-standard, fixed a priori:</b> momentum lookbacks (Moskowitz 2012, Jegadeesh–Titman 1993, Han et al 2024), Parkinson vol (1980), Carver sizing (2015), Ledoit–Wolf (2004), 3-state HMM (Hamilton 1989, Nystrup 2016), BOCPD (Adams–MacKay 2007). <b>Not grid-searched for Sharpe.</b>",
        "<b>2 — Mechanically derived:</b> IC windows W<sub>min</sub> = 3×horizon; Butterworth cutoff = 3×refit; LW window from T/N; BOCPD hazard 1/252; DD exponent 1.5 (Chassang 2019).",
        "<b>3 — First-principles, LOCKED:</b> the authority matrix — never fitted, cells gated by causal IC.",
        "<b>What WAS data-driven (disclosed):</b> which signals survive — orthogonality gate + per-book IC, not a Sharpe search (killed: 63d TSMOM, XSMOM 21d).",
        f"The one empirically calibrated number: cost η = {n('0.543')}, back-solved on a real Binance order-book walk (Almgren 2005)."]),
    ("Why arithmetic?", "“Why arithmetic returns?”", [
        "Realized-ROI convention; it lifts the <b>benchmarks at least as much as me</b> → conservative, not number-shopping."]),
    ("Risk controls?", "“Risk controls / drawdown cap?”", [
        f"<b>Always-on:</b> vol-targeting · hard caps ({n('30%')}/asset · gross = long+short ≤ {n('2×')} NAV · net = long−short ≈ 0) · Ledoit-Wolf de-diversification · regime-conditional exposure scaling (realized ~{n('25%')} of book in stress; template scalar {n('0.40')}).",
        "Convex drawdown overlay + circuit breakers <b>exist but aren't active</b> in the reported numbers → no hard DD cap on them; headline is the conservative, un-overlaid basis. Overlay can be enabled if tail protection &gt; Sharpe."]),
    ("Worst case?", "“Bootstrap / worst case?”", [
        f"{n('10k')} stationary block-bootstrap; 95% interval <b>above zero</b>.",
        "Survives resampling but the lower tail is thin — <b>real but marginal</b>."]),
    ("How current?", "“How current are these numbers?”", [
        f"Results basis pinned at <b>Jun 14</b> (n={n('332')}); the OOS fold is refreshed <b>through Jul 9</b> and the slide says so.",
        f"Checked by re-running the full pipeline through last week: PRISM {n('0.80')}, BTC {n('0.79')}, SPY {n('0.83')} — same statistical tie (SE ≈ {n('0.4')}); the ordering wobbling inside the noise is the point.",
        "I didn't re-base the deck for a two-week extension."]),
    ("Capacity?", "“Capacity?”", [
        f"$1MM = conservative headline (≈ {n('12 bps')} one-way); retail ≤ $25K near-frictionless.",
        "Formal capacity/scaling study above $1MM is <b>on the roadmap</b>."]),
    ("Other side of the trade?", "“Who's on the other side of your trades?”", [
        f"<b>Structural retail flow, not other quant desks:</b> leveraged longs paying funding ~{n('9 days in 10')} (carry) · forced liquidation cascades and panic (contrarian) · under-reaction to confirmed news in a retail-dominated market (trend).",
        "Perp funding mechanics make the carry leg <b>structural</b>.",
        "Honest caveat: behavioral edges decay — that's why the forward test gates capital and richer data is roadmap #1."]),
    ("Running live?", "“Is anything running live right now?”", [
        f"The <b>paper-trading infrastructure</b> — weekly rebalances, monitoring, kill-switch discipline — has been running since {n('Jan 2026')} on the retail-scale config.",
        "The <b>$1MM realistic spec presented today now enters that same forward test</b> — the gate before any capital.",
        f"Most recent OOS evidence is already on slide 11: the partial 2026 fold is {n('−0.17')} (refreshed through Jul 9) — reported as-is rather than waiting for a friendlier stub."]),
    ("What breaks at scale?", "“What breaks first as you scale?”", [
        "<b>The alt legs.</b> Impact is size-convex (√ of order/ADV) and alt depth is a fraction of the majors' — scaling forces concentration into BTC/ETH.",
        "That bleeds exactly the <b>cross-sectional breadth</b> the Fundamental Law argument depends on.",
        f"Quantified: {n('1.03')} gross → {n('0.80')} @$1MM → {n('0.59')} @$10MM. Cost-aware optimization + capacity study = roadmap #3."]),
]

ANCHORS = [
    ("SHARPE", f"{n('0.80')} net $1MM (gross {n('1.03')}) · {n('0.88')} w/ idle-cash · BTC {n('0.82')} · SPY {n('0.85')} → <b>indistinguishable</b> (SE ≈ {n('0.4')}, n={n('332')} wk)"),
    ("RISK", f"MaxDD {n('−25%')} (BTC {n('−77%')}) · |β| {n('&lt; 0.1')} full-sample (per-fold up to {n('0.17')})"),
    ("SCOPE", f"{n('25')}-asset universe ({n('18')} traded) · 2020–2026"),
    ("WFCV", f"{n('4/5')} folds +, mean {n('0.64')} · 2022 {n('+0.92')} vs BTC {n('−1.51')} · 2026 YTD {n('−0.17')}"),
    ("RESAMPLE", f"bootstrap 95% <b>above zero</b> · CPCV {n('13/15')}"),
    ("ALPHA", f"α {n('+17.4%')} / {n('+20.1%')} vs BTC/SPY (p ≈ {n('0.11')} <b>n.s.</b>) · Q5−Q1 {n('+1.30%/7d')} (t ≈ {n('2.96')} <b>sig.</b>)"),
    ("CHARACTER", f"{n('99.8%')} idiosyncratic · turnover ~{n('15×')} one-way (~{n('24d')} hold)"),
    ("LAW", f"per-book IC ≈ {n('0.05')} · ρ ≈ {n('0.10')} · ~{n('1,300')} bets/yr · ceiling ≈ {n('1.8')} → realized gross {n('1.03')}"),
    ("ML", f"ρ ≈ {n('0.02')} · blend {n('1.00')} vs books {n('0.74')} · {n('3/5')} folds"),
]

BACKUP = [
    ("BOOK SIGNALS", f"TSMOM {n('7d + 21d')} (2× long-side prior); OI mom {n('14d')}; vol-dispersion. Moskowitz–Ooi–Pedersen 2012, Jegadeesh–Titman 1993, Han/Kang/Ryu 2024. <i>Ablated:</i> 63d TSMOM, XSMOM 21d."),
    ("IC ESTIMATION", f"Feature-screen horizons TF {n('14d')} / CT {n('21d')} / FC {n('7d')} (routing IC {n('7d')} uniform); windows {n('63/84/70d')}; W<sub>min</sub> = 3×horizon, W<sub>max</sub> = 1.5×W; shrinkage λ = {n('0.30')} within / {n('0.20')} cross; refit {n('21d')}; Butterworth 13wk (= 3×refit), order 2; EWMA span {n('252')}."),
    ("REGIME HMM", f"3 states; diagonal Gaussian on [daily ret, 30d vol, 20d autocorr]; monthly refit, 2-yr rolling, {n('20')} restarts; variance-sorted. Hamilton 1989, Nystrup 2016."),
    ("MATRIX M", f"9 scalars: TF {n('1.20/0.50/0.30')}, CT {n('0.60/1.10/1.20')}, FC {n('0.90/1.00/0.80')}. First-principles, <b>LOCKED</b>."),
    ("CADENCE", f"BOCPD hazard {n('1/252')}, alarm π* = {n('0.80')} (Adams–MacKay 2007); CUSUM {n('0.05')}; rebalance band {n('2%')} NAV."),
    ("SIZING / RISK", f"Parkinson 21d (1980); Carver inverse-vol (2015); Ledoit–Wolf 30d/60d (2004); caps {n('30%')} + {n('2×')}; DD<sub>max</sub> {n('−35%')}, exp {n('1.5')} (Chassang 2019), floor 0.10."),
    ("COST", f"η = {n('0.543')} on real Binance depth (Almgren 2005; Tóth 2011); ½-spread (Abdi–Ranaldo 2017); venue fees."),
    ("VALIDATION", "CPCV N=6 / k=2; WFCV purge 1wk / embargo 2wk (López de Prado 2018)."),
]

END_T = 660  # ~11:00

# =====================================================================
# BUILD
# =====================================================================
story = []

# ---- prep page 1: timing & frame + four points ----
story += header("PRISM CUE DECK · PREP", "~11:00 TALK + ~4:00 Q&amp;A · HARD 15:00")
story.append(P("Timing &amp; frame", S_H1))
story.append(Spacer(1, 8))
story += point_box(f"Script ≈ {n('1,620')} words → done ≈ {n('10:50')}; ending early is deliberate — the surplus is Q&A. Hard slot {n('15:00')}.")
for text, warn in [
    (f"<b>Checkpoints:</b> slide 6 by {n('3:15')} · slide 10 by {n('6:40')} · slide 13 by {n('9:15')} · done {n('~10:50')}.", False),
    ("<b>Slow slides:</b> 7 · 10 · 11 get the reclaimed time — deliberate pace, don't add material.", False),
    ("<b>Behind at slide 12?</b> Compress 13–14 to each slide's closing sentence.", True),
    ("<b>Audience &amp; goal:</b> quant PMs at top funds — near-pitch; goal = <b>interview / offer</b>. The rigor IS the pitch — never soften a hedge. <b>The Q&amp;A is where you get hired.</b>", True),
    ("<b>Frame:</b> lead with <b>diversification character</b> + <b>research process</b> — not a Sharpe headline.", False),
    ("<b>Deck:</b> 23 pages — narrate 1–14, thank-you 15 up for Q&amp;A, appendix 16–23 silent.", False),
    ("<b>Trimmed-for-time detail</b> (84d MVRV window, VWAP replay, cost ladder, FF5/PCA shares, ML pipeline stages) = Q&amp;A material — on the landmine pages.", False),
]:
    story.append(beat(text, warn, style=S_BEAT_P))
story.append(Spacer(1, 14))
story.append(P("Four points to volunteer first", S_H1))
story.append(Spacer(1, 8))
for text in [
    f"{n('0.80')} vs BTC {n('0.82')} / SPY {n('0.85')} = <b>statistical tie</b> (SE ≈ 0.4) — lead with character: β ≈ 0, ⅓ the drawdown, positive through the bear.",
    f"Time-series Sharpe <b>borderline</b> (t ≈ {n('2.0')}); α <b>not sig.</b> (p ≈ {n('0.11')}); the significant result is <b>cross-sectional</b> (Q5−Q1, t ≈ {n('2.96')}, bounce-robust).",
    "Bootstrap clears zero but the lower tail is thin — <b>edge is real but marginal</b>.",
    f"Actively-trading &amp; cost-sensitive: ~{n('0.23')} Sharpe of cost baked in (1.03 → 0.80); 2026 YTD negative; trails BTC in bulls.",
]:
    story.append(beat(text, style=S_BEAT_P))
story.append(PageBreak())

# ---- prep page 2: anchor numbers ----
story += header("PRISM CUE DECK · PREP", "ANCHOR NUMBERS")
story.append(P("Anchor numbers <font size='11' color='#5B6770'>(don't flub)</font>", S_H1))
story.append(Spacer(1, 10))
rows = [[P(k, S_KV_K), P(v, S_KV_V)] for k, v in ANCHORS]
t = Table(rows, colWidths=[W * 0.17, W * 0.83])
t.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, -1), KV_BG),
    ("BOX", (0, 0), (-1, -1), 0.5, LINE),
    ("LINEBELOW", (0, 0), (-1, -2), 0.4, LINE),
    ("TOPPADDING", (0, 0), (-1, -1), 6),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
]))
story.append(t)
story.append(Spacer(1, 10))
story.append(P("Arithmetic returns, rf = 0 · net of $1MM cost · DSR &amp; PBO retired — walk-forward is the OOS gate.", S_NOTE))
story.append(PageBreak())

# ---- talk cards: one per page (SAY/SEGUE are pinned to the page bottom in footer()) ----
FRAME_TOP = letter[1] - 46  # 746

def _h(f, width=None):
    return f.wrap(width or W, 10_000)[1]

for i, c in enumerate(TALK):
    nxt = TALK[i + 1]["t"] if i + 1 < len(TALK) else END_T
    head_right = f"START @ {fmt(c['t'])} · NEXT @ {fmt(nxt)}"
    title_markup = f"<font color='#004280'>S{c['no']}</font>&nbsp;&nbsp;{c['title']}"

    # measure the card (fresh copies) to spread leftover space between beats
    fixed = (_h(header(c["tag"], head_right)[0]) + 14
             + _h(P(title_markup, S_H1)) + 10
             + _h(point_box(c["point"])[0]) + 16)
    beats_h = sum(_h(beat(t, w)) + S_BEAT.spaceAfter for t, w in c["beats"])
    seg_h = _h(Paragraph(sym(c["segue"]), S_SEGUE), W - 62)
    pinned_top = 58 + seg_h + 10
    if c["say"]:
        pinned_top += _h(Paragraph(sym(c["say"]), S_SAY), W - 62) + 10
    usable = FRAME_TOP - pinned_top - 24
    n_gaps = max(1, len(c["beats"]) - 1)
    spread = max(0.0, min(26.0, (usable - fixed - beats_h) / n_gaps))

    story += header(c["tag"], head_right)
    story.append(P(title_markup, S_H1))
    story.append(Spacer(1, 10))
    story += point_box(c["point"])
    for k, (text, warn) in enumerate(c["beats"]):
        if k:
            story.append(Spacer(1, spread))
        story.append(beat(text, warn))
    story.append(PageBreak())

# ---- Q&A index ----
story += header("PRISM CUE DECK · Q&amp;A", "UNTIL 15:00")
story.append(P("Q&amp;A — landmines", S_H1))
story.append(Spacer(1, 10))
half = (len(QA) + 1) // 2
idx_rows = []
for r in range(half):
    left = f"<b><font color='#B0483A'>Q{r + 1}</font></b>&nbsp;&nbsp;{QA[r][0]}"
    right = ""
    if r + half < len(QA):
        right = f"<b><font color='#B0483A'>Q{r + half + 1}</font></b>&nbsp;&nbsp;{QA[r + half][0]}"
    idx_rows.append([P(left, S_IDX), P(right, S_IDX)])
t = Table(idx_rows, colWidths=[W / 2, W / 2])
t.setStyle(TableStyle([
    ("TOPPADDING", (0, 0), (-1, -1), 4),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ("LEFTPADDING", (0, 0), (-1, -1), 0),
]))
story.append(t)
story.append(Spacer(1, 12))
story.append(P("Answers follow in order, Q1–Q19. Crisp version first; expand only if pressed.", S_NOTE))
story.append(PageBreak())

# ---- landmines (flow, ~2-3 per page) ----
story += header("PRISM CUE DECK · Q&amp;A LANDMINES", "CRISP ANSWERS")
for k, (short, q, bullets) in enumerate(QA):
    block = [P(f"<font color='#B0483A'>Q{k + 1}</font>&nbsp;&nbsp;{q}", S_QA_Q)]
    for b in bullets:
        block.append(Paragraph(sym(f'<font color="#5B6770">•</font>&nbsp;&nbsp;{b}'), S_QA_B))
    story.append(KeepTogether(block))
    if k < len(QA) - 1:
        story.append(Spacer(1, 8))
        story.append(HRFlowable(width="100%", thickness=0.5, color=LINE))
        story.append(Spacer(1, 8))
story.append(PageBreak())

# ---- backup ----
story += header("PRISM CUE DECK · BACKUP", "DO NOT VOLUNTEER")
story.append(P("Parameter sourcing <font size='11' color='#5B6770'>(sourcing for any single number)</font>", S_H1))
story.append(Spacer(1, 10))
rows = [[P(k, S_KV_K), P(v, S_KV_VC)] for k, v in BACKUP]
t = Table(rows, colWidths=[W * 0.17, W * 0.83])
t.setStyle(TableStyle([
    ("LINEBELOW", (0, 0), (-1, -2), 0.4, LINE),
    ("TOPPADDING", (0, 0), (-1, -1), 6),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ("LEFTPADDING", (0, 0), (-1, -1), 0),
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
]))
story.append(t)
story.append(Spacer(1, 10))
story.append(P("Spec §11 (Parameter Budget) is the authoritative table.", S_NOTE))

# ---- doc ----
TALK_FIRST_PAGE = 3  # pages 3..17 hold the 15 talk cards (asserted after build)

def _pin(canvas, label, text, style, y):
    """Draw a labelled paragraph at absolute y; return its height."""
    p = Paragraph(sym(text), style)
    _, h = p.wrap(W - 62, 160)
    p.drawOn(canvas, 112, y)
    lab = Paragraph(label, S_LABEL)
    _, lh = lab.wrap(56, 30)
    lab.drawOn(canvas, 50, y + h - lh)
    return h

def footer(canvas, doc):
    canvas.saveState()
    i = canvas.getPageNumber() - TALK_FIRST_PAGE
    if 0 <= i < len(TALK):  # pin SAY/SEGUE to the bottom of each talk page
        c = TALK[i]
        y = 58
        y += _pin(canvas, "SEGUE", c["segue"], S_SEGUE, y) + 10
        if c["say"]:
            y += _pin(canvas, "SAY", c["say"], S_SAY, y) + 10
        canvas.setStrokeColor(LINE)
        canvas.setLineWidth(0.7)
        canvas.line(50, y, letter[0] - 50, y)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(GREY)
    canvas.drawString(50, 32, "PRISM cue deck — ~11:00 talk + ~4:00 Q&A · checkpoints S6 3:15 · S10 6:40 · S13 9:15")
    canvas.drawRightString(letter[0] - 50, 32, f"{canvas.getPageNumber()}")
    canvas.restoreState()

OUT = str(Path(__file__).resolve().parents[2] / "docs" / "presentation" / "cue_deck.pdf")
doc = BaseDocTemplate(
    OUT,
    pagesize=letter, leftMargin=50, rightMargin=50, topMargin=46, bottomMargin=52,
    title="PRISM Cue Deck", author="Drew Verzino",
)
frame = Frame(50, 52, letter[0] - 100, letter[1] - 98, id="main")
doc.addPageTemplates([PageTemplate(id="page", frames=[frame], onPage=footer)])
doc.build(story)
print("built OK")

# ---- structure check: every talk card must own exactly its page ----
try:
    from pypdf import PdfReader
except ImportError:
    print("pypdf not installed — skipped structure check")
else:
    r = PdfReader(OUT)
    for i in range(len(TALK)):
        norm = re.sub(r"\s+", "", r.pages[TALK_FIRST_PAGE - 1 + i].extract_text() or "")
        assert f"SLIDE{i + 1}·" in norm, f"talk card {i + 1} is not on page {TALK_FIRST_PAGE + i}"
    print(f"structure check OK — {len(r.pages)} pages, talk cards on pages {TALK_FIRST_PAGE}-{TALK_FIRST_PAGE + len(TALK) - 1}")
