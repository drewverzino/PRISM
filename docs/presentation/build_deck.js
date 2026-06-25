/* PRISM alpha-research video deck — strategy thesis first, progressively granular empirics.
 * 16:9 (13.33" x 7.5"). Native slide headers everywhere; figures are exact-canvas,
 * title-less PNGs placed under a uniform header bar. Numbers: NUMBERS_PROVENANCE.md.
 * Build: node build_deck.js  ->  PRISM_alpha_research.pptx
 */
const pptxgen = require("pptxgenjs");

const INK = "1F2937", ACCENT = "1A56DB", MUTED = "6B7280", PANEL = "F9FAFB",
      GRID = "E5E7EB", POS = "0E9F6E", NEG = "D03801", BTC = "F7931A",
      DARK = "0E1733", ICE = "CADCFC", WHITE = "FFFFFF";
const W = 13.333, H = 7.5;
const FONT = "Helvetica Neue";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.author = "Drew Verzino";
pres.title = "PRISM — Regime-Conditional Multi-Book Crypto Long-Short";

let pageNum = 0;
function footer(slide, dark = false) {
  pageNum += 1;
  slide.addText(`PRISM · Baruch MFE Fundamentals of Alpha Research · ${pageNum}`, {
    x: W - 5.2, y: H - 0.34, w: 5.0, h: 0.28, align: "right",
    fontSize: 9, color: dark ? ICE : MUTED, fontFace: FONT,
  });
}

function header(slide, kicker, title, context) {
  if (kicker) {
    slide.addText(kicker, {
      x: 0.45, y: 0.22, w: 8.0, h: 0.28, fontSize: 11, bold: true,
      color: ACCENT, fontFace: FONT, charSpacing: 3, margin: 0,
    });
  }
  slide.addText(title, {
    x: 0.45, y: kicker ? 0.50 : 0.30, w: W - 1.0, h: 0.52, fontSize: 23,
    bold: true, color: INK, fontFace: FONT, margin: 0,
  });
  if (context) {
    slide.addText(context, {
      x: 0.45, y: kicker ? 1.04 : 0.86, w: W - 1.0, h: 0.36, fontSize: 11,
      color: MUTED, fontFace: FONT, margin: 0,
    });
  }
}

function figSlide(figPath, kicker, title, context, notes) {
  const slide = pres.addSlide();
  slide.background = { color: WHITE };
  header(slide, kicker, title, context);
  slide.addImage({
    path: figPath,
    x: 0.37, y: 1.52, w: 12.6, h: 5.5,
    sizing: { type: "contain", w: 12.6, h: 5.5 },
  });
  footer(slide);
  slide.addNotes(notes);
  return slide;
}

function statCard(slide, x, y, w, h, value, label, color = ACCENT) {
  slide.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: PANEL }, line: { color: GRID, width: 1 } });
  slide.addShape(pres.shapes.RECTANGLE, { x, y, w: 0.07, h, fill: { color } });
  slide.addText(value, { x: x + 0.18, y: y + 0.12, w: w - 0.3, h: h * 0.52, fontSize: 32, bold: true, color: INK, fontFace: FONT, margin: 0, valign: "middle" });
  slide.addText(label, { x: x + 0.18, y: y + h * 0.60, w: w - 0.3, h: h * 0.36, fontSize: 11, color: MUTED, fontFace: FONT, margin: 0, valign: "top" });
}

/* ================================================================ 1 · TITLE */
{
  const s = pres.addSlide();
  s.background = { color: DARK };
  s.addText("PRISM", { x: 0.8, y: 1.25, w: 11.7, h: 1.05, fontSize: 60, bold: true, color: WHITE, fontFace: FONT, charSpacing: 4, margin: 0 });
  s.addText("A regime-conditional, three-book crypto long-short strategy", {
    x: 0.8, y: 2.35, w: 11.7, h: 0.55, fontSize: 24, color: ICE, fontFace: FONT, margin: 0 });
  s.addText("Strategy thesis · signal construction · costs · portfolio construction · empirical evidence · robustness · limitations", {
    x: 0.8, y: 2.95, w: 11.0, h: 0.45, fontSize: 13, italic: true, color: "8FA3CC", fontFace: FONT, margin: 0 });

  const chips = [
    ["32", "research sessions"],
    ["183", "logged experiments"],
    ["6", "validation gates"],
    ["LIVE", "forward test (paper)"],
  ];
  chips.forEach(([v, l], i) => {
    const cx = 0.8 + i * 3.05;
    s.addShape(pres.shapes.RECTANGLE, { x: cx, y: 4.15, w: 2.75, h: 1.25, fill: { color: "16224A" }, line: { color: "2A3B6E", width: 1 } });
    s.addText(v, { x: cx, y: 4.27, w: 2.75, h: 0.6, fontSize: 30, bold: true, align: "center", color: v === "LIVE" ? "5EEAD4" : WHITE, fontFace: FONT, margin: 0 });
    s.addText(l, { x: cx, y: 4.88, w: 2.75, h: 0.4, fontSize: 11.5, align: "center", color: "8FA3CC", fontFace: FONT, margin: 0 });
  });
  s.addText("Drew Verzino · Baruch MFE · Fundamentals of Alpha Research", {
    x: 0.8, y: 6.35, w: 11.7, h: 0.4, fontSize: 14, color: ICE, fontFace: FONT, margin: 0 });
  footer(s, true);
  s.addNotes(
    "PRISM is a systematic crypto long-short strategy I built and validated over thirty-two documented research sessions. " +
    "In the next nine minutes I'll walk through the strategy thesis, how the signals and portfolio are constructed, what it costs to trade, " +
    "and then work progressively deeper into the empirical evidence — from headline results down to information coefficients and t-statistics — " +
    "including a lookahead bug I found in my own pipeline and the haircut that followed. " +
    "The strategy is paper trading live today, and every number cites its source."
  );
}

/* ============================================================== 2 · THESIS */
{
  const s = pres.addSlide();
  s.background = { color: WHITE };
  header(s, "STRATEGY", "Thesis: signal families have regime-dependent edge",
    "Route authority to the book with theoretical edge in the current regime — instead of blending everything with static weights");

  const bullets = [
    ["Trend-following pays in directional markets and bleeds in chop.", true],
    ["Contrarian signals (on-chain valuation, funding extremes, liquidation cascades) pay at emotional extremes — which cluster in chop and stress.", true],
    ["Funding carry is regime-agnostic income with crash risk in stress.", true],
    ["So: classify the regime probabilistically, scale each book's authority by a fixed scalar matrix, and let realized IC route within books.", false],
  ];
  s.addText(bullets.map(([t, br]) => ({ text: t, options: { bullet: { code: "2022" }, breakLine: br, paraSpaceAfter: 10 } })), {
    x: 0.55, y: 1.85, w: 6.3, h: 3.5, fontSize: 14.5, color: INK, fontFace: FONT, valign: "top" });

  s.addShape(pres.shapes.RECTANGLE, { x: 0.55, y: 5.6, w: 6.3, h: 1.25, fill: { color: PANEL }, line: { color: GRID, width: 1 } });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.55, y: 5.6, w: 0.07, h: 1.25, fill: { color: NEG } });
  s.addText([
    { text: "Design discipline: ", options: { bold: true } },
    { text: "the matrix is fixed from first principles and has never been fit to returns — it is not a free parameter, by construction. That protects the deflated-Sharpe trial count." },
  ], { x: 0.75, y: 5.7, w: 6.0, h: 1.05, fontSize: 12.5, color: INK, fontFace: FONT, valign: "middle", margin: 0 });

  const th = { fill: { color: ACCENT }, color: WHITE, bold: true, align: "center", valign: "middle" };
  const tc = { align: "center", valign: "middle", color: INK };
  s.addTable([
    [{ text: "Book scalar", options: th }, { text: "Trending", options: th }, { text: "Choppy", options: th }, { text: "Stress", options: th }],
    [{ text: "TF — Trend", options: { ...tc, bold: true, align: "left" } }, { text: "1.20", options: { ...tc, fill: { color: "DBEAFE" }, bold: true } }, { text: "0.50", options: tc }, { text: "0.30", options: tc }],
    [{ text: "CT — Contrarian", options: { ...tc, bold: true, align: "left" } }, { text: "0.60", options: tc }, { text: "1.10", options: { ...tc, fill: { color: "FEF3C7" }, bold: true } }, { text: "1.20", options: { ...tc, fill: { color: "FEE2E2" }, bold: true } }],
    [{ text: "FC — Carry", options: { ...tc, bold: true, align: "left" } }, { text: "0.90", options: tc }, { text: "1.00", options: tc }, { text: "0.80", options: tc }],
  ], { x: 7.35, y: 2.1, w: 5.45, h: 2.5, colW: [1.85, 1.2, 1.2, 1.2], fontSize: 13, fontFace: FONT, border: { pt: 0.75, color: GRID }, rowH: 0.62 });
  s.addText("Authority = M × regime posterior (soft blend of rule-based gate + 3-state HMM). Highlighted cells: where each book earns its keep.", {
    x: 7.35, y: 4.75, w: 5.45, h: 0.8, fontSize: 11, italic: true, color: MUTED, fontFace: FONT, margin: 0 });

  footer(s);
  s.addNotes(
    "The hypothesis: trend, contrarian, and carry each have a regime where they have edge and a regime where they bleed. " +
    "So PRISM classifies the regime probabilistically — a rule-based gate blended with a three-state Hidden Markov model — " +
    "and scales each book's authority through this fixed scalar matrix. Key discipline: the matrix was set from first principles and never optimized against returns. " +
    "If a backtest disagreed, we investigated the data — we didn't tune the matrix. That protects the deflated-Sharpe trial count."
  );
}

/* ====================================================== 3 · ARCHITECTURE F2 */
figSlide("figures/f02_architecture.png", "STRATEGY",
  "Three books, one capital pool — authority routed by regime and realized IC",
  "Every component causal at every time t · weekly rebalance on a daily clock · 18-asset universe (per-asset IC screened)",
  "The architecture end to end. Data feeds three books — trend, contrarian, funding carry — each outputting a signal between minus one and plus one per asset per day. " +
  "Forecast combination multiplies three things: regime-scaled authority, a causal information-coefficient weight per book per asset, and a conviction scalar. " +
  "Construction is vol-targeted with hard caps; risk overlays gate the rebalance cadence. " +
  "Every component is causal at every timestamp — and that claim gets audited later in the deck."
);

/* =========================================================== 4 · SIGNALS F3 */
figSlide("figures/f03_book_tables.png", "STRATEGY",
  "28 features across three books — every one normalized, gated, and scoped",
  "Feature set per wiki/architecture/signal_books.md · asset scope follows data quality (options/on-chain features BTC/ETH only)",
  "Twenty-eight features across three books, built uniformly: z-score over a rolling window, squashed through tanh, so everything lives on one scale. " +
  "Two gates keep the set honest. The orthogonality gate rejects any candidate correlated above point-seven with an existing feature — " +
  "that's how funding-magnitude died, at minus point-nine-five against funding-carry. " +
  "And the contrarian book needs multiple confirming features before it fires — no single indicator calls a bottom. " +
  "Options and on-chain features apply to bitcoin and ether only, where the data is real."
);

/* ========================================================== 5 · DATA LAYER */
{
  const s = pres.addSlide();
  s.background = { color: WHITE };
  header(s, "STRATEGY", "Data: eleven sources, point-in-time, gaps excluded — never interpolated",
    "Alpha research is mostly data hygiene — the universe, the gaps, and the timestamps are where backtests quietly lie");

  const th = { fill: { color: ACCENT }, color: WHITE, bold: true, valign: "middle" };
  const tc = { valign: "middle", color: INK };
  s.addTable([
    [{ text: "Source", options: th }, { text: "Data", options: th }, { text: "Cost", options: th }],
    [{ text: "yfinance / CCXT", options: tc }, { text: "spot OHLCV, VIX, DXY, CME basis", options: tc }, { text: "free", options: tc }],
    [{ text: "Gate.io public", options: tc }, { text: "funding, OI, liquidations, long/short", options: tc }, { text: "free", options: tc }],
    [{ text: "Coin Metrics", options: tc }, { text: "MVRV, NUPL (on-chain valuation)", options: tc }, { text: "free", options: tc }],
    [{ text: "Deribit public", options: tc }, { text: "DVOL implied vol + options chain", options: tc }, { text: "free", options: tc }],
    [{ text: "Alternative.me / FRED / trends", options: tc }, { text: "Fear & Greed, macro, search volume", options: tc }, { text: "free", options: tc }],
    [{ text: "CoinGlass", options: tc }, { text: "aggregated OI, leverage ratio", options: tc }, { text: "$29/mo", options: tc }],
  ], { x: 0.55, y: 1.85, w: 6.6, h: 4.3, colW: [2.3, 3.1, 1.2], fontSize: 11.5, fontFace: FONT, border: { pt: 0.75, color: GRID } });

  const hygiene = [
    ["Point-in-time universe", "signal at time t uses only assets active at the most recent quarterly snapshot — no survivorship"],
    ["Gap policy", "gaps > 2 days are excluded from features, never forward-filled into existence"],
    ["Venue honesty", "Binance/Bybit futures are geo-blocked for US accounts — we substitute Gate.io and say so"],
    ["Instrument honesty", "Coinbase CFM nano perps launched mid-2025; pre-launch short-leg funding uses a proxy, disclosed"],
  ];
  let y = 1.85;
  hygiene.forEach(([h, b]) => {
    s.addShape(pres.shapes.RECTANGLE, { x: 7.45, y, w: 0.07, h: 0.98, fill: { color: ACCENT } });
    s.addText([
      { text: h + " — ", options: { bold: true } },
      { text: b },
    ], { x: 7.65, y, w: 5.2, h: 0.98, fontSize: 12, color: INK, fontFace: FONT, valign: "top", margin: 0 });
    y += 1.13;
  });

  footer(s);
  s.addNotes(
    "Eleven sources, one store, and a lazy feature layer — raw data is persisted, derived features never are, so experiments can't contaminate the store. " +
    "Three hygiene rules matter most. The universe is point-in-time with quarterly snapshots — no survivorship. " +
    "Gaps longer than two days are excluded, never interpolated — a filled gap is a fabricated price. " +
    "And we're honest about venues: US accounts can't reach Binance futures, and the Coinbase nano perp only launched mid twenty twenty-five — both disclosed, not worked around."
  );
}

/* ========================================================= 6 · UNIVERSE F12 */
figSlide("figures/f12_universe_expansion.png", "STRATEGY",
  "Breadth helps only if the signal survives it — we screened, not sprayed",
  "Fundamental Law: more assets raise the Sharpe ceiling (IC ~0.065 -> ceiling ~1.5), but realized IC per asset is not uniform · source: wiki session_32",
  "Universe selection was an experiment, not an assumption. The Fundamental Law says breadth raises the Sharpe ceiling, so we tested expanding from ten assets toward twenty-five. " +
  "Blanket expansion failed — twenty-five assets halved the Sharpe because weak-IC assets dilute the routing. " +
  "Per-asset IC screening found the answer: eighteen assets, the top eight of fifteen candidates added to the original ten. " +
  "More breadth helps only when the signal survives it."
);

/* ============================================== 7 · PORTFOLIO CONSTRUCTION */
{
  const s = pres.addSlide();
  s.background = { color: WHITE };
  header(s, "STRATEGY", "Portfolio construction: vol-targeted and correlation-aware",
    "Forecast combination then position sizing — constant-vol construction, plus the realities of a $20K account");

  s.addShape(pres.shapes.RECTANGLE, { x: 0.55, y: 1.85, w: 6.4, h: 1.4, fill: { color: DARK } });
  s.addText([
    { text: "w  =  forecast × conviction × vol_target", options: { breakLine: true } },
    { text: "         ÷ (instrument_vol × √N)" },
  ], { x: 0.8, y: 1.93, w: 6.0, h: 1.24, fontSize: 15, color: "9EEFD8", fontFace: "Menlo", valign: "middle", margin: 0 });

  const rows = [
    ["Parkinson vol estimator", "OHLC range-based, ~5× more efficient than close-to-close for a 24/7 market — 21-day window"],
    ["Ledoit–Wolf shrinkage", "rolling 63-day correlation estimate conditions the diversification credit"],
    ["Conviction scaling", "|forecast|^0.5 × vol-stability — sizes positions, never flips direction"],
    ["Hard caps", "30% gross per asset · 2.0× gross leverage · $50 minimum position (account granularity)"],
    ["Cadence", "weekly rebalance, gated by CUSUM events on BTC returns — trade when something happened, not on a clock"],
  ];
  let y = 3.55;
  rows.forEach(([h, b]) => {
    s.addShape(pres.shapes.RECTANGLE, { x: 0.55, y, w: 0.07, h: 0.62, fill: { color: ACCENT } });
    s.addText([{ text: h + " — ", options: { bold: true } }, { text: b }], {
      x: 0.75, y, w: 6.2, h: 0.62, fontSize: 11.5, color: INK, fontFace: FONT, valign: "top", margin: 0 });
    y += 0.72;
  });

  s.addImage({ path: "figures/f11_exposure.png", x: 7.25, y: 1.95, w: 5.7, h: 2.95, sizing: { type: "contain", w: 5.7, h: 2.95 } });
  s.addText("Mechanism illustration (re-collected data): gross leverage breathes with regime — extends in trends, de-risks in stress, capped at 2×.", {
    x: 7.35, y: 5.1, w: 5.5, h: 0.85, fontSize: 11, italic: true, color: MUTED, fontFace: FONT, margin: 0 });

  footer(s);
  s.addNotes(
    "Sizing follows the formula on screen: forecast times conviction times the vol target, over instrument vol and root N — root N prices in imperfect correlation. " +
    "Instrument vol is the Parkinson range estimator — about five times more efficient than close-to-close in a market that never closes — and Ledoit-Wolf shrinkage conditions the correlation estimate. " +
    "Then small-account reality: thirty percent per-asset cap, two-times gross cap, fifty-dollar minimum ticket. " +
    "Rebalances are weekly, gated by a CUSUM filter — trade when the market moved, not because it's Friday."
  );
}

/* ============================================================= 8 · COSTS F8 */
figSlide("figures/f08_cost_sensitivity.png", "STRATEGY",
  "Costs are modeled per asset — and the edge survives a tripling of them",
  "10–40bps round-trip per asset + short-leg funding carry · every headline number is net of 1× costs · sweep on re-collected data (structure, not canonical levels)",
  "Costs are modeled per asset, not averaged: ten basis points round-trip for bitcoin and ether, up to forty for the thinnest alt, " +
  "plus funding carry on every short leg — shorts receive funding about ninety percent of days in crypto. " +
  "Every number in this deck is net of these costs, and the sweep shows even tripling them leaves the strategy positive. " +
  "Slippage is the weakest assumption in the stack — that returns in the limitations."
);

/* =========================================================== 9 · PROCESS F7 */
figSlide("figures/f07_iteration_funnel.png", "PROCESS",
  "Most of what we tried did not survive — and that is the point",
  "Central experiment registry + 32 session reports · every discard has a logged rationale · DSR trial count tracked throughout (~147 at S31)",
  "Before the results, the process. Thirty-two documented sessions, one hundred eighty-three experiments in a central registry, forty-two percent keep rate. " +
  "Every discard has a logged rationale — negative results are evidence, not noise — and the registry feeds the deflated Sharpe ratio: every trial counts against the final result."
);

/* ==================================================== 10 · HEADLINE RESULTS */
{
  const s = pres.addSlide();
  s.background = { color: WHITE };
  header(s, "RESULTS", "Documented results — in-sample, 18 assets, causal IC, costs included",
    "From the commit-dated S32 research log (April 2026) · in-sample single path — the statistical and OOS evidence follows");

  statCard(s, 0.55, 1.85, 2.95, 1.55, "1.24", "annualized Sharpe (weekly obs)", ACCENT);
  statCard(s, 3.70, 1.85, 2.95, 1.55, "24.3%", "CAGR at the configured vol target", ACCENT);
  statCard(s, 6.85, 1.85, 2.95, 1.55, "−8.0%", "maximum drawdown", POS);
  statCard(s, 10.00, 1.85, 2.78, 1.55, "2.43", "Calmar ratio", ACCENT);

  statCard(s, 0.55, 3.65, 2.95, 1.55, "15/15", "CPCV paths positive (mean 1.24)", POS);
  statCard(s, 3.70, 3.65, 2.95, 1.55, "0.59", "BTC buy-and-hold Sharpe, same period", BTC);
  statCard(s, 6.85, 3.65, 2.95, 1.55, "~200", "weekly observations (4 yrs)", MUTED);
  statCard(s, 10.00, 3.65, 2.78, 1.55, "≈1.5", "Fundamental-Law Sharpe ceiling (IC 0.065)", MUTED);

  s.addShape(pres.shapes.RECTANGLE, { x: 0.55, y: 5.6, w: 12.23, h: 1.3, fill: { color: PANEL }, line: { color: GRID, width: 1 } });
  s.addText([
    { text: "Context, per our own reporting rule: ", options: { bold: true } },
    { text: "2020–2025 daily-bar backtest sampled weekly, in-sample, costs included (10–40bps round-trip + short-leg funding), 18-asset point-in-time universe. " },
    { text: "A single in-sample path means little on its own — the next four slides are the part that counts. ", options: { italic: true } },
    { text: "Provenance: original research machine was lost; these are the commit-dated results from the repo research log, with the validation structure independently re-verified on re-collected data (June 2026).", options: { color: MUTED } },
  ], { x: 0.8, y: 5.7, w: 11.8, h: 1.1, fontSize: 11.5, color: INK, fontFace: FONT, valign: "middle", margin: 0 });

  footer(s);
  s.addNotes(
    "The in-sample headline: Sharpe one point two four, twenty-four percent annual growth, eight percent max drawdown, net of costs — " +
    "against bitcoin buy-and-hold at zero point six. Two honesty notes. " +
    "First: this is a single in-sample path with about two hundred weekly observations — the statistical and out-of-sample evidence that follows is what actually matters. " +
    "Second, provenance: the original research machine was lost, so these are the commit-dated numbers from the research log, re-verified structurally on re-collected data this month."
  );
}

/* ============================================================= 11 · WFCV F5 */
figSlide("figures/f05_wfcv_folds.png", "RESULTS",
  "Out of sample, sequentially — positive in bear, recovery, and bull",
  "Expanding-window walk-forward CV (S32 documented, 10-asset Phase-1 universe, causal IC, costs included) · per-fold pipeline fit on train years only",
  "The honest estimate: expanding-window walk-forward — train on the past, test on the next full year, refit everything inside the training window only. " +
  "Twenty twenty-two is the fold that matters: bitcoin fell sixty-five percent — and the strategy delivered plus zero point nine, up nineteen percent out of sample. " +
  "Positive again in the recovery and bull years, mean fold Sharpe one point one seven. " +
  "It does trail bitcoin buy-and-hold in bull years — visible right there — and that's the honest trade-off this strategy makes."
);

/* ======================================================== 12 · CHARACTER F9 */
figSlide("figures/f09_alpha_character.png", "RESULTS",
  "A diversifier, not a beta ride — alpha with near-zero market exposure",
  "Walk-forward OOS folds (S32 documented) · CAPM regression on weekly returns · the low down-capture IS the product",
  "So what IS this thing? A diversifier. Positive Jensen alpha against both bitcoin and the S&P in every out-of-sample fold, betas inside plus or minus zero point two. " +
  "The capture profile is the product: under sixteen percent of bitcoin's up-moves, essentially none of its down-moves. " +
  "It is not an alpha machine that beats buy-and-hold in a mania — it's the uncorrelated stream you want next to beta, and I'd rather say that plainly."
);

/* ================================================ 13 · ALPHA STATISTICS F14 */
figSlide("figures/f14_alpha_stats.png", "RESULTS",
  "The forecast ranks returns, and the alpha survives Newey-West",
  "Re-collected data 2026-06 · 307 weekly obs, costs included · HAC/Newey-West errors throughout · documented canonical headline remains IS Sharpe 1.24",
  "One level deeper. Per-date forecast quintiles rank forward returns — the five-minus-one spread is eighty basis points a week, Newey-West t of two point six. " +
  "Portfolio level: Sharpe t-stat three point eight, probabilistic Sharpe above ninety-nine percent, Jensen alpha around twenty-two percent a year at an R-squared of two percent — " +
  "almost none of it is market exposure. And the flags are on the table: hit rate above our own checklist line, DSR failing under pessimistic dispersion assumptions. Reported, not hidden."
);

/* =============================================== 14 · SIGNAL STATISTICS F13 */
figSlide("figures/f13_signal_stats.png", "RESULTS",
  "At the most granular level: IC ≈ 0.02–0.08, honestly measured",
  "Re-collected data, 18 assets, ~2,100 daily obs · NW t-stats at primary horizons: CT +1.5, FC +1.5 · documented Tier-1 values from v5_baselines.md",
  "And down at the signal level. The canonical information-coefficient structure reproduces on independently re-collected data — " +
  "trend-following at point-zero-five-eight versus point-zero-five-two documented, with shortfalls exactly where the unrecoverable features live. " +
  "Cross-sectionally, contrarian and carry rank assets with Newey-West t-stats around one and a half; trend is a time-series engine, by design. " +
  "And the rolling panel is why routing must be causal: IC is unstable, so authority is re-earned monthly, out of sample."
);

/* ============================================================ 15 · GATES F6 */
figSlide("figures/f06_gate_scorecard.png", "ROBUSTNESS",
  "Six gates, honestly reported — including the one we fail",
  "PBO fails our conservative 0.30 gate (passes the standard 0.50) · diagnosed structural (S31, 27 experiments) · rank instability persists on re-collected data",
  "Six gates, all reported — including the failure. Purged cross-validation: fifteen of fifteen paths positive. Walk-forward: every fold positive. " +
  "The bootstrap interval excludes zero, and the deflated Sharpe survives two hundred counted trials. " +
  "PBO fails our conservative point-three gate at point-three-seven-five. Twenty-seven experiments diagnosed it as structural — " +
  "bull-market training blocks paired with bear-market test blocks — not parameter overfit. It passes the standard threshold, but our bar is stricter, so it stays a FAIL. " +
  "And the final holdout has never been touched — sealed until the paper-trading gate clears."
);

/* ============================================================= 16 · LEAK F4 */
figSlide("figures/f04_leak_story.png", "ROBUSTNESS",
  "We found our own lookahead bias — and took the haircut",
  "S32 (documented): static full-period IC weights were an oracle · runs identical except IC weighting · source: morning_report_s32.md",
  "The slide I most want you to remember. Building walk-forward validation, we audited every pipeline component for causality. Six of seven were clean. " +
  "The seventh — the IC weights routing authority across books — was computed over the full sample. An oracle: at time zero it knew which books would work. " +
  "Removing it cost thirty-eight percent of the Sharpe — one sixty-eight became one-oh-four — and we rebased everything on the honest number. " +
  "What did NOT catch it: nine hundred fifty-six green unit tests. Only sequential validation did. " +
  "And on a fully re-collected dataset this month, the leak reproduced."
);

/* ========================================================= 17 · LIMITATIONS */
{
  const s = pres.addSlide();
  s.background = { color: WHITE };
  header(s, "ROBUSTNESS", "Limitations — stated before anyone asks",
    "Every one of these is documented in the research log, not discovered by a reviewer");

  const lims = [
    ["Trails beta in manias", "underperforms BTC buy-and-hold in 2 of 3 OOS folds — the cost of near-zero down-capture. This is a diversifier, not a bull-market vehicle."],
    ["PBO fails our gate", "0.375 vs our conservative 0.30 (standard 0.50 passes). Diagnosed structural, but a FAIL is a FAIL until walk-forward fully replaces CSCV."],
    ["Statistical power", "~200 weekly observations: minimum detectable Sharpe ≈ 1.0 at 80% power. CI lower bound (0.5) is the number we trust, not the point estimate."],
    ["Short instrument history", "CFM nano perps launched mid-2025; the short leg's pre-launch funding history is a proxy. Live fills will differ from modeled slippage."],
    ["Crypto-only concentration", "one asset class, one market structure. A regime the 2020–2025 sample never produced (e.g. a multi-year drawdown) is unmodeled."],
    ["Capacity and account size", "designed for $10–25K retail accounts; cost model and granularity floors do not extrapolate to institutional size."],
  ];
  const colX = [0.55, 6.85];
  lims.forEach(([h, b], i) => {
    const x = colX[i % 2], y = 1.85 + Math.floor(i / 2) * 1.68;
    s.addShape(pres.shapes.RECTANGLE, { x, y, w: 5.9, h: 1.52, fill: { color: PANEL }, line: { color: GRID, width: 1 } });
    s.addShape(pres.shapes.RECTANGLE, { x, y, w: 0.07, h: 1.52, fill: { color: NEG } });
    s.addText([{ text: h + "\n", options: { bold: true, fontSize: 13 } }, { text: b, options: { fontSize: 11.5 } }], {
      x: x + 0.2, y: y + 0.08, w: 5.55, h: 1.4, color: INK, fontFace: FONT, valign: "top", margin: 0 });
  });

  footer(s);
  s.addNotes(
    "Limitations, stated plainly. It trails buy-and-hold in manias — the price of near-zero down-capture. " +
    "PBO stays a fail on the scorecard even after diagnosis. With two hundred weekly observations, the bootstrap lower bound — about zero point five — is the number we trust, not the point estimate. " +
    "The short leg trades an instrument under a year old, so modeled slippage is the weakest assumption. " +
    "One asset class, engineered for a small retail account — none of it extrapolates to institutional capacity."
  );
}

/* =============================================== 18 · FORWARD TEST + CLOSE */
{
  const s = pres.addSlide();
  s.background = { color: DARK };
  s.addText("The backtest is a diagnostic. The forward test is the experiment.", {
    x: 0.6, y: 0.35, w: 12.1, h: 0.6, fontSize: 24, bold: true, color: WHITE, fontFace: FONT, margin: 0 });
  s.addText("Paper trading relaunched June 2026 on this machine — live dashboard, weekly rebalances, kill switches armed", {
    x: 0.6, y: 0.98, w: 12.1, h: 0.4, fontSize: 12.5, color: "8FA3CC", fontFace: FONT, margin: 0 });

  s.addImage({ path: "figures/dashboard_live.png", x: 0.6, y: 1.55, w: 7.6, h: 4.75, sizing: { type: "contain", w: 7.6, h: 4.75 } });
  s.addText("Live capture, June 10 2026: mark-to-market NAV from streaming Coinbase prices · regime Choppy · gross 72% · BTC/ETH short, quality-alt long book", {
    x: 0.6, y: 6.4, w: 7.6, h: 0.55, fontSize: 10.5, italic: true, color: "8FA3CC", fontFace: FONT, margin: 0 });

  const steps = [
    ["Now", "fresh forward test: weekly Friday rebalances, daily data QC + health monitor, −25% kill switch"],
    ["12+ weeks", "rolling live-vs-model tracking; only then does the sealed holdout get its one read"],
    ["Next research", "execution realism (TWAP fills vs Parkinson assumptions) and orthogonal macro data"],
  ];
  let y = 1.75;
  steps.forEach(([h, b]) => {
    s.addShape(pres.shapes.RECTANGLE, { x: 8.5, y, w: 4.25, h: 1.12, fill: { color: "16224A" }, line: { color: "2A3B6E", width: 1 } });
    s.addText([{ text: h + "\n", options: { bold: true, color: "5EEAD4", fontSize: 12 } }, { text: b, options: { fontSize: 10.5, color: ICE } }], {
      x: 8.68, y: y + 0.06, w: 3.95, h: 1.0, fontFace: FONT, valign: "top", margin: 0 });
    y += 1.27;
  });

  s.addText([
    { text: "What I hope you take away: ", options: { bold: true, color: WHITE } },
    { text: "a process that counts its trials, audits its own causality, reports the gate it fails, and seals its holdout. The Sharpe is rented — the discipline compounds.", options: { color: ICE } },
  ], { x: 8.5, y: 5.65, w: 4.25, h: 1.5, fontSize: 12, fontFace: FONT, valign: "top", margin: 0 });

  s.addText("Drew Verzino · drew.verzino@gmail.com · full research log, wiki and provenance in the repository", {
    x: 0.6, y: 7.02, w: 9.5, h: 0.35, fontSize: 11, color: "8FA3CC", fontFace: FONT, margin: 0 });
  footer(s, true);
  s.addNotes(
    "Backtests are diagnostics; the forward test is the experiment. This is the live dashboard as of June tenth — streaming prices marking the book to market, " +
    "short bitcoin and ether against a long book of quality alts, gross exposure seventy-two percent, kill switch armed at minus twenty-five. " +
    "After twelve clean weeks of live-versus-model tracking, the sealed holdout gets its single read. " +
    "One takeaway: the process — counted trials, audited causality, a reported failure, a sealed holdout — is the asset. Thanks — the full research log is in the repository."
  );
}

/* =========================================================== BACKUP DIVIDER */
{
  const s = pres.addSlide();
  s.background = { color: DARK };
  s.addText("Backup", { x: 0.8, y: 3.1, w: 11.7, h: 0.9, fontSize: 44, bold: true, color: WHITE, fontFace: FONT, margin: 0 });
  s.addText("Data reconstruction replication · bootstrap distribution · exposure mechanics · rubric mapping", {
    x: 0.8, y: 4.05, w: 11.7, h: 0.5, fontSize: 14, color: "8FA3CC", fontFace: FONT, margin: 0 });
  footer(s, true);
  s.addNotes("Backup slides — not narrated in the video.");
}

figSlide("figures/f01_equity_curve.png", "BACKUP · DATA RECONSTRUCTION",
  "Replication equity curve — NOT the canonical backtest",
  "Original data store lost with research machine · public-API re-collection (options/OI/macro gaps documented) · 2020-02 to 2025-12 · IS, costs included",
  "Backup: full-period equity curve from the June 2026 data reconstruction — clearly labeled as NOT the canonical backtest. " +
  "The replication reproduces the validation structure but not the exact path; several sources cannot be re-collected historically."
);
figSlide("figures/f10_bootstrap.png", "BACKUP · DATA RECONSTRUCTION",
  "Bootstrap: trade the lower bound, not the point estimate",
  "10,000 block-bootstrap replications (block = 6 weeks, seeded) on re-collected data · documented S32 weekly CI [0.50, 1.95]",
  "Backup: bootstrap distribution of the Sharpe on the re-collected data. " +
  "The documented S32 weekly confidence interval was zero point five to one point nine five. The principle stands regardless of dataset."
);
figSlide("figures/f11_exposure.png", "BACKUP · DATA RECONSTRUCTION",
  "Exposure is a regime decision, not a constant",
  "Gross leverage and net exposure through time · vol-targeted sizing with Parkinson OHLC vol · cap 30%/asset, 2× gross",
  "Backup: gross leverage and net exposure through time on the reconstruction — the regime-conditional exposure mechanism in action."
);

/* ======================================================= BACKUP · RUBRIC MAP */
{
  const s = pres.addSlide();
  s.background = { color: WHITE };
  header(s, "BACKUP", "Assignment rubric mapping", "Where each course requirement lives in this deck and in the repository");
  const th = { fill: { color: ACCENT }, color: WHITE, bold: true, valign: "middle" };
  const tc = { valign: "middle", color: INK };
  s.addTable([
    [{ text: "Course requirement", options: th }, { text: "Where", options: th }],
    [{ text: "Features from multiple datasets (2+ asset-level sources)", options: tc }, { text: "Slides 4–6 · 11 sources, 28 features, 3 books", options: tc }],
    [{ text: "Research hygiene: missing values, outliers, point-in-time", options: tc }, { text: "Slide 5 · gap policy, PIT universe, venue disclosure", options: tc }],
    [{ text: "Model fitting, simple → complex, justified", options: tc }, { text: "Slide 9 · 183 logged experiments, 42% keep rate", options: tc }],
    [{ text: "Forecast combination step", options: tc }, { text: "Slides 2–3 · regime scalars × causal IC routing", options: tc }],
    [{ text: "Portfolio construction step", options: tc }, { text: "Slide 7 · vol targeting, Ledoit–Wolf, caps", options: tc }],
    [{ text: "Final ROI / Sharpe (net of costs)", options: tc }, { text: "Slides 8, 10 · cost model + documented results", options: tc }],
    [{ text: "Checking the model works at logical intervals", options: tc }, { text: "Slides 11–16 · WFCV, statistics, gates, leak audit", options: tc }],
    [{ text: "Paper trading; assumptions; next steps", options: tc }, { text: "Slides 17–18 · limitations, live forward test", options: tc }],
  ], { x: 0.7, y: 1.85, w: 11.9, h: 5.0, colW: [6.3, 5.6], fontSize: 12.5, fontFace: FONT, border: { pt: 0.75, color: GRID } });
  footer(s);
  s.addNotes("Backup: explicit mapping from the course assignment to deck sections and repo artifacts.");
}

pres.writeFile({ fileName: "PRISM_alpha_research.pptx" }).then(() => {
  console.log("written: PRISM_alpha_research.pptx");
});
