# PRISM Dashboard UI Overhaul — Design Spec

**Date:** 2026-04-13
**Status:** Draft — pending user review

## Context

The PRISM dashboard serves as the real-time monitoring interface for a systematic
crypto long-short paper trading strategy. The current UI (React 19 + Recharts +
Tailwind v4) is functional but lacks the reactive, polished feel expected of a
fintech-grade trading dashboard. Charts don't animate, numbers don't tick, and
the overall styling feels like a prototype rather than a production tool.

**Goal:** Transform the dashboard into a polished terminal-style trading interface
that feels reactive and professional — combining the smooth aesthetics of
TradingView/Coinbase Pro with the information density of Deribit/FTX Pro.

## Architecture: v4 (3-Book)

The dashboard reflects PRISM's v4 architecture:
- **3 signal books:** TF (Trend-Follow), CT (Contrarian), FC (Flow/Crowding)
- **18 assets:** Phase 1 (10, CFM): BTC, ETH, SOL, AVAX, LINK, XRP, DOT, DOGE, LTC, ADA.
  Phase 2 (8, Kraken): BCH, UNI, NEAR, RUNE, ICP, AAVE, FIL, INJ.
- **Regime posteriors:** 3-state (Trending/Choppy/Stress) with soft posteriors
- **Phi values:** TF phi, CT phi, FC phi (from SCALAR_MATRIX @ posterior)
- **IC routing:** Per-asset TF IC, CT IC, FC IC weights

## Design System

### Fonts

- **UI text:** Outfit (Google Fonts) — rounded, modern, warm
- **Numbers/data:** Fira Code (Google Fonts) — monospace with ligatures
- **Font sizes (bumped from current):**
  - Hero stats: 26px (was 20px)
  - Card values: 18px
  - Table data: 13px (was 11px)
  - Section labels: 11px uppercase, 0.6-0.8px letter-spacing
  - Subtle/sub text: 11px
  - Asset names in tables: 14px Outfit bold

### Color Palette

| Token | Hex | Usage |
|-------|-----|-------|
| `--bg-base` | `#0c0e14` | Page background |
| `--bg-header` | `#0f1119` | Header, nav bar |
| `--bg-card` | `#13151d` | Card/panel surfaces |
| `--border` | `#1c1f2b` | All borders, dividers |
| `--text-primary` | `#e1e3ea` | Primary text, numbers |
| `--text-secondary` | `#6b7280` | Labels, subtitles, muted |
| `--accent` | `#2962ff` | Active tab, chart line, focus |
| `--green` | `#0ecb81` | Positive P&L, long, connected |
| `--red` | `#f6465d` | Negative P&L, short, critical |
| `--yellow` | `#f0b90b` | Warning, choppy regime |
| `--purple` | `#7b61ff` | SPY benchmark overlay |

### Surfaces

- **Stats bar:** Seamless grid — cells separated by 1px `--border` gap, no individual
  card borders. Outer container has 10px border-radius with overflow hidden.
- **Panels/cards:** `--bg-card` with `1px solid --border`, 10px border-radius.
- **Chart inner area:** Slightly darker `#10121a` for depth separation.
- **Table rows:** Transparent default, `#1c1f2b20` on hover (0.15s transition).

### Interactive Elements

- **Timeframe pills:** `--bg-base` container, 6px radius. Active pill: `--accent` bg.
  Inactive: `--text-secondary`, hover → `--text-primary` with `--border` bg.
- **Direction badges:** `LONG` = `--green` text + 15% opacity bg. `SHORT` = `--red`
  text + 15% opacity bg. `FLAT` = `--text-secondary` + 15% opacity bg. All 4px radius.
- **Connection dots:** Live = `--green` + glow shadow + pulse animation. WS = `--accent`.
  Disconnected = `--red`.

## Charting: Lightweight Charts

Replace Recharts with [lightweight-charts](https://github.com/nicehash/lightweight-charts)
(TradingView's open-source canvas library).

**Why:** Canvas-based 60fps rendering, built-in crosshairs with price tags, smooth
real-time streaming updates, gradient area fills, pinch-to-zoom, drag-to-pan.
~40KB gzipped. The exact engine behind tradingview.com.

**Chart types used:**
- **Equity curve (Portfolio):** Area chart with gradient fill (`--accent`). Overlay
  line series for BTC B&H (dashed `--yellow`) and SPY B&H (dashed `--purple`).
- **Drawdown (Portfolio sidebar):** Area chart, `--red`, inverted (values ≤ 0).
- **Rolling Sharpe (Portfolio sidebar):** Line chart, `--green`, with zero-line dashed.
- **Regime posterior (Regime tab):** Stacked area — Trending (`--green`), Choppy
  (`--yellow`), Stress (`--red`). Sum to 1.0.
- **BOCPD pi_t (Regime tab):** Line chart, `--red`, 0-1 range, alarm threshold at 0.8.

**Chart annotations:** Vertical dashed lines at regime change dates (colored by
new regime). Small colored dots at top of chart. Visible on equity curve chart.

**All charts share:**
- Dark background `#10121a`
- Grid lines: `--border` at 0.5px
- Y-axis labels: Fira Code 9px, right-aligned
- Crosshair: light `--text-secondary` at 25% opacity
- Price tag: `--accent` rounded rect with white Fira Code text

## Page Layout

### Tab Structure (5 tabs)

| Tab | Content |
|-----|---------|
| **Portfolio** | NAV, P&L, equity chart + benchmarks, drawdown, Sharpe, 18-asset positions table |
| **Regime** | Posterior chart, phi bar chart, BOCPD sparkline, regime posterior bar |
| **Signals** | Per-asset forecasts, TF/CT/FC IC routing table, signal strength heatmap |
| **Risk** | Traffic light, risk flags, data freshness matrix, drawdown/Sharpe metrics |
| **Alerts** | Alert log with toast-style cards, filterable by type |

### Header (persistent across all tabs)

```
[PRISM logo] [PAPER badge]    [live ticker: top 5 movers from 18 assets]    [timestamp] [Coinbase dot] [WS dot]
```

- Ticker strip shows the 5 assets with largest absolute price change since last
  rebalance. Prices in Fira Code, green/red colored. Pulsing green dot.
- If >5 assets have live prices, rotate through them or show top movers.

### Portfolio Tab Layout

```
┌─────────────────────────────────────────────────────────────┐
│ [Stats bar: NAV | P&L | Drawdown | Regime | Exposure]       │ ← 5-cell seamless grid
├──────────────────────────────────────┬──────────────────────┤
│ Equity Curve (Lightweight Charts)    │ Drawdown mini chart  │
│ - Area + gradient fill              │ Sharpe mini chart    │
│ - BTC/SPY overlays                  │ Regime posterior bar │
│ - Regime change annotations         │                      │
│ - Timeframe selector: 1M/1H/1D/1W  │                      │
├──────────────────────────────────────┴──────────────────────┤
│ Positions table (18 assets)                                  │
│ Cols: Asset | Live Price | Return | P&L Contrib | Weight |  │
│       Direction | Forecast                                   │
│ - Collapsible (click header to toggle)                      │
│ - Row hover highlight                                        │
│ - Ticking prices with green/red flash                       │
└─────────────────────────────────────────────────────────────┘
```

Main chart column ≈ 70% width. Sidebar ≈ 300px fixed.

### Regime Tab Layout

```
┌─────────────────────────────────────────────────────────────┐
│ [Stats: Regime | Exposure | P(Trending) | P(Choppy) |       │
│  P(Stress)]                                                  │
├──────────────────────────────────────┬──────────────────────┤
│ Regime Posterior Over Time           │ Book Amplitude (phi) │
│ (stacked area, Lightweight Charts)   │ Horizontal bar chart │
│ Timeframe: 1D / 1W                  │ TF / CT / FC         │
├──────────────────────────────────────┴──────────────────────┤
│ BOCPD Changepoint Posterior (pi_t) — sparkline, weekly      │
└─────────────────────────────────────────────────────────────┘
```

### Signals Tab Layout (split from Regime in current UI)

```
┌─────────────────────────────────────────────────────────────┐
│ Forecasts & IC Routing (18 assets × 3 books)                │
│ Cols: Asset | Net Forecast | TF IC | CT IC | FC IC          │
│ - Color-coded forecast cells (gradient green→red)           │
│ - Sortable by column                                        │
│ - Collapsible                                               │
└─────────────────────────────────────────────────────────────┘
```

### Risk Tab Layout

```
┌─────────────────────────────────────────────────────────────┐
│ [Traffic light — centered]                                   │
│ [Kill switch banner if active — full width red]              │
├──────────────────────────────────────┬──────────────────────┤
│ Risk flags grid (3-4 cards)          │ Summary metrics       │
│ - Drawdown, Sharpe, Regime State     │ NAV, DD, Sharpe, Wks │
├──────────────────────────────────────┴──────────────────────┤
│ Data Freshness matrix (18 assets × sources)                  │
│ - Colored dots: green/yellow/red by staleness               │
│ - Collapsible                                               │
└─────────────────────────────────────────────────────────────┘
```

### Alerts Tab (new, split from Risk)

```
┌─────────────────────────────────────────────────────────────┐
│ Alert log — toast-style cards                                │
│ - Regime change, kill switch, DD warning, data stale, etc.  │
│ - Filterable by type                                        │
│ - Timestamp + icon + message                                │
│ - Most recent first                                         │
└─────────────────────────────────────────────────────────────┘
```

## UI Features

### Ticking Numbers

When a live price or P&L value changes via WebSocket:
1. Compare new value to previous value
2. If increased: flash text `--green` with subtle glow, fade back over 0.6s
3. If decreased: flash text `--red` with subtle glow, fade back over 0.6s
4. Apply to: live prices in header ticker, position prices in table, NAV stat,
   unrealized P&L stat

Implementation: CSS animation classes (`tick-up`, `tick-down`) triggered by
a `useRef` comparison in each cell component.

### Sparkline Mini-Charts

Small inline SVG sparklines (80×32px) in stats cards showing recent trend.
Applied to: NAV, Drawdown, Rolling Sharpe on the Portfolio sidebar.

### Loading Skeletons

Animated shimmer placeholders while WebSocket data loads on first connect.
Replace the current "No paper trading data yet" with skeleton shapes matching
the stats bar, chart area, and table layout.

### Notification Toasts

In-app toast popups for events pushed via WebSocket:
- **Regime change:** Blue left-border, rotation icon
- **Data stale:** Yellow left-border, clock icon
- **Kill switch:** Red left-border, siren icon
- **Rebalance complete:** Green left-border, check icon

Auto-dismiss after 8 seconds. Stack in top-right corner. Max 3 visible.

### Sound Alerts

Audio ping on critical events:
- Regime transition (Trending→Stress or vice versa)
- Kill switch trigger
- Browser Notification API permission requested on first load.
- Sounds are short (< 1s), subtle. Use Web Audio API oscillator (no audio files).

### Animated Tab Transitions

Fade + slight translateY on tab switch (0.3s ease). Content fades in when
entering a tab. No exit animation (instant unmount).

### Collapsible Panels

Click section header (e.g., "Current Positions", "Data Freshness") to
collapse/expand with smooth height animation. State persisted in localStorage.

### Responsive / Mobile-Friendly

- Stats bar: 5 columns → 2 columns on mobile, 3 on tablet
- Chart + sidebar: stacked vertically on <1024px
- Positions table: horizontal scroll on small screens
- Header ticker: show 3 assets on mobile, 5 on desktop
- Breakpoints: 640px (mobile), 1024px (tablet), 1280px+ (desktop)

## Technical Decisions

### Dependencies to Add

- `lightweight-charts` — TradingView's canvas chart library (~40KB gzip)

### Dependencies to Remove

- `recharts` — replaced entirely by lightweight-charts

### Files to Create/Modify

**New files:**
- `src/dashboard/web/src/components/Chart.tsx` — Lightweight Charts wrapper
- `src/dashboard/web/src/components/TickingNumber.tsx` — Animated value cell
- `src/dashboard/web/src/components/Skeleton.tsx` — Loading skeleton
- `src/dashboard/web/src/components/Toast.tsx` — Notification toast
- `src/dashboard/web/src/components/CollapsibleSection.tsx` — Collapsible wrapper
- `src/dashboard/web/src/hooks/useSound.ts` — Web Audio API alert sounds
- `src/dashboard/web/src/pages/Signals.tsx` — New signals tab (split from Regime)
- `src/dashboard/web/src/pages/Alerts.tsx` — New alerts tab (split from Risk)
- `src/dashboard/web/src/theme.ts` — CSS custom properties / design tokens

**Modified files:**
- `src/dashboard/web/src/index.css` — Design system CSS, font imports, animations
- `src/dashboard/web/src/App.tsx` — 5 tabs, toast container, animated transitions
- `src/dashboard/web/src/pages/Portfolio.tsx` — Full rewrite with new layout
- `src/dashboard/web/src/pages/Regime.tsx` — Rewrite, signals split out
- `src/dashboard/web/src/pages/Risk.tsx` — Rewrite, alerts split out
- `src/dashboard/web/src/components/StatsCard.tsx` — Rewrite with sparklines
- `src/dashboard/web/src/components/TimeframeSelector.tsx` — New pill styling
- `src/dashboard/web/src/components/TrafficLight.tsx` — Updated styling
- `src/dashboard/web/src/hooks/useWebSocket.ts` — Add previous-value tracking for ticking
- `src/dashboard/web/package.json` — Add lightweight-charts, remove recharts
- `src/dashboard/web/vite.config.ts` — Update chunk splitting for lightweight-charts

**Backend:** No changes needed. All data is already served via WebSocket. The
5-tab split is purely frontend — the same WebSocket payload feeds all tabs.

## Verification

1. `npm run build` — production build succeeds, no TypeScript errors
2. Start API: `uv run uvicorn src.dashboard.api.main:app --host 127.0.0.1 --port 8000`
3. Open http://127.0.0.1:8000 — all 5 tabs render with live data
4. Equity chart shows gradient fill, crosshairs work on hover, benchmarks overlay
5. Live prices tick with green/red flash animation
6. Tab switching has smooth fade transition
7. Positions table shows all 18 assets (or active subset)
8. Regime posterior stacked area renders in Lightweight Charts
9. Loading skeletons appear on first connect before WebSocket data arrives
10. Toasts appear on simulated regime change event
11. Responsive: resize browser to <1024px, verify stacked layout
12. `uv run pytest tests/ -v` — all backend tests still pass (no backend changes)
