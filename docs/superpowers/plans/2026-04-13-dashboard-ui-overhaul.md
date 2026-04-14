# Dashboard UI Overhaul Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Transform the PRISM dashboard from a Recharts prototype into a polished fintech-grade trading interface with Lightweight Charts, ticking numbers, toasts, skeletons, and a 5-tab layout — all using Outfit + Fira Code fonts against the approved dark palette.

**Architecture:** Pure frontend overhaul — no backend changes. Replace Recharts with TradingView's lightweight-charts (canvas-based). Rewrite all 3 existing pages + add 2 new ones. New shared components (Chart, TickingNumber, Toast, Skeleton, CollapsibleSection). Design tokens via CSS custom properties in index.css.

**Tech Stack:** React 19, TypeScript, Tailwind v4, lightweight-charts, Vite 8, Outfit + Fira Code (Google Fonts)

**Spec:** `docs/superpowers/specs/2026-04-13-dashboard-ui-overhaul-design.md`

---

## File Map

| File | Action | Purpose |
|------|--------|---------|
| `src/dashboard/web/package.json` | Modify | Add lightweight-charts, remove recharts |
| `src/dashboard/web/vite.config.ts` | Modify | Update chunk splitting |
| `src/dashboard/web/src/index.css` | Rewrite | Design system: fonts, CSS vars, animations |
| `src/dashboard/web/index.html` | Modify | Google Fonts preconnect |
| `src/dashboard/web/src/components/Chart.tsx` | Create | Lightweight Charts React wrapper |
| `src/dashboard/web/src/components/TickingNumber.tsx` | Create | Animated number with green/red flash |
| `src/dashboard/web/src/components/Skeleton.tsx` | Create | Loading shimmer placeholders |
| `src/dashboard/web/src/components/Toast.tsx` | Create | Notification toast system |
| `src/dashboard/web/src/components/CollapsibleSection.tsx` | Create | Expandable panels with localStorage |
| `src/dashboard/web/src/hooks/useSound.ts` | Create | Web Audio API alert pings |
| `src/dashboard/web/src/hooks/usePrevious.ts` | Create | Previous-value ref for tick detection |
| `src/dashboard/web/src/App.tsx` | Rewrite | 5 tabs, header with ticker, toast container, transitions |
| `src/dashboard/web/src/pages/Portfolio.tsx` | Rewrite | New layout with Lightweight Charts |
| `src/dashboard/web/src/pages/Regime.tsx` | Rewrite | Slimmed down (signals split out) |
| `src/dashboard/web/src/pages/Signals.tsx` | Create | 18-asset forecast + IC routing table |
| `src/dashboard/web/src/pages/Risk.tsx` | Rewrite | Redesigned, alerts split out |
| `src/dashboard/web/src/pages/Alerts.tsx` | Create | Alert log with filters |
| `src/dashboard/web/src/components/StatsCard.tsx` | Rewrite | New design system styling |
| `src/dashboard/web/src/components/TimeframeSelector.tsx` | Rewrite | Pill-style selector |
| `src/dashboard/web/src/components/TrafficLight.tsx` | Rewrite | Updated styling |

---

## Task 1: Dependencies & Config

**Files:**
- Modify: `src/dashboard/web/package.json`
- Modify: `src/dashboard/web/vite.config.ts`
- Modify: `src/dashboard/web/index.html`

- [ ] **Step 1: Swap chart library**

```bash
cd src/dashboard/web
npm uninstall recharts
npm install lightweight-charts
```

- [ ] **Step 2: Update vite.config.ts for lightweight-charts chunk splitting**

Replace the entire file with:

```typescript
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      '/api': 'http://localhost:8000',
      '/ws': { target: 'ws://localhost:8000', ws: true },
    },
  },
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('node_modules/lightweight-charts') || id.includes('node_modules/fancy-canvas')) {
            return 'charts'
          }
        },
      },
    },
  },
})
```

- [ ] **Step 3: Add Google Fonts preconnect to index.html**

In `src/dashboard/web/index.html`, add inside `<head>` before the existing `<link>`:

```html
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700&family=Fira+Code:wght@400;500;600;700&display=swap" rel="stylesheet">
```

Also update `<title>` from `web` to `PRISM`.

- [ ] **Step 4: Verify build**

```bash
npm run build
```

Expected: Build succeeds. Recharts chunk gone, new `charts` chunk for lightweight-charts appears.

- [ ] **Step 5: Commit**

```bash
git add -A src/dashboard/web/package.json src/dashboard/web/vite.config.ts src/dashboard/web/index.html src/dashboard/web/package-lock.json
git commit -m "feat(dashboard): swap recharts for lightweight-charts, add Outfit + Fira Code fonts"
```

---

## Task 2: Design System CSS

**Files:**
- Rewrite: `src/dashboard/web/src/index.css`

- [ ] **Step 1: Rewrite index.css with full design system**

Replace entire file:

```css
@import "tailwindcss";

/* ===== Fonts ===== */
body {
  margin: 0;
  font-family: 'Outfit', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  background-color: var(--bg-base);
  color: var(--text-primary);
}

#root {
  min-height: 100vh;
}

/* ===== Design Tokens ===== */
:root {
  --bg-base: #0c0e14;
  --bg-header: #0f1119;
  --bg-card: #13151d;
  --bg-chart: #10121a;
  --border: #1c1f2b;
  --text-primary: #e1e3ea;
  --text-secondary: #6b7280;
  --accent: #2962ff;
  --green: #0ecb81;
  --red: #f6465d;
  --yellow: #f0b90b;
  --purple: #7b61ff;
  --font-mono: 'Fira Code', 'Consolas', monospace;
}

/* ===== Utility Classes ===== */
.mono {
  font-family: var(--font-mono);
}

.card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 10px;
}

.label {
  color: var(--text-secondary);
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.6px;
  font-weight: 500;
}

/* ===== Stats Bar ===== */
.stats-bar {
  display: grid;
  gap: 1px;
  background: var(--border);
  border-radius: 10px;
  overflow: hidden;
}

.stats-bar > div {
  background: var(--bg-card);
  padding: 16px 18px;
}

/* ===== Ticking Number Animations ===== */
@keyframes tick-up {
  0% { color: var(--green); text-shadow: 0 0 8px color-mix(in srgb, var(--green) 40%, transparent); }
  100% { text-shadow: none; }
}

@keyframes tick-down {
  0% { color: var(--red); text-shadow: 0 0 8px color-mix(in srgb, var(--red) 40%, transparent); }
  100% { text-shadow: none; }
}

.tick-up { animation: tick-up 0.6s ease-out; }
.tick-down { animation: tick-down 0.6s ease-out; }

/* ===== Connection Pulse ===== */
@keyframes pulse {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.3; }
}

.dot-live {
  width: 7px; height: 7px; border-radius: 50%;
  background: var(--green);
  box-shadow: 0 0 6px color-mix(in srgb, var(--green) 50%, transparent);
  animation: pulse 2s infinite;
}

/* ===== Loading Skeleton ===== */
@keyframes shimmer {
  0% { background-position: -400px 0; }
  100% { background-position: 400px 0; }
}

.skeleton {
  background: linear-gradient(90deg, var(--bg-card) 25%, var(--border) 50%, var(--bg-card) 75%);
  background-size: 800px 100%;
  animation: shimmer 1.5s infinite;
  border-radius: 4px;
}

/* ===== Tab Fade In ===== */
@keyframes fadeIn {
  from { opacity: 0; transform: translateY(6px); }
  to { opacity: 1; transform: translateY(0); }
}

.page-enter {
  animation: fadeIn 0.3s ease;
}

/* ===== Toast ===== */
@keyframes toast-in {
  from { opacity: 0; transform: translateX(100%); }
  to { opacity: 1; transform: translateX(0); }
}

@keyframes toast-out {
  from { opacity: 1; transform: translateX(0); }
  to { opacity: 0; transform: translateX(100%); }
}

.toast-enter { animation: toast-in 0.3s ease; }
.toast-exit { animation: toast-out 0.3s ease forwards; }

/* ===== Collapsible ===== */
.collapsible-content {
  overflow: hidden;
  transition: max-height 0.3s ease, opacity 0.3s ease;
}

/* ===== Table ===== */
.data-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}

.data-table thead th {
  color: var(--text-secondary);
  font-size: 10px;
  text-transform: uppercase;
  letter-spacing: 0.5px;
  font-weight: 500;
  text-align: right;
  padding: 8px 0;
  border-bottom: 1px solid var(--border);
}

.data-table thead th:first-child {
  text-align: left;
}

.data-table tbody tr {
  border-bottom: 1px solid color-mix(in srgb, var(--border) 10%, transparent);
  transition: background 0.15s;
}

.data-table tbody tr:hover {
  background: color-mix(in srgb, var(--border) 12%, transparent);
}

.data-table tbody td {
  padding: 10px 0;
  text-align: right;
  font-family: var(--font-mono);
}

.data-table tbody td:first-child {
  text-align: left;
  font-family: 'Outfit', sans-serif;
  font-weight: 600;
  font-size: 14px;
  color: white;
}

/* ===== Direction Badges ===== */
.badge {
  display: inline-block;
  padding: 3px 12px;
  border-radius: 4px;
  font-size: 11px;
  font-weight: 600;
  font-family: var(--font-mono);
}

.badge-long { background: color-mix(in srgb, var(--green) 15%, transparent); color: var(--green); }
.badge-short { background: color-mix(in srgb, var(--red) 15%, transparent); color: var(--red); }
.badge-flat { background: color-mix(in srgb, var(--text-secondary) 15%, transparent); color: var(--text-secondary); }

/* ===== Responsive ===== */
@media (max-width: 1024px) {
  .stats-bar { grid-template-columns: repeat(3, 1fr) !important; }
  .chart-grid { grid-template-columns: 1fr !important; }
}

@media (max-width: 640px) {
  .stats-bar { grid-template-columns: repeat(2, 1fr) !important; }
}
```

- [ ] **Step 2: Verify build**

```bash
cd src/dashboard/web && npm run build
```

Expected: Build succeeds. No TypeScript errors (CSS only).

- [ ] **Step 3: Commit**

```bash
git add src/dashboard/web/src/index.css
git commit -m "feat(dashboard): design system CSS — tokens, animations, utilities"
```

---

## Task 3: Utility Hooks

**Files:**
- Create: `src/dashboard/web/src/hooks/usePrevious.ts`
- Create: `src/dashboard/web/src/hooks/useSound.ts`

- [ ] **Step 1: Create usePrevious hook**

Create `src/dashboard/web/src/hooks/usePrevious.ts`:

```typescript
import { useRef, useEffect } from 'react'

export function usePrevious<T>(value: T): T | undefined {
  const ref = useRef<T | undefined>(undefined)
  useEffect(() => {
    ref.current = value
  })
  return ref.current
}
```

- [ ] **Step 2: Create useSound hook**

Create `src/dashboard/web/src/hooks/useSound.ts`:

```typescript
import { useCallback, useRef } from 'react'

const AUDIO_CTX_KEY = '__prism_audio_ctx__'

function getAudioContext(): AudioContext | null {
  try {
    if (!(window as Record<string, unknown>)[AUDIO_CTX_KEY]) {
      (window as Record<string, unknown>)[AUDIO_CTX_KEY] = new AudioContext()
    }
    return (window as Record<string, unknown>)[AUDIO_CTX_KEY] as AudioContext
  } catch {
    return null
  }
}

function playTone(frequency: number, duration: number, type: OscillatorType = 'sine') {
  const ctx = getAudioContext()
  if (!ctx) return
  const osc = ctx.createOscillator()
  const gain = ctx.createGain()
  osc.type = type
  osc.frequency.value = frequency
  gain.gain.setValueAtTime(0.08, ctx.currentTime)
  gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + duration)
  osc.connect(gain)
  gain.connect(ctx.destination)
  osc.start()
  osc.stop(ctx.currentTime + duration)
}

export function useSound() {
  const lastPlayRef = useRef(0)

  const playAlert = useCallback((type: 'regime_change' | 'kill_switch' | 'info') => {
    const now = Date.now()
    if (now - lastPlayRef.current < 2000) return // debounce 2s
    lastPlayRef.current = now

    switch (type) {
      case 'regime_change':
        playTone(880, 0.15, 'sine')
        setTimeout(() => playTone(1100, 0.15, 'sine'), 180)
        break
      case 'kill_switch':
        playTone(440, 0.3, 'square')
        setTimeout(() => playTone(330, 0.3, 'square'), 350)
        break
      case 'info':
        playTone(660, 0.1, 'sine')
        break
    }
  }, [])

  return { playAlert }
}
```

- [ ] **Step 3: Verify build**

```bash
cd src/dashboard/web && npx tsc --noEmit
```

Expected: No errors.

- [ ] **Step 4: Commit**

```bash
git add src/dashboard/web/src/hooks/usePrevious.ts src/dashboard/web/src/hooks/useSound.ts
git commit -m "feat(dashboard): add usePrevious and useSound hooks"
```

---

## Task 4: Shared UI Components

**Files:**
- Create: `src/dashboard/web/src/components/TickingNumber.tsx`
- Create: `src/dashboard/web/src/components/Skeleton.tsx`
- Create: `src/dashboard/web/src/components/Toast.tsx`
- Create: `src/dashboard/web/src/components/CollapsibleSection.tsx`
- Rewrite: `src/dashboard/web/src/components/StatsCard.tsx`
- Rewrite: `src/dashboard/web/src/components/TimeframeSelector.tsx`
- Rewrite: `src/dashboard/web/src/components/TrafficLight.tsx`

- [ ] **Step 1: Create TickingNumber component**

Create `src/dashboard/web/src/components/TickingNumber.tsx`:

```typescript
import { memo, useRef, useEffect } from 'react'
import { usePrevious } from '../hooks/usePrevious'

interface Props {
  value: number | null | undefined
  format?: (n: number) => string
  className?: string
}

export default memo(function TickingNumber({ value, format, className = '' }: Props) {
  const prev = usePrevious(value)
  const ref = useRef<HTMLSpanElement>(null)

  useEffect(() => {
    if (value == null || prev == null || value === prev || !ref.current) return
    const cls = value > prev ? 'tick-up' : 'tick-down'
    ref.current.classList.remove('tick-up', 'tick-down')
    // Force reflow to restart animation
    void ref.current.offsetWidth
    ref.current.classList.add(cls)
  }, [value, prev])

  const text = value == null ? '--' : format ? format(value) : String(value)

  return (
    <span ref={ref} className={`mono ${className}`}>
      {text}
    </span>
  )
})
```

- [ ] **Step 2: Create Skeleton component**

Create `src/dashboard/web/src/components/Skeleton.tsx`:

```typescript
import { memo } from 'react'

interface Props {
  width?: string
  height?: string
  className?: string
}

export const Skeleton = memo(function Skeleton({ width = '100%', height = '20px', className = '' }: Props) {
  return <div className={`skeleton ${className}`} style={{ width, height }} />
})

export function StatsBarSkeleton({ columns = 5 }: { columns?: number }) {
  return (
    <div className="stats-bar" style={{ gridTemplateColumns: `repeat(${columns}, 1fr)` }}>
      {Array.from({ length: columns }, (_, i) => (
        <div key={i} style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <Skeleton width="60%" height="10px" />
          <Skeleton width="50%" height="24px" />
          <Skeleton width="40%" height="10px" />
        </div>
      ))}
    </div>
  )
}

export function ChartSkeleton() {
  return (
    <div className="card" style={{ padding: 16 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 14 }}>
        <Skeleton width="100px" height="12px" />
        <Skeleton width="140px" height="24px" />
      </div>
      <Skeleton width="100%" height="260px" />
    </div>
  )
}

export function TableSkeleton({ rows = 5 }: { rows?: number }) {
  return (
    <div className="card" style={{ padding: 16 }}>
      <Skeleton width="140px" height="12px" className="" />
      <div style={{ marginTop: 14, display: 'flex', flexDirection: 'column', gap: 12 }}>
        {Array.from({ length: rows }, (_, i) => (
          <div key={i} style={{ display: 'flex', gap: 16 }}>
            <Skeleton width="50px" height="14px" />
            <Skeleton width="80px" height="14px" />
            <Skeleton width="60px" height="14px" />
            <Skeleton width="60px" height="14px" />
            <Skeleton width="50px" height="14px" />
          </div>
        ))}
      </div>
    </div>
  )
}
```

- [ ] **Step 3: Create Toast component**

Create `src/dashboard/web/src/components/Toast.tsx`:

```typescript
import { useState, useCallback, useRef, useEffect, createContext, useContext, memo } from 'react'

interface ToastItem {
  id: number
  type: 'info' | 'warning' | 'danger' | 'success'
  title: string
  message: string
  exiting?: boolean
}

interface ToastCtx {
  addToast: (type: ToastItem['type'], title: string, message: string) => void
}

const ToastContext = createContext<ToastCtx>({ addToast: () => {} })
export const useToast = () => useContext(ToastContext)

const BORDER_COLORS: Record<ToastItem['type'], string> = {
  info: 'var(--accent)',
  warning: 'var(--yellow)',
  danger: 'var(--red)',
  success: 'var(--green)',
}

const ICONS: Record<ToastItem['type'], string> = {
  info: '\u{1F504}',
  warning: '\u{26A0}\u{FE0F}',
  danger: '\u{1F6A8}',
  success: '\u{2705}',
}

const ToastCard = memo(function ToastCard({ toast, onDismiss }: { toast: ToastItem; onDismiss: (id: number) => void }) {
  return (
    <div
      className={toast.exiting ? 'toast-exit' : 'toast-enter'}
      style={{
        background: 'var(--bg-card)',
        border: '1px solid var(--border)',
        borderLeft: `3px solid ${BORDER_COLORS[toast.type]}`,
        borderRadius: 8,
        padding: '12px 16px',
        display: 'flex',
        alignItems: 'center',
        gap: 10,
        boxShadow: '0 8px 32px #00000060',
        maxWidth: 360,
        cursor: 'pointer',
        backdropFilter: 'blur(8px)',
      }}
      onClick={() => onDismiss(toast.id)}
    >
      <span style={{ fontSize: 16, flexShrink: 0 }}>{ICONS[toast.type]}</span>
      <div style={{ minWidth: 0 }}>
        <div style={{ fontSize: 12, fontWeight: 600, color: 'var(--text-primary)' }}>{toast.title}</div>
        <div style={{ fontSize: 11, color: 'var(--text-secondary)', marginTop: 1 }}>{toast.message}</div>
      </div>
    </div>
  )
})

export function ToastProvider({ children }: { children: React.ReactNode }) {
  const [toasts, setToasts] = useState<ToastItem[]>([])
  const idRef = useRef(0)

  const dismiss = useCallback((id: number) => {
    setToasts(prev => prev.map(t => t.id === id ? { ...t, exiting: true } : t))
    setTimeout(() => setToasts(prev => prev.filter(t => t.id !== id)), 300)
  }, [])

  const addToast = useCallback((type: ToastItem['type'], title: string, message: string) => {
    const id = ++idRef.current
    setToasts(prev => {
      const next = [...prev, { id, type, title, message }]
      return next.slice(-3) // max 3 visible
    })
    setTimeout(() => dismiss(id), 8000)
  }, [dismiss])

  return (
    <ToastContext.Provider value={{ addToast }}>
      {children}
      <div style={{
        position: 'fixed', top: 16, right: 16, zIndex: 9999,
        display: 'flex', flexDirection: 'column', gap: 8,
        pointerEvents: 'none',
      }}>
        {toasts.map(t => (
          <div key={t.id} style={{ pointerEvents: 'auto' }}>
            <ToastCard toast={t} onDismiss={dismiss} />
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  )
}
```

- [ ] **Step 4: Create CollapsibleSection component**

Create `src/dashboard/web/src/components/CollapsibleSection.tsx`:

```typescript
import { useState, useRef, useEffect, useCallback, memo } from 'react'

interface Props {
  id: string
  title: string
  badge?: React.ReactNode
  defaultOpen?: boolean
  children: React.ReactNode
}

export default memo(function CollapsibleSection({ id, title, badge, defaultOpen = true, children }: Props) {
  const storageKey = `prism-collapse-${id}`
  const [open, setOpen] = useState(() => {
    const stored = localStorage.getItem(storageKey)
    return stored !== null ? stored === '1' : defaultOpen
  })
  const contentRef = useRef<HTMLDivElement>(null)

  const toggle = useCallback(() => {
    setOpen(prev => {
      const next = !prev
      localStorage.setItem(storageKey, next ? '1' : '0')
      return next
    })
  }, [storageKey])

  useEffect(() => {
    const el = contentRef.current
    if (!el) return
    if (open) {
      el.style.maxHeight = el.scrollHeight + 'px'
      el.style.opacity = '1'
    } else {
      el.style.maxHeight = '0'
      el.style.opacity = '0'
    }
  }, [open])

  return (
    <div className="card" style={{ overflow: 'hidden' }}>
      <div
        onClick={toggle}
        style={{
          display: 'flex', justifyContent: 'space-between', alignItems: 'center',
          padding: '14px 16px', cursor: 'pointer', userSelect: 'none',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <span className="label">{title}</span>
          {badge}
        </div>
        <span style={{
          color: 'var(--text-secondary)', fontSize: 10,
          transform: open ? 'rotate(180deg)' : 'rotate(0)',
          transition: 'transform 0.2s',
        }}>
          &#9660;
        </span>
      </div>
      <div ref={contentRef} className="collapsible-content" style={{ maxHeight: open ? 2000 : 0, opacity: open ? 1 : 0 }}>
        <div style={{ padding: '0 16px 16px' }}>
          {children}
        </div>
      </div>
    </div>
  )
})
```

- [ ] **Step 5: Rewrite StatsCard**

Replace entire `src/dashboard/web/src/components/StatsCard.tsx`:

```typescript
import { memo } from 'react'

interface Props {
  label: string
  value: string | React.ReactNode
  subtext?: string
  color?: 'green' | 'red' | 'yellow' | 'default'
}

const COLOR_MAP = {
  green: 'var(--green)',
  red: 'var(--red)',
  yellow: 'var(--yellow)',
  default: '#fff',
} as const

export default memo(function StatsCard({ label, value, subtext, color = 'default' }: Props) {
  return (
    <div>
      <div className="label">{label}</div>
      <div className="mono" style={{ fontSize: 26, fontWeight: 700, marginTop: 4, color: COLOR_MAP[color] }}>
        {value}
      </div>
      {subtext && <div style={{ color: 'var(--text-secondary)', fontSize: 11, marginTop: 2 }}>{subtext}</div>}
    </div>
  )
})
```

Note: StatsCard no longer renders its own card wrapper — it sits inside a `.stats-bar` cell.

- [ ] **Step 6: Rewrite TimeframeSelector**

Replace entire `src/dashboard/web/src/components/TimeframeSelector.tsx`:

```typescript
import { memo, useCallback } from 'react'

export type Timeframe = '1m' | '1h' | '1d' | '1w'

interface Props {
  value: Timeframe
  onChange: (tf: Timeframe) => void
  options?: Timeframe[]
}

const LABELS: Record<Timeframe, string> = { '1m': '1M', '1h': '1H', '1d': '1D', '1w': '1W' }

export default memo(function TimeframeSelector({ value, onChange, options }: Props) {
  const items = options ?? (['1m', '1h', '1d', '1w'] as Timeframe[])

  return (
    <div style={{ display: 'flex', gap: 2, background: 'var(--bg-base)', borderRadius: 6, padding: 3 }}>
      {items.map(tf => (
        <button
          key={tf}
          onClick={() => onChange(tf)}
          style={{
            padding: '4px 10px',
            fontSize: 11,
            fontWeight: value === tf ? 600 : 400,
            background: value === tf ? 'var(--accent)' : 'transparent',
            color: value === tf ? 'white' : 'var(--text-secondary)',
            border: 'none',
            borderRadius: 4,
            cursor: 'pointer',
            transition: 'all 0.15s',
            fontFamily: 'inherit',
          }}
        >
          {LABELS[tf]}
        </button>
      ))}
    </div>
  )
})
```

- [ ] **Step 7: Rewrite TrafficLight**

Replace entire `src/dashboard/web/src/components/TrafficLight.tsx`:

```typescript
import { memo } from 'react'

interface Props {
  status: 'GREEN' | 'YELLOW' | 'RED'
  label?: string
}

const CONFIG = {
  GREEN: { bg: 'var(--green)', text: 'All Clear' },
  YELLOW: { bg: 'var(--yellow)', text: 'Warning' },
  RED: { bg: 'var(--red)', text: 'Critical' },
} as const

export default memo(function TrafficLight({ status, label }: Props) {
  const cfg = CONFIG[status]
  return (
    <div className="card" style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 8, padding: '24px 32px' }}>
      <div style={{
        width: 36, height: 36, borderRadius: '50%', background: cfg.bg,
        boxShadow: `0 0 16px ${cfg.bg}60, 0 0 0 6px ${cfg.bg}20`,
      }} />
      <p style={{ fontSize: 18, fontWeight: 700, color: 'white' }}>{status}</p>
      <p style={{ fontSize: 11, color: 'var(--text-secondary)' }}>{label || cfg.text}</p>
    </div>
  )
})
```

- [ ] **Step 8: Verify build**

```bash
cd src/dashboard/web && npx tsc --noEmit && npm run build
```

Expected: No errors. Build succeeds.

- [ ] **Step 9: Commit**

```bash
git add src/dashboard/web/src/components/ src/dashboard/web/src/hooks/
git commit -m "feat(dashboard): add TickingNumber, Skeleton, Toast, CollapsibleSection + rewrite StatsCard, TimeframeSelector, TrafficLight"
```

---

## Task 5: Lightweight Charts Wrapper

**Files:**
- Create: `src/dashboard/web/src/components/Chart.tsx`

- [ ] **Step 1: Create Chart wrapper component**

Create `src/dashboard/web/src/components/Chart.tsx`:

```typescript
import { memo, useRef, useEffect, useCallback } from 'react'
import {
  createChart,
  type IChartApi,
  type ISeriesApi,
  type DeepPartial,
  type ChartOptions,
  type AreaSeriesOptions,
  type LineSeriesOptions,
  ColorType,
  LineStyle,
  type AreaData,
  type LineData,
  type Time,
} from 'lightweight-charts'

const CHART_DEFAULTS: DeepPartial<ChartOptions> = {
  layout: {
    background: { type: ColorType.Solid, color: '#10121a' },
    textColor: '#6b7280',
    fontFamily: "'Fira Code', monospace",
    fontSize: 9,
  },
  grid: {
    vertLines: { color: '#1c1f2b', style: LineStyle.Solid },
    horzLines: { color: '#1c1f2b', style: LineStyle.Solid },
  },
  crosshair: {
    vertLine: { color: '#6b728040', labelBackgroundColor: '#2962ff' },
    horzLine: { color: '#6b728040', labelBackgroundColor: '#2962ff' },
  },
  rightPriceScale: {
    borderColor: '#1c1f2b',
  },
  timeScale: {
    borderColor: '#1c1f2b',
    timeVisible: false,
  },
  handleScroll: true,
  handleScale: true,
}

export interface AreaSeriesConfig {
  type: 'area'
  data: AreaData<Time>[]
  options?: DeepPartial<AreaSeriesOptions>
}

export interface LineSeriesConfig {
  type: 'line'
  data: LineData<Time>[]
  options?: DeepPartial<LineSeriesOptions>
}

export type SeriesConfig = AreaSeriesConfig | LineSeriesConfig

interface Props {
  series: SeriesConfig[]
  height?: number
  chartOptions?: DeepPartial<ChartOptions>
  timeVisible?: boolean
}

export default memo(function Chart({ series, height = 260, chartOptions, timeVisible }: Props) {
  const containerRef = useRef<HTMLDivElement>(null)
  const chartRef = useRef<IChartApi | null>(null)
  const seriesRefs = useRef<ISeriesApi<'Area' | 'Line'>[]>([])

  // Create chart on mount
  useEffect(() => {
    if (!containerRef.current) return
    const opts = {
      ...CHART_DEFAULTS,
      ...chartOptions,
      width: containerRef.current.clientWidth,
      height,
    }
    if (timeVisible !== undefined) {
      opts.timeScale = { ...opts.timeScale, timeVisible }
    }
    const chart = createChart(containerRef.current, opts)
    chartRef.current = chart

    return () => {
      chart.remove()
      chartRef.current = null
      seriesRefs.current = []
    }
  }, [height, timeVisible]) // eslint-disable-line react-hooks/exhaustive-deps

  // Update series data
  useEffect(() => {
    const chart = chartRef.current
    if (!chart) return

    // Remove old series
    seriesRefs.current.forEach(s => {
      try { chart.removeSeries(s) } catch { /* already removed */ }
    })
    seriesRefs.current = []

    // Add new series
    series.forEach(cfg => {
      if (cfg.data.length === 0) return
      if (cfg.type === 'area') {
        const s = chart.addAreaSeries({
          lineColor: '#2962ff',
          topColor: 'rgba(41, 98, 255, 0.3)',
          bottomColor: 'rgba(41, 98, 255, 0)',
          lineWidth: 2,
          crosshairMarkerRadius: 5,
          crosshairMarkerBorderColor: '#10121a',
          crosshairMarkerBorderWidth: 2,
          ...cfg.options,
        })
        s.setData(cfg.data)
        seriesRefs.current.push(s)
      } else {
        const s = chart.addLineSeries({
          color: '#6b7280',
          lineWidth: 1,
          crosshairMarkerRadius: 3,
          ...cfg.options,
        })
        s.setData(cfg.data)
        seriesRefs.current.push(s)
      }
    })

    chart.timeScale().fitContent()
  }, [series])

  // Handle resize
  useEffect(() => {
    const container = containerRef.current
    const chart = chartRef.current
    if (!container || !chart) return

    const observer = new ResizeObserver(entries => {
      const { width } = entries[0].contentRect
      chart.applyOptions({ width })
    })
    observer.observe(container)
    return () => observer.disconnect()
  }, [])

  return <div ref={containerRef} style={{ borderRadius: 6, overflow: 'hidden' }} />
})
```

- [ ] **Step 2: Verify build**

```bash
cd src/dashboard/web && npx tsc --noEmit
```

Expected: No errors.

- [ ] **Step 3: Commit**

```bash
git add src/dashboard/web/src/components/Chart.tsx
git commit -m "feat(dashboard): add Lightweight Charts React wrapper component"
```

---

## Task 6: App Shell — 5 Tabs, Header, Toast Container

**Files:**
- Rewrite: `src/dashboard/web/src/App.tsx`

- [ ] **Step 1: Rewrite App.tsx**

Replace entire `src/dashboard/web/src/App.tsx`:

```typescript
import { createContext, useContext, useMemo } from 'react'
import { Routes, Route, NavLink } from 'react-router-dom'
import { useWebSocket, type DashboardState } from './hooks/useWebSocket'
import { ToastProvider } from './components/Toast'
import TickingNumber from './components/TickingNumber'
import Portfolio from './pages/Portfolio'
import Regime from './pages/Regime'
import Signals from './pages/Signals'
import Risk from './pages/Risk'
import Alerts from './pages/Alerts'

const tabs = [
  { to: '/', label: 'Portfolio' },
  { to: '/regime', label: 'Regime' },
  { to: '/signals', label: 'Signals' },
  { to: '/risk', label: 'Risk' },
  { to: '/alerts', label: 'Alerts' },
]

interface DashboardCtx {
  state: DashboardState
  connected: boolean
  lastUpdate: Date | null
}

const DashboardContext = createContext<DashboardCtx>(null!)
export const useDashboard = () => useContext(DashboardContext)

const fmtPrice = (n: number) => n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })

function App() {
  const { state, connected, lastUpdate } = useWebSocket()
  const { prices, feed_connected } = state.live

  // Top 5 assets by absolute price (show all we have)
  const tickerSymbols = useMemo(() => {
    const entries = Object.entries(prices)
    return entries.slice(0, 5)
  }, [prices])

  return (
    <DashboardContext.Provider value={{ state, connected, lastUpdate }}>
      <ToastProvider>
        <div style={{ minHeight: '100vh', background: 'var(--bg-base)' }}>
          {/* Header */}
          <header style={{
            display: 'flex', justifyContent: 'space-between', alignItems: 'center',
            padding: '10px 28px', borderBottom: '1px solid var(--border)',
            background: 'var(--bg-header)',
          }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
              <span style={{ fontSize: 18, fontWeight: 700, color: '#fff', letterSpacing: -0.3 }}>PRISM</span>
              <span style={{
                background: 'linear-gradient(135deg, #2962ff20, #2962ff10)',
                color: '#5b8def', padding: '3px 10px', borderRadius: 5,
                fontSize: 11, fontWeight: 600, border: '1px solid #2962ff30',
              }}>PAPER</span>
            </div>

            {/* Live ticker */}
            <div style={{ display: 'flex', gap: 20, fontSize: 12 }} className="mono">
              {tickerSymbols.map(([sym, price]) => (
                <span key={sym} style={{ color: 'var(--text-secondary)' }}>
                  {sym}{' '}
                  <TickingNumber
                    value={price}
                    format={fmtPrice}
                    className=""
                  />
                </span>
              ))}
              {feed_connected && tickerSymbols.length > 0 && (
                <span className="dot-live" style={{ alignSelf: 'center' }} />
              )}
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 14, fontSize: 11 }}>
              {lastUpdate && (
                <span className="mono" style={{ color: 'var(--text-secondary)' }}>
                  {lastUpdate.toLocaleTimeString()}
                </span>
              )}
              <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
                {feed_connected
                  ? <span className="dot-live" />
                  : <span style={{ width: 7, height: 7, borderRadius: '50%', background: 'var(--red)', display: 'inline-block' }} />
                }
                <span style={{ color: 'var(--text-secondary)' }}>{feed_connected ? 'Coinbase' : 'No feed'}</span>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
                <span style={{
                  width: 7, height: 7, borderRadius: '50%', display: 'inline-block',
                  background: connected ? 'var(--accent)' : 'var(--red)',
                }} />
                <span style={{ color: 'var(--text-secondary)' }}>{connected ? 'WS' : 'Disconnected'}</span>
              </div>
            </div>
          </header>

          {/* Tabs */}
          <nav style={{
            display: 'flex', gap: 0, padding: '0 28px',
            borderBottom: '1px solid var(--border)', background: 'var(--bg-header)',
          }}>
            {tabs.map(tab => (
              <NavLink
                key={tab.to}
                to={tab.to}
                end={tab.to === '/'}
                style={({ isActive }) => ({
                  padding: '11px 18px',
                  fontSize: 13,
                  fontWeight: isActive ? 600 : 400,
                  color: isActive ? '#fff' : 'var(--text-secondary)',
                  borderBottom: isActive ? '2px solid var(--accent)' : '2px solid transparent',
                  textDecoration: 'none',
                  transition: 'color 0.15s',
                })}
              >
                {tab.label}
              </NavLink>
            ))}
          </nav>

          {/* Disconnected banner */}
          {!connected && (
            <div style={{
              background: '#78350f30', borderBottom: '1px solid #92400e50',
              padding: '8px 28px', fontSize: 12, color: '#fcd34d',
            }}>
              WebSocket disconnected. Attempting to reconnect...
            </div>
          )}

          {/* Content */}
          <main style={{ maxWidth: 1400, margin: '0 auto', padding: '16px 28px' }} className="page-enter">
            <Routes>
              <Route path="/" element={<Portfolio />} />
              <Route path="/regime" element={<Regime />} />
              <Route path="/signals" element={<Signals />} />
              <Route path="/risk" element={<Risk />} />
              <Route path="/alerts" element={<Alerts />} />
            </Routes>
          </main>
        </div>
      </ToastProvider>
    </DashboardContext.Provider>
  )
}

export default App
```

- [ ] **Step 2: Create placeholder pages for Signals and Alerts**

These will be fleshed out in later tasks. Create minimal versions so the build passes.

Create `src/dashboard/web/src/pages/Signals.tsx`:

```typescript
import { useDashboard } from '../App'

export default function Signals() {
  const { state } = useDashboard()
  return <div className="page-enter"><p style={{ color: 'var(--text-secondary)' }}>Signals page — implementing...</p></div>
}
```

Create `src/dashboard/web/src/pages/Alerts.tsx`:

```typescript
import { useDashboard } from '../App'

export default function Alerts() {
  const { state } = useDashboard()
  return <div className="page-enter"><p style={{ color: 'var(--text-secondary)' }}>Alerts page — implementing...</p></div>
}
```

- [ ] **Step 3: Verify build**

```bash
cd src/dashboard/web && npx tsc --noEmit && npm run build
```

Expected: Build succeeds.

- [ ] **Step 4: Commit**

```bash
git add src/dashboard/web/src/App.tsx src/dashboard/web/src/pages/Signals.tsx src/dashboard/web/src/pages/Alerts.tsx
git commit -m "feat(dashboard): app shell with 5 tabs, ticker header, toast container"
```

---

## Task 7: Portfolio Page

**Files:**
- Rewrite: `src/dashboard/web/src/pages/Portfolio.tsx`

This is the largest single page. It uses Chart (Lightweight Charts), TickingNumber, StatsCard, CollapsibleSection, TimeframeSelector, and Skeleton.

- [ ] **Step 1: Rewrite Portfolio.tsx**

Replace entire `src/dashboard/web/src/pages/Portfolio.tsx` with the new layout. The file will be ~300 lines. Key structure:

1. Hooks: `useDashboard()`, `useNavHistory('1w')`, `useBenchmarks(timeframe)`, all memoized chart data
2. Loading state → `StatsBarSkeleton` + `ChartSkeleton` + `TableSkeleton`
3. Stats bar: 5-cell grid with `StatsCard` inside `.stats-bar`
4. Chart + sidebar grid: `Chart` component for equity curve (area + 2 line overlays), sidebar with drawdown mini chart, Sharpe mini chart, regime posterior bar
5. Collapsible positions table with `TickingNumber` cells for live prices

The chart data conversion from the WebSocket format to Lightweight Charts format (`{ time: string, value: number }`) happens in `useMemo` blocks.

**Important:** Lightweight Charts expects `time` as `'YYYY-MM-DD'` string for daily data. The WebSocket `history[].date` is already in this format. For sub-daily (`1m`, `1h`), use Unix timestamps.

Full implementation: write the complete file following the layout from the approved mockup (stats bar → chart grid with sidebar → collapsible positions table). Use `TickingNumber` for live prices and P&L values. Use the `.data-table`, `.badge-long`, `.badge-short` CSS classes from the design system.

- [ ] **Step 2: Verify the page renders**

```bash
cd src/dashboard/web && npx tsc --noEmit && npm run build
```

Then start the API + open `http://127.0.0.1:8000` and verify the Portfolio tab renders with the new design.

- [ ] **Step 3: Commit**

```bash
git add src/dashboard/web/src/pages/Portfolio.tsx
git commit -m "feat(dashboard): rewrite Portfolio page with Lightweight Charts + new design"
```

---

## Task 8: Regime Page

**Files:**
- Rewrite: `src/dashboard/web/src/pages/Regime.tsx`

- [ ] **Step 1: Rewrite Regime.tsx**

Slimmed down version — the signals/IC routing table moves to the Signals tab. This page shows:
1. Stats bar: Regime, Exposure, P(Trending), P(Choppy), P(Stress)
2. Posterior stacked area chart (3 area series in Lightweight Charts — stacking requires baseline series approach or 3 overlapping areas)
3. Phi bar chart (keep as inline SVG — Lightweight Charts doesn't do horizontal bar charts)
4. BOCPD sparkline (line series, 0-1 range)

**Note on stacked areas:** Lightweight Charts does not have native stacked area. Use 3 area series where each value is cumulative (Trending, Trending+Choppy, Trending+Choppy+Stress=1.0) with decreasing opacity. OR keep this specific chart as an inline SVG since it's conceptually different from a time-series price chart.

Recommended: Use inline SVG for the posterior stacked area and phi bar chart. Use Lightweight Charts only for BOCPD (it's a proper time series).

- [ ] **Step 2: Verify build and render**

```bash
cd src/dashboard/web && npx tsc --noEmit && npm run build
```

- [ ] **Step 3: Commit**

```bash
git add src/dashboard/web/src/pages/Regime.tsx
git commit -m "feat(dashboard): rewrite Regime page with new design"
```

---

## Task 9: Signals Page

**Files:**
- Rewrite: `src/dashboard/web/src/pages/Signals.tsx`

- [ ] **Step 1: Implement Signals page**

Full signals table — 18 assets × 5 columns (Asset, Net Forecast, TF IC, CT IC, FC IC). Color-coded forecast cells with gradient from green (positive) to red (negative). Uses the `.data-table` CSS class. Sortable by clicking column headers (local state, no library needed — just `Array.sort`).

The data comes from `state.signals.latest` which already has `{ symbol, net_forecast, tf_ic, ct_ic, fc_ic }` per asset.

- [ ] **Step 2: Verify and commit**

```bash
cd src/dashboard/web && npx tsc --noEmit && npm run build
git add src/dashboard/web/src/pages/Signals.tsx
git commit -m "feat(dashboard): implement Signals page with sortable IC routing table"
```

---

## Task 10: Risk Page

**Files:**
- Rewrite: `src/dashboard/web/src/pages/Risk.tsx`

- [ ] **Step 1: Rewrite Risk.tsx**

Updated design: TrafficLight (centered), kill switch banner, risk flags grid, metrics row, collapsible data freshness matrix. Alerts section removed (now on Alerts tab).

Uses `CollapsibleSection` for the data freshness grid. Uses new design tokens for all colors.

- [ ] **Step 2: Verify and commit**

```bash
cd src/dashboard/web && npx tsc --noEmit && npm run build
git add src/dashboard/web/src/pages/Risk.tsx
git commit -m "feat(dashboard): rewrite Risk page with new design, collapsible data freshness"
```

---

## Task 11: Alerts Page

**Files:**
- Rewrite: `src/dashboard/web/src/pages/Alerts.tsx`

- [ ] **Step 1: Implement Alerts page**

Alert log with toast-style cards. Data from `state.risk.alerts`. Filterable by alert type (dropdown or pill selector). Shows timestamp + icon + alert_type + payload summary. Most recent first.

Uses the same `ICONS` and `BORDER_COLORS` from the Toast component for consistency.

- [ ] **Step 2: Verify and commit**

```bash
cd src/dashboard/web && npx tsc --noEmit && npm run build
git add src/dashboard/web/src/pages/Alerts.tsx
git commit -m "feat(dashboard): implement Alerts page with filterable alert log"
```

---

## Task 12: Toast Integration + Sound Alerts

**Files:**
- Modify: `src/dashboard/web/src/App.tsx` (or a new hook)

- [ ] **Step 1: Add regime change detection and toast firing**

Create a small effect in `App.tsx` (or a `useAlertWatcher` hook) that:
1. Tracks previous `state.regime.current.dominant_regime` via `usePrevious`
2. On change: fires `addToast('info', 'Regime Change', \`${prev} → ${current}\`)`  and `playAlert('regime_change')`
3. Tracks `state.risk.status.kill_switch_active` — on transition to true: fires danger toast + `playAlert('kill_switch')`

- [ ] **Step 2: Verify toasts appear**

Start the API, open dashboard. Simulate a regime change by modifying paper_trade.db (or wait for a real one). Verify toast appears in top-right, auto-dismisses after 8s.

- [ ] **Step 3: Commit**

```bash
git add src/dashboard/web/src/
git commit -m "feat(dashboard): wire toast notifications and sound alerts for regime changes"
```

---

## Task 13: Final Polish & Verification

- [ ] **Step 1: Full build**

```bash
cd src/dashboard/web && npm run build
```

Expected: No errors. Check chunk sizes — `charts` chunk should be ~40KB gzip.

- [ ] **Step 2: Visual verification**

Start API: `uv run uvicorn src.dashboard.api.main:app --host 127.0.0.1 --port 8000`

Check each tab:
- [ ] Portfolio: stats bar, equity chart with crosshairs, drawdown/Sharpe sidebar, positions table with ticking prices
- [ ] Regime: posterior chart, phi bars, BOCPD sparkline
- [ ] Signals: 18-asset table with color-coded forecasts, sortable
- [ ] Risk: traffic light, flags, collapsible data freshness
- [ ] Alerts: alert log with filter

Check interactions:
- [ ] Live prices tick green/red on update
- [ ] Tab transitions fade in smoothly
- [ ] Collapsible sections remember state across tab switches
- [ ] Positions table hover highlights rows
- [ ] Responsive: resize to <1024px, verify stacked layout

- [ ] **Step 3: Backend tests still pass**

```bash
cd /c/Users/drewv/Desktop/PRISM && uv run pytest tests/ -x -q
```

Expected: All 922 tests pass (no backend changes).

- [ ] **Step 4: Final commit**

```bash
git add -A src/dashboard/web/
git commit -m "feat(dashboard): complete UI overhaul — Lightweight Charts, Outfit + Fira Code, 5-tab fintech terminal"
```

---

## Execution Summary

| Task | Description | Est. complexity |
|------|-------------|-----------------|
| 1 | Dependencies & config | Small |
| 2 | Design system CSS | Small |
| 3 | Utility hooks | Small |
| 4 | Shared UI components (7 files) | Medium |
| 5 | Lightweight Charts wrapper | Medium |
| 6 | App shell (5 tabs, header, toasts) | Medium |
| 7 | Portfolio page (full rewrite) | Large |
| 8 | Regime page (rewrite) | Medium |
| 9 | Signals page (new) | Medium |
| 10 | Risk page (rewrite) | Medium |
| 11 | Alerts page (new) | Small |
| 12 | Toast + sound integration | Small |
| 13 | Final polish & verification | Small |
