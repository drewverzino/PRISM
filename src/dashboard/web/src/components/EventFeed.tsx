import { useState, useEffect, useRef, useCallback } from 'react'
import type { DashboardState } from '../hooks/useWebSocket'
import { usePrevious } from '../hooks/usePrevious'

interface FeedEvent {
  id: string
  timestamp: Date
  type: 'regime_change' | 'data_stale' | 'kill_switch' | 'rebalance' | 'drawdown' | 'sharpe_warning' | 'recovery' | 'unknown'
  message: string
}

const EVENT_COLORS: Record<string, string> = {
  regime_change: 'var(--accent)',
  data_stale: 'var(--yellow)',
  kill_switch: 'var(--red)',
  rebalance: 'var(--green)',
  drawdown: 'var(--red)',
  sharpe_warning: 'var(--yellow)',
  recovery: 'var(--green)',
  unknown: 'var(--text-secondary)',
}

const EVENT_ICONS: Record<string, string> = {
  regime_change: '\u25C6',
  data_stale: '\u25B3',
  kill_switch: '\u2716',
  rebalance: '\u21BB',
  drawdown: '\u25BC',
  sharpe_warning: '\u25B3',
  recovery: '\u25B2',
  unknown: '\u2022',
}

function mapAlertType(alertType: string): FeedEvent['type'] {
  const map: Record<string, FeedEvent['type']> = {
    regime_change: 'regime_change',
    data_stale: 'data_stale',
    kill_switch: 'kill_switch',
    rebalance_summary: 'rebalance',
    rebalance: 'rebalance',
    drawdown_warning: 'drawdown',
    sharpe_warning: 'sharpe_warning',
    recovery: 'recovery',
  }
  return map[alertType] ?? 'unknown'
}

function formatAlertMessage(alert: DashboardState['risk']['alerts'][number]): string {
  const payload = alert.payload
  if (typeof payload === 'object' && payload !== null) {
    if ('message' in payload && typeof payload.message === 'string') return payload.message
    if ('description' in payload && typeof payload.description === 'string') return payload.description
  }
  return alert.alert_type.replace(/_/g, ' ')
}

const STORAGE_KEY = 'prism-event-feed-collapsed'

export default function EventFeed({ state }: { state: DashboardState }) {
  const [collapsed, setCollapsed] = useState(() => {
    try { return localStorage.getItem(STORAGE_KEY) === '1' } catch { return false }
  })
  const [synthEvents, setSynthEvents] = useState<FeedEvent[]>([])
  const idCounter = useRef(0)

  const prevRegime = usePrevious(state.regime.current.dominant_regime)

  // Synthesize regime change events
  useEffect(() => {
    const regime = state.regime.current.dominant_regime
    if (prevRegime && regime && prevRegime !== regime) {
      const event: FeedEvent = {
        id: `synth-${++idCounter.current}`,
        timestamp: new Date(),
        type: 'regime_change',
        message: `Regime: ${prevRegime} \u2192 ${regime}`,
      }
      setSynthEvents(prev => [event, ...prev].slice(0, 50))
    }
  }, [state.regime.current.dominant_regime, prevRegime])

  const toggleCollapsed = useCallback(() => {
    setCollapsed(prev => {
      const next = !prev
      try { localStorage.setItem(STORAGE_KEY, next ? '1' : '0') } catch { /* noop */ }
      return next
    })
  }, [])

  // Merge alert-sourced events with synthetic events
  const alertEvents: FeedEvent[] = state.risk.alerts.map((a, i) => ({
    id: `alert-${i}-${a.timestamp}`,
    timestamp: new Date(a.timestamp),
    type: mapAlertType(a.alert_type),
    message: formatAlertMessage(a),
  }))

  const allEvents = [...alertEvents, ...synthEvents]
    .sort((a, b) => b.timestamp.getTime() - a.timestamp.getTime())
    .slice(0, 50)

  const eventCount = allEvents.length

  return (
    <>
      {/* Collapsed toggle tab (visible when sidebar hidden) */}
      {collapsed && (
        <div
          onClick={toggleCollapsed}
          style={{
            position: 'fixed', right: 0, top: 120,
            background: 'var(--bg-card)', border: '1px solid var(--border)',
            borderRight: 'none', borderRadius: '6px 0 0 6px',
            padding: '8px 6px', cursor: 'pointer', zIndex: 20,
            writingMode: 'vertical-rl', textOrientation: 'mixed',
            fontSize: 10, color: 'var(--text-secondary)', letterSpacing: 0.5,
            display: 'flex', alignItems: 'center', gap: 6,
          }}
        >
          <span style={{
            writingMode: 'horizontal-tb',
            background: 'var(--accent)', color: 'white',
            borderRadius: 8, padding: '1px 5px', fontSize: 9, fontWeight: 600,
          }}>{eventCount}</span>
          EVENTS
        </div>
      )}

      {/* Sidebar */}
      <aside
        className="event-feed-sidebar"
        style={{
          width: collapsed ? 0 : 280,
          minWidth: collapsed ? 0 : 280,
          overflow: 'hidden',
          borderLeft: collapsed ? 'none' : '1px solid var(--border)',
          background: 'var(--bg-header)',
          display: 'flex', flexDirection: 'column',
          transition: 'width 0.2s, min-width 0.2s',
        }}
      >
        {/* Header */}
        <div
          onClick={toggleCollapsed}
          style={{
            padding: '12px 14px', borderBottom: '1px solid var(--border)',
            display: 'flex', alignItems: 'center', justifyContent: 'space-between',
            cursor: 'pointer', flexShrink: 0,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <span style={{
              fontSize: 10, fontWeight: 600, color: 'var(--text-secondary)',
              letterSpacing: 0.8, textTransform: 'uppercase',
            }}>Event Feed</span>
            <span style={{
              background: 'var(--accent)', color: 'white',
              borderRadius: 8, padding: '1px 6px', fontSize: 9, fontWeight: 600,
            }}>{eventCount}</span>
          </div>
          <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>{'\u2715'}</span>
        </div>

        {/* Event list */}
        <div style={{ flex: 1, overflowY: 'auto', padding: '4px 0' }}>
          {allEvents.length === 0 && (
            <div style={{ padding: '24px 14px', fontSize: 11, color: 'var(--text-secondary)', textAlign: 'center' }}>
              No events yet
            </div>
          )}
          {allEvents.map(event => (
            <div
              key={event.id}
              style={{
                padding: '8px 14px',
                borderLeft: `3px solid ${EVENT_COLORS[event.type] ?? EVENT_COLORS.unknown}`,
                marginBottom: 1,
              }}
            >
              <div style={{
                fontFamily: 'var(--font-mono)', fontSize: 10,
                color: 'var(--text-secondary)', marginBottom: 3,
              }}>
                {event.timestamp.toLocaleTimeString()}
                {' '}
                {event.timestamp.toLocaleDateString(undefined, { month: 'short', day: 'numeric' })}
              </div>
              <div style={{ fontSize: 11, color: 'var(--text-primary)', lineHeight: 1.4 }}>
                <span style={{ color: EVENT_COLORS[event.type] ?? EVENT_COLORS.unknown, marginRight: 5 }}>
                  {EVENT_ICONS[event.type] ?? EVENT_ICONS.unknown}
                </span>
                <span style={{
                  fontSize: 9, fontWeight: 600, textTransform: 'uppercase',
                  color: EVENT_COLORS[event.type] ?? EVENT_COLORS.unknown,
                  marginRight: 6, letterSpacing: 0.3,
                }}>
                  {event.type.replace(/_/g, ' ')}
                </span>
                <span style={{ color: 'var(--text-primary)' }}>{event.message}</span>
              </div>
            </div>
          ))}
        </div>
      </aside>
    </>
  )
}
