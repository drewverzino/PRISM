import { useState, useMemo } from 'react'
import { useDashboard } from '../App'

type FilterType = 'all' | 'regime_change' | 'kill_switch' | 'dd_warning' | 'data_stale'

const FILTERS: { key: FilterType; label: string }[] = [
  { key: 'all', label: 'All' },
  { key: 'regime_change', label: 'Regime Change' },
  { key: 'kill_switch', label: 'Kill Switch' },
  { key: 'dd_warning', label: 'DD Warning' },
  { key: 'data_stale', label: 'Data Stale' },
]

const ALERT_BORDER: Record<string, string> = {
  regime_change: 'var(--accent)',
  kill_switch: 'var(--red)',
  dd_warning: 'var(--yellow)',
  sharpe_warning: 'var(--yellow)',
  data_stale: 'var(--accent)',
  recovery: 'var(--green)',
  rebalance_summary: 'var(--accent)',
}

const ALERT_ICON: Record<string, string> = {
  regime_change: '\u{1F504}',
  kill_switch: '\u{1F6A8}',
  dd_warning: '\u{26A0}\u{FE0F}',
  sharpe_warning: '\u{1F4C9}',
  data_stale: '\u{23F0}',
  recovery: '\u{2705}',
  rebalance_summary: '\u{1F4CB}',
}

export default function Alerts() {
  const { state } = useDashboard()
  const alerts = state.risk.alerts
  const [filter, setFilter] = useState<FilterType>('all')

  const filtered = useMemo(() => {
    const sorted = [...alerts].reverse()
    if (filter === 'all') return sorted
    return sorted.filter(a => a.alert_type === filter)
  }, [alerts, filter])

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      {/* Filter pills */}
      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
        {FILTERS.map(f => (
          <button
            key={f.key}
            onClick={() => setFilter(f.key)}
            style={{
              padding: '6px 14px',
              fontSize: 11,
              fontWeight: filter === f.key ? 600 : 400,
              background: filter === f.key ? 'var(--accent)' : 'var(--bg-card)',
              color: filter === f.key ? 'white' : 'var(--text-secondary)',
              border: `1px solid ${filter === f.key ? 'var(--accent)' : 'var(--border)'}`,
              borderRadius: 6,
              cursor: 'pointer',
              fontFamily: 'inherit',
              transition: 'all 0.15s',
            }}
          >
            {f.label}
          </button>
        ))}
      </div>

      {/* Alert cards */}
      {filtered.length === 0 ? (
        <div className="card" style={{ padding: 40, textAlign: 'center' }}>
          <p style={{ color: 'var(--text-secondary)', fontSize: 13, margin: 0 }}>
            No alerts recorded yet
          </p>
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          {filtered.map((alert, i) => {
            const borderColor = ALERT_BORDER[alert.alert_type] ?? 'var(--accent)'
            const icon = ALERT_ICON[alert.alert_type] ?? '\u{1F514}'
            const payloadStr = Object.entries(alert.payload)
              .map(([k, v]) => `${k}: ${typeof v === 'object' ? JSON.stringify(v) : String(v)}`)
              .join(' | ')

            return (
              <div
                key={i}
                className="card"
                style={{
                  padding: '12px 16px',
                  borderLeft: `3px solid ${borderColor}`,
                  display: 'flex',
                  alignItems: 'flex-start',
                  gap: 12,
                }}
              >
                <span style={{ fontSize: 16, flexShrink: 0, lineHeight: 1.4 }}>{icon}</span>
                <div style={{ flex: 1, minWidth: 0 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 2 }}>
                    <span style={{ fontSize: 12, fontWeight: 600, color: 'white' }}>
                      {alert.alert_type.replace(/_/g, ' ')}
                    </span>
                    <span className="mono" style={{ fontSize: 10, color: 'var(--text-secondary)' }}>
                      {alert.timestamp.slice(0, 19)}
                    </span>
                  </div>
                  {payloadStr && (
                    <p className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)', margin: 0, wordBreak: 'break-all' }}>
                      {payloadStr}
                    </p>
                  )}
                </div>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}
