import { useMemo } from 'react'
import type { DashboardState } from '../hooks/useWebSocket'

interface Props {
  state: DashboardState
  connected: boolean
  lastUpdate: Date | null
}

export default function StatusBar({ state, connected, lastUpdate }: Props) {
  const latency = useMemo(() => {
    if (!lastUpdate) return null
    const ms = Date.now() - lastUpdate.getTime()
    return (ms / 1000).toFixed(1)
  }, [lastUpdate])

  const freshness = useMemo(() => {
    const items = state.risk.data_freshness
    if (!items.length) return { fresh: 0, total: 0 }
    const fresh = items.filter(d => d.status === 'GREEN').length
    return { fresh, total: items.length }
  }, [state.risk.data_freshness])

  const feedConnected = state.live.feed_connected
  const weeksLogged = state.risk.status.weeks_logged

  const dotStyle = (ok: boolean): React.CSSProperties => ({
    width: 6, height: 6, borderRadius: '50%',
    background: ok ? 'var(--green)' : 'var(--red)',
    display: 'inline-block', flexShrink: 0,
  })

  const separatorStyle: React.CSSProperties = {
    color: 'var(--border)', margin: '0 10px', userSelect: 'none',
  }

  return (
    <div style={{
      borderTop: '1px solid var(--border)',
      background: 'var(--bg-header)',
      padding: '6px 24px',
      display: 'flex',
      alignItems: 'center',
      fontFamily: 'var(--font-mono)',
      fontSize: 10,
      color: 'var(--text-secondary)',
      gap: 0,
      flexShrink: 0,
    }}>
      {/* WS status */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
        <span style={dotStyle(connected)} />
        <span>WS {connected ? 'Connected' : 'Disconnected'}</span>
        {connected && latency && <span>{latency}s</span>}
      </div>

      <span style={separatorStyle}>|</span>

      {/* Coinbase feed */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
        <span style={dotStyle(feedConnected)} />
        <span>{feedConnected ? 'Coinbase Live' : 'Coinbase Down'}</span>
      </div>

      <span style={separatorStyle}>|</span>

      {/* Data freshness */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
        <span style={dotStyle(freshness.fresh === freshness.total && freshness.total > 0)} />
        <span>Data: {freshness.fresh}/{freshness.total} fresh</span>
      </div>

      <span style={separatorStyle}>|</span>

      {/* Weeks logged */}
      <span>{weeksLogged} weeks logged</span>

      <span style={separatorStyle}>|</span>

      {/* Last update */}
      <span>Last update: {lastUpdate ? lastUpdate.toLocaleTimeString() : '--:--:--'}</span>
    </div>
  )
}
