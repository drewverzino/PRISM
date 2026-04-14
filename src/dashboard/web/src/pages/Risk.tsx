import { useDashboard } from '../App'
import TrafficLight from '../components/TrafficLight'
import StatsCard from '../components/StatsCard'
import CollapsibleSection from '../components/CollapsibleSection'

const STATUS_DOT: Record<string, string> = {
  GREEN: 'var(--green)',
  YELLOW: 'var(--yellow)',
  RED: 'var(--red)',
}

export default function Risk() {
  const { state } = useDashboard()
  const { status, data_freshness: freshness } = state.risk

  const portfolioFlags = status.flags.filter(f => !f.name.startsWith('data_'))

  const ddColor = (status.drawdown ?? 0) <= -0.15 ? 'red' as const : 'default' as const
  const sharpeColor = (status.rolling_sharpe ?? 0) < 0 ? 'red' as const : 'green' as const

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {/* Traffic light */}
      <div style={{ display: 'flex', justifyContent: 'center' }}>
        <TrafficLight
          status={status.overall_status}
          label={status.kill_switch_active ? 'KILL SWITCH ACTIVE' : undefined}
        />
      </div>

      {/* Kill switch banner */}
      {status.kill_switch_active && (
        <div className="card" style={{
          background: 'color-mix(in srgb, var(--red) 12%, var(--bg-card))',
          border: '1px solid var(--red)',
          padding: '20px 24px',
          textAlign: 'center',
        }}>
          <p style={{ color: 'var(--red)', fontWeight: 700, fontSize: 18, margin: 0 }}>
            KILL SWITCH ACTIVE - LIQUIDATE ALL POSITIONS
          </p>
          <p style={{ color: 'var(--red)', fontSize: 12, marginTop: 6, opacity: 0.8 }}>
            Drawdown has breached -25%. Immediate action required.
          </p>
        </div>
      )}

      {/* Risk flags grid */}
      {portfolioFlags.length > 0 && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(240px, 1fr))', gap: 12 }}>
          {portfolioFlags.map(flag => (
            <div key={flag.name} className="card" style={{ padding: '14px 16px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
                <div style={{
                  width: 8, height: 8, borderRadius: '50%',
                  background: STATUS_DOT[flag.status] ?? 'var(--text-secondary)',
                  boxShadow: `0 0 6px ${STATUS_DOT[flag.status] ?? 'transparent'}40`,
                }} />
                <span className="label">{flag.name.replace(/_/g, ' ')}</span>
              </div>
              <p style={{ fontSize: 14, color: 'white', fontWeight: 600, margin: 0 }}>{flag.value}</p>
              <p style={{ fontSize: 11, color: 'var(--text-secondary)', marginTop: 4 }}>{flag.message}</p>
            </div>
          ))}
        </div>
      )}

      {/* Summary metrics */}
      <div className="stats-bar" style={{ gridTemplateColumns: 'repeat(4, 1fr)' }}>
        <StatsCard
          label="NAV"
          value={status.nav != null ? `$${status.nav.toLocaleString('en-US', { maximumFractionDigits: 0 })}` : '--'}
        />
        <StatsCard
          label="Drawdown"
          value={status.drawdown != null ? `${(status.drawdown * 100).toFixed(1)}%` : '--'}
          color={ddColor}
        />
        <StatsCard
          label="13w Sharpe"
          value={status.rolling_sharpe != null ? status.rolling_sharpe.toFixed(3) : '--'}
          color={sharpeColor}
        />
        <StatsCard
          label="Weeks Logged"
          value={String(status.weeks_logged)}
        />
      </div>

      {/* Data freshness */}
      <CollapsibleSection id="data-freshness" title="DATA FRESHNESS">
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(200px, 1fr))', gap: 8 }}>
          {freshness.map((item, i) => (
            <div
              key={i}
              style={{
                display: 'flex', alignItems: 'center', gap: 8,
                padding: '8px 10px', borderRadius: 6,
                background: 'var(--bg-base)', border: '1px solid var(--border)',
              }}
            >
              <div style={{
                width: 6, height: 6, borderRadius: '50%', flexShrink: 0,
                background: STATUS_DOT[item.status] ?? 'var(--text-secondary)',
              }} />
              <div style={{ minWidth: 0 }}>
                <p style={{ fontSize: 12, color: 'white', margin: 0, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                  {item.source}{item.symbol ? ` / ${item.symbol}` : ''}
                </p>
                <p className="mono" style={{ fontSize: 10, color: 'var(--text-secondary)', margin: 0 }}>
                  {item.last_date} ({item.days_stale}d)
                </p>
              </div>
            </div>
          ))}
        </div>
      </CollapsibleSection>

      {/* Timestamp */}
      {status.timestamp && (
        <p style={{ fontSize: 11, color: 'var(--text-secondary)', textAlign: 'center', margin: 0 }}>
          Last monitor check: {status.timestamp.slice(0, 19)} UTC
        </p>
      )}
    </div>
  )
}
