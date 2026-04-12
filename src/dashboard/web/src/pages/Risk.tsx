import { useDashboard } from '../App'
import TrafficLight from '../components/TrafficLight'
import clsx from 'clsx'

const STATUS_ICON: Record<string, string> = {
  GREEN: 'bg-green-500',
  YELLOW: 'bg-yellow-500',
  RED: 'bg-red-500',
}

const ALERT_ICONS: Record<string, string> = {
  regime_change: '\u{1F504}',
  kill_switch: '\u{1F6A8}',
  dd_warning: '\u{26A0}\u{FE0F}',
  sharpe_warning: '\u{1F4C9}',
  data_stale: '\u{23F0}',
  recovery: '\u{2705}',
}

export default function Risk() {
  const { state } = useDashboard()
  const { status, data_freshness: freshness, alerts } = state.risk

  const portfolioFlags = status.flags.filter((f) => !f.name.startsWith('data_'))

  return (
    <div className="space-y-6">
      <div className="flex justify-center">
        <TrafficLight
          status={status.overall_status}
          label={status.kill_switch_active ? 'KILL SWITCH ACTIVE' : undefined}
        />
      </div>

      {status.kill_switch_active && (
        <div className="bg-red-900/40 border border-red-700 rounded-lg p-4 text-center">
          <p className="text-red-300 font-bold text-lg">
            KILL SWITCH ACTIVE - LIQUIDATE ALL POSITIONS
          </p>
          <p className="text-red-400 text-sm mt-1">
            Drawdown has breached -25%. Immediate action required.
          </p>
        </div>
      )}

      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        {portfolioFlags.map((flag) => (
          <div key={flag.name} className="bg-[#222533] rounded-lg p-4 border border-[#2d3040]">
            <div className="flex items-center gap-2 mb-2">
              <div className={clsx('w-2.5 h-2.5 rounded-full', STATUS_ICON[flag.status])} />
              <p className="text-xs text-[#8b8fa3] uppercase">{flag.name.replace(/_/g, ' ')}</p>
            </div>
            <p className="text-sm text-white font-medium">{flag.value}</p>
            <p className="text-xs text-[#8b8fa3] mt-1">{flag.message}</p>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <div className="bg-[#222533] rounded-lg p-3 border border-[#2d3040]">
          <p className="text-xs text-[#8b8fa3]">NAV</p>
          <p className="text-lg text-white font-medium">
            {status.nav != null ? `$${status.nav.toLocaleString('en-US', { maximumFractionDigits: 0 })}` : '--'}
          </p>
        </div>
        <div className="bg-[#222533] rounded-lg p-3 border border-[#2d3040]">
          <p className="text-xs text-[#8b8fa3]">Drawdown</p>
          <p className={clsx('text-lg font-medium', (status.drawdown ?? 0) <= -0.15 ? 'text-red-400' : 'text-white')}>
            {status.drawdown != null ? `${(status.drawdown * 100).toFixed(1)}%` : '--'}
          </p>
        </div>
        <div className="bg-[#222533] rounded-lg p-3 border border-[#2d3040]">
          <p className="text-xs text-[#8b8fa3]">13w Sharpe</p>
          <p className={clsx('text-lg font-medium', (status.rolling_sharpe ?? 0) < 0 ? 'text-red-400' : 'text-green-400')}>
            {status.rolling_sharpe != null ? status.rolling_sharpe.toFixed(3) : '--'}
          </p>
        </div>
        <div className="bg-[#222533] rounded-lg p-3 border border-[#2d3040]">
          <p className="text-xs text-[#8b8fa3]">Weeks Logged</p>
          <p className="text-lg text-white font-medium">{status.weeks_logged}</p>
        </div>
      </div>

      <div className="bg-[#222533] rounded-lg p-4 border border-[#2d3040]">
        <h3 className="text-sm font-medium text-[#8b8fa3] mb-3">Data Freshness</h3>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
          {freshness.map((item, i) => (
            <div
              key={i}
              className="flex items-center gap-2 p-2 rounded bg-[#1a1d27] border border-[#2d3040]"
            >
              <div className={clsx('w-2 h-2 rounded-full flex-shrink-0', STATUS_ICON[item.status])} />
              <div className="min-w-0">
                <p className="text-xs text-white truncate">
                  {item.source}{item.symbol ? ` / ${item.symbol}` : ''}
                </p>
                <p className="text-[10px] text-[#8b8fa3]">
                  {item.last_date} ({item.days_stale}d)
                </p>
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="bg-[#222533] rounded-lg p-4 border border-[#2d3040]">
        <h3 className="text-sm font-medium text-[#8b8fa3] mb-3">Recent Alerts</h3>
        {alerts.length === 0 ? (
          <p className="text-sm text-[#8b8fa3]">No alerts recorded yet.</p>
        ) : (
          <div className="space-y-2">
            {alerts.slice(0, 20).map((alert, i) => (
              <div key={i} className="flex items-center gap-3 p-2 rounded bg-[#1a1d27] border border-[#2d3040]">
                <span className="text-base">{ALERT_ICONS[alert.alert_type] || '\u{1F514}'}</span>
                <div className="flex-1 min-w-0">
                  <p className="text-xs text-white">{alert.alert_type.replace(/_/g, ' ')}</p>
                  <p className="text-[10px] text-[#8b8fa3]">{alert.timestamp.slice(0, 19)}</p>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {status.timestamp && (
        <p className="text-xs text-[#8b8fa3] text-center">
          Last monitor check: {status.timestamp.slice(0, 19)} UTC
        </p>
      )}
    </div>
  )
}
