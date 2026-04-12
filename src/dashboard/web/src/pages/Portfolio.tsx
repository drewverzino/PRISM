import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  AreaChart, Area, Legend,
} from 'recharts'
import { useDashboard } from '../App'
import StatsCard from '../components/StatsCard'
import TimeframeSelector from '../components/TimeframeSelector'
import { useNavHistory, useBenchmarks } from '../hooks/useTimeframeHistory'
import clsx from 'clsx'

const pct = (n: number | null | undefined) =>
  n == null ? '--' : `${(n * 100).toFixed(1)}%`

const usd = (n: number | null | undefined) =>
  n == null ? '--' : `$${n.toLocaleString('en-US', { maximumFractionDigits: 0 })}`

const fmt = (n: number | null | undefined, d = 3) =>
  n == null ? '--' : n.toFixed(d)

/** Format timestamp for X-axis based on timeframe granularity */
function tickFmt(v: string, tf: string): string {
  if (tf === '1m' || tf === '1h') {
    // Show time for intraday: "14:30" or "Apr 12 14:00"
    const d = new Date(v)
    if (isNaN(d.getTime())) return v.slice(11, 16) || v.slice(5)
    return `${(d.getMonth() + 1).toString().padStart(2, '0')}/${d.getDate().toString().padStart(2, '0')} ${d.getHours().toString().padStart(2, '0')}:${d.getMinutes().toString().padStart(2, '0')}`
  }
  // Daily/weekly: "MM-DD"
  return v.slice(5, 10)
}

export default function Portfolio() {
  const { state } = useDashboard()
  const { summary, history } = state.portfolio
  const { prices, feed_connected, mtm_nav, unrealized_pnl, unrealized_pnl_pct, position_pnl } = state.live
  const { timeframe, setTimeframe, data: tfData, loading, error } = useNavHistory('1w')
  const { btc: btcBench, spy: spyBench } = useBenchmarks(timeframe)

  const noData = !summary.rebalance_date && history.length === 0
  if (noData) {
    return (
      <div className="flex flex-col items-center justify-center h-64 gap-3">
        <p className="text-[#8b8fa3] text-lg">No paper trading data yet</p>
        <p className="text-[#8b8fa3] text-sm">
          Run <code className="bg-[#222533] px-2 py-0.5 rounded text-xs text-white">uv run python -m src live compute-rebalance</code> to log your first rebalance.
        </p>
      </div>
    )
  }

  // Choose data source: REST endpoint data (tfData) or WebSocket history (1w default)
  const useWs = tfData === null  // null means "use WebSocket"
  const prismPoints = useWs
    ? history.map((h) => ({ date: h.date, prism: h.nav }))
    : tfData.map((s) => ({ date: s.timestamp, prism: s.nav }))

  // Build lookup maps for benchmarks (keyed by date substring for matching)
  const btcMap = new Map(btcBench.map((b) => [b.date, b.nav]))
  const spyMap = new Map(spyBench.map((b) => [b.date, b.nav]))

  // Merge PRISM + benchmarks — left join on PRISM dates
  const equityData = prismPoints.map((p) => {
    const dateKey = p.date.slice(0, 10)  // normalize "2026-04-10T14:30:00" → "2026-04-10"
    return {
      date: p.date,
      prism: p.prism,
      btc: btcMap.get(dateKey) ?? null,
      spy: spyMap.get(dateKey) ?? null,
    }
  })
  const ddData = useWs
    ? history.map((h) => ({
        date: h.date, drawdown: h.drawdown != null ? h.drawdown * 100 : null,
      }))
    : tfData.map((s) => ({
        date: s.timestamp, drawdown: s.drawdown != null ? s.drawdown * 100 : null,
      }))

  // Sharpe is always weekly
  const sharpeData = history.filter((h) => h.sharpe != null).map((h) => ({ date: h.date, sharpe: h.sharpe }))

  const ddColor = (summary.drawdown ?? 0) <= -0.15 ? 'red' : (summary.drawdown ?? 0) < -0.05 ? 'yellow' : 'default'
  const sharpeColor = (summary.rolling_13w_sharpe ?? 0) < 0 ? 'red' : 'green'

  return (
    <div className="space-y-6">
      {/* Stats row */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
        <StatsCard
          label={mtm_nav != null ? 'Live NAV' : 'NAV'}
          value={usd(mtm_nav ?? summary.nav)}
          subtext={mtm_nav != null && summary.nav != null ? `Base: ${usd(summary.nav)}` : undefined}
        />
        <StatsCard
          label="Unrealized P&L"
          value={unrealized_pnl != null ? `${unrealized_pnl >= 0 ? '+' : ''}$${Math.abs(unrealized_pnl).toFixed(0)}` : '--'}
          subtext={unrealized_pnl_pct != null ? pct(unrealized_pnl_pct) : undefined}
          color={unrealized_pnl != null ? (unrealized_pnl >= 0 ? 'green' : 'red') : 'default'}
        />
        <StatsCard label="Drawdown" value={pct(summary.drawdown)} color={ddColor} />
        <StatsCard
          label="13w Sharpe"
          value={fmt(summary.rolling_13w_sharpe)}
          color={summary.rolling_13w_sharpe != null ? sharpeColor : 'default'}
        />
        <StatsCard
          label="Gross Exposure"
          value={summary.gross_exposure != null ? `${(summary.gross_exposure * 100).toFixed(0)}%` : '--'}
        />
      </div>

      {/* Equity curve */}
      <div className="bg-[#222533] rounded-lg p-4 border border-[#2d3040]">
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-sm font-medium text-[#8b8fa3]">
            Equity Curve (NAV)
            {loading && <span className="ml-2 text-[10px] text-blue-400">Loading...</span>}
            {error && <span className="ml-2 text-[10px] text-red-400">Fetch error</span>}
            {!useWs && !loading && !error && equityData.length === 0 && (
              <span className="ml-2 text-[10px] text-yellow-400">No {timeframe} data yet</span>
            )}
          </h3>
          <TimeframeSelector value={timeframe} onChange={setTimeframe} />
        </div>
        <ResponsiveContainer width="100%" height={300}>
          <LineChart data={equityData}>
            <CartesianGrid strokeDasharray="3 3" stroke="#2d3040" />
            <XAxis dataKey="date" tick={{ fill: '#8b8fa3', fontSize: 11 }} tickFormatter={(v) => tickFmt(v, timeframe)} />
            <YAxis tick={{ fill: '#8b8fa3', fontSize: 11 }} domain={['auto', 'auto']} />
            <Tooltip contentStyle={{ backgroundColor: '#222533', border: '1px solid #2d3040', color: '#e4e6ef' }} />
            <Legend
              wrapperStyle={{ fontSize: 11, color: '#8b8fa3' }}
              iconType="line"
              iconSize={10}
            />
            <Line type="monotone" dataKey="prism" stroke="#3b82f6" strokeWidth={2} dot={false} name="PRISM" />
            {btcBench.length > 0 && (
              <Line type="monotone" dataKey="btc" stroke="#f59e0b" strokeWidth={1.5} dot={false} name="BTC B&H" strokeDasharray="6 3" connectNulls />
            )}
            {spyBench.length > 0 && (
              <Line type="monotone" dataKey="spy" stroke="#8b5cf6" strokeWidth={1.5} dot={false} name="SPY B&H" strokeDasharray="4 2" connectNulls />
            )}
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {/* Drawdown — follows same timeframe as equity curve */}
        <div className="bg-[#222533] rounded-lg p-4 border border-[#2d3040]">
          <h3 className="text-sm font-medium text-[#8b8fa3] mb-3">
            Drawdown (%)
            {!useWs && <span className="ml-1 text-[10px] text-[#4a4d5e]">({timeframe.toUpperCase()})</span>}
          </h3>
          <ResponsiveContainer width="100%" height={200}>
            <AreaChart data={ddData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#2d3040" />
              <XAxis dataKey="date" tick={{ fill: '#8b8fa3', fontSize: 10 }} tickFormatter={(v) => tickFmt(v, timeframe)} />
              <YAxis tick={{ fill: '#8b8fa3', fontSize: 10 }} />
              <Tooltip contentStyle={{ backgroundColor: '#222533', border: '1px solid #2d3040', color: '#e4e6ef' }} />
              <Area type="monotone" dataKey="drawdown" stroke="#ef4444" fill="#ef4444" fillOpacity={0.15} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
        {/* Rolling Sharpe — always weekly */}
        <div className="bg-[#222533] rounded-lg p-4 border border-[#2d3040]">
          <h3 className="text-sm font-medium text-[#8b8fa3] mb-3">
            Rolling 13w Sharpe
            <span className="ml-1 text-[10px] text-[#4a4d5e]">(Weekly)</span>
          </h3>
          <ResponsiveContainer width="100%" height={200}>
            <LineChart data={sharpeData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#2d3040" />
              <XAxis dataKey="date" tick={{ fill: '#8b8fa3', fontSize: 10 }} tickFormatter={(v) => v.slice(5)} />
              <YAxis tick={{ fill: '#8b8fa3', fontSize: 10 }} />
              <Tooltip contentStyle={{ backgroundColor: '#222533', border: '1px solid #2d3040', color: '#e4e6ef' }} />
              <Line type="monotone" dataKey="sharpe" stroke="#22c55e" strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Live prices bar */}
      {feed_connected && Object.keys(prices).length > 0 && (
        <div className="bg-[#1a1d27] rounded-lg p-3 border border-[#2d3040]">
          <div className="flex items-center gap-6 overflow-x-auto">
            <div className="flex items-center gap-1.5 flex-shrink-0">
              <div className="w-1.5 h-1.5 rounded-full bg-green-500 animate-pulse" />
              <span className="text-[10px] text-[#8b8fa3] uppercase tracking-wider">Live</span>
            </div>
            {Object.entries(prices).map(([sym, price]) => (
              <div key={sym} className="flex items-center gap-2 flex-shrink-0">
                <span className="text-xs text-[#8b8fa3]">{sym}</span>
                <span className="text-sm text-white font-mono font-medium">
                  ${price.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Positions table */}
      <div className="bg-[#222533] rounded-lg p-4 border border-[#2d3040]">
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-sm font-medium text-[#8b8fa3]">Current Positions</h3>
          {feed_connected && (
            <span className="text-[10px] text-green-400 flex items-center gap-1">
              <span className="w-1.5 h-1.5 rounded-full bg-green-500 animate-pulse" />
              Live prices
            </span>
          )}
        </div>
        <table className="w-full text-sm">
          <thead>
            <tr className="text-[#8b8fa3] text-xs uppercase">
              <th className="text-left py-2">Asset</th>
              <th className="text-right py-2">Live Price</th>
              <th className="text-right py-2">Return</th>
              <th className="text-right py-2">P&L</th>
              <th className="text-right py-2">Weight</th>
              <th className="text-right py-2">Direction</th>
              <th className="text-right py-2">Forecast</th>
            </tr>
          </thead>
          <tbody>
            {summary.positions.map((pos) => {
              const ppnl = position_pnl[pos.symbol]
              const assetRet = ppnl?.asset_return
              const pnlContrib = ppnl?.pnl_contribution
              return (
                <tr key={pos.symbol} className="border-t border-[#2d3040]">
                  <td className="py-2 font-medium text-white">{pos.symbol}</td>
                  <td className="py-2 text-right font-mono text-white">
                    {prices[pos.symbol]
                      ? `$${prices[pos.symbol].toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
                      : '--'}
                  </td>
                  <td className={clsx('py-2 text-right font-mono text-xs',
                    assetRet != null && assetRet >= 0 ? 'text-green-400' : 'text-red-400'
                  )}>
                    {assetRet != null ? `${assetRet >= 0 ? '+' : ''}${(assetRet * 100).toFixed(2)}%` : '--'}
                  </td>
                  <td className={clsx('py-2 text-right font-mono text-xs',
                    pnlContrib != null && pnlContrib >= 0 ? 'text-green-400' : 'text-red-400'
                  )}>
                    {pnlContrib != null ? `${pnlContrib >= 0 ? '+' : ''}${(pnlContrib * 100).toFixed(3)}%` : '--'}
                  </td>
                  <td className="py-2 text-right">{pct(pos.weight)}</td>
                  <td className="py-2 text-right">
                    <span className={clsx(
                      'px-2 py-0.5 rounded text-xs font-medium',
                      pos.direction === 'LONG' && 'bg-green-500/20 text-green-400',
                      pos.direction === 'SHORT' && 'bg-red-500/20 text-red-400',
                      pos.direction === 'FLAT' && 'bg-gray-500/20 text-gray-400',
                    )}>
                      {pos.direction}
                    </span>
                  </td>
                  <td className={clsx('py-2 text-right', pos.forecast >= 0 ? 'text-green-400' : 'text-red-400')}>
                    {pos.forecast.toFixed(3)}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}
