import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell,
  AreaChart, Area, LineChart, Line,
} from 'recharts'
import { useDashboard } from '../App'
import StatsCard from '../components/StatsCard'
import TimeframeSelector from '../components/TimeframeSelector'
import { useRegimeHistory } from '../hooks/useTimeframeHistory'
import type { Timeframe } from '../components/TimeframeSelector'

const REGIME_COLORS: Record<string, string> = {
  Trending: '#22c55e',
  Choppy: '#eab308',
  Stress: '#ef4444',
}

const BOOK_COLORS: Record<string, string> = {
  TF: '#3b82f6',
  CT: '#22c55e',
  FC: '#f97316',
}

function forecastColor(v: number | null): string {
  if (v == null) return '#8b8fa3'
  if (v > 0.3) return '#22c55e'
  if (v > 0) return '#4ade80'
  if (v > -0.3) return '#fb923c'
  return '#ef4444'
}

export default function Regime() {
  const { state } = useDashboard()
  const { current, history } = state.regime
  const signals = state.signals.latest
  const { timeframe, setTimeframe, data: tfData, loading } = useRegimeHistory('1w')

  if (!current.dominant_regime && history.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center h-64 gap-3">
        <p className="text-[#8b8fa3] text-lg">No regime data yet</p>
        <p className="text-[#8b8fa3] text-sm">Regime data populates after the first rebalance.</p>
      </div>
    )
  }

  const phiData = [
    { name: 'TF', phi: current.tf_phi ?? 0 },
    { name: 'CT', phi: current.ct_phi ?? 0 },
    { name: 'FC', phi: current.fc_phi ?? 0 },
  ]

  // Choose data source: REST (tfData) or WebSocket (1w default)
  const useWs = tfData === null
  const posteriorData = useWs
    ? history.map((h) => ({
        date: h.date,
        Trending: h.p_trending ?? 0,
        Choppy: h.p_choppy ?? 0,
        Stress: h.p_stress ?? 0,
      }))
    : tfData.map((s) => ({
        date: s.timestamp,
        Trending: s.p_trending ?? 0,
        Choppy: s.p_choppy ?? 0,
        Stress: s.p_stress ?? 0,
      }))

  // BOCPD is always weekly
  const bocpdData = history.map((h) => ({
    date: h.date,
    pi_t: h.bocpd_pi_t ?? 0,
  }))

  // Use stepAfter interpolation for daily regime data (honest: constant between rebalances)
  const areaType = timeframe === '1d' ? 'stepAfter' : 'monotone'

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
        <StatsCard
          label="Dominant Regime"
          value={current.dominant_regime ?? '--'}
          color={current.dominant_regime === 'Stress' ? 'red' : current.dominant_regime === 'Choppy' ? 'yellow' : 'green'}
        />
        <StatsCard label="Exposure" value={current.exposure_scalar?.toFixed(2) ?? '--'} />
        <StatsCard
          label="P(Trending)"
          value={current.p_trending != null ? `${(current.p_trending * 100).toFixed(0)}%` : '--'}
          color="green"
        />
        <StatsCard
          label="P(Choppy)"
          value={current.p_choppy != null ? `${(current.p_choppy * 100).toFixed(0)}%` : '--'}
          color="yellow"
        />
        <StatsCard
          label="P(Stress)"
          value={current.p_stress != null ? `${(current.p_stress * 100).toFixed(0)}%` : '--'}
          color="red"
        />
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="bg-[#222533] rounded-lg p-4 border border-[#2d3040]">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-medium text-[#8b8fa3]">
              Regime Posterior Over Time
              {loading && <span className="ml-2 text-[10px] text-blue-400">Loading...</span>}
            </h3>
            <TimeframeSelector
              value={timeframe}
              onChange={setTimeframe}
              options={['1d', '1w'] as Timeframe[]}
            />
          </div>
          <ResponsiveContainer width="100%" height={220}>
            <AreaChart data={posteriorData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#2d3040" />
              <XAxis dataKey="date" tick={{ fill: '#8b8fa3', fontSize: 10 }} tickFormatter={(v) => v.slice(5, 10)} />
              <YAxis tick={{ fill: '#8b8fa3', fontSize: 10 }} domain={[0, 1]} />
              <Tooltip contentStyle={{ backgroundColor: '#222533', border: '1px solid #2d3040', color: '#e4e6ef' }} />
              <Area type={areaType} dataKey="Trending" stackId="1" stroke={REGIME_COLORS.Trending} fill={REGIME_COLORS.Trending} fillOpacity={0.8} />
              <Area type={areaType} dataKey="Choppy" stackId="1" stroke={REGIME_COLORS.Choppy} fill={REGIME_COLORS.Choppy} fillOpacity={0.8} />
              <Area type={areaType} dataKey="Stress" stackId="1" stroke={REGIME_COLORS.Stress} fill={REGIME_COLORS.Stress} fillOpacity={0.8} />
            </AreaChart>
          </ResponsiveContainer>
        </div>

        <div className="bg-[#222533] rounded-lg p-4 border border-[#2d3040]">
          <h3 className="text-sm font-medium text-[#8b8fa3] mb-3">
            Book Amplitude (phi = M @ posterior)
            <span className="ml-1 text-[10px] text-[#4a4d5e]">(Current)</span>
          </h3>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={phiData} layout="vertical">
              <CartesianGrid strokeDasharray="3 3" stroke="#2d3040" />
              <XAxis type="number" tick={{ fill: '#8b8fa3', fontSize: 11 }} domain={[0, 1.4]} />
              <YAxis type="category" dataKey="name" tick={{ fill: '#8b8fa3', fontSize: 12 }} width={30} />
              <Tooltip contentStyle={{ backgroundColor: '#222533', border: '1px solid #2d3040', color: '#e4e6ef' }} />
              <Bar dataKey="phi" radius={[0, 4, 4, 0]}>
                {phiData.map((entry) => (
                  <Cell key={entry.name} fill={BOOK_COLORS[entry.name] ?? '#8b8fa3'} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <p className="text-[10px] text-[#8b8fa3] mt-1">
            TF={current.tf_phi?.toFixed(2) ?? '?'} | CT={current.ct_phi?.toFixed(2) ?? '?'} | FC={current.fc_phi?.toFixed(2) ?? '?'}
          </p>
        </div>
      </div>

      <div className="bg-[#222533] rounded-lg p-4 border border-[#2d3040]">
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-sm font-medium text-[#8b8fa3]">
            BOCPD Changepoint Posterior (pi_t)
            <span className="ml-1 text-[10px] text-[#4a4d5e]">(Weekly)</span>
          </h3>
          <span className="text-xs text-[#8b8fa3]">
            Current: <span className={current.bocpd_pi_t != null && current.bocpd_pi_t > 0.8 ? 'text-red-400 font-medium' : 'text-white'}>
              {current.bocpd_pi_t?.toFixed(3) ?? '--'}
            </span>
            {current.bocpd_pi_t != null && current.bocpd_pi_t > 0.8 && (
              <span className="text-red-400 ml-2">ALARM</span>
            )}
          </span>
        </div>
        <ResponsiveContainer width="100%" height={100}>
          <LineChart data={bocpdData}>
            <CartesianGrid strokeDasharray="3 3" stroke="#2d3040" />
            <XAxis dataKey="date" tick={{ fill: '#8b8fa3', fontSize: 10 }} tickFormatter={(v) => v.slice(5)} />
            <YAxis tick={{ fill: '#8b8fa3', fontSize: 10 }} domain={[0, 1]} />
            <Line type="monotone" dataKey="pi_t" stroke="#ef4444" strokeWidth={1.5} dot={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="bg-[#222533] rounded-lg p-4 border border-[#2d3040]">
        <h3 className="text-sm font-medium text-[#8b8fa3] mb-3">Latest Forecasts & IC Routing</h3>
        <table className="w-full text-sm">
          <thead>
            <tr className="text-[#8b8fa3] text-xs uppercase">
              <th className="text-left py-2">Asset</th>
              <th className="text-right py-2">Net Forecast</th>
              <th className="text-right py-2">TF IC</th>
              <th className="text-right py-2">CT IC</th>
              <th className="text-right py-2">FC IC</th>
            </tr>
          </thead>
          <tbody>
            {signals.map((s) => (
              <tr key={s.symbol} className="border-t border-[#2d3040]">
                <td className="py-2 font-medium text-white">{s.symbol}</td>
                <td className="py-2 text-right">
                  <span
                    className="px-2 py-0.5 rounded text-xs font-mono font-medium"
                    style={{
                      color: forecastColor(s.net_forecast),
                      backgroundColor: forecastColor(s.net_forecast) + '20',
                    }}
                  >
                    {s.net_forecast != null ? (s.net_forecast >= 0 ? '+' : '') + s.net_forecast.toFixed(3) : '--'}
                  </span>
                </td>
                <td className="py-2 text-right text-[#8b8fa3] font-mono text-xs">
                  {s.tf_ic?.toFixed(3) ?? '--'}
                </td>
                <td className="py-2 text-right text-[#8b8fa3] font-mono text-xs">
                  {s.ct_ic?.toFixed(3) ?? '--'}
                </td>
                <td className="py-2 text-right text-[#8b8fa3] font-mono text-xs">
                  {s.fc_ic?.toFixed(3) ?? '--'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
