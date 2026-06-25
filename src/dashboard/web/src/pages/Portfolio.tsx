import { useMemo } from 'react'
import { type Time } from 'lightweight-charts'
import { useDashboard } from '../App'
import StatsCard from '../components/StatsCard'
import TickingNumber from '../components/TickingNumber'
import TimeframeSelector from '../components/TimeframeSelector'
import CollapsibleSection from '../components/CollapsibleSection'
import Chart, { type SeriesConfig } from '../components/Chart'
import { StatsBarSkeleton, ChartSkeleton, TableSkeleton } from '../components/Skeleton'
import { useNavHistory, useBenchmarks } from '../hooks/useTimeframeHistory'

const pct = (n: number | null | undefined) =>
  n == null ? '--' : `${(n * 100).toFixed(1)}%`

const fmtUsd = (n: number) =>
  `$${n.toLocaleString('en-US', { maximumFractionDigits: 0 })}`

const fmtPnl = (n: number) =>
  `${n >= 0 ? '+' : '-'}$${Math.abs(n).toLocaleString('en-US', { maximumFractionDigits: 0 })}`

const fmtPrice = (n: number) =>
  `$${n >= 100
    ? n.toLocaleString('en-US', { minimumFractionDigits: 0, maximumFractionDigits: 0 })
    : n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
  }`

export default function Portfolio() {
  const { state } = useDashboard()
  const { summary, history } = state.portfolio
  const { prices, feed_connected, mtm_nav, position_pnl } = state.live
  const regime = state.regime.current
  const { timeframe, setTimeframe, data: tfData, loading, error } = useNavHistory('1w')
  const { btc: btcBench, spy: spyBench } = useBenchmarks(timeframe)

  const useWs = tfData === null

  // Equity curve series
  const equitySeries = useMemo<SeriesConfig[]>(() => {
    const raw = useWs
      ? history.map(h => ({ time: h.date.slice(0, 10) as unknown as Time, value: h.nav ?? 0 }))
      : (tfData ?? []).map(s => ({ time: s.timestamp.slice(0, 10) as unknown as Time, value: s.nav ?? 0 }))
    if (raw.length === 0) return []

    const series: SeriesConfig[] = [
      {
        type: 'area' as const,
        data: raw,
        options: { lineColor: '#6366f1', topColor: 'rgba(99,102,241,0.3)', bottomColor: 'rgba(99,102,241,0)', lineWidth: 2 },
      },
    ]

    if (btcBench.length > 0) {
      series.push({
        type: 'line' as const,
        data: btcBench.map(b => ({ time: b.date.slice(0, 10) as unknown as Time, value: b.nav })),
        options: { color: '#f59e0b', lineWidth: 1, lineStyle: 2 },
      })
    }
    if (spyBench.length > 0) {
      series.push({
        type: 'line' as const,
        data: spyBench.map(b => ({ time: b.date.slice(0, 10) as unknown as Time, value: b.nav })),
        options: { color: '#a855f7', lineWidth: 1, lineStyle: 2 },
      })
    }

    return series
  }, [history, tfData, btcBench, spyBench, useWs])

  // Drawdown series (values are negative — fill below the line)
  const ddSeries = useMemo<SeriesConfig[]>(() => {
    const raw = useWs
      ? history.map(h => ({ time: h.date.slice(0, 10) as unknown as Time, value: (h.drawdown ?? 0) * 100 }))
      : (tfData ?? []).map(s => ({ time: s.timestamp.slice(0, 10) as unknown as Time, value: (s.drawdown ?? 0) * 100 }))
    if (raw.length === 0) return []
    return [{
      type: 'area' as const,
      data: raw,
      options: {
        lineColor: '#ef4444',
        topColor: 'rgba(239,68,68,0)',          // transparent above line
        bottomColor: 'rgba(239,68,68,0.35)',   // red fill below line
        lineWidth: 1,
      },
    }]
  }, [history, tfData, useWs])

  // Rolling Sharpe series
  const sharpeSeries = useMemo<SeriesConfig[]>(() => {
    const raw = history
      .filter(h => h.sharpe != null)
      .map(h => ({ time: h.date.slice(0, 10) as unknown as Time, value: h.sharpe! }))
    if (raw.length === 0) return []
    return [{
      type: 'line' as const,
      data: raw,
      options: { color: '#22c55e', lineWidth: 2 },
    }]
  }, [history])

  // Compute total return and CAGR from history (hooks must be before early return)
  const startingNav = history.length > 0 ? (history[0].nav ?? 10000) : 10000
  const currentNav = mtm_nav ?? summary.nav ?? startingNav
  const totalReturn = (currentNav / startingNav) - 1
  const totalPnl = currentNav - startingNav

  const cagr = useMemo(() => {
    if (history.length < 2) return null
    const startDate = new Date(history[0].date)
    const endDate = new Date(history[history.length - 1].date)
    const years = (endDate.getTime() - startDate.getTime()) / (365.25 * 24 * 3600 * 1000)
    if (years <= 0) return null
    return Math.pow(currentNav / startingNav, 1 / years) - 1
  }, [history, currentNav, startingNav])

  const noData = !summary.rebalance_date && history.length === 0

  if (noData) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
        <StatsBarSkeleton columns={7} />
        <ChartSkeleton />
        <TableSkeleton rows={5} />
      </div>
    )
  }

  const ddColor = (summary.drawdown ?? 0) <= -0.15 ? 'red' as const : (summary.drawdown ?? 0) < -0.05 ? 'yellow' as const : 'default' as const

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {/* Stats bar */}
      <div className="stats-bar" style={{ gridTemplateColumns: 'repeat(7, 1fr)' }}>
        <StatsCard
          label={mtm_nav != null ? 'Live NAV' : 'NAV'}
          value={<TickingNumber value={currentNav} format={fmtUsd} />}
          subtext={`Start: ${fmtUsd(startingNav)}`}
        />
        <StatsCard
          label="Total P&L"
          value={fmtPnl(totalPnl)}
          subtext={`${totalReturn >= 0 ? '+' : ''}${(totalReturn * 100).toFixed(1)}% total`}
          color={totalPnl >= 0 ? 'green' : 'red'}
        />
        <StatsCard
          label="CAGR"
          value={cagr != null ? `${(cagr * 100).toFixed(1)}%` : '--'}
          subtext="Annualized return"
          color={cagr != null ? (cagr >= 0 ? 'green' : 'red') : 'default'}
        />
        <StatsCard label="Drawdown" value={pct(summary.drawdown)} color={ddColor} />
        <StatsCard
          label="13w Sharpe"
          value={summary.rolling_13w_sharpe != null ? summary.rolling_13w_sharpe.toFixed(2) : '--'}
          color={summary.rolling_13w_sharpe != null ? (summary.rolling_13w_sharpe >= 0 ? 'green' : 'red') : 'default'}
        />
        <StatsCard
          label="Regime"
          value={regime.dominant_regime ?? '--'}
          color={regime.dominant_regime === 'Stress' ? 'red' : regime.dominant_regime === 'Choppy' ? 'yellow' : 'green'}
          subtext={regime.exposure_scalar != null ? `Exp: ${regime.exposure_scalar.toFixed(2)}` : undefined}
        />
        <StatsCard
          label="Gross Exposure"
          value={summary.gross_exposure != null ? `${(summary.gross_exposure * 100).toFixed(0)}%` : '--'}
          subtext={summary.net_exposure != null ? `Net: ${(summary.net_exposure * 100).toFixed(0)}%` : undefined}
        />
      </div>

      {/* Chart + sidebar grid */}
      <div className="chart-grid" style={{ display: 'grid', gridTemplateColumns: '1fr 320px', gap: 10 }}>
        {/* Main equity chart */}
        <div className="card" style={{ padding: 14 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
            <div>
              <span className="label">
                Equity Curve
                {loading && <span style={{ marginLeft: 8, fontSize: 10, color: 'var(--accent)' }}>Loading...</span>}
                {error && <span style={{ marginLeft: 8, fontSize: 10, color: 'var(--red)' }}>Fetch error</span>}
              </span>
            </div>
            <TimeframeSelector value={timeframe} onChange={setTimeframe} />
          </div>
          {equitySeries.length > 0
            ? <Chart series={equitySeries} height={340} logScale />
            : <div style={{ height: 340, display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--text-secondary)', fontSize: 12 }}>No data for this timeframe</div>
          }
          <div style={{ display: 'flex', gap: 20, marginTop: 8 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <div style={{ width: 16, height: 2, background: '#6366f1' }} />
              <span style={{ fontSize: 10, color: 'var(--text-secondary)' }}>PRISM</span>
            </div>
            {btcBench.length > 0 && (
              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <div style={{ width: 16, height: 2, background: '#f59e0b', borderTop: '1px dashed #f59e0b' }} />
                <span style={{ fontSize: 10, color: 'var(--text-secondary)' }}>BTC B&H</span>
              </div>
            )}
            {spyBench.length > 0 && (
              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <div style={{ width: 16, height: 2, background: '#a855f7', borderTop: '1px dashed #a855f7' }} />
                <span style={{ fontSize: 10, color: 'var(--text-secondary)' }}>SPY B&H</span>
              </div>
            )}
          </div>
        </div>

        {/* Sidebar — two charts fill the full height */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          {/* Drawdown chart */}
          <div className="card" style={{ padding: 12, flex: 1, display: 'flex', flexDirection: 'column' }}>
            <span className="label" style={{ marginBottom: 6, display: 'block' }}>Drawdown</span>
            <div style={{ flex: 1 }}>
              {ddSeries.length > 0
                ? <Chart series={ddSeries} height={160} />
                : <div style={{ height: 160, background: 'var(--bg-chart)', borderRadius: 6 }} />
              }
            </div>
          </div>

          {/* Rolling Sharpe chart */}
          <div className="card" style={{ padding: 12, flex: 1, display: 'flex', flexDirection: 'column' }}>
            <span className="label" style={{ marginBottom: 6, display: 'block' }}>Rolling 13w Sharpe</span>
            <div style={{ flex: 1 }}>
              {sharpeSeries.length > 0
                ? <Chart series={sharpeSeries} height={160} />
                : <div style={{ height: 160, background: 'var(--bg-chart)', borderRadius: 6 }} />
              }
            </div>
          </div>
        </div>
      </div>

      {/* Positions */}
      <CollapsibleSection
        id="positions"
        title="CURRENT POSITIONS"
        badge={
          feed_connected ? (
            <span style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
              <span className="dot-live" />
              <span style={{ fontSize: 9, color: 'var(--green)' }}>Live</span>
            </span>
          ) : undefined
        }
      >
        <table className="data-table">
          <thead>
            <tr>
              <th>Asset</th>
              <th>Live Price</th>
              <th>Return</th>
              <th>P&L</th>
              <th>Weight</th>
              <th>Direction</th>
              <th>Forecast</th>
            </tr>
          </thead>
          <tbody>
            {summary.positions.map(pos => {
              const ppnl = position_pnl[pos.symbol]
              const assetRet = ppnl?.asset_return
              const pnlContrib = ppnl?.pnl_contribution
              const livePrice = prices[pos.symbol]
              const dir = pos.direction
              return (
                <tr key={pos.symbol}>
                  <td>{pos.symbol}</td>
                  <td>
                    {livePrice != null
                      ? <TickingNumber value={livePrice} format={fmtPrice} />
                      : '--'
                    }
                  </td>
                  <td style={{ color: assetRet != null ? (assetRet >= 0 ? 'var(--green)' : 'var(--red)') : 'var(--text-secondary)' }}>
                    {assetRet != null ? `${assetRet >= 0 ? '+' : ''}${(assetRet * 100).toFixed(2)}%` : '--'}
                  </td>
                  <td style={{ color: pnlContrib != null ? (pnlContrib >= 0 ? 'var(--green)' : 'var(--red)') : 'var(--text-secondary)' }}>
                    {pnlContrib != null ? `${pnlContrib >= 0 ? '+' : ''}${(pnlContrib * 100).toFixed(3)}%` : '--'}
                  </td>
                  <td>{pct(pos.weight)}</td>
                  <td>
                    <span className={`badge badge-${dir === 'LONG' ? 'long' : dir === 'SHORT' ? 'short' : 'flat'}`}>
                      {dir}
                    </span>
                  </td>
                  <td style={{ color: pos.forecast >= 0 ? 'var(--green)' : 'var(--red)' }}>
                    {pos.forecast.toFixed(3)}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </CollapsibleSection>
    </div>
  )
}
