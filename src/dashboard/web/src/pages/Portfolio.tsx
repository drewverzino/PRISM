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
  `${n >= 0 ? '+' : ''}$${Math.abs(n).toLocaleString('en-US', { maximumFractionDigits: 0 })}`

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
        options: { lineColor: '#2962ff', topColor: 'rgba(41,98,255,0.3)', bottomColor: 'rgba(41,98,255,0)', lineWidth: 2 },
      },
    ]

    if (btcBench.length > 0) {
      series.push({
        type: 'line' as const,
        data: btcBench.map(b => ({ time: b.date.slice(0, 10) as unknown as Time, value: b.nav })),
        options: { color: '#f0b90b', lineWidth: 1, lineStyle: 2 },
      })
    }
    if (spyBench.length > 0) {
      series.push({
        type: 'line' as const,
        data: spyBench.map(b => ({ time: b.date.slice(0, 10) as unknown as Time, value: b.nav })),
        options: { color: '#7b61ff', lineWidth: 1, lineStyle: 2 },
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
        lineColor: '#f6465d',
        topColor: 'rgba(246,70,93,0)',        // transparent above line
        bottomColor: 'rgba(246,70,93,0.35)',   // red fill below line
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
      options: { color: '#0ecb81', lineWidth: 2 },
    }]
  }, [history])

  // Regime posterior bar (T/C/S)
  const pT = (regime.p_trending ?? 0) * 100
  const pC = (regime.p_choppy ?? 0) * 100
  const pS = (regime.p_stress ?? 0) * 100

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
      <div style={{ display: 'flex', flexDirection: 'column', gap: 24 }}>
        <StatsBarSkeleton columns={7} />
        <ChartSkeleton />
        <TableSkeleton rows={5} />
      </div>
    )
  }

  const ddColor = (summary.drawdown ?? 0) <= -0.15 ? 'red' as const : (summary.drawdown ?? 0) < -0.05 ? 'yellow' as const : 'default' as const

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 24 }}>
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
      <div className="chart-grid" style={{ display: 'grid', gridTemplateColumns: '1fr 300px', gap: 16 }}>
        {/* Main equity chart */}
        <div className="card" style={{ padding: 16 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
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
            ? <Chart series={equitySeries} height={280} />
            : <div style={{ height: 280, display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--text-secondary)', fontSize: 12 }}>No data for this timeframe</div>
          }
          <div style={{ display: 'flex', gap: 20, marginTop: 10 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <div style={{ width: 16, height: 2, background: '#2962ff' }} />
              <span style={{ fontSize: 10, color: 'var(--text-secondary)' }}>PRISM</span>
            </div>
            {btcBench.length > 0 && (
              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <div style={{ width: 16, height: 2, background: '#f0b90b', borderTop: '1px dashed #f0b90b' }} />
                <span style={{ fontSize: 10, color: 'var(--text-secondary)' }}>BTC B&H</span>
              </div>
            )}
            {spyBench.length > 0 && (
              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <div style={{ width: 16, height: 2, background: '#7b61ff', borderTop: '1px dashed #7b61ff' }} />
                <span style={{ fontSize: 10, color: 'var(--text-secondary)' }}>SPY B&H</span>
              </div>
            )}
          </div>
        </div>

        {/* Sidebar */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          {/* Drawdown mini chart */}
          <div className="card" style={{ padding: 12 }}>
            <span className="label" style={{ marginBottom: 8, display: 'block' }}>Drawdown</span>
            {ddSeries.length > 0
              ? <Chart series={ddSeries} height={100} />
              : <div style={{ height: 100, background: 'var(--bg-chart)', borderRadius: 6 }} />
            }
          </div>

          {/* Rolling Sharpe mini chart */}
          <div className="card" style={{ padding: 12 }}>
            <span className="label" style={{ marginBottom: 8, display: 'block' }}>Rolling 13w Sharpe</span>
            {sharpeSeries.length > 0
              ? <Chart series={sharpeSeries} height={100} />
              : <div style={{ height: 100, background: 'var(--bg-chart)', borderRadius: 6 }} />
            }
          </div>

          {/* Regime posterior bar */}
          <div className="card" style={{ padding: 12 }}>
            <span className="label" style={{ marginBottom: 8, display: 'block' }}>Regime Posterior</span>
            <svg width="100%" height="28" viewBox="0 0 100 28" preserveAspectRatio="none">
              <rect x="0" y="0" width={pT} height="28" fill="var(--green)" rx="4" />
              <rect x={pT} y="0" width={pC} height="28" fill="var(--yellow)" />
              <rect x={pT + pC} y="0" width={pS} height="28" fill="var(--red)" rx="0" />
            </svg>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 6 }}>
              <span style={{ fontSize: 9, color: 'var(--green)' }}>T {pT.toFixed(0)}%</span>
              <span style={{ fontSize: 9, color: 'var(--yellow)' }}>C {pC.toFixed(0)}%</span>
              <span style={{ fontSize: 9, color: 'var(--red)' }}>S {pS.toFixed(0)}%</span>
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
