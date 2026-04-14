import { useMemo } from 'react'
import { type Time } from 'lightweight-charts'
import { useDashboard } from '../App'
import StatsCard from '../components/StatsCard'
import TimeframeSelector from '../components/TimeframeSelector'
import Chart, { type SeriesConfig } from '../components/Chart'
import { StatsBarSkeleton, ChartSkeleton } from '../components/Skeleton'
import { useRegimeHistory } from '../hooks/useTimeframeHistory'
import type { Timeframe } from '../components/TimeframeSelector'

const BOOK_COLORS: Record<string, string> = {
  TF: '#2962ff',
  CT: '#0ecb81',
  FC: '#f97316',
}

export default function Regime() {
  const { state } = useDashboard()
  const { current, history } = state.regime
  const { timeframe, setTimeframe, data: tfData, loading } = useRegimeHistory('1w')

  const useWs = tfData === null

  // Build cumulative stacked area series for regime posteriors.
  // Lightweight Charts doesn't have native stacking, so we use 3 area series
  // with cumulative values: Trending fills 0..pT, Choppy fills 0..pT+pC, Stress fills 0..1.
  // Render order: Stress (bottom layer, full height), then Choppy, then Trending (top).
  const posteriorSeries = useMemo<SeriesConfig[]>(() => {
    const raw = useWs
      ? history.map(h => ({
          time: h.date.slice(0, 10) as unknown as Time,
          t: h.p_trending ?? 0,
          c: h.p_choppy ?? 0,
          s: h.p_stress ?? 0,
        }))
      : (tfData ?? []).map(s => ({
          time: s.timestamp.slice(0, 10) as unknown as Time,
          t: s.p_trending ?? 0,
          c: s.p_choppy ?? 0,
          s: s.p_stress ?? 0,
        }))
    if (raw.length === 0) return []

    // Bottom layer (covers full 0..1): Stress color
    const stressData = raw.map(d => ({ time: d.time, value: d.t + d.c + d.s }))
    // Middle layer (covers 0..pT+pC): Choppy color
    const choppyData = raw.map(d => ({ time: d.time, value: d.t + d.c }))
    // Top layer (covers 0..pT): Trending color
    const trendData = raw.map(d => ({ time: d.time, value: d.t }))

    return [
      {
        type: 'area' as const,
        data: stressData,
        options: { lineColor: '#f6465d', topColor: 'rgba(246,70,93,0.7)', bottomColor: 'rgba(246,70,93,0.3)', lineWidth: 1 },
      },
      {
        type: 'area' as const,
        data: choppyData,
        options: { lineColor: '#f0b90b', topColor: 'rgba(240,185,11,0.7)', bottomColor: 'rgba(240,185,11,0.3)', lineWidth: 1 },
      },
      {
        type: 'area' as const,
        data: trendData,
        options: { lineColor: '#0ecb81', topColor: 'rgba(14,203,129,0.7)', bottomColor: 'rgba(14,203,129,0.3)', lineWidth: 1 },
      },
    ]
  }, [history, tfData, useWs])

  // BOCPD sparkline
  const bocpdSeries = useMemo<SeriesConfig[]>(() => {
    const raw = history
      .filter(h => h.bocpd_pi_t != null)
      .map(h => ({ time: h.date.slice(0, 10) as unknown as Time, value: h.bocpd_pi_t! }))
    if (raw.length === 0) return []
    return [{
      type: 'line' as const,
      data: raw,
      options: { color: '#f6465d', lineWidth: 2 },
    }]
  }, [history])

  // Phi data for SVG bars
  const phiData = [
    { name: 'TF', value: current.tf_phi ?? 0, color: BOOK_COLORS.TF },
    { name: 'CT', value: current.ct_phi ?? 0, color: BOOK_COLORS.CT },
    { name: 'FC', value: current.fc_phi ?? 0, color: BOOK_COLORS.FC },
  ]
  const maxPhi = Math.max(1.0, ...phiData.map(d => d.value))

  const noData = !current.dominant_regime && history.length === 0

  if (noData) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 24 }}>
        <StatsBarSkeleton columns={5} />
        <ChartSkeleton />
      </div>
    )
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 24 }}>
      {/* Stats bar */}
      <div className="stats-bar" style={{ gridTemplateColumns: 'repeat(5, 1fr)' }}>
        <StatsCard
          label="Dominant Regime"
          value={current.dominant_regime ?? '--'}
          color={current.dominant_regime === 'Stress' ? 'red' : current.dominant_regime === 'Choppy' ? 'yellow' : 'green'}
        />
        <StatsCard label="Exposure Scalar" value={current.exposure_scalar?.toFixed(2) ?? '--'} />
        <StatsCard label="P(Trending)" value={current.p_trending != null ? `${(current.p_trending * 100).toFixed(0)}%` : '--'} color="green" />
        <StatsCard label="P(Choppy)" value={current.p_choppy != null ? `${(current.p_choppy * 100).toFixed(0)}%` : '--'} color="yellow" />
        <StatsCard label="P(Stress)" value={current.p_stress != null ? `${(current.p_stress * 100).toFixed(0)}%` : '--'} color="red" />
      </div>

      {/* Two-column grid */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
        {/* Left: Regime posterior over time */}
        <div className="card" style={{ padding: 16 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
            <span className="label">
              Regime Posterior
              {loading && <span style={{ marginLeft: 8, fontSize: 10, color: 'var(--accent)' }}>Loading...</span>}
            </span>
            <TimeframeSelector value={timeframe} onChange={setTimeframe} options={['1d', '1w'] as Timeframe[]} />
          </div>
          {posteriorSeries.length > 0
            ? <Chart series={posteriorSeries} height={220} />
            : <div style={{ height: 220, display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--text-secondary)', fontSize: 12 }}>No regime data</div>
          }
          <div style={{ display: 'flex', gap: 16, marginTop: 8 }}>
            <span style={{ fontSize: 9, color: 'var(--green)' }}>Trending</span>
            <span style={{ fontSize: 9, color: 'var(--yellow)' }}>Choppy</span>
            <span style={{ fontSize: 9, color: 'var(--red)' }}>Stress</span>
          </div>
        </div>

        {/* Right: Phi bar chart */}
        <div className="card" style={{ padding: 16 }}>
          <span className="label" style={{ display: 'block', marginBottom: 16 }}>
            Book Amplitude (phi)
            <span style={{ marginLeft: 6, fontSize: 9, color: 'var(--text-secondary)', textTransform: 'none' }}>(current)</span>
          </span>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 14, marginTop: 8 }}>
            {phiData.map(d => (
              <div key={d.name} style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <span className="mono" style={{ width: 24, fontSize: 12, color: d.color, fontWeight: 600 }}>{d.name}</span>
                <div style={{ flex: 1, height: 22, background: 'var(--bg-base)', borderRadius: 4, overflow: 'hidden' }}>
                  <div style={{
                    width: `${(d.value / maxPhi) * 100}%`,
                    height: '100%',
                    background: d.color,
                    borderRadius: 4,
                    transition: 'width 0.3s ease',
                    opacity: 0.8,
                  }} />
                </div>
                <span className="mono" style={{ width: 40, fontSize: 12, color: 'var(--text-primary)', textAlign: 'right' }}>
                  {d.value.toFixed(2)}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* BOCPD sparkline */}
      <div className="card" style={{ padding: 16 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
          <span className="label">
            BOCPD Changepoint Posterior (pi_t)
            <span style={{ marginLeft: 6, fontSize: 9, color: 'var(--text-secondary)', textTransform: 'none' }}>(weekly)</span>
          </span>
          <span className="mono" style={{ fontSize: 12 }}>
            Current:{' '}
            <span style={{ color: current.bocpd_pi_t != null && current.bocpd_pi_t > 0.8 ? 'var(--red)' : 'white', fontWeight: 600 }}>
              {current.bocpd_pi_t?.toFixed(3) ?? '--'}
            </span>
            {current.bocpd_pi_t != null && current.bocpd_pi_t > 0.8 && (
              <span style={{ color: 'var(--red)', marginLeft: 8, fontWeight: 700 }}>ALARM</span>
            )}
          </span>
        </div>
        {bocpdSeries.length > 0
          ? <Chart series={bocpdSeries} height={100} />
          : <div style={{ height: 100, background: 'var(--bg-chart)', borderRadius: 6 }} />
        }
      </div>
    </div>
  )
}
