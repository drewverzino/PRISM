import { memo, useRef, useEffect } from 'react'
import {
  createChart,
  AreaSeries,
  LineSeries,
  type IChartApi,
  type ISeriesApi,
  type DeepPartial,
  type ChartOptions,
  type AreaSeriesPartialOptions,
  type LineSeriesPartialOptions,
  type SeriesType,
  ColorType,
  LineStyle,
  PriceScaleMode,
  type AreaData,
  type LineData,
  type Time,
} from 'lightweight-charts'

const CHART_DEFAULTS: DeepPartial<ChartOptions> = {
  layout: {
    background: { type: ColorType.Solid, color: '#0e1017' },
    textColor: '#8a93a6',
    fontFamily: "'JetBrains Mono Variable', 'JetBrains Mono', 'Consolas', monospace",
    fontSize: 9,
  },
  grid: {
    vertLines: { color: '#1c1f2b', style: LineStyle.Solid },
    horzLines: { color: '#1c1f2b', style: LineStyle.Solid },
  },
  crosshair: {
    vertLine: { color: '#8a93a640', labelBackgroundColor: '#6366f1' },
    horzLine: { color: '#8a93a640', labelBackgroundColor: '#6366f1' },
  },
  rightPriceScale: {
    borderColor: '#1c1f2b',
  },
  timeScale: {
    borderColor: '#1c1f2b',
    timeVisible: false,
  },
  handleScroll: true,
  handleScale: true,
}

export interface AreaSeriesConfig {
  type: 'area'
  data: AreaData<Time>[]
  options?: AreaSeriesPartialOptions
}

export interface LineSeriesConfig {
  type: 'line'
  data: LineData<Time>[]
  options?: LineSeriesPartialOptions
}

export type SeriesConfig = AreaSeriesConfig | LineSeriesConfig

interface Props {
  series: SeriesConfig[]
  height?: number
  chartOptions?: DeepPartial<ChartOptions>
  timeVisible?: boolean
  logScale?: boolean
}

/**
 * Compute a lightweight fingerprint of the series structure (count + types + data lengths).
 * Used to detect when series need to be torn down and rebuilt vs. just updated in-place.
 */
function seriesFingerprint(series: SeriesConfig[]): string {
  return series.map(s => `${s.type}:${s.data.length}`).join('|')
}

export default memo(function Chart({ series, height = 260, chartOptions, timeVisible, logScale }: Props) {
  const containerRef = useRef<HTMLDivElement>(null)
  const chartRef = useRef<IChartApi | null>(null)
  const seriesRefs = useRef<ISeriesApi<SeriesType, Time>[]>([])
  const prevFingerprint = useRef<string>('')
  const hasInitialized = useRef(false)

  // Create chart on mount
  useEffect(() => {
    if (!containerRef.current) return
    const opts: DeepPartial<ChartOptions> = {
      ...CHART_DEFAULTS,
      ...chartOptions,
      width: containerRef.current.clientWidth,
      height,
    }
    if (timeVisible !== undefined) {
      opts.timeScale = { ...opts.timeScale, timeVisible }
    }
    if (logScale) {
      opts.rightPriceScale = { ...opts.rightPriceScale, mode: PriceScaleMode.Logarithmic }
    }
    const chart = createChart(containerRef.current, opts)
    chartRef.current = chart
    hasInitialized.current = false
    prevFingerprint.current = ''

    return () => {
      chart.remove()
      chartRef.current = null
      seriesRefs.current = []
      hasInitialized.current = false
      prevFingerprint.current = ''
    }
  }, [height, timeVisible, logScale]) // eslint-disable-line react-hooks/exhaustive-deps

  // Update series data — smart diffing to preserve zoom/scroll state
  useEffect(() => {
    const chart = chartRef.current
    if (!chart) return

    const fp = seriesFingerprint(series)
    const structureChanged = fp !== prevFingerprint.current

    if (structureChanged) {
      // Series structure changed (different count or types) — full rebuild
      seriesRefs.current.forEach(s => {
        try { chart.removeSeries(s) } catch { /* already removed */ }
      })
      seriesRefs.current = []

      series.forEach(cfg => {
        if (cfg.data.length === 0) return
        if (cfg.type === 'area') {
          const s = chart.addSeries(AreaSeries, {
            lineColor: '#6366f1',
            topColor: 'rgba(99, 102, 241, 0.3)',
            bottomColor: 'rgba(99, 102, 241, 0)',
            lineWidth: 2,
            crosshairMarkerRadius: 5,
            crosshairMarkerBorderColor: '#0e1017',
            crosshairMarkerBorderWidth: 2,
            ...cfg.options,
          })
          s.setData(cfg.data)
          seriesRefs.current.push(s)
        } else {
          const s = chart.addSeries(LineSeries, {
            color: '#8a93a6',
            lineWidth: 1,
            crosshairMarkerRadius: 3,
            ...cfg.options,
          })
          s.setData(cfg.data)
          seriesRefs.current.push(s)
        }
      })

      prevFingerprint.current = fp

      // Only fitContent on initial load — not on subsequent structural changes
      // that the user triggered (like timeframe switches)
      if (!hasInitialized.current) {
        chart.timeScale().fitContent()
        hasInitialized.current = true
      } else {
        // Structural change (e.g. timeframe switch) — fit to show new data range
        chart.timeScale().fitContent()
      }
    } else if (seriesRefs.current.length > 0) {
      // Same structure — update data in place WITHOUT touching zoom/scroll
      let refIdx = 0
      series.forEach(cfg => {
        if (cfg.data.length === 0) return
        const ref = seriesRefs.current[refIdx]
        if (ref) {
          ref.setData(cfg.data)
        }
        refIdx++
      })
      // NO fitContent() here — preserves user's zoom/scroll state
    }
  }, [series])

  // Handle resize
  useEffect(() => {
    const container = containerRef.current
    const chart = chartRef.current
    if (!container || !chart) return

    const observer = new ResizeObserver(entries => {
      const { width } = entries[0].contentRect
      chart.applyOptions({ width })
    })
    observer.observe(container)
    return () => observer.disconnect()
  }, [])

  return <div ref={containerRef} style={{ borderRadius: 6, overflow: 'hidden' }} />
})
