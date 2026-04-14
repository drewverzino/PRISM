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

export default memo(function Chart({ series, height = 260, chartOptions, timeVisible, logScale }: Props) {
  const containerRef = useRef<HTMLDivElement>(null)
  const chartRef = useRef<IChartApi | null>(null)
  const seriesRefs = useRef<ISeriesApi<SeriesType, Time>[]>([])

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

    return () => {
      chart.remove()
      chartRef.current = null
      seriesRefs.current = []
    }
  }, [height, timeVisible, logScale]) // eslint-disable-line react-hooks/exhaustive-deps

  // Update series data
  useEffect(() => {
    const chart = chartRef.current
    if (!chart) return

    // Remove old series
    seriesRefs.current.forEach(s => {
      try { chart.removeSeries(s) } catch { /* already removed */ }
    })
    seriesRefs.current = []

    // Add new series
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

    chart.timeScale().fitContent()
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
