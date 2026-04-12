import { useState, useEffect, useRef } from 'react'
import type { Timeframe } from '../components/TimeframeSelector'

export interface NavSnapshot {
  timestamp: string
  nav: number | null
  drawdown: number | null
  unrealized_pnl: number | null
}

export interface RegimeSnapshot {
  timestamp: string
  regime_state: string | null
  p_trending: number | null
  p_choppy: number | null
  p_stress: number | null
}

interface TimeframeResponse<T> {
  timeframe: string
  count: number
  data: T[]
}

function apiBase(): string {
  const port = window.location.port === '5173' ? '8000' : window.location.port
  return `${window.location.protocol}//${window.location.hostname}:${port}`
}

async function fetchJSON<T>(url: string): Promise<T> {
  const res = await fetch(url)
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${res.statusText}`)
  return res.json() as Promise<T>
}

/**
 * Hook for multi-timeframe NAV history data.
 *
 * - `1w` returns `null` for `data`, signalling the caller to use the
 *   existing WebSocket history (zero regression).
 * - `1m`, `1h`, `1d` fetch from the REST `/api/history/nav` endpoint.
 *   Returns `[]` on error so the chart shows empty instead of silently
 *   falling back to WebSocket.
 */
export function useNavHistory(defaultTf: Timeframe = '1w') {
  const [timeframe, setTimeframe] = useState<Timeframe>(defaultTf)
  const [data, setData] = useState<NavSnapshot[] | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const intervalRef = useRef<ReturnType<typeof setInterval>>(undefined)

  useEffect(() => {
    if (intervalRef.current) {
      clearInterval(intervalRef.current)
      intervalRef.current = undefined
    }

    if (timeframe === '1w') {
      setData(null)
      setLoading(false)
      setError(null)
      return
    }

    const fetchData = () => {
      setLoading(true)
      setError(null)
      fetchJSON<TimeframeResponse<NavSnapshot>>(
        `${apiBase()}/api/history/nav?timeframe=${timeframe}&limit=2000`
      )
        .then((resp) => {
          setData(resp.data)
          setError(null)
        })
        .catch((err) => {
          console.error('Nav history fetch error:', err)
          setData([])  // empty array so chart shows empty, not WebSocket fallback
          setError(String(err))
        })
        .finally(() => setLoading(false))
    }

    fetchData()

    // Poll: 60s for 1m, 5m for 1h, 30m for 1d
    const pollMs = timeframe === '1m' ? 60_000 : timeframe === '1h' ? 300_000 : 1_800_000
    intervalRef.current = setInterval(fetchData, pollMs)

    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current)
    }
  }, [timeframe])

  return { timeframe, setTimeframe, data, loading, error }
}

// ---------------------------------------------------------------------------
// Benchmarks: BTC + SPY buy-and-hold
// ---------------------------------------------------------------------------

export interface BenchmarkPoint {
  date: string
  nav: number
}

interface BenchmarkResponse {
  btc: BenchmarkPoint[]
  spy: BenchmarkPoint[]
}

/**
 * Hook for BTC and SPY buy-and-hold benchmark data.
 *
 * Fetches once per timeframe change. Only supports 1d and 1w —
 * for 1m/1h benchmarks are not meaningful (SPY doesn't trade 24/7).
 */
export function useBenchmarks(timeframe: Timeframe) {
  const [btc, setBtc] = useState<BenchmarkPoint[]>([])
  const [spy, setSpy] = useState<BenchmarkPoint[]>([])

  // Only fetch for 1d and 1w
  const effectiveTf = timeframe === '1m' || timeframe === '1h' ? '1d' : timeframe

  useEffect(() => {
    fetchJSON<BenchmarkResponse>(
      `${apiBase()}/api/history/benchmarks?timeframe=${effectiveTf}`
    )
      .then((resp) => {
        setBtc(resp.btc)
        setSpy(resp.spy)
      })
      .catch((err) => {
        console.error('Benchmark fetch error:', err)
        setBtc([])
        setSpy([])
      })
  }, [effectiveTf])

  return { btc, spy }
}

/**
 * Hook for multi-timeframe regime history data.
 *
 * Only supports `1d` and `1w`. Returns `null` for `1w` (use WebSocket).
 */
export function useRegimeHistory(defaultTf: Timeframe = '1w') {
  const [timeframe, setTimeframe] = useState<Timeframe>(defaultTf)
  const [data, setData] = useState<RegimeSnapshot[] | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (timeframe === '1w') {
      setData(null)
      setLoading(false)
      setError(null)
      return
    }

    setLoading(true)
    setError(null)
    fetchJSON<TimeframeResponse<RegimeSnapshot>>(
      `${apiBase()}/api/history/regime?timeframe=${timeframe}&limit=2000`
    )
      .then((resp) => {
        setData(resp.data)
        setError(null)
      })
      .catch((err) => {
        console.error('Regime history fetch error:', err)
        setData([])
        setError(String(err))
      })
      .finally(() => setLoading(false))
  }, [timeframe])

  return { timeframe, setTimeframe, data, loading, error }
}
