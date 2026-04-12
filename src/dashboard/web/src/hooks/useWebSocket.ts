import { useState, useEffect, useRef, useCallback } from 'react'

export interface DashboardState {
  portfolio: {
    summary: {
      rebalance_date: string | null
      nav: number | null
      drawdown: number | null
      cumulative_return: number | null
      rolling_13w_sharpe: number | null
      weekly_return: number | null
      gross_exposure: number | null
      net_exposure: number | null
      regime_state: string | null
      positions: Array<{
        symbol: string
        weight: number
        forecast: number
        direction: 'LONG' | 'SHORT' | 'FLAT'
        trade: number
      }>
    }
    history: Array<{
      date: string
      nav: number | null
      drawdown: number | null
      weekly_return: number | null
      sharpe: number | null
      gross_exposure: number | null
    }>
  }
  regime: {
    current: {
      dominant_regime: string | null
      exposure_scalar: number | null
      p_trending: number | null
      p_choppy: number | null
      p_stress: number | null
      tf_phi: number | null
      ct_phi: number | null
      fc_phi: number | null
      bocpd_pi_t: number | null
    }
    history: Array<{
      date: string
      dominant_regime: string | null
      p_trending: number | null
      p_choppy: number | null
      p_stress: number | null
      tf_phi: number | null
      ct_phi: number | null
      fc_phi: number | null
      exposure_scalar: number | null
      bocpd_pi_t: number | null
    }>
  }
  signals: {
    latest: Array<{
      symbol: string
      net_forecast: number | null
      tf_ic: number | null
      ct_ic: number | null
      fc_ic: number | null
    }>
  }
  risk: {
    status: {
      timestamp: string | null
      overall_status: 'GREEN' | 'YELLOW' | 'RED'
      nav: number | null
      drawdown: number | null
      rolling_sharpe: number | null
      regime_state: string | null
      kill_switch_active: boolean
      weeks_logged: number
      flags: Array<{
        name: string
        status: 'GREEN' | 'YELLOW' | 'RED'
        value: string
        message: string
      }>
    }
    data_freshness: Array<{
      source: string
      symbol: string | null
      last_date: string
      days_stale: number
      status: 'GREEN' | 'YELLOW' | 'RED'
    }>
    alerts: Array<{
      timestamp: string
      alert_type: string
      payload: Record<string, unknown>
    }>
  }
  live: {
    prices: Record<string, number>
    feed_connected: boolean
    last_price_update: number | null
    mtm_nav: number | null
    unrealized_pnl: number | null
    unrealized_pnl_pct: number | null
    position_pnl: Record<string, {
      live_price: number
      ref_price: number | null
      asset_return: number | null
      pnl_contribution: number | null
      weight: number
      direction: string
    }>
  }
  meta: {
    connected: boolean
  }
}

const EMPTY_STATE: DashboardState = {
  portfolio: {
    summary: {
      rebalance_date: null, nav: null, drawdown: null, cumulative_return: null,
      rolling_13w_sharpe: null, weekly_return: null, gross_exposure: null,
      net_exposure: null, regime_state: null, positions: [],
    },
    history: [],
  },
  regime: {
    current: {
      dominant_regime: null, exposure_scalar: null, p_trending: null,
      p_choppy: null, p_stress: null, tf_phi: null, ct_phi: null,
      fc_phi: null, bocpd_pi_t: null,
    },
    history: [],
  },
  signals: { latest: [] },
  risk: {
    status: {
      timestamp: null, overall_status: 'GREEN', nav: null, drawdown: null,
      rolling_sharpe: null, regime_state: null, kill_switch_active: false,
      weeks_logged: 0, flags: [],
    },
    data_freshness: [],
    alerts: [],
  },
  live: {
    prices: {},
    feed_connected: false,
    last_price_update: null,
    mtm_nav: null,
    unrealized_pnl: null,
    unrealized_pnl_pct: null,
    position_pnl: {},
  },
  meta: { connected: false },
}

export function useWebSocket() {
  const [state, setState] = useState<DashboardState>(EMPTY_STATE)
  const [connected, setConnected] = useState(false)
  const [lastUpdate, setLastUpdate] = useState<Date | null>(null)
  const wsRef = useRef<WebSocket | null>(null)
  const reconnectTimer = useRef<ReturnType<typeof setTimeout>>(undefined)

  const connect = useCallback(() => {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const host = window.location.hostname
    // In dev mode (Vite proxy), connect to the API port directly
    const port = window.location.port === '5173' ? '8000' : window.location.port
    const url = `${protocol}//${host}:${port}/ws`

    const ws = new WebSocket(url)
    wsRef.current = ws

    ws.onopen = () => {
      setConnected(true)
    }

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data) as DashboardState
        setState(data)
        setLastUpdate(new Date())
      } catch {
        // ignore malformed messages
      }
    }

    ws.onclose = () => {
      setConnected(false)
      wsRef.current = null
      // Reconnect after 3 seconds
      reconnectTimer.current = setTimeout(connect, 3000)
    }

    ws.onerror = () => {
      ws.close()
    }
  }, [])

  useEffect(() => {
    connect()
    return () => {
      if (reconnectTimer.current) clearTimeout(reconnectTimer.current)
      wsRef.current?.close()
    }
  }, [connect])

  return { state, connected, lastUpdate }
}
