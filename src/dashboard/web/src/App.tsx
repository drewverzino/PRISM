import { createContext, useContext, useEffect, useMemo } from 'react'
import { Routes, Route, NavLink } from 'react-router-dom'
import { useWebSocket, type DashboardState } from './hooks/useWebSocket'
import { ToastProvider, useToast } from './components/Toast'
import TickingNumber from './components/TickingNumber'
import { usePrevious } from './hooks/usePrevious'
import { useSound } from './hooks/useSound'
import EventFeed from './components/EventFeed'
import StatusBar from './components/StatusBar'
import StaleOverlay from './components/StaleOverlay'
import Portfolio from './pages/Portfolio'
import Regime from './pages/Regime'
import Signals from './pages/Signals'
import Risk from './pages/Risk'
import Alerts from './pages/Alerts'

const tabs = [
  { to: '/', label: 'Portfolio' },
  { to: '/regime', label: 'Regime' },
  { to: '/signals', label: 'Signals' },
  { to: '/risk', label: 'Risk' },
  { to: '/alerts', label: 'Alerts' },
]

interface DashboardCtx {
  state: DashboardState
  connected: boolean
  lastUpdate: Date | null
}

const DashboardContext = createContext<DashboardCtx>(null!)
export const useDashboard = () => useContext(DashboardContext)

const fmtPrice = (n: number) =>
  n >= 100
    ? n.toLocaleString('en-US', { minimumFractionDigits: 0, maximumFractionDigits: 0 })
    : n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })

// All assets sorted by price descending for the sliding ticker
const useTickerSymbols = (prices: Record<string, number>) =>
  useMemo(() => {
    return Object.entries(prices).sort((a, b) => b[1] - a[1])
  }, [prices])

/** Watches regime/kill-switch changes and fires toasts + sound alerts. */
function AlertWatcher({ state }: { state: DashboardState }) {
  const { addToast } = useToast()
  const { playAlert } = useSound()
  const prevRegime = usePrevious(state.regime.current.dominant_regime)
  const prevKillSwitch = usePrevious(state.risk.status.kill_switch_active)

  useEffect(() => {
    const regime = state.regime.current.dominant_regime
    if (prevRegime && regime && prevRegime !== regime) {
      addToast('info', 'Regime Change', `${prevRegime} \u2192 ${regime}`)
      playAlert('regime_change')
    }
  }, [state.regime.current.dominant_regime, prevRegime, addToast, playAlert])

  useEffect(() => {
    const ks = state.risk.status.kill_switch_active
    if (prevKillSwitch === false && ks === true) {
      addToast('danger', 'Kill Switch Triggered', 'Drawdown breached -25%. Liquidate all positions.')
      playAlert('kill_switch')
    }
  }, [state.risk.status.kill_switch_active, prevKillSwitch, addToast, playAlert])

  return null
}

function App() {
  const { state, connected, lastUpdate } = useWebSocket()
  const { prices, feed_connected } = state.live
  const tickerSymbols = useTickerSymbols(prices)

  return (
    <ToastProvider>
      <DashboardContext.Provider value={{ state, connected, lastUpdate }}>
        <AlertWatcher state={state} />
        <div style={{ display: 'flex', minHeight: '100vh' }}>
        <div style={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', background: 'var(--bg-base)', color: 'var(--text-primary)' }}>
          {/* Header */}
          <header style={{
            background: 'var(--bg-header)',
            borderBottom: '1px solid var(--border)',
            padding: '0 24px',
            height: 48,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
          }}>
            {/* Left: brand */}
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <span style={{ fontSize: 16, fontWeight: 700, color: 'white', letterSpacing: 1.5 }}>PRISM</span>
              <span style={{
                fontSize: 9, fontWeight: 600, color: 'var(--yellow)',
                background: 'color-mix(in srgb, var(--yellow) 12%, transparent)',
                padding: '2px 8px', borderRadius: 4, letterSpacing: 0.8,
              }}>PAPER</span>
            </div>

            {/* Center: sliding ticker tape */}
            <div style={{
              flex: 1, overflow: 'hidden', margin: '0 20px',
              maskImage: 'linear-gradient(to right, transparent, black 40px, black calc(100% - 40px), transparent)',
              WebkitMaskImage: 'linear-gradient(to right, transparent, black 40px, black calc(100% - 40px), transparent)',
            }}>
              {tickerSymbols.length > 0 && (
                <div className="ticker-scroll" style={{
                  display: 'flex', alignItems: 'center', gap: 24,
                  width: 'max-content',
                }}>
                  {/* Duplicate the list for seamless loop */}
                  {[...tickerSymbols, ...tickerSymbols].map(([sym, price], i) => (
                    <div key={`${sym}-${i}`} style={{ display: 'flex', alignItems: 'center', gap: 6, flexShrink: 0 }}>
                      <span style={{ fontSize: 10, color: 'var(--text-mute)', fontWeight: 500 }}>{sym}</span>
                      <TickingNumber value={price} format={(n) => `$${fmtPrice(n)}`} className="" style={{ color: 'var(--amber)', fontSize: 11 }} />
                    </div>
                  ))}
                  {feed_connected && <span className="dot-live" style={{ flexShrink: 0 }} />}
                </div>
              )}
            </div>

            {/* Right: timestamp + connection dots */}
            <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
              {lastUpdate && (
                <span className="mono" style={{ fontSize: 10, color: 'var(--text-secondary)' }}>
                  {lastUpdate.toLocaleTimeString()}
                </span>
              )}
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
                  <div style={{
                    width: 7, height: 7, borderRadius: '50%',
                    background: feed_connected ? 'var(--green)' : 'var(--yellow)',
                    boxShadow: feed_connected ? '0 0 6px color-mix(in srgb, var(--green) 50%, transparent)' : 'none',
                  }} />
                  <span style={{ fontSize: 9, color: 'var(--text-secondary)' }}>
                    {feed_connected ? 'Coinbase' : 'No feed'}
                  </span>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
                  <div style={{
                    width: 7, height: 7, borderRadius: '50%',
                    background: connected ? 'var(--accent)' : 'var(--red)',
                  }} />
                  <span style={{ fontSize: 9, color: 'var(--text-secondary)' }}>
                    {connected ? 'WS' : 'Disconnected'}
                  </span>
                </div>
              </div>
            </div>
          </header>

          {/* Tabs */}
          <nav style={{ borderBottom: '1px solid var(--border)', padding: '0 24px', background: 'var(--bg-header)' }}>
            <div style={{ maxWidth: 1600, margin: '0 auto', display: 'flex', gap: 2 }}>
              {tabs.map(tab => (
                <NavLink
                  key={tab.to}
                  to={tab.to}
                  end={tab.to === '/'}
                  style={({ isActive }) => ({
                    padding: '12px 18px',
                    fontSize: 13,
                    fontWeight: 500,
                    color: isActive ? 'white' : 'var(--text-secondary)',
                    borderBottom: isActive ? '2px solid var(--accent)' : '2px solid transparent',
                    textDecoration: 'none',
                    transition: 'color 0.15s, border-color 0.15s',
                  })}
                >
                  {tab.label}
                </NavLink>
              ))}
            </div>
          </nav>

          {/* Disconnected banner — prominent red/yellow tint */}
          {!connected && (
            <div style={{
              background: 'color-mix(in srgb, var(--red) 8%, var(--bg-header))',
              borderBottom: '1px solid color-mix(in srgb, var(--red) 30%, transparent)',
              padding: '10px 24px',
              display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 8,
            }}>
              <div style={{
                width: 8, height: 8, borderRadius: '50%', background: 'var(--red)',
                animation: 'pulse 1.5s infinite',
              }} />
              <span style={{
                fontSize: 11, fontWeight: 600, color: 'var(--red)',
                fontFamily: 'var(--font-mono)', letterSpacing: 0.5,
              }}>
                WEBSOCKET DISCONNECTED
              </span>
              <span style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                Reconnecting...
              </span>
            </div>
          )}

          {/* Content */}
          <main style={{ maxWidth: 1600, margin: '0 auto', padding: '14px 20px', flex: 1, width: '100%', boxSizing: 'border-box' }}>
            <StaleOverlay lastUpdate={lastUpdate} threshold={30}>
              <div className="page-enter">
                <Routes>
                  <Route path="/" element={<Portfolio />} />
                  <Route path="/regime" element={<Regime />} />
                  <Route path="/signals" element={<Signals />} />
                  <Route path="/risk" element={<Risk />} />
                  <Route path="/alerts" element={<Alerts />} />
                </Routes>
              </div>
            </StaleOverlay>
          </main>
          <StatusBar state={state} connected={connected} lastUpdate={lastUpdate} />
        </div>
        <EventFeed state={state} />
        </div>
      </DashboardContext.Provider>
    </ToastProvider>
  )
}

export default App
