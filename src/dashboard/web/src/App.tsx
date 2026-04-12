import { createContext, useContext } from 'react'
import { Routes, Route, NavLink } from 'react-router-dom'
import { useWebSocket, type DashboardState } from './hooks/useWebSocket'
import Portfolio from './pages/Portfolio'
import Regime from './pages/Regime'
import Risk from './pages/Risk'

const tabs = [
  { to: '/', label: 'Portfolio' },
  { to: '/regime', label: 'Regime & Signals' },
  { to: '/risk', label: 'Risk Monitor' },
]

// Context so pages don't need their own data fetching
interface DashboardCtx {
  state: DashboardState
  connected: boolean
  lastUpdate: Date | null
}

const DashboardContext = createContext<DashboardCtx>(null!)
export const useDashboard = () => useContext(DashboardContext)

function App() {
  const { state, connected, lastUpdate } = useWebSocket()

  return (
    <DashboardContext.Provider value={{ state, connected, lastUpdate }}>
      <div className="min-h-screen bg-[#0f1117]">
        {/* Header */}
        <header className="border-b border-[#2d3040] px-6 py-3">
          <div className="max-w-7xl mx-auto flex items-center justify-between">
            <div className="flex items-center gap-3">
              <span className="text-lg font-semibold text-white tracking-tight">
                PRISM
              </span>
              <span className="text-xs text-[#8b8fa3] bg-[#222533] px-2 py-0.5 rounded">
                Paper Trading
              </span>
            </div>
            <div className="flex items-center gap-4">
              {lastUpdate && (
                <span className="text-[10px] text-[#8b8fa3] font-mono">
                  {lastUpdate.toLocaleTimeString()}
                </span>
              )}
              <div className="flex items-center gap-3">
                <div className="flex items-center gap-1.5">
                  <div className={`w-2 h-2 rounded-full ${
                    state.live?.feed_connected ? 'bg-green-500 animate-pulse' : 'bg-yellow-500'
                  }`} />
                  <span className="text-[10px] text-[#8b8fa3]">
                    {state.live?.feed_connected ? 'Coinbase' : 'No feed'}
                  </span>
                </div>
                <div className="flex items-center gap-1.5">
                  <div className={`w-2 h-2 rounded-full ${
                    connected ? 'bg-blue-500' : 'bg-red-500'
                  }`} />
                  <span className="text-[10px] text-[#8b8fa3]">
                    {connected ? 'WS' : 'Disconnected'}
                  </span>
                </div>
              </div>
            </div>
          </div>
        </header>

        {/* Tabs */}
        <nav className="border-b border-[#2d3040] px-6">
          <div className="max-w-7xl mx-auto flex gap-1">
            {tabs.map((tab) => (
              <NavLink
                key={tab.to}
                to={tab.to}
                end={tab.to === '/'}
                className={({ isActive }) =>
                  `px-4 py-3 text-sm font-medium border-b-2 transition-colors ${
                    isActive
                      ? 'text-white border-blue-500'
                      : 'text-[#8b8fa3] border-transparent hover:text-white hover:border-[#4a4d5e]'
                  }`
                }
              >
                {tab.label}
              </NavLink>
            ))}
          </div>
        </nav>

        {/* Disconnected banner */}
        {!connected && (
          <div className="bg-yellow-900/30 border-b border-yellow-700/50 px-6 py-2">
            <p className="max-w-7xl mx-auto text-xs text-yellow-300">
              WebSocket disconnected. Attempting to reconnect...
            </p>
          </div>
        )}

        {/* Content */}
        <main className="max-w-7xl mx-auto px-6 py-6">
          <Routes>
            <Route path="/" element={<Portfolio />} />
            <Route path="/regime" element={<Regime />} />
            <Route path="/risk" element={<Risk />} />
          </Routes>
        </main>
      </div>
    </DashboardContext.Provider>
  )
}

export default App
