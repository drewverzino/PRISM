import { useState, useMemo } from 'react'
import { useDashboard } from '../App'
import { TableSkeleton } from '../components/Skeleton'

type SortKey = 'symbol' | 'net_forecast' | 'tf_ic' | 'ct_ic' | 'fc_ic'
type SortDir = 'asc' | 'desc'

function forecastColor(v: number | null): string {
  if (v == null) return 'var(--text-secondary)'
  if (v > 0.3) return 'var(--green)'
  if (v > 0) return '#4ade80'
  if (v > -0.3) return '#fb923c'
  return 'var(--red)'
}

function forecastBg(v: number | null): string {
  if (v == null) return 'transparent'
  if (v > 0.3) return 'color-mix(in srgb, var(--green) 15%, transparent)'
  if (v > 0) return 'rgba(74, 222, 128, 0.12)'
  if (v > -0.3) return 'rgba(251, 146, 60, 0.12)'
  return 'color-mix(in srgb, var(--red) 15%, transparent)'
}

const COLUMNS: { key: SortKey; label: string }[] = [
  { key: 'symbol', label: 'Asset' },
  { key: 'net_forecast', label: 'Net Forecast' },
  { key: 'tf_ic', label: 'TF IC' },
  { key: 'ct_ic', label: 'CT IC' },
  { key: 'fc_ic', label: 'FC IC' },
]

export default function Signals() {
  const { state } = useDashboard()
  const signals = state.signals.latest

  const [sortKey, setSortKey] = useState<SortKey>('symbol')
  const [sortDir, setSortDir] = useState<SortDir>('asc')

  const sorted = useMemo(() => {
    const arr = [...signals]
    arr.sort((a, b) => {
      const av = a[sortKey]
      const bv = b[sortKey]
      if (av == null && bv == null) return 0
      if (av == null) return 1
      if (bv == null) return -1
      if (typeof av === 'string' && typeof bv === 'string') {
        return sortDir === 'asc' ? av.localeCompare(bv) : bv.localeCompare(av)
      }
      const na = av as number
      const nb = bv as number
      return sortDir === 'asc' ? na - nb : nb - na
    })
    return arr
  }, [signals, sortKey, sortDir])

  const handleSort = (key: SortKey) => {
    if (key === sortKey) {
      setSortDir(d => d === 'asc' ? 'desc' : 'asc')
    } else {
      setSortKey(key)
      setSortDir(key === 'symbol' ? 'asc' : 'desc')
    }
  }

  if (signals.length === 0) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 24 }}>
        <span className="label">Forecasts & IC Routing</span>
        <TableSkeleton rows={8} />
      </div>
    )
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 24 }}>
      <span className="label">Forecasts & IC Routing</span>

      <div className="card" style={{ padding: 16 }}>
        <table className="data-table">
          <thead>
            <tr>
              {COLUMNS.map(col => (
                <th
                  key={col.key}
                  onClick={() => handleSort(col.key)}
                  style={{ cursor: 'pointer', userSelect: 'none' }}
                >
                  {col.label}
                  {sortKey === col.key && (
                    <span style={{ marginLeft: 4, fontSize: 8 }}>
                      {sortDir === 'asc' ? '\u25B2' : '\u25BC'}
                    </span>
                  )}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {sorted.map(s => (
              <tr key={s.symbol}>
                <td>{s.symbol}</td>
                <td>
                  <span
                    className="badge"
                    style={{
                      color: forecastColor(s.net_forecast),
                      background: forecastBg(s.net_forecast),
                    }}
                  >
                    {s.net_forecast != null
                      ? `${s.net_forecast >= 0 ? '+' : ''}${s.net_forecast.toFixed(3)}`
                      : '--'
                    }
                  </span>
                </td>
                <td style={{ color: 'var(--text-secondary)' }}>
                  {s.tf_ic?.toFixed(3) ?? '--'}
                </td>
                <td style={{ color: 'var(--text-secondary)' }}>
                  {s.ct_ic?.toFixed(3) ?? '--'}
                </td>
                <td style={{ color: 'var(--text-secondary)' }}>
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
