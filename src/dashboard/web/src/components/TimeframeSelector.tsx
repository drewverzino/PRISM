import { memo } from 'react'

export type Timeframe = '1m' | '1h' | '1d' | '1w'

interface Props {
  value: Timeframe
  onChange: (tf: Timeframe) => void
  options?: Timeframe[]
}

const LABELS: Record<Timeframe, string> = { '1m': '1M', '1h': '1H', '1d': '1D', '1w': '1W' }

export default memo(function TimeframeSelector({ value, onChange, options }: Props) {
  const items = options ?? (['1m', '1h', '1d', '1w'] as Timeframe[])

  return (
    <div style={{ display: 'flex', gap: 2, background: 'var(--bg-base)', borderRadius: 6, padding: 3 }}>
      {items.map(tf => (
        <button
          key={tf}
          onClick={() => onChange(tf)}
          style={{
            padding: '4px 10px',
            fontSize: 11,
            fontWeight: value === tf ? 600 : 400,
            background: value === tf ? 'var(--accent)' : 'transparent',
            color: value === tf ? 'white' : 'var(--text-secondary)',
            border: 'none',
            borderRadius: 4,
            cursor: 'pointer',
            transition: 'all 0.15s',
            fontFamily: 'inherit',
          }}
        >
          {LABELS[tf]}
        </button>
      ))}
    </div>
  )
})
