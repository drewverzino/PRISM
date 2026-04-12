export type Timeframe = '1m' | '1h' | '1d' | '1w'

interface Props {
  value: Timeframe
  onChange: (tf: Timeframe) => void
  /** Subset of available timeframes for this chart context */
  options?: Timeframe[]
}

const LABELS: Record<Timeframe, string> = {
  '1m': '1M',
  '1h': '1H',
  '1d': '1D',
  '1w': '1W',
}

export default function TimeframeSelector({ value, onChange, options }: Props) {
  const items = options ?? (['1m', '1h', '1d', '1w'] as Timeframe[])

  return (
    <div className="flex gap-0.5 bg-[#1a1d27] rounded p-0.5">
      {items.map((tf) => (
        <button
          key={tf}
          onClick={() => onChange(tf)}
          className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors ${
            value === tf
              ? 'bg-blue-500 text-white'
              : 'text-[#8b8fa3] hover:text-white hover:bg-[#2d3040]'
          }`}
        >
          {LABELS[tf]}
        </button>
      ))}
    </div>
  )
}
