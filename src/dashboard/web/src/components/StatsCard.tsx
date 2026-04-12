import clsx from 'clsx'

interface Props {
  label: string
  value: string
  subtext?: string
  color?: 'green' | 'red' | 'yellow' | 'default'
}

export default function StatsCard({ label, value, subtext, color = 'default' }: Props) {
  return (
    <div className="bg-[#222533] rounded-lg p-4 border border-[#2d3040]">
      <p className="text-xs text-[#8b8fa3] uppercase tracking-wider mb-1">{label}</p>
      <p
        className={clsx('text-xl font-semibold', {
          'text-green-400': color === 'green',
          'text-red-400': color === 'red',
          'text-yellow-400': color === 'yellow',
          'text-white': color === 'default',
        })}
      >
        {value}
      </p>
      {subtext && <p className="text-xs text-[#8b8fa3] mt-1">{subtext}</p>}
    </div>
  )
}
