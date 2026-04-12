import clsx from 'clsx'

interface Props {
  status: 'GREEN' | 'YELLOW' | 'RED'
  label?: string
}

const statusConfig = {
  GREEN: { bg: 'bg-green-500', ring: 'ring-green-500/30', text: 'All Clear' },
  YELLOW: { bg: 'bg-yellow-500', ring: 'ring-yellow-500/30', text: 'Warning' },
  RED: { bg: 'bg-red-500', ring: 'ring-red-500/30', text: 'Critical' },
}

export default function TrafficLight({ status, label }: Props) {
  const cfg = statusConfig[status]
  return (
    <div className="flex flex-col items-center gap-2 bg-[#222533] rounded-lg p-6 border border-[#2d3040]">
      <div className={clsx('w-8 h-8 rounded-full ring-4', cfg.bg, cfg.ring)} />
      <p className="text-lg font-semibold text-white">{status}</p>
      <p className="text-xs text-[#8b8fa3]">{label || cfg.text}</p>
    </div>
  )
}
