import { memo } from 'react'

interface Props {
  label: string
  value: string | React.ReactNode
  subtext?: string
  color?: 'green' | 'red' | 'yellow' | 'default'
}

const COLOR_MAP = {
  green: 'var(--green)',
  red: 'var(--red)',
  yellow: 'var(--yellow)',
  default: '#fff',
} as const

export default memo(function StatsCard({ label, value, subtext, color = 'default' }: Props) {
  return (
    <div>
      <div className="label">{label}</div>
      <div className="mono" style={{ fontSize: 22, fontWeight: 700, marginTop: 2, color: COLOR_MAP[color] }}>
        {value}
      </div>
      {subtext && <div style={{ color: 'var(--text-secondary)', fontSize: 11, marginTop: 2 }}>{subtext}</div>}
    </div>
  )
})
