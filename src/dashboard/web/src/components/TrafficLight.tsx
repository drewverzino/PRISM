import { memo } from 'react'

interface Props {
  status: 'GREEN' | 'YELLOW' | 'RED'
  label?: string
}

const CONFIG = {
  GREEN: { bg: 'var(--green)', text: 'All Clear' },
  YELLOW: { bg: 'var(--yellow)', text: 'Warning' },
  RED: { bg: 'var(--red)', text: 'Critical' },
} as const

export default memo(function TrafficLight({ status, label }: Props) {
  const cfg = CONFIG[status]
  return (
    <div className="card" style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 8, padding: '24px 32px' }}>
      <div style={{
        width: 36, height: 36, borderRadius: '50%', background: cfg.bg,
        boxShadow: `0 0 16px ${cfg.bg}60, 0 0 0 6px ${cfg.bg}20`,
      }} />
      <p style={{ fontSize: 18, fontWeight: 700, color: 'white', margin: 0 }}>{status}</p>
      <p style={{ fontSize: 11, color: 'var(--text-secondary)', margin: 0 }}>{label || cfg.text}</p>
    </div>
  )
})
