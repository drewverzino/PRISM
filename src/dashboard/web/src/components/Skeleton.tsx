import { memo } from 'react'

interface Props {
  width?: string
  height?: string
  className?: string
}

export const Skeleton = memo(function Skeleton({ width = '100%', height = '20px', className = '' }: Props) {
  return <div className={`skeleton ${className}`} style={{ width, height }} />
})

export function StatsBarSkeleton({ columns = 5 }: { columns?: number }) {
  return (
    <div className="stats-bar" style={{ gridTemplateColumns: `repeat(${columns}, 1fr)` }}>
      {Array.from({ length: columns }, (_, i) => (
        <div key={i} style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <Skeleton width="60%" height="10px" />
          <Skeleton width="50%" height="24px" />
          <Skeleton width="40%" height="10px" />
        </div>
      ))}
    </div>
  )
}

export function ChartSkeleton() {
  return (
    <div className="card" style={{ padding: 16 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 14 }}>
        <Skeleton width="100px" height="12px" />
        <Skeleton width="140px" height="24px" />
      </div>
      <Skeleton width="100%" height="260px" />
    </div>
  )
}

export function TableSkeleton({ rows = 5 }: { rows?: number }) {
  return (
    <div className="card" style={{ padding: 16 }}>
      <Skeleton width="140px" height="12px" />
      <div style={{ marginTop: 14, display: 'flex', flexDirection: 'column', gap: 12 }}>
        {Array.from({ length: rows }, (_, i) => (
          <div key={i} style={{ display: 'flex', gap: 16 }}>
            <Skeleton width="50px" height="14px" />
            <Skeleton width="80px" height="14px" />
            <Skeleton width="60px" height="14px" />
            <Skeleton width="60px" height="14px" />
            <Skeleton width="50px" height="14px" />
          </div>
        ))}
      </div>
    </div>
  )
}
