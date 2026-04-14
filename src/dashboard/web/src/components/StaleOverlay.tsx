interface Props {
  lastUpdate: Date | null
  threshold?: number
  children: React.ReactNode
}

export default function StaleOverlay({ lastUpdate, threshold = 30, children }: Props) {
  const isStale = lastUpdate == null || (Date.now() - lastUpdate.getTime()) > threshold * 1000

  return (
    <div style={{ position: 'relative' }}>
      {children}
      {isStale && (
        <div style={{
          position: 'absolute', inset: 0, background: 'rgba(12,14,20,0.7)',
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          borderRadius: 10, zIndex: 10,
        }}>
          <span style={{ color: 'var(--text-secondary)', fontSize: 11, fontFamily: 'var(--font-mono)' }}>
            Stale {lastUpdate ? `since ${lastUpdate.toLocaleTimeString()}` : '\u2014 no data'}
          </span>
        </div>
      )}
    </div>
  )
}
