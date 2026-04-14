import { useState, useRef, useEffect, useCallback, memo } from 'react'

interface Props {
  id: string
  title: string
  badge?: React.ReactNode
  defaultOpen?: boolean
  children: React.ReactNode
}

export default memo(function CollapsibleSection({ id, title, badge, defaultOpen = true, children }: Props) {
  const storageKey = `prism-collapse-${id}`
  const [open, setOpen] = useState(() => {
    const stored = localStorage.getItem(storageKey)
    return stored !== null ? stored === '1' : defaultOpen
  })
  const contentRef = useRef<HTMLDivElement>(null)

  const toggle = useCallback(() => {
    setOpen(prev => {
      const next = !prev
      localStorage.setItem(storageKey, next ? '1' : '0')
      return next
    })
  }, [storageKey])

  useEffect(() => {
    const el = contentRef.current
    if (!el) return
    if (open) {
      el.style.maxHeight = el.scrollHeight + 'px'
      el.style.opacity = '1'
    } else {
      el.style.maxHeight = '0'
      el.style.opacity = '0'
    }
  }, [open])

  return (
    <div className="card" style={{ overflow: 'hidden' }}>
      <div
        onClick={toggle}
        style={{
          display: 'flex', justifyContent: 'space-between', alignItems: 'center',
          padding: '14px 16px', cursor: 'pointer', userSelect: 'none',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <span className="label">{title}</span>
          {badge}
        </div>
        <span style={{
          color: 'var(--text-secondary)', fontSize: 10,
          transform: open ? 'rotate(180deg)' : 'rotate(0)',
          transition: 'transform 0.2s',
        }}>
          &#9660;
        </span>
      </div>
      <div ref={contentRef} className="collapsible-content" style={{ maxHeight: open ? 2000 : 0, opacity: open ? 1 : 0 }}>
        <div style={{ padding: '0 16px 16px' }}>
          {children}
        </div>
      </div>
    </div>
  )
})
