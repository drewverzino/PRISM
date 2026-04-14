import { useState, useCallback, useRef, createContext, useContext, memo } from 'react'

interface ToastItem {
  id: number
  type: 'info' | 'warning' | 'danger' | 'success'
  title: string
  message: string
  exiting?: boolean
}

interface ToastCtx {
  addToast: (type: ToastItem['type'], title: string, message: string) => void
}

const ToastContext = createContext<ToastCtx>({ addToast: () => {} })
export const useToast = () => useContext(ToastContext)

const BORDER_COLORS: Record<ToastItem['type'], string> = {
  info: 'var(--accent)',
  warning: 'var(--yellow)',
  danger: 'var(--red)',
  success: 'var(--green)',
}

const ICONS: Record<ToastItem['type'], string> = {
  info: '\u{1F504}',
  warning: '\u{26A0}\u{FE0F}',
  danger: '\u{1F6A8}',
  success: '\u{2705}',
}

const ToastCard = memo(function ToastCard({ toast, onDismiss }: { toast: ToastItem; onDismiss: (id: number) => void }) {
  return (
    <div
      className={toast.exiting ? 'toast-exit' : 'toast-enter'}
      style={{
        background: 'var(--bg-card)',
        border: '1px solid var(--border)',
        borderLeft: `3px solid ${BORDER_COLORS[toast.type]}`,
        borderRadius: 8,
        padding: '12px 16px',
        display: 'flex',
        alignItems: 'center',
        gap: 10,
        boxShadow: '0 8px 32px #00000060',
        maxWidth: 360,
        cursor: 'pointer',
      }}
      onClick={() => onDismiss(toast.id)}
    >
      <span style={{ fontSize: 16, flexShrink: 0 }}>{ICONS[toast.type]}</span>
      <div style={{ minWidth: 0 }}>
        <div style={{ fontSize: 12, fontWeight: 600, color: 'var(--text-primary)' }}>{toast.title}</div>
        <div style={{ fontSize: 11, color: 'var(--text-secondary)', marginTop: 1 }}>{toast.message}</div>
      </div>
    </div>
  )
})

export function ToastProvider({ children }: { children: React.ReactNode }) {
  const [toasts, setToasts] = useState<ToastItem[]>([])
  const idRef = useRef(0)

  const dismiss = useCallback((id: number) => {
    setToasts(prev => prev.map(t => t.id === id ? { ...t, exiting: true } : t))
    setTimeout(() => setToasts(prev => prev.filter(t => t.id !== id)), 300)
  }, [])

  const addToast = useCallback((type: ToastItem['type'], title: string, message: string) => {
    const id = ++idRef.current
    setToasts(prev => {
      const next = [...prev, { id, type, title, message }]
      return next.slice(-3)
    })
    setTimeout(() => dismiss(id), 8000)
  }, [dismiss])

  return (
    <ToastContext.Provider value={{ addToast }}>
      {children}
      <div style={{
        position: 'fixed', top: 16, right: 16, zIndex: 9999,
        display: 'flex', flexDirection: 'column', gap: 8,
        pointerEvents: 'none',
      }}>
        {toasts.map(t => (
          <div key={t.id} style={{ pointerEvents: 'auto' }}>
            <ToastCard toast={t} onDismiss={dismiss} />
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  )
}
