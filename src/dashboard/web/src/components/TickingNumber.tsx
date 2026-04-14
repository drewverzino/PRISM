import { memo, useRef, useEffect } from 'react'
import { usePrevious } from '../hooks/usePrevious'

interface Props {
  value: number | null | undefined
  format?: (n: number) => string
  className?: string
  style?: React.CSSProperties
}

export default memo(function TickingNumber({ value, format, className = '', style }: Props) {
  const prev = usePrevious(value)
  const ref = useRef<HTMLSpanElement>(null)

  useEffect(() => {
    if (value == null || prev == null || value === prev || !ref.current) return
    const cls = value > prev ? 'tick-up' : 'tick-down'
    ref.current.classList.remove('tick-up', 'tick-down')
    void ref.current.offsetWidth
    ref.current.classList.add(cls)
  }, [value, prev])

  const text = value == null ? '--' : format ? format(value) : String(value)

  return (
    <span ref={ref} className={`mono ${className}`} style={style}>
      {text}
    </span>
  )
})
