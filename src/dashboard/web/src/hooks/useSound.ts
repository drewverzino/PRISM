import { useCallback, useRef } from 'react'

const AUDIO_CTX_KEY = '__prism_audio_ctx__'

function getAudioContext(): AudioContext | null {
  try {
    if (!(window as Record<string, unknown>)[AUDIO_CTX_KEY]) {
      (window as Record<string, unknown>)[AUDIO_CTX_KEY] = new AudioContext()
    }
    return (window as Record<string, unknown>)[AUDIO_CTX_KEY] as AudioContext
  } catch {
    return null
  }
}

function playTone(frequency: number, duration: number, type: OscillatorType = 'sine') {
  const ctx = getAudioContext()
  if (!ctx) return
  const osc = ctx.createOscillator()
  const gain = ctx.createGain()
  osc.type = type
  osc.frequency.value = frequency
  gain.gain.setValueAtTime(0.08, ctx.currentTime)
  gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + duration)
  osc.connect(gain)
  gain.connect(ctx.destination)
  osc.start()
  osc.stop(ctx.currentTime + duration)
}

export function useSound() {
  const lastPlayRef = useRef(0)

  const playAlert = useCallback((type: 'regime_change' | 'kill_switch' | 'info') => {
    const now = Date.now()
    if (now - lastPlayRef.current < 2000) return
    lastPlayRef.current = now

    switch (type) {
      case 'regime_change':
        playTone(880, 0.15, 'sine')
        setTimeout(() => playTone(1100, 0.15, 'sine'), 180)
        break
      case 'kill_switch':
        playTone(440, 0.3, 'square')
        setTimeout(() => playTone(330, 0.3, 'square'), 350)
        break
      case 'info':
        playTone(660, 0.1, 'sine')
        break
    }
  }, [])

  return { playAlert }
}
