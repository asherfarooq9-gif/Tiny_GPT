import { useEffect, useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'

interface Particle {
  id: number
  x: number
  y: number
  size: number
  color: string
}

const COLORS = ['#f59e0b', '#10b981', '#6366f1', '#ec4899', '#f97316']

interface SparklesProps {
  active: boolean
}

export function Sparkles({ active }: SparklesProps) {
  const [particles, setParticles] = useState<Particle[]>([])

  useEffect(() => {
    if (!active) return
    const burst: Particle[] = Array.from({ length: 18 }, (_, i) => ({
      id: Date.now() + i,
      x: 30 + Math.random() * 40,
      y: 30 + Math.random() * 40,
      size: 6 + Math.random() * 10,
      color: COLORS[Math.floor(Math.random() * COLORS.length)],
    }))
    setParticles(burst)
    const t = setTimeout(() => setParticles([]), 1200)
    return () => clearTimeout(t)
  }, [active])

  return (
    <div style={{ position: 'fixed', inset: 0, pointerEvents: 'none', zIndex: 50 }}>
      <AnimatePresence>
        {particles.map((p) => (
          <motion.div
            key={p.id}
            initial={{ opacity: 1, x: `${p.x}vw`, y: `${p.y}vh`, scale: 1 }}
            animate={{
              opacity: 0,
              x: `${p.x + (Math.random() - 0.5) * 20}vw`,
              y: `${p.y - 15 - Math.random() * 20}vh`,
              scale: 0,
            }}
            exit={{ opacity: 0 }}
            transition={{ duration: 1, ease: 'easeOut' }}
            style={{
              position: 'fixed',
              width: p.size,
              height: p.size,
              borderRadius: '50%',
              background: p.color,
            }}
          />
        ))}
      </AnimatePresence>
    </div>
  )
}
