import { useEffect, useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'

interface StoryOutputProps {
  text: string
  loading: boolean
  error: string | null
}

export function StoryOutput({ text, loading, error }: StoryOutputProps) {
  const [displayed, setDisplayed] = useState('')

  useEffect(() => {
    if (!text) { setDisplayed(''); return }
    setDisplayed('')
    let i = 0
    const id = setInterval(() => {
      i++
      setDisplayed(text.slice(0, i))
      if (i >= text.length) clearInterval(id)
    }, 18)
    return () => clearInterval(id)
  }, [text])

  return (
    <AnimatePresence>
      {(loading || text || error) && (
        <motion.div
          className="story-output"
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: 10 }}
          transition={{ duration: 0.4 }}
        >
          {loading && (
            <div className="story-loading">
              <motion.span
                animate={{ opacity: [0.4, 1, 0.4] }}
                transition={{ repeat: Infinity, duration: 1.4 }}
              >
                ✨ Once upon a time, the magic is being woven…
              </motion.span>
            </div>
          )}
          {error && <div className="story-error">⚠️ {error}</div>}
          {!loading && !error && displayed && (
            <p className="story-text">{displayed}<span className="cursor">|</span></p>
          )}
        </motion.div>
      )}
    </AnimatePresence>
  )
}
