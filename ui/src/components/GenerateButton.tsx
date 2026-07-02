import { motion } from 'framer-motion'

interface GenerateButtonProps {
  loading: boolean
  onClick: () => void
}

export function GenerateButton({ loading, onClick }: GenerateButtonProps) {
  return (
    <motion.button
      className="generate-btn"
      onClick={onClick}
      disabled={loading}
      whileHover={{ scale: 1.05, boxShadow: '0 0 24px rgba(180,120,40,0.5)' }}
      whileTap={{ scale: 0.97 }}
      animate={loading ? { opacity: 0.7 } : { opacity: 1 }}
    >
      {loading ? (
        <span className="btn-inner">
          <motion.span
            animate={{ rotate: 360 }}
            transition={{ repeat: Infinity, duration: 1, ease: 'linear' }}
            style={{ display: 'inline-block' }}
          >
            📖
          </motion.span>
          {' '}Writing…
        </span>
      ) : (
        <span className="btn-inner">📖 Tell My Story</span>
      )}
    </motion.button>
  )
}
