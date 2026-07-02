import { useState, useRef, useEffect } from 'react'
import { motion } from 'framer-motion'
import './App.css'
import { PromptBox } from './components/PromptBox'
import { Controls } from './components/Controls'
import { GenerateButton } from './components/GenerateButton'
import { StoryOutput } from './components/StoryOutput'
import { Sparkles } from './components/Sparkles'
import { useGenerate } from './hooks/useGenerate'

export default function App() {
  const [prompt, setPrompt] = useState('Once upon a time')
  const [maxTokens, setMaxTokens] = useState(150)
  const [temperature, setTemperature] = useState(0.6)
  const [topK, setTopK] = useState(40)
  const [topP, setTopP] = useState(0.9)
  const [sparkle, setSparkle] = useState(false)
  const prevText = useRef('')

  const { text, loading, error, generate } = useGenerate()

  useEffect(() => {
    if (text && text !== prevText.current) {
      prevText.current = text
      setSparkle(false)
      requestAnimationFrame(() => setSparkle(true))
    }
  }, [text])

  function handleGenerate() {
    generate({ prompt, maxTokens, temperature, topK, topP })
  }

  return (
    <div className="app">
      <Sparkles active={sparkle} />

      <motion.div
        className="title-wrap"
        initial={{ opacity: 0, y: -20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.6 }}
      >
        <h1 className="title">✨ TinyStories GPT ✨</h1>
        <p className="subtitle">A 1M-parameter storyteller, trained on children's tales</p>
      </motion.div>

      <motion.div
        className="card"
        initial={{ opacity: 0, y: 24 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5, delay: 0.15 }}
      >
        <PromptBox value={prompt} onChange={setPrompt} disabled={loading} />
        <hr className="divider" />
        <Controls
          maxTokens={maxTokens}
          temperature={temperature}
          topK={topK}
          topP={topP}
          disabled={loading}
          onMaxTokens={setMaxTokens}
          onTemperature={setTemperature}
          onTopK={setTopK}
          onTopP={setTopP}
        />
        <div className="btn-wrap">
          <GenerateButton loading={loading} onClick={handleGenerate} />
        </div>
      </motion.div>

      <StoryOutput text={text} loading={loading} error={error} />
    </div>
  )
}
