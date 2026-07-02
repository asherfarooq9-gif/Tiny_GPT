import { useState } from 'react'

interface GenerateParams {
  prompt: string
  maxTokens: number
  temperature: number
  topK: number
  topP: number
}

interface GenerateState {
  text: string
  loading: boolean
  error: string | null
}

export function useGenerate() {
  const [state, setState] = useState<GenerateState>({
    text: '',
    loading: false,
    error: null,
  })

  async function generate(params: GenerateParams): Promise<void> {
    setState({ text: '', loading: true, error: null })
    try {
      const res = await fetch('/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: params.prompt,
          max_tokens: params.maxTokens,
          temperature: params.temperature,
          top_k: params.topK,
          top_p: params.topP,
        }),
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }))
        throw new Error(err.detail ?? 'Server error')
      }
      const data = await res.json()
      setState({ text: data.text as string, loading: false, error: null })
    } catch (err: unknown) {
      setState({
        text: '',
        loading: false,
        error: err instanceof Error ? err.message : 'Unknown error',
      })
    }
  }

  return { ...state, generate }
}
