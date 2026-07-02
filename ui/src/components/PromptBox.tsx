interface PromptBoxProps {
  value: string
  onChange: (v: string) => void
  disabled: boolean
}

export function PromptBox({ value, onChange, disabled }: PromptBoxProps) {
  return (
    <div className="field-group">
      <label className="field-label">Your story begins…</label>
      <textarea
        className="prompt-textarea"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        disabled={disabled}
        placeholder="Once upon a time"
        rows={3}
        maxLength={500}
      />
    </div>
  )
}
