interface SliderProps {
  label: string
  value: number
  min: number
  max: number
  step: number
  disabled: boolean
  onChange: (v: number) => void
}

function Slider({ label, value, min, max, step, disabled, onChange }: SliderProps) {
  return (
    <div className="slider-group">
      <div className="slider-header">
        <span className="slider-label">{label}</span>
        <span className="slider-value">{value}</span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(Number(e.target.value))}
        className="slider"
      />
    </div>
  )
}

interface ControlsProps {
  maxTokens: number
  temperature: number
  topK: number
  topP: number
  disabled: boolean
  onMaxTokens: (v: number) => void
  onTemperature: (v: number) => void
  onTopK: (v: number) => void
  onTopP: (v: number) => void
}

export function Controls({
  maxTokens, temperature, topK, topP, disabled,
  onMaxTokens, onTemperature, onTopK, onTopP,
}: ControlsProps) {
  return (
    <div className="controls">
      <Slider label="Max tokens" value={maxTokens} min={10} max={500} step={10}
        disabled={disabled} onChange={onMaxTokens} />
      <Slider label="Temperature" value={temperature} min={0.1} max={2.0} step={0.1}
        disabled={disabled} onChange={onTemperature} />
      <Slider label="Top-K" value={topK} min={1} max={200} step={1}
        disabled={disabled} onChange={onTopK} />
      <Slider label="Top-P" value={topP} min={0.1} max={1.0} step={0.05}
        disabled={disabled} onChange={onTopP} />
    </div>
  )
}
