import { useState } from 'react'
import './ConfigPanel.css'

const TONES = [
  { id: 'descriptive',  label: 'descriptive',  emoji: '📝', desc: 'objective, scene-setting' },
  { id: 'poetic',       label: 'poetic',        emoji: '🌙', desc: 'soft, lyrical, dreamy' },
  { id: 'action',       label: 'action',        emoji: '⚡', desc: 'motion, energy, movement' },
  { id: 'minimalist',   label: 'minimalist',    emoji: '◻',  desc: 'short, punchy, clean' },
  { id: 'hook',         label: 'hook',          emoji: '👀', desc: 'pov, watch this, stop scroll' },
  { id: 'storytelling', label: 'storytelling',  emoji: '📖', desc: 'narrative arc, chapters' },
  { id: 'nostalgic',    label: 'nostalgic',     emoji: '🎞️', desc: 'memory, feelings, time' },
  { id: 'hype',         label: 'hype',          emoji: '🔥', desc: 'loud, caps, maximum energy' },
  { id: 'chill',        label: 'chill',         emoji: '☁️', desc: 'lo-fi, calm, no thoughts' },
  { id: 'chaos',        label: 'chaos',         emoji: '🃏', desc: 'unhinged, villain era, feral' },
]

const PLATFORMS = [
  { id: 'instagram', label: 'Instagram Reels' },
  { id: 'tiktok',    label: 'TikTok' },
  { id: 'youtube',   label: 'YouTube Shorts' },
]

const ADVANCED_PARAMS = [
  { key: 'num_frames',      label: 'Frames sampled',   min: 4,  max: 30, default: 12, step: 2,  hint: 'More frames = better analysis, slower' },
  { key: 'num_hashtags',    label: 'Hashtag count',    min: 4,  max: 20, default: 10, step: 1,  hint: 'How many hashtags to generate' },
  { key: 'top_k_objects',   label: 'Max objects',      min: 3,  max: 15, default: 8,  step: 1,  hint: 'Top-K objects kept from Qwen output' },
  { key: 'motion_frames',   label: 'Motion frames',    min: 10, max: 60, default: 30, step: 5,  hint: 'Frames used for optical flow' },
  { key: 'num_colours',     label: 'Colour clusters',  min: 3,  max: 8,  default: 5,  step: 1,  hint: 'K-Means clusters for palette' },
  { key: 'qwen_max_frames', label: 'Qwen frame limit', min: 2,  max: 10, default: 6,  step: 1,  hint: 'Frames sent to vision model (speed vs quality)' },
]

const DEFAULT_ADVANCED = Object.fromEntries(ADVANCED_PARAMS.map(p => [p.key, p.default]))

export default function ConfigPanel({ config, onChange }) {
  const [showAdvanced, setShowAdvanced] = useState(false)

  const toggleTone = (id) => {
    const next = config.tones.includes(id)
      ? config.tones.filter(t => t !== id)
      : [...config.tones, id]
    if (next.length === 0) return
    onChange({ ...config, tones: next })
  }

  const selectAll = () => onChange({ ...config, tones: TONES.map(t => t.id) })
  const clearAll  = () => onChange({ ...config, tones: [TONES[0].id] })

  const updateAdvanced = (key, val) => {
    onChange({ ...config, advanced: { ...(config.advanced || DEFAULT_ADVANCED), [key]: Number(val) } })
  }

  const advanced = config.advanced || DEFAULT_ADVANCED

  return (
    <div className="config-panel">
      {/* Tone selector */}
      <div className="config-section">
        <div className="config-section-head">
          <span className="config-label">caption tones</span>
          <div className="tone-controls">
            <button className="micro-btn" onClick={selectAll}>all</button>
            <button className="micro-btn" onClick={clearAll}>none</button>
            <span className="tone-count">{config.tones.length} selected</span>
          </div>
        </div>
        <div className="tone-grid">
          {TONES.map(t => (
            <button
              key={t.id}
              className={`tone-btn ${config.tones.includes(t.id) ? 'active' : ''}`}
              onClick={() => toggleTone(t.id)}
              title={t.desc}
            >
              <span className="tone-emoji">{t.emoji}</span>
              <span className="tone-label">{t.label}</span>
              {config.tones.includes(t.id) && <span className="tone-check">✓</span>}
            </button>
          ))}
        </div>
      </div>

      {/* Platform */}
      <div className="config-section">
        <div className="config-label">platform</div>
        <div className="platform-grid">
          {PLATFORMS.map(p => (
            <button
              key={p.id}
              className={`platform-btn ${config.platform === p.id ? 'active' : ''}`}
              onClick={() => onChange({ ...config, platform: p.id })}
            >
              {p.label}
            </button>
          ))}
        </div>
      </div>

      {/* Advanced params toggle */}
      <button
        className="advanced-toggle"
        onClick={() => setShowAdvanced(v => !v)}
      >
        <span>advanced parameters</span>
        <span className={`toggle-arrow ${showAdvanced ? 'open' : ''}`}>›</span>
      </button>

      {showAdvanced && (
        <div className="advanced-grid">
          {ADVANCED_PARAMS.map(p => (
            <div key={p.key} className="adv-field">
              <div className="adv-head">
                <span className="adv-label">{p.label}</span>
                <span className="adv-val">{advanced[p.key]}</span>
              </div>
              <input
                type="range"
                min={p.min}
                max={p.max}
                step={p.step}
                value={advanced[p.key]}
                onChange={e => updateAdvanced(p.key, e.target.value)}
                className="adv-slider"
              />
              <span className="adv-hint">{p.hint}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}