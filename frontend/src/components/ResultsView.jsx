import { useState } from 'react'
import { motion } from 'framer-motion'
import './ResultsView.css'

const TONE_ICONS = {
  descriptive: '📝', poetic: '🌙', action: '⚡', minimalist: '◻', hook: '👀'
}

function ScoreBar({ value, color = '#c8ff00' }) {
  return (
    <div className="score-track">
      <motion.div
        className="score-fill"
        style={{ background: color }}
        initial={{ width: 0 }}
        animate={{ width: `${Math.round(value * 100)}%` }}
        transition={{ duration: 0.6, ease: 'easeOut' }}
      />
    </div>
  )
}

function ColourPalette({ palette }) {
  return (
    <div className="palette-strip">
      {palette.map((swatch, i) => (
        <div
          key={i}
          className="swatch"
          style={{ background: swatch.hex, flex: swatch.pct }}
          title={`${swatch.hex} — ${Math.round(swatch.pct * 100)}%`}
        />
      ))}
    </div>
  )
}

function MotionGraph({ magnitudes }) {
  if (!magnitudes || magnitudes.length === 0) return null
  const max = Math.max(...magnitudes, 1)
  const pts = magnitudes.map((v, i) => {
    const x = (i / (magnitudes.length - 1)) * 260
    const y = 40 - (v / max) * 36
    return `${x},${y}`
  }).join(' ')

  return (
    <svg className="motion-graph" viewBox="0 0 260 44" preserveAspectRatio="none">
      <polyline points={pts} fill="none" stroke="#c8ff00" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
      <polyline points={`0,40 ${pts} 260,40`} fill="rgba(200,255,0,0.08)" stroke="none" />
    </svg>
  )
}

export default function ResultsView({ result, onReset }) {
  const [selectedIdx, setSelectedIdx] = useState(0)
  const [copied, setCopied] = useState(false)

  const { meta, analysis, captions, hashtags, thumbnail } = result
  const best = captions[selectedIdx]

  const handleCopy = () => {
    const text = `${best.caption}\n\n${hashtags.join('  ')}`
    navigator.clipboard.writeText(text).then(() => {
      setCopied(true)
      setTimeout(() => setCopied(false), 2000)
    })
  }

  return (
    <div className="results-view">
      {/* top row */}
      <div className="results-top">
        {thumbnail && (
          <motion.img
            src={`data:image/jpeg;base64,${thumbnail}`}
            className="result-thumb"
            alt="video frame"
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.4 }}
          />
        )}
        <div className="result-meta">
          <div className="meta-grid">
            {[
              { k: 'scene',   v: analysis.scene },
              { k: 'mood',    v: analysis.mood },
              { k: 'pacing',  v: analysis.pacing },
              { k: 'camera',  v: analysis.camera_motion },
              { k: 'fps',     v: meta.fps },
              { k: 'duration', v: `${meta.duration_s}s` },
            ].map(({ k, v }) => (
              <div key={k} className="meta-item">
                <span className="meta-key">{k}</span>
                <span className="meta-val">{v}</span>
              </div>
            ))}
          </div>
          <ColourPalette palette={analysis.palette} />
        </div>
      </div>

      {/* best caption card */}
      <motion.div
        className="best-caption-card"
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.15 }}
      >
        <div className="best-label">
          <span className="best-badge">best match</span>
          <span className="best-tone">{TONE_ICONS[best?.tone]} {best?.tone}</span>
        </div>
        <div className="best-text">{best?.caption}</div>
        <div className="hashtag-row">
          {hashtags.map((h, i) => (
            <span key={i} className="hashtag">{h}</span>
          ))}
        </div>
        <button className="copy-btn" onClick={handleCopy}>
          {copied ? '✓ copied!' : 'copy caption + hashtags'}
        </button>
      </motion.div>

      {/* all candidates */}
      <div className="section-head">all candidates</div>
      <div className="candidates-list">
        {captions.map((c, i) => (
          <motion.div
            key={i}
            className={`candidate-row ${i === selectedIdx ? 'selected' : ''}`}
            onClick={() => setSelectedIdx(i)}
            initial={{ opacity: 0, x: -10 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ delay: 0.1 + i * 0.05 }}
          >
            <div className="cand-top">
              <span className="cand-tone">{TONE_ICONS[c.tone]} {c.tone}</span>
              <span className="cand-score">{Math.round(c.score * 100)}%</span>
            </div>
            <div className="cand-caption">{c.caption}</div>
            <div className="cand-scores">
              <div className="sub-score">
                <span>keyword</span>
                <ScoreBar value={c.kw_score} color="#c8ff00" />
              </div>
              <div className="sub-score">
                <span>length</span>
                <ScoreBar value={c.len_score} color="#a78bfa" />
              </div>
              <div className="sub-score">
                <span>engagement</span>
                <ScoreBar value={c.eng_score} color="#ff6b9d" />
              </div>
            </div>
          </motion.div>
        ))}
      </div>

      {/* analysis panels */}
      <div className="section-head">pipeline analysis</div>
      <div className="analysis-grid">
        {/* Objects */}
        <div className="analysis-card">
          <div className="analysis-card-title">detected objects (yolov8)</div>
          <div className="object-list">
            {analysis.object_details.slice(0, 8).map((obj, i) => (
              <div key={i} className="obj-row">
                <span className="obj-name">{obj.name}</span>
                <span className="obj-freq">×{obj.freq}</span>
                <ScoreBar value={obj.score / (analysis.object_details[0]?.score || 1)} color="#c8ff00" />
                <span className="obj-conf">{Math.round(obj.mean_conf * 100)}%</span>
              </div>
            ))}
          </div>
        </div>

        {/* Scene */}
        <div className="analysis-card">
          <div className="analysis-card-title">scene classification (mobilenetv2)</div>
          <div className="scene-list">
            {analysis.scene_rank.map((s, i) => (
              <div key={i} className="scene-row">
                <span className={`scene-name ${i === 0 ? 'scene-top' : ''}`}>{s.label}</span>
                <ScoreBar value={s.prob} color={i === 0 ? '#c8ff00' : '#444'} />
                <span className="scene-prob">{(s.prob * 100).toFixed(1)}%</span>
              </div>
            ))}
          </div>
        </div>

        {/* Motion */}
        <div className="analysis-card analysis-card-wide">
          <div className="analysis-card-title">optical flow — motion signal</div>
          <MotionGraph magnitudes={analysis.motion_signal} />
          <div className="motion-meta">
            <div className="motion-stat">
              <span className="motion-label">avg magnitude</span>
              <span className="motion-val">{analysis.avg_magnitude}</span>
            </div>
            <div className="motion-stat">
              <span className="motion-label">pacing</span>
              <span className="motion-val accent">{analysis.pacing}</span>
            </div>
            <div className="motion-stat">
              <span className="motion-label">camera</span>
              <span className="motion-val">{analysis.camera_motion}</span>
            </div>
          </div>
        </div>
      </div>

      <button className="ghost-btn reset-btn" onClick={onReset}>
        ← new video
      </button>
    </div>
  )
}
