import { useState, useCallback, useRef } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import UploadZone from './components/UploadZone.jsx'
import ConfigPanel from './components/ConfigPanel.jsx'
import ProcessingView from './components/ProcessingView.jsx'
import ResultsView from './components/ResultsView.jsx'
import './App.css'

const STAGES = [
  'extracting frames',
  'running qwen2.5-vl vision analysis',
  'analysing colour palette',
  'optical flow + motion',
  'merging analysis signals',
  'generating captions (10 tones)',
  'vectorised ranking + scoring',
]

export default function App() {
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [config, setConfig] = useState({
    tones: ['descriptive', 'poetic', 'action', 'minimalist', 'hook'],
    platform: 'instagram',
  })
  const [phase, setPhase] = useState('idle') // idle | processing | results | error
  const [stageIdx, setStageIdx] = useState(0)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const stageTimerRef = useRef(null)

  const handleFile = useCallback((f) => {
    setFile(f)
    setPreviewUrl(URL.createObjectURL(f))
    setPhase('idle')
    setResult(null)
    setError(null)
  }, [])

  const startStageAnimation = useCallback(() => {
    setStageIdx(0)
    let i = 0
    stageTimerRef.current = setInterval(() => {
      i++
      if (i < STAGES.length) setStageIdx(i)
      else clearInterval(stageTimerRef.current)
    }, 1400)
  }, [])

  const handleGenerate = useCallback(async () => {
    if (!file) return
    setPhase('processing')
    setError(null)
    startStageAnimation()

    const fd = new FormData()
    fd.append('video', file)

    // Build query string with tones, platform, and all advanced params
    const adv = config.advanced || {}
    const params = new URLSearchParams({
      tones:           config.tones.join(','),
      platform:        config.platform,
      num_frames:      adv.num_frames      ?? 12,
      num_hashtags:    adv.num_hashtags    ?? 10,
      top_k_objects:   adv.top_k_objects   ?? 8,
      motion_frames:   adv.motion_frames   ?? 30,
      num_colours:     adv.num_colours     ?? 5,
      qwen_max_frames: adv.qwen_max_frames ?? 6,
    })

    try {
      const res = await fetch(`/api/generate?${params}`, { method: 'POST', body: fd })
      const data = await res.json()
      clearInterval(stageTimerRef.current)
      if (!res.ok || !data.success) {
        setError(data.detail || 'Pipeline failed. Check the backend logs.')
        setPhase('error')
        return
      }
      setResult(data)
      setPhase('results')
    } catch (e) {
      clearInterval(stageTimerRef.current)
      setError('Could not reach the backend. Is it running on port 8000?')
      setPhase('error')
    }
  }, [file, config, startStageAnimation])

  const handleReset = useCallback(() => {
    setFile(null)
    setPreviewUrl(null)
    setResult(null)
    setError(null)
    setPhase('idle')
    setStageIdx(0)
  }, [])

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="logo">
          <span className="logo-main">captionit</span>
          <span className="logo-tag">ipcv pipeline</span>
        </div>
        <div className="header-pills">
          <span className="pill pill-green">qwen2.5-vl</span>
          <span className="pill pill-purple">optical flow</span>
          <span className="pill pill-pink">10 tones</span>
        </div>
      </header>

      <main className="app-main">
        <AnimatePresence mode="wait">
          {phase === 'idle' && (
            <motion.div
              key="idle"
              className="idle-layout"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              transition={{ duration: 0.35 }}
            >
              <div className="hero">
                <h1 className="hero-title">
                  drop a reel.<br />
                  <span className="accent-text">get a caption that slays.</span>
                </h1>
                <p className="hero-sub">
                  8-stage IPCV pipeline → gen z captions, no cap
                </p>
              </div>

              <UploadZone
                onFile={handleFile}
                file={file}
                previewUrl={previewUrl}
              />

              {file && (
                <motion.div
                  initial={{ opacity: 0, y: 12 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: 0.1 }}
                >
                  <ConfigPanel config={config} onChange={setConfig} />
                  <button className="generate-btn" onClick={handleGenerate}>
                    <span>run pipeline</span>
                    <span className="btn-arrow">→</span>
                  </button>
                </motion.div>
              )}
            </motion.div>
          )}

          {phase === 'processing' && (
            <motion.div
              key="processing"
              initial={{ opacity: 0, scale: 0.97 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.3 }}
            >
              <ProcessingView stages={STAGES} currentStage={stageIdx} />
            </motion.div>
          )}

          {phase === 'results' && result && (
            <motion.div
              key="results"
              initial={{ opacity: 0, y: 16 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.4 }}
            >
              <ResultsView result={result} onReset={handleReset} />
            </motion.div>
          )}

          {phase === 'error' && (
            <motion.div
              key="error"
              className="error-view"
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.3 }}
            >
              <div className="error-icon">✕</div>
              <h2>pipeline failed</h2>
              <p className="error-msg">{error}</p>
              <button className="ghost-btn" onClick={handleReset}>try again</button>
            </motion.div>
          )}
        </AnimatePresence>
      </main>

      <footer className="app-footer">
        <span>ipcv coursework — caption generator</span>
        <span className="footer-sep">·</span>
        <span>fastapi + react + yolov8 + mobilenetv2</span>
      </footer>
    </div>
  )
}