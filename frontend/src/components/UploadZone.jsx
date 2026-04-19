import { useRef, useState, useCallback } from 'react'
import { motion } from 'framer-motion'
import './UploadZone.css'

export default function UploadZone({ onFile, file, previewUrl }) {
  const inputRef = useRef(null)
  const [dragging, setDragging] = useState(false)

  const handleDrop = useCallback((e) => {
    e.preventDefault()
    setDragging(false)
    const f = e.dataTransfer.files[0]
    if (f && f.type.startsWith('video/')) onFile(f)
  }, [onFile])

  const handleChange = useCallback((e) => {
    const f = e.target.files[0]
    if (f) onFile(f)
  }, [onFile])

  const fmtSize = (bytes) => {
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
  }

  if (file && previewUrl) {
    return (
      <motion.div
        className="upload-loaded"
        initial={{ opacity: 0, scale: 0.97 }}
        animate={{ opacity: 1, scale: 1 }}
        transition={{ duration: 0.3 }}
      >
        <video
          className="video-thumb"
          src={previewUrl}
          muted
          playsInline
          onMouseEnter={e => e.target.play()}
          onMouseLeave={e => { e.target.pause(); e.target.currentTime = 0 }}
        />
        <div className="file-meta">
          <div className="file-name">{file.name}</div>
          <div className="file-size">{fmtSize(file.size)}</div>
          <button
            className="change-btn"
            onClick={() => inputRef.current?.click()}
          >
            change file
          </button>
          <input
            ref={inputRef}
            type="file"
            accept="video/*"
            style={{ display: 'none' }}
            onChange={handleChange}
          />
        </div>
        <div className="video-badge">hover to preview</div>
      </motion.div>
    )
  }

  return (
    <motion.div
      className={`upload-zone ${dragging ? 'dragging' : ''}`}
      onClick={() => inputRef.current?.click()}
      onDragOver={e => { e.preventDefault(); setDragging(true) }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
      whileHover={{ borderColor: 'rgba(200,255,0,0.4)' }}
      transition={{ duration: 0.2 }}
    >
      <input
        ref={inputRef}
        type="file"
        accept="video/*"
        style={{ display: 'none' }}
        onChange={handleChange}
      />
      <div className="upload-icon-wrap">
        <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
          <path d="M15 10l4.553-2.069A1 1 0 0121 8.845v6.31a1 1 0 01-1.447.894L15 14M3 8a2 2 0 012-2h10a2 2 0 012 2v8a2 2 0 01-2 2H5a2 2 0 01-2-2V8z" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </div>
      <div className="upload-text">
        <span className="upload-main">
          {dragging ? 'drop it like it\'s hot 🔥' : 'drop your video here'}
        </span>
        <span className="upload-sub">mp4, mov, webm — under 100mb</span>
      </div>
      <div className="upload-hint">or click to browse</div>
    </motion.div>
  )
}
