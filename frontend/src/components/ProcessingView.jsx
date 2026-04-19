import { motion } from 'framer-motion'
import './ProcessingView.css'

export default function ProcessingView({ stages, currentStage }) {
  return (
    <div className="processing-view">
      <div className="proc-animation">
        <div className="proc-rings">
          <motion.div
            className="ring ring-1"
            animate={{ rotate: 360 }}
            transition={{ duration: 3, repeat: Infinity, ease: 'linear' }}
          />
          <motion.div
            className="ring ring-2"
            animate={{ rotate: -360 }}
            transition={{ duration: 2, repeat: Infinity, ease: 'linear' }}
          />
          <div className="ring-center">
            <span className="ring-pct">{Math.round((currentStage / (stages.length - 1)) * 100)}%</span>
          </div>
        </div>
      </div>

      <div className="proc-current">
        <motion.div
          key={currentStage}
          className="proc-stage-name"
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -8 }}
          transition={{ duration: 0.3 }}
        >
          {stages[currentStage]}
        </motion.div>
      </div>

      <div className="proc-stages">
        {stages.map((s, i) => (
          <motion.div
            key={s}
            className={`proc-step ${i < currentStage ? 'done' : i === currentStage ? 'active' : 'pending'}`}
            initial={{ opacity: 0, x: -10 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ delay: i * 0.05 }}
          >
            <div className="step-dot">
              {i < currentStage ? (
                <svg width="10" height="10" viewBox="0 0 10 10" fill="none">
                  <path d="M2 5l2 2 4-4" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"/>
                </svg>
              ) : i === currentStage ? (
                <motion.div
                  className="step-pulse"
                  animate={{ scale: [1, 1.4, 1] }}
                  transition={{ duration: 1, repeat: Infinity }}
                />
              ) : null}
            </div>
            <span className="step-label">{s}</span>
          </motion.div>
        ))}
      </div>
    </div>
  )
}
