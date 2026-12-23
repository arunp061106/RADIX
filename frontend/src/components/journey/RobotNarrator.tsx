import React from 'react'
import { ArrowRight } from 'lucide-react'

export type RobotMood = 'curious' | 'alert' | 'working' | 'inspecting' | 'happy'

/**
 * Natural Nano Banana Robot Guide + Comic Speech Cloud.
 * - While reading: subtle natural explaining gesture & gentle breathing bob.
 * - On Continue: leans forward, rolls on its wheels with trailing speed lines,
 *   and arrives in the next stage's speech bubble.
 */
export function RobotNarrator({
  mood,
  rolling,
  stepLabel,
  headline,
  story,
  promptHint,
  onNextStep,
  hasNext,
}: {
  mood: RobotMood
  rolling: boolean
  stepLabel: string
  headline: string
  story: string
  promptHint?: string
  onNextStep?: () => void
  hasNext?: boolean
}) {
  const accent =
    mood === 'alert'
      ? '#b91c1c'
      : mood === 'happy'
        ? '#15803d'
        : '#2563eb'

  return (
    <div className="j-narrator-wrap" aria-live="polite">
      {/* Natural Wheeled Robot Character + Trailing Speed Lines */}
      <div className={`j-robot-stage ${rolling ? 'is-rolling' : 'is-explaining'}`} aria-hidden="true">
        {/* Horizontal speed/motion lines ("sleeping lines") behind robot when rolling */}
        <div className="j-speed-lines">
          <span className="j-speed-line l1" />
          <span className="j-speed-line l2" />
          <span className="j-speed-line l3" />
        </div>

        <div className="j-robot-body-wrap">
          <img
            src="/radix-robot.png"
            alt="RADIX assistant robot"
            className="j-robot-img"
            width={106}
            height={106}
          />
          {/* Subtle animated hand-wave / wheel-spin indicator overlays */}
          <span className="j-hand-pulse" style={{ borderColor: accent }} />
          <span className="j-wheel-glow" />
        </div>
        <div className="j-robot-name">RADIX GUIDE</div>
      </div>

      {/* Comic Speech Cloud */}
      <div className={`j-speech-cloud ${rolling ? 'is-updating' : ''}`}>
        <div className="j-speech-top">
          <span className="j-speech-step" style={{ color: accent }}>{stepLabel}</span>
          {promptHint && <span className="j-speech-hint">{promptHint}</span>}
        </div>
        <div className="j-speech-headline">{headline}</div>
        <p className="j-speech-body">{story}</p>
        {hasNext && onNextStep && (
          <div style={{ marginTop: 12 }}>
            <button className="j-ctrl-btn primary" onClick={onNextStep} disabled={rolling}>
              {rolling ? 'Rolling to next step…' : 'Continue story'} <ArrowRight size={13} />
            </button>
          </div>
        )}
      </div>
    </div>
  )
}
