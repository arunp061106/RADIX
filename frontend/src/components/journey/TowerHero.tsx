import React from 'react'
import { ArrowDown, ArrowRight } from 'lucide-react'
import { LiveRfCanvas } from './LiveRfCanvas'

export function TowerHero({
  onExploreJourney,
  onOpenPlatform,
}: {
  onExploreJourney: () => void
  onOpenPlatform: () => void
}) {
  return (
    <section className="j-hero">
      <div className="journey-inner">
        <div className="j-hero-grid">
          <div>
            <div className="j-eyebrow">RADIX · Wireless Data Infrastructure</div>
            <h1 className="j-hero-title">
              Wireless data deserves better infrastructure.
            </h1>
            <p className="j-hero-sub">
              RADIX transforms fragmented wireless measurements into validated, traceable and AI-ready datasets.
            </p>
            <div className="j-hero-actions">
              <button className="j-action-primary" onClick={onExploreJourney}>
                Explore the data journey <ArrowDown size={14} />
              </button>
              <button className="j-action-link" onClick={onOpenPlatform}>
                Open platform <ArrowRight size={14} />
              </button>
            </div>
          </div>

          {/* Real-time RF Channel & SignalTrust Gate Canvas (clean white instrument) */}
          <div className="j-hero-figure">
            <LiveRfCanvas />
            <div className="j-figure-caption">
              <span>Live RF Channel Oscilloscope · Re(h) &amp; Im(h) filtered through SignalTrust</span>
              <span style={{ display: 'inline-flex', gap: 12 }}>
                <span style={{ color: '#171717' }}>― Re(h)</span>
                <span style={{ color: '#2563eb' }}>― Im(h)</span>
                <span style={{ color: '#b91c1c' }}>■ Intercepted fault</span>
              </span>
            </div>
          </div>
        </div>
      </div>
    </section>
  )
}
