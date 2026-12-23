import React, { useCallback, useEffect, useState } from 'react'
import { api } from '../services/api'
import type { DatasetRecord, ExperimentRecord, OverviewStats, SignalTrustReport } from '../types/api'
import type { NavPage } from '../App'
import { TowerHero } from '../components/journey/TowerHero'
import { TowerToTrustJourney } from '../components/journey/TowerToTrustJourney'
import { LiveDemoSection } from '../components/journey/LiveDemoSection'

export function JourneyPage({ onNavigate }: { onNavigate: (page: NavPage, datasetId?: string) => void }) {
  const [overview, setOverview] = useState<OverviewStats | null>(null)
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([])
  const [silver, setSilver] = useState<DatasetRecord[]>([])
  const [reports, setReports] = useState<SignalTrustReport[]>([])

  const loadLiveState = useCallback(async () => {
    try {
      const [ov, ex, ds, rep] = await Promise.all([
        api.overview(),
        api.listExperiments(),
        api.listDatasets('silver'),
        api.listQualityReports(),
      ])
      setOverview(ov)
      setExperiments(ex)
      setSilver(ds)
      setReports(rep)
    } catch {
      // Keep interactive experience functional even while API initializes
    }
  }, [])

  useEffect(() => {
    loadLiveState()
  }, [loadLiveState])

  const scrollToJourney = () => {
    const el = document.getElementById('tower-to-trust')
    if (el) el.scrollIntoView({ behavior: 'smooth' })
  }

  return (
    <div className="journey-root">
      <TowerHero
        onExploreJourney={scrollToJourney}
        onOpenPlatform={() => onNavigate('results')}
      />
      <TowerToTrustJourney
        overview={overview}
        experiments={experiments}
        silverDatasets={silver}
        reports={reports}
        onNavigate={onNavigate}
      />
      <LiveDemoSection
        onNavigate={onNavigate}
        onDemoComplete={loadLiveState}
      />
    </div>
  )
}
