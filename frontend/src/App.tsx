import React, { useEffect, useState } from 'react'
import { Compass, Download, LayoutDashboard, PlusCircle, ShieldCheck, Table2, type LucideIcon } from 'lucide-react'
import { api } from './services/api'
import type { HealthInfo } from './types/api'
import { JourneyPage } from './pages/JourneyPage'
import { ResultsHomePage } from './pages/ResultsHomePage'
import { GenerateUploadPage } from './pages/GenerateUploadPage'
import { QualityCheckPage } from './pages/QualityCheckPage'
import { ExploreDataPage } from './pages/ExploreDataPage'
import { ExportSimplePage } from './pages/ExportSimplePage'

export type NavPage = 'journey' | 'results' | 'add' | 'quality' | 'explore' | 'export'

const NAV_ITEMS: Array<{ key: NavPage; label: string; icon: LucideIcon }> = [
  { key: 'journey', label: 'Data Journey', icon: Compass },
  { key: 'results', label: 'Platform', icon: LayoutDashboard },
  { key: 'add', label: 'Generate & Upload', icon: PlusCircle },
  { key: 'quality', label: 'Quality Check', icon: ShieldCheck },
  { key: 'explore', label: 'Explore Data', icon: Table2 },
  { key: 'export', label: 'Export', icon: Download },
]

export function App() {
  const [page, setPage] = useState<NavPage>('journey')
  const [focusedDatasetId, setFocusedDatasetId] = useState<string>('')
  const [health, setHealth] = useState<HealthInfo | null>(null)

  useEffect(() => {
    api
      .health()
      .then((h) => setHealth(h))
      .catch(() => {})
  }, [])

  const openPage = (next: NavPage, datasetId?: string) => {
    if (datasetId) setFocusedDatasetId(datasetId)
    setPage(next)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  return (
    <div>
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand-row" style={{ cursor: 'pointer' }} onClick={() => openPage('journey')}>
            <span className="brand-name">RADIX</span>
            <span className="brand-tag">Wireless Data Engineering</span>
          </div>

          <nav className="topnav" aria-label="Main navigation">
            {NAV_ITEMS.map(({ key, label, icon: Icon }) => (
              <button
                key={key}
                className={`nav-tab ${page === key ? 'active' : ''}`}
                onClick={() => openPage(key)}
                aria-current={page === key ? 'page' : undefined}
              >
                <Icon size={14} />
                {label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      {page === 'journey' ? (
        <main>
          <JourneyPage onNavigate={openPage} />
        </main>
      ) : (
        <main className="container">
          {page === 'results' && <ResultsHomePage health={health} onNavigate={openPage} />}
          {page === 'add' && <GenerateUploadPage onNavigate={openPage} />}
          {page === 'quality' && <QualityCheckPage initialDatasetId={focusedDatasetId} onNavigate={openPage} />}
          {page === 'explore' && <ExploreDataPage initialDatasetId={focusedDatasetId} />}
          {page === 'export' && <ExportSimplePage initialDatasetId={focusedDatasetId} />}
        </main>
      )}
    </div>
  )
}

export default App
