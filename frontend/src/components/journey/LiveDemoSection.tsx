import React, { useState } from 'react'
import { ArrowRight, Play } from 'lucide-react'
import { api } from '../../services/api'
import type { NavPage } from '../../App'
import type { DatasetRecord, IngestionRun, SignalTrustReport } from '../../types/api'
import { formatNumber } from '../UiPrimitives'

const DEMO_STEPS = [
  'Ingesting',
  'Inspecting schema',
  'Validating values',
  'Detecting duplicates',
  'Isolating failed records',
  'Writing validated output',
]

export function LiveDemoSection({
  onNavigate,
  onDemoComplete,
}: {
  onNavigate: (page: NavPage, datasetId?: string) => void
  onDemoComplete?: () => void
}) {
  const [stepIdx, setStepIdx] = useState(-1)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<{
    experiment_id: string
    ingestion: IngestionRun
    silver_dataset: DatasetRecord
    rejected_dataset: DatasetRecord | null
    quality_report: SignalTrustReport
  } | null>(null)

  const runLiveDemo = async () => {
    setRunning(true)
    setError(null)
    setResult(null)
    setStepIdx(0)

    const timers: number[] = []
    for (let i = 1; i < DEMO_STEPS.length - 1; i++) {
      timers.push(window.setTimeout(() => setStepIdx(i), i * 260))
    }

    try {
      const res = await api.runJourneyDemo()
      timers.forEach((t) => window.clearTimeout(t))
      setStepIdx(DEMO_STEPS.length)
      setResult(res)
      onDemoComplete?.()
    } catch (e) {
      timers.forEach((t) => window.clearTimeout(t))
      setStepIdx(-1)
      setError((e as Error).message)
    } finally {
      setRunning(false)
    }
  }

  const failedCategories = result
    ? Array.from(new Set(result.quality_report.issues.filter((i) => i.severity !== 'info').map((i) => i.category)))
    : []

  return (
    <section className="j-section j-section-alt" style={{ borderBottom: 'none' }}>
      <div className="journey-inner">
        <div className="j-section-head">
          <div>
            <h2 className="j-section-title">From raw wireless observations to trusted datasets.</h2>
            <p className="j-section-sub">
              Trigger a controlled backend run with known injected errors (NaN/Inf, missing SNR, spikes, duplicates, and metadata mismatches) to see RADIX isolate failures in real time.
            </p>
          </div>
          <span className="j-sim-note">Simulated demonstration fixture · real backend run</span>
        </div>

        <div className="j-demo-panel">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 14, flexWrap: 'wrap' }}>
            <div style={{ fontSize: 13.5, color: '#404040' }}>
              Generates 1,010 simulated RF observations, validates them through SignalTrust, and writes Parquet output.
            </div>
            <button className="j-ctrl-btn primary" onClick={runLiveDemo} disabled={running}>
              <Play size={13} /> {running ? 'Running pipeline…' : result ? 'Run demonstration again' : 'Run demonstration'}
            </button>
          </div>

          <div className="j-demo-steps" aria-live="polite">
            {DEMO_STEPS.map((label, idx) => {
              const cls = stepIdx > idx ? 'done' : stepIdx === idx ? 'active' : ''
              return (
                <div key={label} className={`j-demo-step ${cls}`}>
                  <div style={{ fontFamily: 'var(--mono)', fontSize: 10, color: '#737373' }}>0{idx + 1}</div>
                  <div style={{ marginTop: 3, fontWeight: 600 }}>{label}</div>
                </div>
              )
            })}
          </div>

          {error && (
            <div style={{ padding: '10px 12px', border: '1px solid #fecaca', background: '#fef2f2', color: '#b91c1c', fontSize: 13 }}>
              {error}
            </div>
          )}

          {result && (
            <>
              <div className="j-demo-metrics">
                <div className="j-demo-metric">
                  <div className="j-kv-k">Input Records</div>
                  <div className="j-kv-v" style={{ fontSize: 18 }}>{formatNumber(result.ingestion.rows_received)}</div>
                </div>
                <div className="j-demo-metric">
                  <div className="j-kv-k">Valid Output</div>
                  <div className="j-kv-v" style={{ fontSize: 18, color: '#15803d' }}>{formatNumber(result.ingestion.rows_valid)}</div>
                </div>
                <div className="j-demo-metric">
                  <div className="j-kv-k">Quarantined</div>
                  <div className="j-kv-v" style={{ fontSize: 18, color: '#b91c1c' }}>{formatNumber(result.ingestion.rows_rejected)}</div>
                </div>
                <div className="j-demo-metric">
                  <div className="j-kv-k">Duration</div>
                  <div className="j-kv-v" style={{ fontSize: 18 }}>{result.ingestion.duration_s != null ? `${result.ingestion.duration_s.toFixed(3)}s` : '—'}</div>
                </div>
              </div>

              <div className="j-kv-table" style={{ marginTop: 12 }}>
                <div className="j-kv-cell">
                  <div className="j-kv-k">Failed Categories</div>
                  <div className="j-kv-v">{failedCategories.join(', ') || 'none'}</div>
                </div>
                <div className="j-kv-cell">
                  <div className="j-kv-k">Output Parquet Path</div>
                  <div className="j-kv-v">{result.silver_dataset.storage_path}</div>
                </div>
              </div>

              <div style={{ display: 'flex', gap: 10, marginTop: 16, flexWrap: 'wrap' }}>
                <button className="j-ctrl-btn primary" onClick={() => onNavigate('quality', result.silver_dataset.dataset_id)}>
                  Inspect validation report <ArrowRight size={13} />
                </button>
                <button className="j-ctrl-btn" onClick={() => onNavigate('explore', result.silver_dataset.dataset_id)}>
                  Explore dataset
                </button>
                <button className="j-ctrl-btn" onClick={() => onNavigate('export', result.silver_dataset.dataset_id)}>
                  Open Export
                </button>
              </div>
            </>
          )}
        </div>
      </div>
    </section>
  )
}
