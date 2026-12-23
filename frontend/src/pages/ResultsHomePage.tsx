import React, { useEffect, useState } from 'react'
import { ArrowUpRight, Plus } from 'lucide-react'
import { api } from '../services/api'
import type { AnalyticsSummary, DatasetRecord, HealthInfo, OverviewStats, SignalTrustReport } from '../types/api'
import type { NavPage } from '../App'
import { InlineScoreBar, IqConstellationPlot, PowerDensityChart, type IqPoint, type RejectedIqPoint } from '../components/RfCharts'
import {
  EmptyState,
  formatBytes,
  formatNumber,
  friendlyDatasetName,
  OriginChip,
  ReadinessPill,
} from '../components/UiPrimitives'

interface BenchmarkData {
  speedup_gpu_vs_cpu?: number
  gpu_name?: string
  gpu?: { elapsed_s?: number; elements_per_sec?: number; peak_gpu_memory_mb?: number }
  cpu?: { elapsed_s?: number }
  data_pipeline?: { duckdb_agg_query_ms?: number; validation_rps?: number; row_count?: number }
}

interface EvalSuite {
  precision?: number
  recall?: number
  injected_corrupted_records?: number
  confusion_matrix?: { tp: number; fp: number; fn: number; tn: number }
}

interface EvalData {
  rule_check?: EvalSuite
  subtle_fault_evaluation?: EvalSuite
}

export function ResultsHomePage({
  health,
  onNavigate,
}: {
  health: HealthInfo | null
  onNavigate: (page: NavPage, datasetId?: string) => void
}) {
  const [overview, setOverview] = useState<OverviewStats | null>(null)
  const [silver, setSilver] = useState<DatasetRecord[]>([])
  const [reports, setReports] = useState<SignalTrustReport[]>([])
  const [activeId, setActiveId] = useState<string>('')
  const [analytics, setAnalytics] = useState<AnalyticsSummary | null>(null)
  const [iq, setIq] = useState<{ points: IqPoint[]; rejected_points: RejectedIqPoint[]; has_complex: boolean }>({
    points: [],
    rejected_points: [],
    has_complex: false,
  })
  const [benchmark, setBenchmark] = useState<BenchmarkData | null>(null)
  const [evalReport, setEvalReport] = useState<EvalData | null>(null)
  const [viewMode, setViewMode] = useState<'simple' | 'technical'>('simple')
  const [error, setError] = useState<string | null>(null)

  const loadDatasetVisuals = async (dsId: string) => {
    setActiveId(dsId)
    try {
      const [an, iqRes] = await Promise.all([api.analyticsSummary(dsId), api.iqSample(dsId, 450)])
      setAnalytics(an)
      setIq(iqRes)
    } catch (e) {
      setError((e as Error).message)
    }
  }

  useEffect(() => {
    Promise.all([api.overview(), api.listDatasets('silver'), api.listQualityReports()])
      .then(([ov, ds, rep]) => {
        setOverview(ov)
        setSilver(ds)
        setReports(rep)
        // Prefer a rich Sionna or corrupted dataset on initial load so the RF plot pops immediately
        const defaultDs = ds.find((d) => d.dataset_id.includes('cdl') || d.dataset_id.includes('tdl')) || ds[0]
        if (defaultDs) loadDatasetVisuals(defaultDs.dataset_id)
      })
      .catch((e) => setError((e as Error).message))
    fetch('/api/v1/reports/benchmark').then((r) => (r.ok ? r.json() : null)).then(setBenchmark).catch(() => {})
    fetch('/api/v1/reports/signaltrust-evaluation')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => setEvalReport(d))
      .catch(() => {})
  }, [])

  const activeDs = silver.find((d) => d.dataset_id === activeId)
  const activeReport = reports.find((r) => r.dataset_id === activeId && r.dataset_version === activeDs?.version)
  const cs = analytics?.channel_stats || {}

  return (
    <div>
      {/* Crisp Header + Audience Toggle + Dataset Switcher */}
      <div className="page-head">
        <div>
          <h1 className="page-title">
            {viewMode === 'simple'
              ? 'Clean, trustworthy data for 5G & 6G AI'
              : 'Wireless RF Data Pipeline & Signal Validation'}
          </h1>
          <p className="page-desc">
            {viewMode === 'simple'
              ? 'AI models fail when radio data contains errors. RADIX collects wireless signal data, automatically catches and separates bad readings, and prepares clean datasets ready for training.'
              : 'Ingests complex-valued 5G/6G channel data from NVIDIA Sionna and external formats (CSV, NumPy, Aerial HDF5), validates every sample with SignalTrust, stores lossless Parquet/DuckDB layers, and exports ML-ready tensors.'}
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
          <div className="seg-row" role="group" aria-label="Dashboard detail level">
            <button
              type="button"
              className={`seg-btn ${viewMode === 'simple' ? 'active' : ''}`}
              onClick={() => setViewMode('simple')}
            >
              Simple View
            </button>
            <button
              type="button"
              className={`seg-btn ${viewMode === 'technical' ? 'active' : ''}`}
              onClick={() => setViewMode('technical')}
            >
              Technical
            </button>
          </div>
          {silver.length > 0 && (
            <select
              value={activeId}
              onChange={(e) => loadDatasetVisuals(e.target.value)}
              aria-label="Inspect dataset"
              style={{ width: 230 }}
            >
              {silver.map((d) => (
                <option key={d.dataset_id} value={d.dataset_id}>
                  {friendlyDatasetName(d.dataset_id)} ({formatNumber(d.row_count)} rows)
                </option>
              ))}
            </select>
          )}
          <button className="btn btn-primary" onClick={() => onNavigate('add')}>
            <Plus size={14} /> Run / Upload
          </button>
        </div>
      </div>

      {error && <div className="notice notice-err">{error}</div>}

      {/* Simple 3-step explanation strip for non-technical readers */}
      {viewMode === 'simple' && (
        <div
          className="frame"
          style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', overflow: 'hidden' }}
        >
          <div style={{ padding: '13px 18px', borderRight: '1px solid var(--line)' }}>
            <div className="metric-k">1 · Collect</div>
            <div style={{ fontSize: 13, color: 'var(--ink-2)', marginTop: 3 }}>
              Creates simulated 5G/6G radio data on the GPU or accepts uploaded files.
            </div>
          </div>
          <div style={{ padding: '13px 18px', borderRight: '1px solid var(--line)' }}>
            <div className="metric-k">2 · Verify</div>
            <div style={{ fontSize: 13, color: 'var(--ink-2)', marginTop: 3 }}>
              Automatically spots missing, broken, duplicate, or out-of-range readings.
            </div>
          </div>
          <div style={{ padding: '13px 18px' }}>
            <div className="metric-k">3 · Deliver</div>
            <div style={{ fontSize: 13, color: 'var(--ink-2)', marginTop: 3 }}>
              Quarantines bad rows and exports clean, AI-ready datasets in one click.
            </div>
          </div>
        </div>
      )}

      {/* Engineering Proof Strip (4 hairline cells — real measured metrics) */}
      <div className="metric-strip">
        <div className="metric-cell">
          <div className="metric-k">{viewMode === 'simple' ? 'Speed on GPU' : 'GPU Speedup (CUDA)'}</div>
          <div className="metric-v">{benchmark?.speedup_gpu_vs_cpu ? `${benchmark.speedup_gpu_vs_cpu}×` : health?.gpu.cuda_available ? 'CUDA' : 'CPU'}</div>
          <div className="metric-note">
            {viewMode === 'simple'
              ? 'Faster processing using the laptop NVIDIA GPU'
              : benchmark?.gpu?.elapsed_s != null && benchmark?.cpu?.elapsed_s != null
                ? `${benchmark.gpu.elapsed_s}s RTX 4050 vs ${benchmark.cpu.elapsed_s}s CPU`
                : 'MIMO-OFDM complex workload'}
          </div>
        </div>
        <div className="metric-cell">
          <div className="metric-k">{viewMode === 'simple' ? 'Search Speed' : 'DuckDB Query Latency'}</div>
          <div className="metric-v">{benchmark?.data_pipeline?.duckdb_agg_query_ms != null ? `${benchmark.data_pipeline.duckdb_agg_query_ms} ms` : '—'}</div>
          <div className="metric-note">
            {viewMode === 'simple' ? 'Instant analysis across 50,000 rows' : '50,000-row ZSTD Parquet aggregation'}
          </div>
        </div>
        <div className="metric-cell">
          <div className="metric-k">Rule check</div>
          <div className="metric-v">
            {evalReport?.rule_check?.confusion_matrix
              ? `${evalReport.rule_check.confusion_matrix.tp}/${evalReport.rule_check.injected_corrupted_records}`
              : `${overview?.total_rejected_records ?? 0} caught`}
          </div>
          <div className="metric-note">
            {evalReport?.rule_check
              ? `Rule P=${evalReport.rule_check.precision?.toFixed(2)} R=${evalReport.rule_check.recall?.toFixed(2)} · Subtle ${evalReport.subtle_fault_evaluation?.confusion_matrix?.tp ?? 0}/${evalReport.subtle_fault_evaluation?.injected_corrupted_records ?? 0}`
              : 'Labelled fault benchmark'}
          </div>
        </div>
        <div className="metric-cell">
          <div className="metric-k">{viewMode === 'simple' ? 'Data Processed' : 'Processed Volume'}</div>
          <div className="metric-v">{formatNumber(overview?.total_records_processed ?? 0)}</div>
          <div className="metric-note">
            {silver.length} datasets · {overview?.total_rejected_records ?? 0} bad rows removed
          </div>
        </div>
      </div>

      {/* Interactive Live Pipeline Bar (Technical mode shows exact stages) */}
      {viewMode === 'technical' && activeDs && (
        <div className="pipeline-bar" aria-label="Pipeline stages for selected dataset">
          <button className="pipe-node" onClick={() => onNavigate('add')}>
            <div className="pipe-idx">01 Source</div>
            <div className="pipe-name">{activeDs.source_type}</div>
            <div className="pipe-val">{activeDs.data_origin === 'synthetic_simulation' ? 'Sionna GPU' : activeDs.data_origin === 'aerial_test_vector' ? 'Aerial HDF5' : 'External'}</div>
          </button>
          <button className="pipe-node" onClick={() => onNavigate('explore', activeDs.dataset_id)}>
            <div className="pipe-idx">02 Raw Layer</div>
            <div className="pipe-name">Immutable</div>
            <div className="pipe-val">{formatNumber((activeReport?.total_records ?? activeDs.row_count))} rows</div>
          </button>
          <button className="pipe-node" onClick={() => onNavigate('quality', activeDs.dataset_id)}>
            <div className="pipe-idx">03 SignalTrust</div>
            <div className="pipe-name">6 Checks + ML</div>
            <div className={`pipe-val ${activeReport && activeReport.critical_count > 0 ? 'bad' : ''}`}>
              {activeReport ? `${activeReport.overall_score.toFixed(1)}/100` : '—'}
            </div>
          </button>
          <button className="pipe-node" onClick={() => onNavigate('explore', activeDs.dataset_id)}>
            <div className="pipe-idx">04 Silver Layer</div>
            <div className="pipe-name">Lossless re/im</div>
            <div className="pipe-val">{formatNumber(activeDs.row_count)} valid</div>
          </button>
          <button className="pipe-node" onClick={() => onNavigate('quality', activeDs.dataset_id)}>
            <div className="pipe-idx">05 Quarantine</div>
            <div className="pipe-name">Rejected Rows</div>
            <div className={`pipe-val ${(activeReport?.rejected_records ?? 0) > 0 ? 'bad' : ''}`}>
              {formatNumber(activeReport?.rejected_records ?? 0)} isolated
            </div>
          </button>
          <button className="pipe-node" onClick={() => onNavigate('export', activeDs.dataset_id)}>
            <div className="pipe-idx">06 Export</div>
            <div className="pipe-name">Parquet / .pt</div>
            <div className={`pipe-val ${activeDs.export_eligibility === 'blocked' ? 'bad' : ''}`}>
              {activeDs.export_eligibility || 'ready'}
            </div>
          </button>
        </div>
      )}

      {!silver.length ? (
        <div className="frame frame-pad">
          <EmptyState
            title="No datasets registered yet"
            detail="Run a Sionna channel simulation or upload a CSV / NumPy / Aerial HDF5 file."
            action={<button className="btn btn-primary" onClick={() => onNavigate('add')}>Generate or Upload</button>}
          />
        </div>
      ) : (
        <>
          {/* Real Domain-Authentic RF Visuals */}
          <div className="workbench-grid">
            <div className="frame" style={{ marginBottom: 0 }}>
              <div className="frame-head">
                <div>
                  <h2 className="frame-title">
                    {viewMode === 'simple' ? 'Radio Signal Map (Good vs Bad Data)' : 'Complex Channel Plane — I / Q Constellation'}
                  </h2>
                  <p className="frame-sub">
                    {viewMode === 'simple'
                      ? 'Healthy signal readings cluster near the center. Red × marks show bad readings caught and removed.'
                      : activeDs ? `${friendlyDatasetName(activeDs.dataset_id)} · Re(h) vs Im(h) sampled via DuckDB` : ''}
                  </p>
                </div>
                {activeDs && <OriginChip origin={activeDs.data_origin} />}
              </div>
              <div className="frame-pad">
                {iq.has_complex && iq.points.length > 0 ? (
                  <IqConstellationPlot points={iq.points} rejectedPoints={iq.rejected_points} />
                ) : (
                  <EmptyState title="No complex channel coefficients" detail="Select a Sionna, NumPy complex, or Aerial HDF5 dataset to inspect the I/Q plane." />
                )}
              </div>
            </div>

            <div className="frame" style={{ marginBottom: 0, display: 'flex', flexDirection: 'column' }}>
              <div className="frame-head">
                <div>
                  <h2 className="frame-title">
                    {viewMode === 'simple' ? 'Signal Strength Summary' : 'Channel Power Distribution (dB)'}
                  </h2>
                  <p className="frame-sub">
                    {viewMode === 'simple'
                      ? 'Shows how strong the signal typically is — the dashed line marks the middle reading.'
                      : 'Empirical power density with p50 median & p95 markers'}
                  </p>
                </div>
                {activeDs && <ReadinessPill status={activeDs.export_eligibility} />}
              </div>
              <div className="frame-pad" style={{ flex: 1 }}>
                <PowerDensityChart
                  bins={analytics?.power_db_histogram || []}
                  p50Db={cs.power_db_p50}
                  p95Db={cs.power_db_p95}
                />
              </div>
              {viewMode === 'technical' ? (
                <div className="kv-grid">
                  <div className="kv-cell">
                    <div className="kv-k">|h| Mean</div>
                    <div className="kv-v">{cs.mag_mean != null ? cs.mag_mean.toFixed(4) : '—'}</div>
                  </div>
                  <div className="kv-cell">
                    <div className="kv-k">Power p50</div>
                    <div className="kv-v">{cs.power_db_p50 != null ? `${cs.power_db_p50.toFixed(2)} dB` : '—'}</div>
                  </div>
                  <div className="kv-cell">
                    <div className="kv-k">Power p95</div>
                    <div className="kv-v">{cs.power_db_p95 != null ? `${cs.power_db_p95.toFixed(2)} dB` : '—'}</div>
                  </div>
                  <div className="kv-cell">
                    <div className="kv-k">Tensor Shape</div>
                    <div className="kv-v">{activeDs?.tensor_shape?.length ? activeDs.tensor_shape.join('×') : 'tabular'}</div>
                  </div>
                  <div className="kv-cell">
                    <div className="kv-k">Storage Size</div>
                    <div className="kv-v">{activeDs ? formatBytes(activeDs.size_bytes) : '—'}</div>
                  </div>
                  <div className="kv-cell">
                    <div className="kv-k">Format</div>
                    <div className="kv-v">Parquet ZSTD</div>
                  </div>
                </div>
              ) : (
                <div className="kv-grid">
                  <div className="kv-cell">
                    <div className="kv-k">Clean Readings</div>
                    <div className="kv-v">{activeDs ? formatNumber(activeDs.row_count) : '—'}</div>
                  </div>
                  <div className="kv-cell">
                    <div className="kv-k">Bad Rows Removed</div>
                    <div className="kv-v">{activeReport ? formatNumber(activeReport.rejected_records) : '0'}</div>
                  </div>
                  <div className="kv-cell">
                    <div className="kv-k">File Size</div>
                    <div className="kv-v">{activeDs ? formatBytes(activeDs.size_bytes) : '—'}</div>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Crisp Dataset Inventory Table */}
          <div className="frame" style={{ marginBottom: 0 }}>
            <div className="frame-head">
              <div>
                <h2 className="frame-title">Dataset Catalog ({silver.length})</h2>
                <p className="frame-sub">Click any row to update the I/Q plane and power profile above.</p>
              </div>
              <button className="btn btn-sm" onClick={() => onNavigate('quality', activeId)}>
                Inspect SignalTrust <ArrowUpRight size={13} />
              </button>
            </div>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Dataset</th>
                    <th>Origin</th>
                    <th>Shape</th>
                    <th>Valid Rows</th>
                    <th>Quarantined</th>
                    <th>SignalTrust</th>
                    <th>Status</th>
                    <th></th>
                  </tr>
                </thead>
                <tbody>
                  {silver.map((ds) => {
                    const rep = reports.find((r) => r.dataset_id === ds.dataset_id && r.dataset_version === ds.version)
                    return (
                      <tr
                        key={`${ds.dataset_id}_${ds.version}`}
                        className={ds.dataset_id === activeId ? 'selected-row' : undefined}
                        onClick={() => loadDatasetVisuals(ds.dataset_id)}
                        style={{ cursor: 'pointer' }}
                      >
                        <td style={{ fontWeight: 600 }}>{friendlyDatasetName(ds.dataset_id)}</td>
                        <td><OriginChip origin={ds.data_origin} /></td>
                        <td className="mono">{ds.tensor_shape?.length ? ds.tensor_shape.join('×') : 'tabular'}</td>
                        <td className="mono">{formatNumber(ds.row_count)}</td>
                        <td className="mono" style={{ color: (rep?.rejected_records ?? 0) > 0 ? '#991b1b' : '#64748b', fontWeight: (rep?.rejected_records ?? 0) > 0 ? 600 : 400 }}>
                          {formatNumber(rep?.rejected_records ?? 0)}
                        </td>
                        <td><InlineScoreBar score={ds.quality_score} /></td>
                        <td><ReadinessPill status={ds.export_eligibility} /></td>
                        <td style={{ textAlign: 'right' }}>
                          <button
                            className="btn btn-sm"
                            onClick={(e) => {
                              e.stopPropagation()
                              onNavigate('export', ds.dataset_id)
                            }}
                          >
                            Export
                          </button>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  )
}
