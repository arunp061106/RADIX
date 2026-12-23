import React, { useEffect, useState } from 'react'
import { api } from '../services/api'
import type { SignalTrustReport } from '../types/api'
import type { NavPage } from '../App'
import {
  EmptyState,
  formatNumber,
  friendlyDatasetName,
  friendlyDimension,
  OriginChip,
  ReadinessPill,
} from '../components/UiPrimitives'
import { InlineScoreBar } from '../components/RfCharts'

export function QualityCheckPage({
  initialDatasetId,
  onNavigate,
}: {
  initialDatasetId?: string
  onNavigate: (page: NavPage, datasetId?: string) => void
}) {
  const [reports, setReports] = useState<SignalTrustReport[]>([])
  const [selectedId, setSelectedId] = useState<string>('')
  const [compareId, setCompareId] = useState<string>('')
  const [sevFilter, setSevFilter] = useState<'all' | 'critical' | 'warning'>('all')
  const [evalStats, setEvalStats] = useState<{
    rule_check?: { precision: number; recall: number; injected_corrupted_records: number; confusion_matrix?: { tp: number } }
    subtle_fault_evaluation?: { precision: number; recall: number; injected_corrupted_records: number; confusion_matrix?: { tp: number } }
  } | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api
      .listQualityReports()
      .then((list) => {
        setReports(list)
        const match = initialDatasetId ? list.find((r) => r.dataset_id === initialDatasetId) : list[0]
        if (match) setSelectedId(match.report_id)
        if (list.length >= 2) {
          const other = list.find((r) => r.report_id !== (match?.report_id || ''))
          if (other) setCompareId(other.report_id)
        }
      })
      .catch((e) => setError((e as Error).message))
    fetch('/api/v1/reports/signaltrust-evaluation')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => setEvalStats(d))
      .catch(() => {})
  }, [initialDatasetId])

  const selected = reports.find((r) => r.report_id === selectedId)
  const compared = reports.find((r) => r.report_id === compareId)
  const visibleIssues = (selected?.issues || []).filter((iss) => {
    if (sevFilter === 'critical') return iss.severity === 'critical'
    if (sevFilter === 'warning') return iss.severity === 'warning'
    return iss.severity !== 'info'
  })

  return (
    <div>
      <div className="page-head">
        <div>
          <h1 className="page-title">Quality Check (SignalTrust)</h1>
          <p className="page-desc">
            Plain-English reliability report showing exactly what passed, what failed, and how to fix it.
          </p>
        </div>
        {reports.length > 0 && (
          <div style={{ minWidth: 260 }}>
            <select value={selectedId} onChange={(e) => setSelectedId(e.target.value)} aria-label="Choose dataset">
              {reports.map((r) => (
                <option key={r.report_id} value={r.report_id}>
                  {friendlyDatasetName(r.dataset_id)} (v{r.dataset_version}) — {Math.round(r.overall_score)}/100
                </option>
              ))}
            </select>
          </div>
        )}
      </div>

      {error && <div className="notice notice-err">{error}</div>}

      {!selected ? (
        <div className="card">
          <EmptyState title="No quality reports yet" detail="Generate or upload a dataset first to inspect SignalTrust findings." />
        </div>
      ) : (
        <>
          {/* Main Verdict Card */}
          <div className={`verdict-banner ${selected.critical_count > 0 ? 'bad' : selected.warning_count > 0 ? 'warn' : 'good'}`}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 18 }}>
              <div style={{ borderRight: '1px solid var(--line)', paddingRight: 18 }}>
                <div style={{ fontSize: 10.5, textTransform: 'uppercase', letterSpacing: '0.06em', color: 'var(--ink-3)', fontWeight: 600 }}>Score</div>
                <div className="mono" style={{ fontSize: 28, fontWeight: 700, color: selected.critical_count > 0 ? '#991b1b' : '#166534', lineHeight: 1.1 }}>
                  {selected.overall_score.toFixed(1)}
                </div>
              </div>
              <div>
                <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginBottom: 4 }}>
                  <OriginChip origin={selected.data_origin} />
                  <ReadinessPill status={selected.export_eligibility} />
                </div>
                <h2 className="verdict-heading">{friendlyDatasetName(selected.dataset_id)}</h2>
                <p className="verdict-text">
                  {formatNumber(selected.valid_records)} valid rows · {formatNumber(selected.rejected_records)} bad rows separated
                  {selected.critical_count > 0
                    ? ` · Blocked due to ${selected.critical_count} critical problem(s)`
                    : ' · Safe for ML export'}
                </p>
              </div>
            </div>
            <button className="btn" onClick={() => onNavigate('export', selected.dataset_id)}>
              Export Options
            </button>
          </div>

          <div className="grid-2">
            {/* 6 Health Dimensions */}
            <div className="card" style={{ marginBottom: 0 }}>
              <div className="card-head">
                <div>
                  <h2 className="card-title">Health Breakdown</h2>
                  <p className="card-sub">Score out of 100 across 6 reliability checks.</p>
                </div>
              </div>
              {selected.dimension_scores.map((d) => (
                <div className="bar-row" key={d.dimension}>
                  <span className="bar-label">{friendlyDimension(d.dimension)}</span>
                  <div className="bar-track">
                    <div
                      className="bar-fill"
                      style={{
                        width: `${d.score}%`,
                        background: d.score >= 85 ? '#15803d' : d.score >= 65 ? '#d97706' : '#dc2626',
                      }}
                    />
                  </div>
                  <span className="bar-num">{Math.round(d.score)}</span>
                </div>
              ))}
              <p style={{ fontSize: 12, color: 'var(--ink-muted)', margin: '14px 0 0' }}>
                Note: This score checks data integrity against configured rules — it does not certify scientific accuracy.
              </p>
            </div>

            {/* Side-by-side Compare */}
            <div className="card" style={{ marginBottom: 0 }}>
              <div className="card-head">
                <div>
                  <h2 className="card-title">Compare With Another Dataset</h2>
                  <p className="card-sub">See how quality differs side-by-side.</p>
                </div>
                {reports.length >= 2 && (
                  <select style={{ width: 'auto', minWidth: 180 }} value={compareId} onChange={(e) => setCompareId(e.target.value)} aria-label="Compare dataset">
                    {reports.map((r) => (
                      <option key={r.report_id} value={r.report_id}>
                        {friendlyDatasetName(r.dataset_id)} (v{r.dataset_version})
                      </option>
                    ))}
                  </select>
                )}
              </div>
              {compared ? (
                <div>
                  <div className="table-scroll">
                    <table>
                      <thead>
                        <tr>
                          <th>Check</th>
                          <th>This</th>
                          <th>Other</th>
                          <th>Diff</th>
                        </tr>
                      </thead>
                      <tbody>
                        {selected.dimension_scores.map((da) => {
                          const db = compared.dimension_scores.find((x) => x.dimension === da.dimension)
                          const diff = db ? Math.round(da.score - db.score) : 0
                          return (
                            <tr key={da.dimension}>
                              <td>{friendlyDimension(da.dimension)}</td>
                              <td className="mono">{Math.round(da.score)}</td>
                              <td className="mono">{db ? Math.round(db.score) : '—'}</td>
                              <td className="mono" style={{ color: diff > 0 ? '#15803d' : diff < 0 ? '#b91c1c' : '#667085', fontWeight: 600 }}>
                                {diff > 0 ? `+${diff}` : diff === 0 ? '—' : diff}
                              </td>
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              ) : (
                <EmptyState title="Add a second dataset" detail="Once you have 2+ datasets, you can compare their health here." />
              )}
            </div>
          </div>

          {/* Issues List */}
          <div className="card" style={{ marginTop: 18 }}>
            <div className="card-head">
              <div>
                <h2 className="card-title">Issues Found</h2>
                <p className="card-sub">
                  {selected.critical_count} critical · {selected.warning_count} warnings
                </p>
              </div>
              <div className="seg-row">
                {(['all', 'critical', 'warning'] as const).map((k) => (
                  <button key={k} className={`seg-btn ${sevFilter === k ? 'active' : ''}`} onClick={() => setSevFilter(k)}>
                    {k === 'all' ? 'All' : k === 'critical' ? 'Critical' : 'Warnings'}
                  </button>
                ))}
              </div>
            </div>

            {visibleIssues.length === 0 ? (
              <EmptyState title="No issues in this category" detail="Everything checked out cleanly for this dataset." />
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                {visibleIssues.map((iss, idx) => (
                  <div
                    key={idx}
                    style={{
                      border: '1px solid var(--border)',
                      borderRadius: 8,
                      padding: '13px 15px',
                      background: 'var(--bg)',
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, marginBottom: 4 }}>
                      <strong style={{ fontSize: 13.5 }}>{iss.message}</strong>
                      <ReadinessPill status={iss.severity} />
                    </div>
                    {iss.remediation && (
                      <div style={{ fontSize: 13, color: 'var(--ink-secondary)' }}>Suggested fix: {iss.remediation}</div>
                    )}
                    <details className="disclosure" style={{ marginTop: 8, padding: '6px 10px' }}>
                      <summary>Rule details ({iss.rule_id})</summary>
                      <pre className="raw-pre">
                        {JSON.stringify(
                          {
                            category: iss.category,
                            affected_count: iss.affected_count,
                            affected_ratio: iss.affected_ratio,
                            sample_row_indices: iss.sample_indices,
                          },
                          null,
                          2,
                        )}
                      </pre>
                    </details>
                  </div>
                ))}
              </div>
            )}
          </div>

          {evalStats?.rule_check && (
            <div className="notice notice-info">
              <span>
                <strong>Rule check:</strong> Caught{' '}
                <strong>
                  {evalStats.rule_check.confusion_matrix?.tp ?? 0}/{evalStats.rule_check.injected_corrupted_records}
                </strong>{' '}
                obvious faults ({Math.round(evalStats.rule_check.precision * 100)}% precision,{' '}
                {Math.round(evalStats.rule_check.recall * 100)}% recall).{' '}
                {evalStats.subtle_fault_evaluation && (
                  <>
                    <strong>Subtle faults:</strong> Caught{' '}
                    <strong>
                      {evalStats.subtle_fault_evaluation.confusion_matrix?.tp ?? 0}/
                      {evalStats.subtle_fault_evaluation.injected_corrupted_records}
                    </strong>{' '}
                    ({Math.round(evalStats.subtle_fault_evaluation.recall * 100)}% recall).
                  </>
                )}
              </span>
            </div>
          )}
        </>
      )}
    </div>
  )
}
