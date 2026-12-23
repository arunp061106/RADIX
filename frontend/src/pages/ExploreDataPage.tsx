import React, { useEffect, useState } from 'react'
import { Search } from 'lucide-react'
import { api } from '../services/api'
import type { DatasetRecord } from '../types/api'
import { EmptyState, formatBytes, formatNumber, friendlyDatasetName, OriginChip, ReadinessPill } from '../components/UiPrimitives'

export function ExploreDataPage({ initialDatasetId }: { initialDatasetId?: string }) {
  const [datasets, setDatasets] = useState<DatasetRecord[]>([])
  const [search, setSearch] = useState('')
  const [selected, setSelected] = useState<DatasetRecord | null>(null)
  const [preview, setPreview] = useState<{ columns: string[]; rows: Record<string, unknown>[]; total_rows: number } | null>(null)
  const [sql, setSql] = useState('SELECT dataset_id, layer, row_count, quality_score FROM datasets ORDER BY created_at DESC')
  const [sqlResult, setSqlResult] = useState<{ columns: string[]; rows: Record<string, unknown>[] } | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api
      .listDatasets('silver')
      .then((list) => {
        setDatasets(list)
        const target = initialDatasetId ? list.find((d) => d.dataset_id === initialDatasetId) : list[0]
        if (target) openPreview(target)
      })
      .catch((e) => setError((e as Error).message))
  }, [initialDatasetId])

  const openPreview = async (ds: DatasetRecord) => {
    setSelected(ds)
    setError(null)
    try {
      setPreview(await api.previewDataset(ds.dataset_id, ds.version, 25))
    } catch (e) {
      setError((e as Error).message)
    }
  }

  const runSql = async () => {
    setError(null)
    try {
      setSqlResult(await api.runSql(sql, 100))
    } catch (e) {
      setError((e as Error).message)
    }
  }

  const filtered = datasets.filter((d) =>
    friendlyDatasetName(d.dataset_id).toLowerCase().includes(search.toLowerCase()) ||
    d.data_origin.toLowerCase().includes(search.toLowerCase()),
  )

  const formatCell = (val: unknown) => {
    if (val === null || val === undefined) return '—'
    if (typeof val === 'number') return Number.isInteger(val) ? val.toLocaleString() : val.toFixed(4)
    return String(val)
  }

  return (
    <div>
      <div className="page-head">
        <div>
          <h1 className="page-title">Explore Data</h1>
          <p className="page-desc">
            Browse cleaned rows, inspect complex signal values, and run optional SQL queries via DuckDB.
          </p>
        </div>
        <div style={{ position: 'relative', width: 260 }}>
          <Search size={15} style={{ position: 'absolute', left: 10, top: 11, color: '#667085' }} />
          <input
            type="search"
            placeholder="Filter datasets…"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            style={{ paddingLeft: 32 }}
          />
        </div>
      </div>

      {error && <div className="notice notice-err">{error}</div>}

      {/* Simple Flow Strip */}
      <div className="card">
        <div className="flow-strip">
          <div className="flow-step">
            <div className="flow-step-label">Raw Files</div>
            <div className="flow-step-num">{datasets.length}</div>
          </div>
          <span className="flow-arrow">→</span>
          <div className="flow-step">
            <div className="flow-step-label">Cleaned (Silver)</div>
            <div className="flow-step-num">{datasets.length}</div>
          </div>
          <span className="flow-arrow">→</span>
          <div className="flow-step">
            <div className="flow-step-label">Complex Preserved</div>
            <div className="flow-step-num">{datasets.filter((d) => d.has_complex_values).length}</div>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-head">
          <div>
            <h2 className="card-title">Cleaned Datasets</h2>
            <p className="card-sub">Click a row to preview its data below.</p>
          </div>
        </div>
        {filtered.length === 0 ? (
          <EmptyState title="No matching datasets" detail="Try clearing the search box or generate a dataset." />
        ) : (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Name</th>
                  <th>Source</th>
                  <th>Status</th>
                  <th>Rows</th>
                  <th>Size</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((ds) => (
                  <tr
                    key={`${ds.dataset_id}_${ds.version}`}
                    onClick={() => openPreview(ds)}
                    style={{ cursor: 'pointer', background: selected?.dataset_id === ds.dataset_id ? '#f3f4f6' : undefined }}
                  >
                    <td style={{ fontWeight: 600 }}>{friendlyDatasetName(ds.dataset_id)}</td>
                    <td><OriginChip origin={ds.data_origin} /></td>
                    <td><ReadinessPill status={ds.export_eligibility} /></td>
                    <td className="mono">{formatNumber(ds.row_count)}</td>
                    <td className="mono">{formatBytes(ds.size_bytes)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {selected && preview && (
        <div className="card">
          <div className="card-head">
            <div>
              <h2 className="card-title">Preview: {friendlyDatasetName(selected.dataset_id)}</h2>
              <p className="card-sub">Showing first {preview.rows.length} of {formatNumber(preview.total_rows)} rows.</p>
            </div>
          </div>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  {preview.columns.slice(0, 10).map((col) => <th key={col}>{col.replace(/_/g, ' ')}</th>)}
                </tr>
              </thead>
              <tbody>
                {preview.rows.map((row, idx) => (
                  <tr key={idx}>
                    {preview.columns.slice(0, 10).map((col) => (
                      <td key={col} className="mono">{formatCell(row[col])}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Optional Advanced SQL Disclosure */}
      <details className="disclosure" style={{ background: '#fff', padding: '14px 18px', borderRadius: 12 }}>
        <summary style={{ fontWeight: 600, color: 'var(--ink)' }}>Advanced: Query the catalog with SQL (DuckDB)</summary>
        <div style={{ marginTop: 12 }}>
          <textarea
            value={sql}
            onChange={(e) => setSql(e.target.value)}
            rows={3}
            style={{ fontFamily: 'var(--mono)', fontSize: 12.5, marginBottom: 10 }}
          />
          <button className="btn btn-primary btn-sm" onClick={runSql}>Run Read-Only Query</button>
          {sqlResult && (
            <div className="table-scroll" style={{ marginTop: 12 }}>
              <table>
                <thead><tr>{sqlResult.columns.map((c) => <th key={c}>{c}</th>)}</tr></thead>
                <tbody>
                  {sqlResult.rows.map((r, i) => (
                    <tr key={i}>{sqlResult.columns.map((c) => <td key={c} className="mono">{formatCell(r[c])}</td>)}</tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </details>
    </div>
  )
}
