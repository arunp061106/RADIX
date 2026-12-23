import React, { useEffect, useState } from 'react'
import { CheckCircle2, Download } from 'lucide-react'
import { api } from '../services/api'
import type { DatasetRecord, ExportRecord } from '../types/api'
import { EmptyState, formatBytes, formatDate, formatNumber, friendlyDatasetName, ReadinessPill } from '../components/UiPrimitives'

const FORMAT_OPTIONS = [
  { key: 'parquet' as const, title: 'Parquet', sub: 'Fastest & smallest for analytics' },
  { key: 'csv' as const, title: 'CSV', sub: 'Opens in Excel or any tool' },
  { key: 'npz' as const, title: 'NumPy (.npz)', sub: 'Native complex arrays for Python' },
  { key: 'pt' as const, title: 'PyTorch (.pt)', sub: 'Ready-to-train complex tensors' },
]

export function ExportSimplePage({ initialDatasetId }: { initialDatasetId?: string }) {
  const [datasets, setDatasets] = useState<DatasetRecord[]>([])
  const [exportsList, setExportsList] = useState<ExportRecord[]>([])
  const [selectedKey, setSelectedKey] = useState('')
  const [format, setFormat] = useState<'parquet' | 'csv' | 'npz' | 'pt'>('parquet')
  const [splitOn, setSplitOn] = useState(true)
  const [trainRatio, setTrainRatio] = useState(0.7)
  const [valRatio, setValRatio] = useState(0.15)
  const [testRatio, setTestRatio] = useState(0.15)
  const [overrideOk, setOverrideOk] = useState(false)
  const [overrideReason, setOverrideReason] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [done, setDone] = useState<ExportRecord | null>(null)

  const load = async () => {
    const [ds, ex] = await Promise.all([api.listDatasets('silver'), api.listExports()])
    setDatasets(ds)
    setExportsList(ex)
    const match = initialDatasetId ? ds.find((d) => d.dataset_id === initialDatasetId) : ds[0]
    if (match && !selectedKey) setSelectedKey(`${match.dataset_id}::${match.version}`)
  }

  useEffect(() => {
    load().catch((e) => setError((e as Error).message))
  }, [])

  const selectedDs = datasets.find((d) => `${d.dataset_id}::${d.version}` === selectedKey)

  const doExport = async () => {
    if (!selectedDs) return
    setBusy(true)
    setError(null)
    setDone(null)
    try {
      const rec = await api.createExport({
        dataset_id: selectedDs.dataset_id,
        version: selectedDs.version,
        export_format: format,
        split_enabled: splitOn,
        train_ratio: Number(trainRatio),
        val_ratio: Number(valRatio),
        test_ratio: Number(testRatio),
        split_seed: 42,
        allow_override: overrideOk,
        override_reason: overrideReason || undefined,
      })
      setDone(rec)
      await load()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div>
      <div className="page-head">
        <div>
          <h1 className="page-title">Export for ML</h1>
          <p className="page-desc">
            Download clean, ready-to-train datasets with automatic train / val / test splits and provenance manifests.
          </p>
        </div>
      </div>

      {error && <div className="notice notice-err">{error}</div>}
      {done && (
        <div className="notice notice-ok" style={{ justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <CheckCircle2 size={18} />
            <span>
              <strong>Export ready!</strong> {friendlyDatasetName(done.dataset_id)} ({done.export_format.toUpperCase()}, {formatBytes(done.size_bytes)})
            </span>
          </div>
          <a className="btn btn-sm btn-primary" href={api.exportDownloadUrl(done.export_id)} download>
            <Download size={14} /> Download File
          </a>
        </div>
      )}

      <div className="card">
        {/* Step 1 */}
        <div className="field">
          <label htmlFor="simple-exp-ds">1. Choose a dataset</label>
          <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
            <select id="simple-exp-ds" style={{ maxWidth: 420 }} value={selectedKey} onChange={(e) => setSelectedKey(e.target.value)}>
              {datasets.map((d) => (
                <option key={`${d.dataset_id}::${d.version}`} value={`${d.dataset_id}::${d.version}`}>
                  {friendlyDatasetName(d.dataset_id)} (v{d.version}) — {formatNumber(d.row_count)} rows
                </option>
              ))}
            </select>
            {selectedDs && <ReadinessPill status={selectedDs.export_eligibility} />}
          </div>
        </div>

        {/* Step 2 */}
        <div className="field">
          <label>2. Choose format</label>
          <div className="grid-2" style={{ marginBottom: 0 }}>
            {FORMAT_OPTIONS.map((f) => (
              <button
                key={f.key}
                type="button"
                className={`choice-card ${format === f.key ? 'selected' : ''}`}
                onClick={() => setFormat(f.key)}
              >
                <div className="choice-title">{f.title}</div>
                <div className="choice-sub">{f.sub}</div>
              </button>
            ))}
          </div>
        </div>

        {/* Step 3 */}
        <div className="field" style={{ marginTop: 14 }}>
          <label style={{ display: 'flex', alignItems: 'center', gap: 8, cursor: 'pointer' }}>
            <input type="checkbox" checked={splitOn} onChange={(e) => setSplitOn(e.target.checked)} />
            3. Automatically split into Train / Validation / Test sets
          </label>
          {splitOn && (
            <div className="grid-3" style={{ maxWidth: 420, marginTop: 8 }}>
              <div>
                <div style={{ fontSize: 11.5, color: 'var(--ink-muted)', marginBottom: 3 }}>Train</div>
                <input type="number" step="0.05" min="0.1" max="0.9" value={trainRatio} onChange={(e) => setTrainRatio(Number(e.target.value))} />
              </div>
              <div>
                <div style={{ fontSize: 11.5, color: 'var(--ink-muted)', marginBottom: 3 }}>Val</div>
                <input type="number" step="0.05" min="0" max="0.5" value={valRatio} onChange={(e) => setValRatio(Number(e.target.value))} />
              </div>
              <div>
                <div style={{ fontSize: 11.5, color: 'var(--ink-muted)', marginBottom: 3 }}>Test</div>
                <input type="number" step="0.05" min="0" max="0.5" value={testRatio} onChange={(e) => setTestRatio(Number(e.target.value))} />
              </div>
            </div>
          )}
        </div>

        {selectedDs?.export_eligibility === 'blocked' && (
          <div className="notice notice-warn" style={{ flexDirection: 'column' }}>
            <strong>This dataset was blocked by SignalTrust due to critical errors.</strong>
            <label style={{ display: 'flex', alignItems: 'center', gap: 8, cursor: 'pointer' }}>
              <input type="checkbox" checked={overrideOk} onChange={(e) => setOverrideOk(e.target.checked)} />
              Override safety block and log an audit record
            </label>
            {overrideOk && (
              <input
                type="text"
                value={overrideReason}
                onChange={(e) => setOverrideReason(e.target.value)}
                placeholder="Why are you exporting this blocked dataset?"
              />
            )}
          </div>
        )}

        <div style={{ marginTop: 14 }}>
          <button className="btn btn-primary" onClick={doExport} disabled={busy || !selectedDs}>
            <Download size={15} /> {busy ? 'Preparing export…' : 'Create Export'}
          </button>
        </div>
      </div>

      <div className="card">
        <div className="card-head">
          <div>
            <h2 className="card-title">Recent Exports</h2>
            <p className="card-sub">Download any previous export package.</p>
          </div>
        </div>
        {exportsList.length === 0 ? (
          <EmptyState title="No exports yet" detail="Create your first ML-ready export above." />
        ) : (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Dataset</th>
                  <th>Format</th>
                  <th>Rows</th>
                  <th>Size</th>
                  <th>Created</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {exportsList.map((ex) => (
                  <tr key={ex.export_id}>
                    <td style={{ fontWeight: 600 }}>{friendlyDatasetName(ex.dataset_id)}</td>
                    <td className="mono">{ex.export_format.toUpperCase()}</td>
                    <td className="mono">{formatNumber(ex.row_count)}</td>
                    <td className="mono">{formatBytes(ex.size_bytes)}</td>
                    <td style={{ color: 'var(--ink-muted)' }}>{formatDate(ex.created_at)}</td>
                    <td>
                      <a className="btn btn-sm" href={api.exportDownloadUrl(ex.export_id)} download>
                        <Download size={13} /> Download
                      </a>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
