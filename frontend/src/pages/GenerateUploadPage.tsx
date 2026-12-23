import React, { useRef, useState } from 'react'
import { CheckCircle2, Sparkles, UploadCloud } from 'lucide-react'
import { api } from '../services/api'
import type { NavPage } from '../App'
import { formatNumber } from '../components/UiPrimitives'

const SIM_PRESETS = [
  { id: '3gpp_tdl_ofdm', title: '3GPP TDL-A Channel', sub: 'Standard multipath fading (3.5 GHz)' },
  { id: '3gpp_umi_ofdm_cdl', title: '3GPP CDL-B MIMO', sub: '2×2 antenna spatial channel (3.5 GHz)' },
  { id: 'ray_tracing_street_canyon', title: '3D Ray Tracing (Sionna RT)', sub: 'Site-specific urban canyon (OptiX CUDA)' },
  { id: '6g_subthz_cdl_c', title: '6G mmWave CDL-C', sub: 'High-frequency NLOS (28 GHz)' },
]

const SIZE_PRESETS = [
  { label: 'Small', batch: 2, snr: [0, 5, 10] },
  { label: 'Medium', batch: 4, snr: [-5, 0, 5, 10, 15] },
  { label: 'Large', batch: 8, snr: [-5, 0, 5, 10, 15, 20] },
]

export function GenerateUploadPage({ onNavigate }: { onNavigate: (page: NavPage, datasetId?: string) => void }) {
  const [scenario, setScenario] = useState('3gpp_tdl_ofdm')
  const [sizeIdx, setSizeIdx] = useState(1)
  const [seed, setSeed] = useState(42)
  const [injectFaults, setInjectFaults] = useState(false)
  const [simBusy, setSimBusy] = useState(false)

  const [file, setFile] = useState<File | null>(null)
  const [dragOver, setDragOver] = useState(false)
  const [label, setLabel] = useState('')
  const [upBusy, setUpBusy] = useState(false)
  const fileRef = useRef<HTMLInputElement>(null)

  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<{ title: string; detail: string; datasetId?: string } | null>(null)

  const runSimulation = async () => {
    setSimBusy(true)
    setError(null)
    setResult(null)
    try {
      const sz = SIZE_PRESETS[sizeIdx]
      const res = await api.runExperiment({
        scenario_id: scenario,
        seed: Number(seed),
        batch_size: sz.batch,
        snr_db_values: sz.snr,
        device: 'auto',
        auto_run_pipeline: true,
        inject_faults: injectFaults,
      })
      const m = res.manifest as { record_count?: number; device_used?: string; execution_time_s?: number }
      const pipe = res.pipeline_result as { silver_dataset?: { dataset_id?: string }; quality_report?: { overall_score?: number; rejected_records?: number } } | null
      setResult({
        title: `Generated ${formatNumber(m.record_count ?? 0)} wireless samples in ${m.execution_time_s}s`,
        detail: `Ran on ${m.device_used} · Quality score ${pipe?.quality_report?.overall_score ?? '—'}/100 · ${pipe?.quality_report?.rejected_records ?? 0} bad rows.`,
        datasetId: pipe?.silver_dataset?.dataset_id,
      })
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setSimBusy(false)
    }
  }

  const uploadFile = async () => {
    if (!file) return
    setUpBusy(true)
    setError(null)
    setResult(null)
    try {
      const fd = new FormData()
      fd.append('file', file)
      fd.append('source_type', 'auto')
      if (label.trim()) fd.append('dataset_name', label.trim())
      fd.append('allow_duplicate_file', 'true')
      const res = await api.uploadDataset(fd)
      const ing = res.ingestion as { rows_received?: number; rows_rejected?: number; duration_s?: number }
      const silver = res.silver_dataset as { dataset_id?: string }
      const rep = res.quality_report as { overall_score?: number }
      setResult({
        title: `Checked ${formatNumber(ing.rows_received ?? 0)} rows from ${file.name}`,
        detail: `Finished in ${ing.duration_s?.toFixed(2)}s · Quality score ${rep?.overall_score ?? '—'}/100 · ${ing.rows_rejected ?? 0} bad rows separated.`,
        datasetId: silver?.dataset_id,
      })
      setFile(null)
      setLabel('')
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setUpBusy(false)
    }
  }

  return (
    <div>
      <div className="page-head">
        <div>
          <h1 className="page-title">Generate or Upload Data</h1>
          <p className="page-desc">
            Create synthetic 3GPP channels on your RTX GPU with Sionna, or drop in an existing wireless dataset to validate it.
          </p>
        </div>
      </div>

      {error && <div className="notice notice-err">{error}</div>}
      {result && (
        <div className="notice notice-ok" style={{ justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <CheckCircle2 size={18} />
            <div>
              <div style={{ fontWeight: 600 }}>{result.title}</div>
              <div style={{ fontSize: 13 }}>{result.detail}</div>
            </div>
          </div>
          {result.datasetId && (
            <div style={{ display: 'flex', gap: 8 }}>
              <button className="btn btn-sm" onClick={() => onNavigate('quality', result.datasetId)}>View Quality</button>
              <button className="btn btn-sm btn-primary" onClick={() => onNavigate('results')}>Go to Results</button>
            </div>
          )}
        </div>
      )}

      <div className="grid-2">
        {/* Card 1: Generate with Sionna */}
        <div className="card" style={{ marginBottom: 0, display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div>
            <h2 className="card-title">Generate Synthetic RF Data (Sionna)</h2>
            <p className="card-sub">Automatically labeled as simulated — runs on CUDA when available.</p>
          </div>

          <div className="choice-grid">
            {SIM_PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                className={`choice-card ${scenario === p.id ? 'selected' : ''}`}
                onClick={() => setScenario(p.id)}
              >
                <div className="choice-title">{p.title}</div>
                <div className="choice-sub">{p.sub}</div>
              </button>
            ))}
          </div>

          <div style={{ display: 'flex', gap: 14, alignItems: 'flex-end', flexWrap: 'wrap' }}>
            <div className="field" style={{ marginBottom: 0 }}>
              <label>Dataset Size</label>
              <div className="seg-row">
                {SIZE_PRESETS.map((s, i) => (
                  <button key={s.label} type="button" className={`seg-btn ${sizeIdx === i ? 'active' : ''}`} onClick={() => setSizeIdx(i)}>
                    {s.label}
                  </button>
                ))}
              </div>
            </div>
            <div className="field" style={{ marginBottom: 0, width: 120 }}>
              <label htmlFor="simple-seed">Random Seed</label>
              <input id="simple-seed" type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} />
            </div>
          </div>

          <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12.5, color: 'var(--ink-2)', cursor: 'pointer' }}>
            <input type="checkbox" checked={injectFaults} onChange={(e) => setInjectFaults(e.target.checked)} />
            Inject sample RF errors (NaN, Inf, extreme spike, bad SNR) to test SignalTrust detection
          </label>

          <div style={{ marginTop: 'auto', paddingTop: 6 }}>
            <button className="btn btn-primary" style={{ width: '100%' }} onClick={runSimulation} disabled={simBusy}>
              <Sparkles size={15} /> {simBusy ? 'Generating on Sionna…' : 'Run Simulation & Check Quality'}
            </button>
          </div>
        </div>

        {/* Card 2: Upload file */}
        <div className="card" style={{ marginBottom: 0, display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div>
            <h2 className="card-title">Upload Your Own File</h2>
            <p className="card-sub">Supports CSV, Parquet, NumPy (.npy/.npz), JSON, and NVIDIA Aerial HDF5 (.h5).</p>
          </div>

          <div
            className={`dropzone ${dragOver ? 'dragover' : ''}`}
            onClick={() => fileRef.current?.click()}
            onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault()
              setDragOver(false)
              if (e.dataTransfer.files?.[0]) setFile(e.dataTransfer.files[0])
            }}
          >
            <input
              ref={fileRef}
              type="file"
              accept=".csv,.parquet,.npz,.npy,.h5,.hdf5,.json"
              style={{ display: 'none' }}
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            />
            <UploadCloud size={28} style={{ color: '#667085', marginBottom: 8 }} />
            <div style={{ fontWeight: 600, color: 'var(--ink)' }}>
              {file ? file.name : 'Click to choose a file or drag it here'}
            </div>
            <div style={{ fontSize: 12.5, color: 'var(--ink-muted)', marginTop: 4 }}>
              {file ? `${(file.size / 1024).toFixed(1)} KB selected` : 'Your original file is never modified'}
            </div>
          </div>

          <div className="field" style={{ marginBottom: 0 }}>
            <label htmlFor="up-name">Short Label (optional)</label>
            <input id="up-name" type="text" value={label} onChange={(e) => setLabel(e.target.value)} placeholder="e.g. lab_capture_run1" />
          </div>

          <div style={{ marginTop: 'auto', paddingTop: 6 }}>
            <button className="btn btn-primary" style={{ width: '100%' }} onClick={uploadFile} disabled={!file || upBusy}>
              {upBusy ? 'Validating file…' : 'Upload & Run Quality Check'}
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
