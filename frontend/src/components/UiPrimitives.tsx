import React from 'react'

export function formatBytes(bytes: number | null | undefined): string {
  if (!bytes || bytes <= 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB']
  const i = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)))
  return `${(bytes / Math.pow(1024, i)).toFixed(i === 0 ? 0 : 1)} ${units[i]}`
}

export function formatNumber(n: number | null | undefined): string {
  if (n === null || n === undefined || Number.isNaN(n)) return '—'
  return n.toLocaleString()
}

export function formatCompact(n: number | null | undefined): string {
  if (n === null || n === undefined || Number.isNaN(n)) return '—'
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`
  if (n >= 10_000) return `${(n / 1_000).toFixed(1)}k`
  return n.toLocaleString()
}

export function formatDate(iso: string | null | undefined): string {
  if (!iso) return '—'
  try {
    return new Date(iso).toLocaleDateString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })
  } catch {
    return iso
  }
}

export function friendlyDatasetName(datasetId: string): string {
  return datasetId
    .replace(/^(silver_|raw_|gold_|rejected_)/, '')
    .replace(/_seed\d+$/, '')
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase())
}

export function friendlyDimension(dim: string): string {
  const map: Record<string, string> = {
    completeness: 'No missing data',
    validity: 'Valid values',
    consistency: 'Consistent signal',
    uniqueness: 'No duplicates',
    temporal_integrity: 'Valid timestamps',
    metadata_integrity: 'Complete metadata',
  }
  return map[dim] || dim.replace(/_/g, ' ')
}

export function OriginChip({ origin }: { origin: string | null | undefined }) {
  const o = (origin || '').toLowerCase()
  if (o === 'synthetic_simulation') return <span className="pill pill-blue">Simulated · Sionna</span>
  if (o === 'aerial_test_vector') return <span className="pill pill-violet">Aerial HDF5</span>
  if (o === 'external_measurement') return <span className="pill pill-green">Real RF</span>
  return <span className="pill pill-gray">Uploaded File</span>
}

export function ReadinessPill({ status }: { status: string | null | undefined }) {
  const s = (status || '').toLowerCase()
  if (s === 'ready' || s === 'completed' || s === 'passed' || s === 'exported') {
    return <span className="pill pill-green">Ready</span>
  }
  if (s === 'ready_with_warnings' || s === 'completed_with_warnings' || s === 'warning') {
    return <span className="pill pill-amber">Warnings</span>
  }
  if (s === 'overridden' || s === 'exported_with_override') {
    return <span className="pill pill-amber">Overridden</span>
  }
  if (s === 'blocked' || s === 'failed' || s === 'critical' || s === 'interrupted') {
    return <span className="pill pill-red">Blocked</span>
  }
  if (s === 'info') {
    return <span className="pill pill-blue">Info</span>
  }
  return <span className="pill pill-gray">{s.replace(/_/g, ' ') || 'Unknown'}</span>
}

export function ScoreRing({ score, size = 48 }: { score: number | null | undefined; size?: number }) {
  const val = Math.max(0, Math.min(100, score ?? 0))
  const r = (size - 6) / 2
  const circ = 2 * Math.PI * r
  const offset = circ - (val / 100) * circ
  const color = val >= 85 ? '#15803d' : val >= 65 ? '#b45309' : '#b91c1c'
  return (
    <div style={{ position: 'relative', width: size, height: size, flexShrink: 0 }}>
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} style={{ transform: 'rotate(-90deg)' }}>
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="#e4e7ec" strokeWidth={5} />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          fill="none"
          stroke={color}
          strokeWidth={5}
          strokeDasharray={circ}
          strokeDashoffset={offset}
          strokeLinecap="round"
        />
      </svg>
      <div
        style={{
          position: 'absolute',
          inset: 0,
          display: 'grid',
          placeItems: 'center',
          fontSize: size >= 52 ? 14 : 12,
          fontWeight: 700,
          color: '#101828',
          fontVariantNumeric: 'tabular-nums',
        }}
      >
        {score != null ? Math.round(val) : '—'}
      </div>
    </div>
  )
}

export function EmptyState({ title, detail, action }: { title: string; detail: string; action?: React.ReactNode }) {
  return (
    <div className="empty-box">
      <div className="empty-title">{title}</div>
      <p style={{ margin: '0 0 14px', fontSize: 13.5 }}>{detail}</p>
      {action}
    </div>
  )
}
