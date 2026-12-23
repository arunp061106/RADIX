import React, { useState } from 'react'

export interface IqPoint {
  re: number
  im: number
  snr_db: number | null
  power_db: number | null
}

export interface RejectedIqPoint {
  re: number | null
  im: number | null
  reason: string
  non_finite: boolean
}

interface IqHoverInfo {
  xPct: number
  yPct: number
  idx: number
  status: 'Valid' | 'Quarantined'
  re: string
  im: string
  mag: string
  powerDb: string
  snrDb: string
  reason?: string
}

/** Static, crisp complex I/Q plane plot (Re(h) vs Im(h)) with interactive per-point hover card. */
export function IqConstellationPlot({
  points,
  rejectedPoints,
}: {
  points: IqPoint[]
  rejectedPoints: RejectedIqPoint[]
}) {
  const [hover, setHover] = useState<IqHoverInfo | null>(null)
  const W = 560
  const H = 300
  const pad = { l: 48, r: 20, t: 18, b: 36 }
  const pw = W - pad.l - pad.r
  const ph = H - pad.t - pad.b

  const mags = points.map((p) => Math.max(Math.abs(p.re), Math.abs(p.im))).sort((a, b) => a - b)
  const p99 = mags.length ? mags[Math.min(mags.length - 1, Math.floor(mags.length * 0.99))] : 1.5
  const bound = Math.max(1.2, Math.ceil(p99 * 1.15 * 2) / 2)

  const size = Math.min(pw, ph)
  const cx = pad.l + pw / 2
  const cy = pad.t + ph / 2
  const scale = size / (2 * bound)

  const sx = (re: number) => cx + re * scale
  const sy = (im: number) => cy - im * scale

  const finiteRejected = rejectedPoints.filter((r) => !r.non_finite && r.re != null && r.im != null)
  const nonFiniteCount = rejectedPoints.filter((r) => r.non_finite).length
  const clippedRejected = finiteRejected.filter((r) => Math.abs(r.re!) > bound || Math.abs(r.im!) > bound).length

  const ticks = [-bound, -bound / 2, 0, bound / 2, bound]

  return (
    <div style={{ position: 'relative' }} onMouseLeave={() => setHover(null)}>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }} role="img" aria-label="Complex I/Q channel scatter plot">
        <rect x={cx - size / 2} y={cy - size / 2} width={size} height={size} fill="#fafbfc" stroke="#e5e5e5" />

        {ticks.map((t, i) => (
          <g key={i}>
            <line
              x1={sx(t)} y1={cy - size / 2}
              x2={sx(t)} y2={cy + size / 2}
              stroke={t === 0 ? '#d4d4d4' : '#f0f0f0'}
              strokeWidth={t === 0 ? 1.2 : 1}
            />
            <line
              x1={cx - size / 2} y1={sy(t)}
              x2={cx + size / 2} y2={sy(t)}
              stroke={t === 0 ? '#d4d4d4' : '#f0f0f0'}
              strokeWidth={t === 0 ? 1.2 : 1}
            />
            <text x={sx(t)} y={cy + size / 2 + 15} textAnchor="middle" fontSize="10" fill="#737373" fontFamily="JetBrains Mono, monospace">
              {t.toFixed(1)}
            </text>
            <text x={cx - size / 2 - 7} y={sy(t) + 3.5} textAnchor="end" fontSize="10" fill="#737373" fontFamily="JetBrains Mono, monospace">
              {t.toFixed(1)}
            </text>
          </g>
        ))}

        {bound >= 1.0 && (
          <>
            <circle cx={cx} cy={cy} r={scale * 1.0} fill="none" stroke="#a3a3a3" strokeDasharray="3 3" strokeWidth={1} />
            <text x={cx + scale * 0.72} y={cy - scale * 0.74} fontSize="9.5" fill="#737373" fontFamily="JetBrains Mono, monospace">
              |h| = 1
            </text>
          </>
        )}

        <text x={cx} y={H - 5} textAnchor="middle" fontSize="10.5" fill="#404040" fontWeight="500">
          In-Phase · Re(h)
        </text>
        <text x={14} y={cy} textAnchor="middle" fontSize="10.5" fill="#404040" fontWeight="500" transform={`rotate(-90 14 ${cy})`}>
          Quadrature · Im(h)
        </text>

        {points.map((p, idx) => {
          if (Math.abs(p.re) > bound || Math.abs(p.im) > bound) return null
          const x = sx(p.re)
          const y = sy(p.im)
          const isHovered = hover?.status === 'Valid' && hover.idx === idx
          return (
            <circle
              key={idx}
              cx={x}
              cy={y}
              r={isHovered ? 5 : 3}
              fill={isHovered ? '#2563eb' : '#0e7490'}
              fillOpacity={isHovered ? 1 : 0.62}
              stroke={isHovered ? '#171717' : 'none'}
              strokeWidth={isHovered ? 1.2 : 0}
              style={{ cursor: 'pointer' }}
              onMouseEnter={() => {
                const mag = Math.sqrt(p.re * p.re + p.im * p.im)
                const pdb = p.power_db != null ? p.power_db : 10 * Math.log10(Math.max(mag * mag, 1e-18))
                setHover({
                  xPct: (x / W) * 100,
                  yPct: (y / H) * 100,
                  idx,
                  status: 'Valid',
                  re: p.re.toFixed(4),
                  im: p.im.toFixed(4),
                  mag: mag.toFixed(4),
                  powerDb: `${pdb.toFixed(2)} dB`,
                  snrDb: p.snr_db != null ? `${p.snr_db} dB` : '—',
                })
              }}
            />
          )
        })}

        {finiteRejected.map((r, idx) => {
          const re = Math.max(-bound, Math.min(bound, r.re!))
          const im = Math.max(-bound, Math.min(bound, r.im!))
          const x = sx(re)
          const y = sy(im)
          const isHovered = hover?.status === 'Quarantined' && hover.idx === idx
          return (
            <g
              key={`r-${idx}`}
              style={{ cursor: 'pointer' }}
              onMouseEnter={() => {
                const mag = Math.sqrt(r.re! * r.re! + r.im! * r.im!)
                setHover({
                  xPct: (x / W) * 100,
                  yPct: (y / H) * 100,
                  idx,
                  status: 'Quarantined',
                  re: r.re!.toFixed(4),
                  im: r.im!.toFixed(4),
                  mag: mag.toFixed(4),
                  powerDb: `${(10 * Math.log10(Math.max(mag * mag, 1e-18))).toFixed(2)} dB`,
                  snrDb: '—',
                  reason: r.reason,
                })
              }}
            >
              <circle cx={x} cy={y} r={7} fill="transparent" />
              <line x1={x - 3.5} y1={y - 3.5} x2={x + 3.5} y2={y + 3.5} stroke="#b91c1c" strokeWidth={isHovered ? 2.4 : 1.6} />
              <line x1={x - 3.5} y1={y + 3.5} x2={x + 3.5} y2={y - 3.5} stroke="#b91c1c" strokeWidth={isHovered ? 2.4 : 1.6} />
            </g>
          )
        })}
      </svg>

      {hover && (
        <div
          style={{
            position: 'absolute',
            left: `${Math.min(72, Math.max(4, hover.xPct + 2))}%`,
            top: `${Math.min(65, Math.max(4, hover.yPct - 10))}%`,
            background: '#ffffff',
            border: '1px solid #171717',
            borderRadius: 3,
            padding: '8px 10px',
            boxShadow: '2px 2px 0 #e5e5e5',
            pointerEvents: 'none',
            zIndex: 10,
            minWidth: 185,
            fontSize: 11.5,
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4, gap: 10 }}>
            <span className="mono" style={{ fontWeight: 700, color: hover.status === 'Valid' ? '#15803d' : '#b91c1c' }}>
              {hover.status.toUpperCase()}
            </span>
            <span className="mono" style={{ fontSize: 10.5, color: '#737373' }}>#{hover.idx + 1}</span>
          </div>
          <div className="mono" style={{ color: '#171717' }}>Re(h): {hover.re}</div>
          <div className="mono" style={{ color: '#171717' }}>Im(h): {hover.im}</div>
          <div className="mono" style={{ color: '#404040' }}>|h|: {hover.mag} · {hover.powerDb}</div>
          <div className="mono" style={{ color: '#737373' }}>SNR: {hover.snrDb}</div>
          {hover.reason && (
            <div style={{ marginTop: 4, color: '#b91c1c', fontSize: 11 }}>Reason: {hover.reason}</div>
          )}
        </div>
      )}

      <div style={{ display: 'flex', gap: 16, alignItems: 'center', fontSize: 11.5, color: '#525252', paddingTop: 6, flexWrap: 'wrap' }}>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
          <span style={{ width: 8, height: 8, borderRadius: '50%', background: '#0e7490', opacity: 0.75 }} />
          Valid ({points.length} sampled · hover any point)
        </span>
        {rejectedPoints.length > 0 && (
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5, color: '#b91c1c' }}>
            <span style={{ fontWeight: 700, fontFamily: 'JetBrains Mono, monospace' }}>×</span>
            Quarantined ({rejectedPoints.length} total{nonFiniteCount ? `, ${nonFiniteCount} NaN/Inf` : ''}{clippedRejected ? `, ${clippedRejected} clipped` : ''})
          </span>
        )}
      </div>
    </div>
  )
}

/** Static, crisp channel power density plot (dB) with interactive per-bar hover card. */
export function PowerDensityChart({
  bins,
  p50Db,
  p95Db,
}: {
  bins: Array<{ bin_start: number; bin_end: number; bin_label: string; count: number }>
  p50Db: number | null | undefined
  p95Db: number | null | undefined
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null)

  if (!bins.length) {
    return <div className="empty-box" style={{ padding: 28 }}>No power distribution available for this dataset.</div>
  }
  const W = 420
  const H = 205
  const pad = { l: 38, r: 14, t: 18, b: 32 }
  const pw = W - pad.l - pad.r
  const ph = H - pad.t - pad.b
  const maxC = Math.max(...bins.map((b) => b.count), 1)
  const totalCount = Math.max(1, bins.reduce((acc, b) => acc + b.count, 0))
  const minX = bins[0].bin_start
  const maxX = bins[bins.length - 1].bin_end
  const spanX = Math.max(maxX - minX, 1e-6)
  const bw = pw / bins.length

  const mapX = (val: number) => pad.l + ((val - minX) / spanX) * pw
  const hoveredBin = hoverIdx != null ? bins[hoverIdx] : null

  return (
    <div style={{ position: 'relative' }} onMouseLeave={() => setHoverIdx(null)}>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }} role="img" aria-label="Channel power distribution in dB">
        {[0, 0.5, 1].map((frac) => {
          const y = pad.t + ph * (1 - frac)
          return (
            <g key={frac}>
              <line x1={pad.l} x2={W - pad.r} y1={y} y2={y} stroke="#f0f0f0" />
              <text x={pad.l - 6} y={y + 3.5} textAnchor="end" fontSize="9.5" fill="#737373" fontFamily="JetBrains Mono, monospace">
                {Math.round(maxC * frac)}
              </text>
            </g>
          )
        })}
        {bins.map((b, i) => {
          const bh = (b.count / maxC) * ph
          const isHovered = hoverIdx === i
          return (
            <rect
              key={i}
              x={pad.l + i * bw + 0.5}
              y={pad.t + ph - bh}
              width={Math.max(1, bw - 1.5)}
              height={bh}
              fill={isHovered ? '#2563eb' : '#171717'}
              fillOpacity={isHovered ? 0.92 : 0.76}
              style={{ cursor: 'pointer' }}
              onMouseEnter={() => setHoverIdx(i)}
            />
          )
        })}

        {p50Db != null && p50Db >= minX && p50Db <= maxX && (
          <g>
            <line x1={mapX(p50Db)} x2={mapX(p50Db)} y1={pad.t} y2={pad.t + ph} stroke="#2563eb" strokeWidth={1.4} strokeDasharray="3 2" />
            <text x={mapX(p50Db)} y={pad.t - 4} textAnchor="middle" fontSize="9.5" fill="#2563eb" fontFamily="JetBrains Mono, monospace" fontWeight="600">
              p50 {p50Db.toFixed(1)}dB
            </text>
          </g>
        )}
        {p95Db != null && p95Db >= minX && p95Db <= maxX && (
          <g>
            <line x1={mapX(p95Db)} x2={mapX(p95Db)} y1={pad.t} y2={pad.t + ph} stroke="#b45309" strokeWidth={1.2} strokeDasharray="2 2" />
            <text x={Math.min(W - pad.r - 18, mapX(p95Db))} y={pad.t - 4} textAnchor="middle" fontSize="9.5" fill="#b45309" fontFamily="JetBrains Mono, monospace" fontWeight="600">
              p95
            </text>
          </g>
        )}

        {[0, Math.floor(bins.length / 2), bins.length - 1].map((idx) => (
          <text
            key={idx}
            x={pad.l + idx * bw + bw / 2}
            y={H - 16}
            textAnchor="middle"
            fontSize="9.5"
            fill="#737373"
            fontFamily="JetBrains Mono, monospace"
          >
            {bins[idx].bin_start.toFixed(1)}
          </text>
        ))}
        <text x={pad.l + pw / 2} y={H - 2} textAnchor="middle" fontSize="10.5" fill="#404040" fontWeight="500">
          Instantaneous Channel Power (dB)
        </text>
      </svg>

      {hoveredBin && hoverIdx != null && (
        <div
          style={{
            position: 'absolute',
            left: `${Math.min(62, Math.max(8, ((pad.l + hoverIdx * bw) / W) * 100))}%`,
            top: 24,
            background: '#ffffff',
            border: '1px solid #171717',
            borderRadius: 3,
            padding: '7px 10px',
            boxShadow: '2px 2px 0 #e5e5e5',
            pointerEvents: 'none',
            zIndex: 10,
            fontSize: 11.5,
          }}
        >
          <div className="mono" style={{ fontWeight: 700, color: '#171717' }}>
            {hoveredBin.bin_start.toFixed(2)} to {hoveredBin.bin_end.toFixed(2)} dB
          </div>
          <div className="mono" style={{ color: '#2563eb' }}>
            {hoveredBin.count.toLocaleString()} samples ({((hoveredBin.count / totalCount) * 100).toFixed(1)}%)
          </div>
        </div>
      )}
    </div>
  )
}

/** Flat horizontal inline score bar. */
export function InlineScoreBar({ score }: { score: number | null | undefined }) {
  const val = Math.max(0, Math.min(100, score ?? 0))
  const color = val >= 85 ? '#15803d' : val >= 65 ? '#b45309' : '#b91c1c'
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 100 }}>
      <div style={{ flex: 1, height: 5, background: '#e5e5e5', borderRadius: 2, overflow: 'hidden' }}>
        <div style={{ width: `${val}%`, height: '100%', background: color }} />
      </div>
      <span className="mono" style={{ width: 32, textAlign: 'right', fontWeight: 600, color }}>
        {score != null ? val.toFixed(0) : '—'}
      </span>
    </div>
  )
}
