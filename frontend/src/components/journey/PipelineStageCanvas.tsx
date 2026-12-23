import React, { useEffect, useRef } from 'react'

/**
 * Stage-synchronized 2D Canvas visualization for the 5 Tower-to-Trust stages:
 *  0: 3GPP OFDM Time-Frequency Resource Grid (64 subcarriers x 14 symbols)
 *  1: Corrupted OFDM Grid & Waveform Faults (NaN holes, impulsive spikes, duplicates)
 *  2: Lossless Complex (Re, Im) Decomposition Stream
 *  3: SignalTrust +/-3sigma Statistical Isolation Gate
 *  4: Clean Validated Columnar Output Stream
 */
export function PipelineStageCanvas({
  stageIdx,
  paused,
}: {
  stageIdx: number
  paused: boolean
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    let rafId = 0
    let t = 0

    const draw = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2)
      const w = Math.max(320, canvas.clientWidth || canvas.parentElement?.clientWidth || 840)
      const h = 164
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr)
        canvas.height = Math.round(h * dpr)
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx.fillStyle = '#ffffff'
      ctx.fillRect(0, 0, w, h)

      const padL = 16
      const padR = 16
      const padT = 24
      const padB = 22
      const pw = w - padL - padR
      const ph = h - padT - padB

      ctx.font = '600 10px "JetBrains Mono", monospace'
      ctx.fillStyle = '#737373'
      ctx.textAlign = 'left'

      if (stageIdx === 0 || stageIdx === 1) {
        // Real 3GPP OFDM Time-Frequency Channel Gain Matrix (28 subcarriers x 14 symbols)
        const cols = 36
        const rows = 10
        const cw = pw / cols
        const ch = ph / rows

        ctx.fillText(
          stageIdx === 0
            ? 'LIVE 3GPP OFDM RESOURCE GRID · |H(f, t)| CHANNEL RESPONSE'
            : 'CORRUPTED OBSERVATIONS · NaN HOLES, SPIKES & DUPLICATE FRAMES',
          padL,
          14,
        )

        for (let c = 0; c < cols; c++) {
          for (let r = 0; r < rows; r++) {
            const x = padL + c * cw
            const y = padT + r * ch
            // Realistic frequency-selective fading pattern
            const mag =
              0.5 +
              0.3 * Math.sin(c * 0.35 - t * 1.1 + r * 0.4) +
              0.2 * Math.cos(r * 0.9 + c * 0.18 + t * 0.7)

            if (stageIdx === 1) {
              // Deterministic fault cells: NaN hole, impulsive spike, duplicate stripe
              if ((c === 9 && (r === 3 || r === 4)) || (c === 23 && r === 6)) {
                ctx.fillStyle = '#fef2f2'
                ctx.fillRect(x + 1, y + 1, cw - 2, ch - 2)
                ctx.strokeStyle = '#b91c1c'
                ctx.strokeRect(x + 1, y + 1, cw - 2, ch - 2)
                continue
              }
              if (c === 16 && r >= 1 && r <= 7) {
                ctx.fillStyle = '#b45309'
                ctx.fillRect(x + 1, y + 1, cw - 2, ch - 2)
                continue
              }
              if (c === 30 || c === 31) {
                ctx.fillStyle = '#525252'
                ctx.fillRect(x + 1, y + 1, cw - 2, ch - 2)
                continue
              }
            }

            const alpha = Math.max(0.08, Math.min(0.85, mag))
            ctx.fillStyle = `rgba(37, 99, 235, ${alpha.toFixed(2)})`
            ctx.fillRect(x + 1, y + 1, cw - 2, ch - 2)
          }
        }
        ctx.fillStyle = '#737373'
        ctx.font = '10px "JetBrains Mono", monospace'
        ctx.fillText('OFDM Symbols (time) →', padL, h - 6)
        ctx.textAlign = 'right'
        ctx.fillText(stageIdx === 1 ? 'Red: NaN/Inf · Amber: Spike · Dark: Duplicate' : 'Subcarriers (freq) ↑', padL + pw, h - 6)
      } else if (stageIdx === 2) {
        // Lossless Complex (h_real, h_imag) dual-channel decomposition
        ctx.fillText('LOSSLESS COMPLEX DECOMPOSITION · h(t) → (h_real, h_imag) FLOAT64', padL, 14)
        const midY1 = padT + ph * 0.28
        const midY2 = padT + ph * 0.74
        ctx.strokeStyle = '#e5e5e5'
        ctx.beginPath()
        ctx.moveTo(padL, midY1)
        ctx.lineTo(padL + pw, midY1)
        ctx.moveTo(padL, midY2)
        ctx.lineTo(padL + pw, midY2)
        ctx.stroke()

        const drawWave = (cy: number, color: string, offset: number, label: string) => {
          ctx.strokeStyle = color
          ctx.lineWidth = 1.5
          ctx.beginPath()
          for (let i = 0; i <= 180; i++) {
            const xn = i / 180
            const x = padL + xn * pw
            const v = 0.55 * Math.sin(xn * 12 - t * 1.4 + offset) + 0.3 * Math.cos(xn * 23 - t * 0.8)
            const y = cy - v * (ph * 0.18)
            if (i === 0) ctx.moveTo(x, y)
            else ctx.lineTo(x, y)
          }
          ctx.stroke()
          ctx.fillStyle = color
          ctx.textAlign = 'left'
          ctx.fillText(label, padL + 4, cy - ph * 0.16)
        }
        drawWave(midY1, '#171717', 0, 'h_real (In-Phase)')
        drawWave(midY2, '#2563eb', 1.57, 'h_imag (Quadrature)')
      } else if (stageIdx === 3) {
        // SignalTrust +/- 3 sigma statistical inspection gate
        ctx.fillText('SIGNALTRUST VALIDATION GATE · STATISTICAL BOUNDS & QUARANTINE ROUTING', padL, 14)
        const midY = padT + ph * 0.45
        const gateX = padL + pw * 0.55
        const band = ph * 0.28

        // Valid band shading
        ctx.fillStyle = '#f7f7f7'
        ctx.fillRect(padL, midY - band, pw, band * 2)
        ctx.strokeStyle = '#d4d4d4'
        ctx.setLineDash([3, 3])
        ctx.beginPath()
        ctx.moveTo(padL, midY - band)
        ctx.lineTo(padL + pw, midY - band)
        ctx.moveTo(padL, midY + band)
        ctx.lineTo(padL + pw, midY + band)
        ctx.stroke()
        ctx.setLineDash([])

        // Gate line
        ctx.strokeStyle = '#2563eb'
        ctx.lineWidth = 1.5
        ctx.beginPath()
        ctx.moveTo(gateX, padT)
        ctx.lineTo(gateX, padT + ph)
        ctx.stroke()

        // Animated sample points passing or deflected to quarantine
        for (let k = 0; k < 28; k++) {
          const prog = ((k / 28) + t * 0.16) % 1
          const x = padL + prog * pw
          const isBad = k % 7 === 0
          let y = midY + Math.sin(k * 1.9) * (band * 0.68)
          if (isBad) {
            // Deflect downward to quarantine after gateX
            y = prog < 0.55 ? midY - band * 1.25 : midY + band * 1.35
          }
          ctx.fillStyle = isBad ? '#b91c1c' : prog > 0.55 ? '#15803d' : '#171717'
          ctx.beginPath()
          ctx.arc(x, y, 3, 0, Math.PI * 2)
          ctx.fill()
        }

        ctx.fillStyle = '#15803d'
        ctx.textAlign = 'right'
        ctx.fillText('VALID → SILVER PARQUET', padL + pw, midY - band - 5)
        ctx.fillStyle = '#b91c1c'
        ctx.fillText('OUTLIER / NaN → QUARANTINE', padL + pw, padT + ph - 2)
      } else {
        // Stage 4: Clean validated columnar Parquet partitions + smooth output
        ctx.fillText('TRUSTED OUTPUT · ZSTD PARQUET PARTITIONS & DUCKDB ANALYTICAL READY', padL, 14)
        const cols = 5
        const gap = 10
        const bw = (pw - gap * (cols - 1)) / cols
        const labels = ['sample_id', 'snr_db', 'h_real', 'h_imag', 'h_power_db']
        for (let i = 0; i < cols; i++) {
          const x = padL + i * (bw + gap)
          ctx.fillStyle = '#f7f7f7'
          ctx.fillRect(x, padT + 4, bw, ph - 10)
          ctx.strokeStyle = '#e5e5e5'
          ctx.strokeRect(x, padT + 4, bw, ph - 10)

          ctx.fillStyle = '#171717'
          ctx.fillRect(x, padT + 4, bw, 20)
          ctx.fillStyle = '#ffffff'
          ctx.font = '600 9.5px "JetBrains Mono", monospace'
          ctx.textAlign = 'center'
          ctx.fillText(labels[i], x + bw / 2, padT + 17)

          // Clean row stripes pulsing subtly to show active write/read
          for (let r = 0; r < 4; r++) {
            const ry = padT + 30 + r * 18
            const activeRow = Math.floor((t * 3) % 4) === r
            ctx.fillStyle = activeRow ? '#eff6ff' : '#ffffff'
            ctx.fillRect(x + 4, ry, bw - 8, 13)
            ctx.strokeStyle = activeRow ? '#bfdbfe' : '#e5e5e5'
            ctx.strokeRect(x + 4, ry, bw - 8, 13)
          }
        }
      }

      if (!paused) {
        t += 0.032
        rafId = window.requestAnimationFrame(draw)
      }
    }

    draw()
    return () => {
      if (rafId) window.cancelAnimationFrame(rafId)
    }
  }, [stageIdx, paused])

  return (
    <canvas
      ref={canvasRef}
      style={{ width: '100%', height: 164, display: 'block' }}
      aria-label="Live stage visualization"
    />
  )
}
