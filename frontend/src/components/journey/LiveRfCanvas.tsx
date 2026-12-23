import React, { useEffect, useRef } from 'react'

/**
 * Realistic, Retina-sharp 2D Canvas RF Channel Oscilloscope & SignalTrust Gate.
 * Renders continuous Re(h) & Im(h) multipath fading waveforms with occasional
 * realistic fault events (impulse spikes / NaN dropouts) intercepted at the gate.
 */
export function LiveRfCanvas({ paused = false }: { paused?: boolean }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    let rafId = 0
    let phase = 0

    const renderFrame = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2)
      const w = Math.max(320, canvas.clientWidth || canvas.parentElement?.clientWidth || 520)
      const h = 240
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr)
        canvas.height = Math.round(h * dpr)
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

      // Clean white instrument surface
      ctx.fillStyle = '#ffffff'
      ctx.fillRect(0, 0, w, h)

      const padL = 44
      const padR = 16
      const padT = 22
      const padB = 28
      const pw = w - padL - padR
      const ph = h - padT - padB
      const midY = padT + ph / 2
      const gateX = padL + pw * 0.64

      // Fine instrument graticule
      ctx.strokeStyle = '#efefef'
      ctx.lineWidth = 1
      for (let i = 0; i <= 4; i++) {
        const y = padT + (ph * i) / 4
        ctx.beginPath()
        ctx.moveTo(padL, y)
        ctx.lineTo(padL + pw, y)
        ctx.stroke()
      }
      for (let i = 0; i <= 8; i++) {
        const x = padL + (pw * i) / 8
        ctx.beginPath()
        ctx.moveTo(x, padT)
        ctx.lineTo(x, padT + ph)
        ctx.stroke()
      }

      // Outer plot frame
      ctx.strokeStyle = '#e5e5e5'
      ctx.strokeRect(padL, padT, pw, ph)

      // +/- 3 sigma SignalTrust threshold lines (subtle dashed)
      const threshOffset = ph * 0.34
      ctx.save()
      ctx.setLineDash([3, 3])
      ctx.strokeStyle = '#d4d4d4'
      ctx.beginPath()
      ctx.moveTo(padL, midY - threshOffset)
      ctx.lineTo(padL + pw, midY - threshOffset)
      ctx.moveTo(padL, midY + threshOffset)
      ctx.lineTo(padL + pw, midY + threshOffset)
      ctx.stroke()
      ctx.restore()

      // Left Y-axis labels
      ctx.fillStyle = '#737373'
      ctx.font = '10px "JetBrains Mono", monospace'
      ctx.textAlign = 'right'
      ctx.fillText('+1.0', padL - 6, padT + 10)
      ctx.fillText('0.0', padL - 6, midY + 3)
      ctx.fillText('-1.0', padL - 6, padT + ph - 2)

      // SignalTrust Gate vertical divider
      ctx.fillStyle = '#fafafa'
      ctx.fillRect(gateX, padT + 1, pw - (gateX - padL) - 1, ph - 2)
      ctx.strokeStyle = '#2563eb'
      ctx.lineWidth = 1.25
      ctx.beginPath()
      ctx.moveTo(gateX, padT)
      ctx.lineTo(gateX, padT + ph)
      ctx.stroke()

      ctx.fillStyle = '#2563eb'
      ctx.font = '600 9.5px "JetBrains Mono", monospace'
      ctx.textAlign = 'center'
      ctx.fillText('SIGNALTRUST GATE', gateX, padT - 7)

      // Multi-tone multipath Rayleigh-like channel waveform
      const sampleVal = (xNorm: number, t: number) => {
        const u = xNorm * 14 - t
        return (
          0.42 * Math.sin(u * 1.3 + 0.4) +
          0.26 * Math.sin(u * 2.9 - 1.1) +
          0.16 * Math.cos(u * 5.1 + 0.7)
        )
      }
      const sampleImag = (xNorm: number, t: number) => {
        const u = xNorm * 14 - t
        return (
          0.40 * Math.cos(u * 1.3 + 0.4) +
          0.25 * Math.sin(u * 2.9 + 0.5) -
          0.15 * Math.sin(u * 5.1 - 0.3)
        )
      }

      // Periodic realistic fault window travelling toward the gate (on the raw side x < gateX)
      const faultCycle = (phase * 0.22) % 1.0
      const faultXNorm = faultCycle * 0.62 // moves from 0 -> gateX

      // 1) Draw Im(h) in restrained blue
      ctx.strokeStyle = '#2563eb'
      ctx.lineWidth = 1.2
      ctx.beginPath()
      const steps = 220
      for (let i = 0; i <= steps; i++) {
        const xNorm = i / steps
        const x = padL + xNorm * pw
        let val = sampleImag(xNorm, phase)
        // Clean output side (x > gateX) never shows raw faults
        const distFault = Math.abs(xNorm - faultXNorm)
        if (x < gateX && distFault < 0.014) {
          val = 0.92 * Math.sign(val || 1)
        }
        const y = midY - val * (ph * 0.42)
        if (i === 0) ctx.moveTo(x, y)
        else ctx.lineTo(x, y)
      }
      ctx.stroke()

      // 2) Draw Re(h) in crisp #171717 ink (with NaN dropout / spike on raw side)
      ctx.strokeStyle = '#171717'
      ctx.lineWidth = 1.6
      ctx.beginPath()
      let penDown = false
      for (let i = 0; i <= steps; i++) {
        const xNorm = i / steps
        const x = padL + xNorm * pw
        const distFault = Math.abs(xNorm - faultXNorm)
        // NaN gap right behind spike on raw side
        if (x < gateX && distFault < 0.012) {
          penDown = false
          continue
        }
        let val = sampleVal(xNorm, phase)
        if (x < gateX && distFault >= 0.012 && distFault < 0.022) {
          val = -0.95
        }
        const y = midY - val * (ph * 0.42)
        if (!penDown) {
          ctx.moveTo(x, y)
          penDown = true
        } else {
          ctx.lineTo(x, y)
        }
      }
      ctx.stroke()

      // Highlight intercepted fault marker on raw side
      if (faultXNorm > 0.04 && faultXNorm < 0.62) {
        const fx = padL + faultXNorm * pw
        ctx.strokeStyle = '#b91c1c'
        ctx.fillStyle = 'rgba(185, 28, 28, 0.08)'
        ctx.fillRect(fx - 8, padT + 4, 16, ph - 8)
        ctx.fillStyle = '#b91c1c'
        ctx.font = '600 9px "JetBrains Mono", monospace'
        ctx.textAlign = 'center'
        ctx.fillText('NaN/Spike', fx, padT + ph - 8)
      }

      // Zone captions at bottom
      ctx.fillStyle = '#737373'
      ctx.font = '10px "JetBrains Mono", monospace'
      ctx.textAlign = 'left'
      ctx.fillText(`RAW RF STREAM · SAMPLE #${Math.floor(phase * 120)}`, padL, h - 8)
      ctx.fillStyle = '#15803d'
      ctx.textAlign = 'right'
      ctx.fillText('VALIDATED PARQUET STREAM', padL + pw, h - 8)

      if (!paused) {
        phase += 0.048
        rafId = window.requestAnimationFrame(renderFrame)
      }
    }

    renderFrame()
    return () => {
      if (rafId) window.cancelAnimationFrame(rafId)
    }
  }, [paused])

  return (
    <canvas
      ref={canvasRef}
      style={{ width: '100%', height: 240, display: 'block' }}
      aria-label="Live real-time RF channel waveform monitor showing raw signal faults intercepted by the SignalTrust gate"
    />
  )
}
