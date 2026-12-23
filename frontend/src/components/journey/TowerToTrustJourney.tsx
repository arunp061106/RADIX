import React, { useEffect, useState } from 'react'
import { ArrowLeft, ArrowRight, Pause, Play, RotateCcw } from 'lucide-react'
import type { DatasetRecord, ExperimentRecord, OverviewStats, SignalTrustReport } from '../../types/api'
import type { NavPage } from '../../App'
import { formatNumber } from '../UiPrimitives'
import { PipelineStageCanvas } from './PipelineStageCanvas'
import { RobotNarrator, type RobotMood } from './RobotNarrator'

interface PacketExample {
  id: string
  kind: 'valid' | 'invalid' | 'missing' | 'duplicate' | 'metadata'
  label: string
  snr: string
  hReal: string
  hImag: string
  status: string
  explanation: string
}

const SAMPLE_PACKETS: PacketExample[] = [
  {
    id: 'RF-2041',
    kind: 'valid',
    label: 'Valid observation',
    snr: '15 dB',
    hReal: '0.684',
    hImag: '-0.312',
    status: 'Passed all checks',
    explanation: 'Finite complex channel coefficient within expected bounds with consistent metadata.',
  },
  {
    id: 'RF-2048',
    kind: 'invalid',
    label: 'Invalid value',
    snr: '15 dB',
    hReal: 'NaN',
    hImag: '0.42',
    status: 'Invalid numerical value',
    explanation: 'A NaN or Inf component can break loss functions and silently corrupt ML training.',
  },
  {
    id: 'RF-2053',
    kind: 'missing',
    label: 'Missing field',
    snr: 'null',
    hReal: '0.512',
    hImag: '0.198',
    status: 'Missing measurement',
    explanation: 'Missing SNR metadata prevents comparing channel quality across signal conditions.',
  },
  {
    id: 'RF-2041',
    kind: 'duplicate',
    label: 'Duplicate record',
    snr: '15 dB',
    hReal: '0.684',
    hImag: '-0.312',
    status: 'Duplicate observation',
    explanation: 'Repeated sample IDs skew summary statistics and can cause train/test leakage.',
  },
  {
    id: 'RF-2067',
    kind: 'metadata',
    label: 'Metadata mismatch',
    snr: '10 dB',
    hReal: '-0.291',
    hImag: '0.734',
    status: 'Inconsistent metadata',
    explanation: 'Observation references an unknown experiment ID that disagrees with the manifest.',
  },
]

const STAGES = [
  { key: 'origin', num: '01.', label: 'Data Origin' },
  { key: 'problem', num: '02.', label: 'Quality Problems' },
  { key: 'process', num: '03.', label: 'RADIX Processing' },
  { key: 'validate', num: '04.', label: 'SignalTrust' },
  { key: 'output', num: '05.', label: 'Trusted Output' },
]

const PROC_NODES: Array<{ key: string; title: string; role: string; nav: NavPage; actionLabel: string }> = [
  {
    key: 'ingest',
    title: '1. Ingestion',
    role: 'Reads Sionna NPZ, CSV, Parquet, NumPy, JSON, or Aerial HDF5 files, assigns a unique ingestion ID, hashes raw bytes, and blocks duplicate file uploads.',
    nav: 'add',
    actionLabel: 'Open Generate & Upload',
  },
  {
    key: 'standardize',
    title: '2. Standardisation',
    role: 'Normalises schema names, timestamps, and identifiers while preserving complex RF signals losslessly as (h_real, h_imag) plus magnitude, phase, and dB power.',
    nav: 'explore',
    actionLabel: 'Open Explore Data',
  },
  {
    key: 'validate',
    title: '3. SignalTrust',
    role: 'Runs structural, value, integrity, temporal, wireless-specific, and statistical checks. Separates invalid rows into Quarantine instead of silently dropping them.',
    nav: 'quality',
    actionLabel: 'Open Quality Check',
  },
  {
    key: 'storage',
    title: '4. Storage & Lineage',
    role: 'Writes immutable Raw, cleaned Silver, aggregated Gold, and Rejected ZSTD Parquet datasets registered in DuckDB with parent-child lineage edges.',
    nav: 'explore',
    actionLabel: 'Explore Stored Datasets',
  },
]

export function TowerToTrustJourney({
  overview,
  experiments,
  silverDatasets,
  reports,
  onNavigate,
}: {
  overview: OverviewStats | null
  experiments: ExperimentRecord[]
  silverDatasets: DatasetRecord[]
  reports: SignalTrustReport[]
  onNavigate: (page: NavPage, datasetId?: string) => void
}) {
  const [stageIdx, setStageIdx] = useState(0)
  const [playing, setPlaying] = useState(true)
  const [rolling, setRolling] = useState(false)
  const [autoTour, setAutoTour] = useState(false)
  const [selectedPacket, setSelectedPacket] = useState<PacketExample>(SAMPLE_PACKETS[1])
  const [selectedNode, setSelectedNode] = useState(PROC_NODES[0])
  const [selectedCheckIdx, setSelectedCheckIdx] = useState(0)
  const [originIndex, setOriginIndex] = useState(0)

  const goToStage = (nextIdx: number) => {
    const clamped = Math.max(0, Math.min(STAGES.length - 1, nextIdx))
    if (clamped === stageIdx) return
    setRolling(true)
    window.setTimeout(() => {
      setStageIdx(clamped)
    }, 320)
    window.setTimeout(() => {
      setRolling(false)
    }, 660)
  }

  useEffect(() => {
    if (!autoTour || !playing) return
    const timer = window.setInterval(() => {
      setStageIdx((s) => {
        if (s >= STAGES.length - 1) {
          setAutoTour(false)
          return s
        }
        setRolling(true)
        window.setTimeout(() => setRolling(false), 650)
        return s + 1
      })
    }, 6500)
    return () => window.clearInterval(timer)
  }, [autoTour, playing])

  const realExp = experiments[originIndex % Math.max(1, experiments.length)]
  const latestReport = reports.find((r) => r.critical_count > 0) || reports[0]
  const latestCleanDs =
    silverDatasets.find((d) => d.export_eligibility === 'ready' || d.export_eligibility === 'ready_with_warnings') ||
    silverDatasets[0]

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'ArrowRight') goToStage(stageIdx + 1)
    if (e.key === 'ArrowLeft') goToStage(stageIdx - 1)
  }

  const checkCategories = [
    {
      name: 'Structural integrity',
      status: latestReport?.issues.some((i) => i.category === 'structural' && i.severity === 'critical') ? 'failed' : 'passed',
      detail: 'Verifies required columns, schema compatibility, and tensor dimensions against validation.yaml contracts.',
      matched: latestReport?.issues.filter((i) => i.category === 'structural') || [],
    },
    {
      name: 'Numerical validity',
      status: latestReport?.issues.some((i) => i.category === 'value' && i.severity === 'critical')
        ? 'quarantined'
        : latestReport?.issues.some((i) => i.category === 'value' && i.severity === 'warning')
          ? 'warning'
          : 'passed',
      detail: 'Detects null cells, NaN, Inf, non-numeric values, and invalid complex number components.',
      matched: latestReport?.issues.filter((i) => i.category === 'value') || [],
    },
    {
      name: 'Temporal consistency',
      status: latestReport?.issues.some((i) => i.category === 'temporal' && i.severity === 'critical')
        ? 'failed'
        : latestReport?.issues.some((i) => i.category === 'temporal' && i.severity === 'warning')
          ? 'warning'
          : 'passed',
      detail: 'Checks timestamp parseability, monotonic ordering, and capture gaps when timestamps exist.',
      matched: latestReport?.issues.filter((i) => i.category === 'temporal') || [],
    },
    {
      name: 'Metadata integrity',
      status: latestReport?.issues.some((i) => (i.category === 'metadata' || i.category === 'integrity') && i.severity === 'critical')
        ? 'quarantined'
        : latestReport?.issues.some((i) => i.category === 'metadata' || i.category === 'integrity')
          ? 'warning'
          : 'passed',
      detail: 'Checks duplicate records, duplicate sample IDs, experiment references, schema version, and complex metadata.',
      matched: latestReport?.issues.filter((i) => i.category === 'metadata' || i.category === 'integrity') || [],
    },
    {
      name: 'Wireless-specific checks',
      status: latestReport?.issues.some((i) => i.category === 'wireless' && i.severity === 'critical')
        ? 'failed'
        : latestReport?.issues.some((i) => i.category === 'wireless' || i.category === 'drift')
          ? 'warning'
          : 'passed',
      detail: 'Evaluates SNR bounds, channel magnitudes, zero-channel ratios, and statistical anomalies. Unusual readings are flagged for context review rather than blindly assumed corrupt.',
      matched: latestReport?.issues.filter((i) => i.category === 'wireless' || i.category === 'drift') || [],
    },
  ]

  const activeCheck = checkCategories[selectedCheckIdx] || checkCategories[0]

  const tagClass = (st: string) =>
    st === 'passed' ? 'j-tag j-tag-ok' : st === 'warning' ? 'j-tag j-tag-warn' : 'j-tag j-tag-bad'

  // Real-time navigation text + Robot story narration tailored to current step & user click
  const navDescriptions = [
    'Step 1 of 5 · Capturing raw wireless channel signals from 5G/6G towers & simulators',
    'Step 2 of 5 · Seeing how real-world interference, dropouts & bad metadata break AI data',
    'Step 3 of 5 · Unpacking complex I/Q waves inside RADIX without losing precision',
    'Step 4 of 5 · Inspecting every observation in SignalTrust & isolating broken rows',
    'Step 5 of 5 · Delivering versioned, traceable, AI-ready Parquet datasets',
  ]

  const getRobotStory = (): { mood: RobotMood; headline: string; story: string; hint: string } => {
    if (stageIdx === 0) {
      return {
        mood: 'curious',
        headline: 'Every wireless link creates thousands of complex numbers per second.',
        story:
          'Picture a busy city train station at 6 PM — thousands of phones pinging nearby 5G antennas at once. Each ping captures how buildings and motion distort the radio wave. If we do not record the exact frequency, antenna setup, and seed, that data is impossible to reproduce later!',
        hint: realExp ? `Currently viewing: ${realExp.channel_model}` : 'Click a source below',
      }
    }
    if (stageIdx === 1) {
      const stories: Record<PacketExample['kind'], { mood: RobotMood; headline: string; story: string }> = {
        valid: {
          mood: 'happy',
          headline: `Packet ${selectedPacket.id} arrived healthy!`,
          story:
            'Both the real and imaginary wave values are clean numbers, the SNR matches, and the ID is unique. This is what good wireless training data looks like.',
        },
        invalid: {
          mood: 'alert',
          headline: `Whoa! Packet ${selectedPacket.id} has a NaN (Not-a-Number) fault!`,
          story:
            'Imagine an autonomous delivery shuttle asking the 5G network for a radar update — and one sensor packet arrives with NaN instead of a number. Just one corrupted value like this can crash an AI training loop or make the model hallucinate!',
        },
        missing: {
          mood: 'alert',
          headline: `Packet ${selectedPacket.id} is missing its SNR reading!`,
          story:
            'Imagine trying to judge how well someone hears you without knowing if they are in a quiet library or a rock concert. Without SNR, an AI model cannot tell a weak antenna from noisy interference.',
        },
        duplicate: {
          mood: 'alert',
          headline: `Wait — ${selectedPacket.id} was logged twice!`,
          story:
            'During a fast street handover, two base stations accidentally logged the exact same measurement. If duplicates sneak into both train and test sets, your AI looks 99% accurate in the lab and fails outdoors.',
        },
        metadata: {
          mood: 'alert',
          headline: `Packet ${selectedPacket.id} has mismatched experiment metadata!`,
          story:
            'This packet claims it came from an unknown test run. Mixing 28 GHz mmWave readings with 3.5 GHz suburban data without tagging them properly silently ruins channel prediction.',
        },
      }
      const s = stories[selectedPacket.kind]
      return { ...s, hint: 'Click any packet below to inspect' }
    }
    if (stageIdx === 2) {
      const nodeStories: Record<string, string> = {
        ingest:
          'Think of Ingestion as airport check-in for RF data. Every incoming file gets a unique ID and a SHA-256 fingerprint, and identical duplicate files are stopped at the door.',
        standardize:
          'Radio waves have both amplitude and phase (complex numbers). Instead of throwing half the wave away, RADIX unpacks it losslessly into h_real and h_imag columns.',
        validate:
          'Before anything enters the clean Silver layer, SignalTrust inspects every single row against documented wireless rules — never silently deleting bad data.',
        storage:
          'Clean data is compressed into ZSTD Parquet columns and registered in DuckDB with full parent-child lineage so anyone can trace where a dataset came from.',
      }
      return {
        mood: 'working',
        headline: `Inside RADIX: ${selectedNode.title}`,
        story: nodeStories[selectedNode.key] || selectedNode.role,
        hint: 'Click any of the 4 nodes below',
      }
    }
    if (stageIdx === 3) {
      return {
        mood: 'inspecting',
        headline: `SignalTrust is checking: ${activeCheck.name}`,
        story:
          activeCheck.name === 'Wireless-specific checks'
            ? 'Careful! Not every unusual spike is corruption — maybe a bus really did block the street antenna! SignalTrust quarantines definite errors like NaN or impossible SNR, and flags statistical anomalies for an engineer to review in context.'
            : `${activeCheck.detail} Every flagged row is isolated into Quarantine with its exact reason so engineers can audit what went wrong.`,
        hint: 'Click a check category below',
      }
    }
    return {
      mood: 'happy',
      headline: 'Clean, versioned, and ready for wireless AI!',
      story:
        'Everything that passed SignalTrust is now stored in fast Parquet columns with a full manifest, lineage history, and DuckDB SQL access. Engineers can export PyTorch tensors or train/val/test splits in one click!',
      hint: 'Click Explore or Export below',
    }
  }

  const robot = getRobotStory()

  return (
    <section
      id="tower-to-trust"
      className={`j-section ${playing ? '' : 'paused'}`}
      onKeyDown={handleKeyDown}
      tabIndex={-1}
      aria-label="Tower-to-Trust Interactive Journey"
    >
      <div className="journey-inner">
        <div className="j-section-head">
          <div>
            <h2 className="j-section-title">Tower-to-Trust: the wireless data pipeline</h2>
            <p className="j-section-sub">
              Follow an observation from signal generation through fault detection and validation into a structured, reproducible dataset.
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button
              className={`j-ctrl-btn ${autoTour ? 'primary' : ''}`}
              onClick={() => {
                setPlaying(true)
                setAutoTour((a) => !a)
              }}
            >
              {autoTour ? <Pause size={13} /> : <Play size={13} />} {autoTour ? 'Stop Guided Tour' : 'Auto-Narrate Tour'}
            </button>
            <button className="j-ctrl-btn" onClick={() => setPlaying((p) => !p)} aria-pressed={!playing}>
              {playing ? <Pause size={13} /> : <Play size={13} />} {playing ? 'Pause Visual' : 'Resume Visual'}
            </button>
            <button
              className="j-ctrl-btn"
              onClick={() => {
                setStageIdx(0)
                setPlaying(true)
              }}
            >
              <RotateCcw size={13} /> Replay
            </button>
          </div>
        </div>

        {/* Real-time Navigation Status Text */}
        <div className="j-live-nav-bar">
          <div>
            <span className="j-live-nav-crumb">LIVE STEP {stageIdx + 1}/5</span>
            <span className="j-live-nav-text">{navDescriptions[stageIdx]}</span>
          </div>
          <span style={{ fontFamily: 'var(--mono)', fontSize: 11, color: '#737373' }}>
            {autoTour ? 'Guided tour active' : 'Interactive mode'}
          </span>
        </div>

        {/* 5-Stage Horizontal Technical Stepper */}
        <div className="j-stepper" role="tablist" aria-label="Pipeline stages">
          {STAGES.map((st, idx) => (
            <button
              key={st.key}
              role="tab"
              aria-selected={stageIdx === idx}
              className={`j-step-btn ${stageIdx === idx ? 'active' : ''}`}
              onClick={() => {
                setAutoTour(false)
                goToStage(idx)
              }}
            >
              <div className="j-step-num">{st.num}</div>
              <div className="j-step-name">{st.label}</div>
            </button>
          ))}
        </div>

        {/* Natural Wheeled Robot Storyteller + Comic Speech Cloud */}
        <RobotNarrator
          mood={robot.mood}
          rolling={rolling}
          stepLabel={`${STAGES[stageIdx].num} ${STAGES[stageIdx].label}`}
          headline={robot.headline}
          story={robot.story}
          promptHint={robot.hint}
          hasNext={stageIdx < STAGES.length - 1}
          onNextStep={() => {
            setAutoTour(false)
            goToStage(stageIdx + 1)
          }}
        />

        {/* Stage-Synchronized Real-Time Canvas Visualization */}
        <div className="j-diagram-box">
          <PipelineStageCanvas stageIdx={stageIdx} paused={!playing} />
        </div>

        {/* Stage Detail Two-Column Panel */}
        <div className="j-detail-grid">
          {stageIdx === 0 && (
            <>
              <div className="j-detail-left">
                <h3 className="j-detail-title">01. Data Origin</h3>
                <p className="j-detail-text">
                  Wireless systems generate large volumes of measurements through simulations, radio equipment and network monitoring systems.
                </p>
                {experiments.length > 0 && (
                  <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                    {experiments.map((exp, idx) => (
                      <button
                        key={exp.experiment_id}
                        className={`j-ctrl-btn ${originIndex % experiments.length === idx ? 'primary' : ''}`}
                        onClick={() => setOriginIndex(idx)}
                      >
                        {exp.channel_model} · {exp.scenario_id}
                      </button>
                    ))}
                  </div>
                )}
                <button className="j-ctrl-btn" style={{ alignSelf: 'flex-start', marginTop: 'auto' }} onClick={() => onNavigate('add')}>
                  Open Generate &amp; Upload <ArrowRight size={13} />
                </button>
              </div>
              <div className="j-detail-right">
                <div className="j-kv-k">Source Inspection</div>
                {realExp ? (
                  <div className="j-kv-table">
                    <div className="j-kv-cell"><div className="j-kv-k">Source Name</div><div className="j-kv-v">{realExp.source_type}</div></div>
                    <div className="j-kv-cell"><div className="j-kv-k">Experiment ID</div><div className="j-kv-v">{realExp.experiment_id}</div></div>
                    <div className="j-kv-cell"><div className="j-kv-k">Channel Config</div><div className="j-kv-v">{realExp.channel_model}</div></div>
                    <div className="j-kv-cell"><div className="j-kv-k">SNR</div><div className="j-kv-v">{Array.isArray((realExp.manifest as { snr_db_config?: number[] })?.snr_db_config) ? `${(realExp.manifest as { snr_db_config: number[] }).snr_db_config.join(', ')} dB` : '—'}</div></div>
                    <div className="j-kv-cell"><div className="j-kv-k">Observations</div><div className="j-kv-v">{formatNumber(realExp.record_count)}</div></div>
                    <div className="j-kv-cell"><div className="j-kv-k">Source Type</div><div className="j-kv-v">{realExp.data_origin}</div></div>
                  </div>
                ) : (
                  <p className="j-detail-text">Generate a Sionna simulation or upload a dataset to populate live source metadata.</p>
                )}
              </div>
            </>
          )}

          {stageIdx === 1 && (
            <>
              <div className="j-detail-left">
                <h3 className="j-detail-title">02. The Data Quality Problem</h3>
                <p className="j-detail-text">
                  Even when wireless measurements are successfully collected, corrupted values, duplicate records and inconsistent metadata can affect downstream research and model development.
                </p>
                <div className="j-obs-grid">
                  {SAMPLE_PACKETS.map((pkt, i) => (
                    <button
                      key={`${pkt.id}-${i}`}
                      className={`j-obs-btn ${pkt.kind} ${selectedPacket === pkt ? 'selected' : ''}`}
                      onClick={() => setSelectedPacket(pkt)}
                    >
                      <div className="j-obs-id">{pkt.id}</div>
                      <div className="j-obs-lbl">{pkt.label}</div>
                    </button>
                  ))}
                </div>
                <div className="j-sim-note" style={{ alignSelf: 'flex-start' }}>
                  Illustrative observation examples · simulated for explanation
                </div>
              </div>
              <div className="j-detail-right">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span className="j-kv-k">Observation Record</span>
                  <span className={selectedPacket.kind === 'valid' ? 'j-tag j-tag-ok' : 'j-tag j-tag-bad'}>{selectedPacket.status}</span>
                </div>
                <div className="j-kv-table">
                  <div className="j-kv-cell"><div className="j-kv-k">Observation ID</div><div className="j-kv-v">{selectedPacket.id}</div></div>
                  <div className="j-kv-cell"><div className="j-kv-k">SNR</div><div className="j-kv-v">{selectedPacket.snr}</div></div>
                  <div className="j-kv-cell"><div className="j-kv-k">Real Component</div><div className="j-kv-v">{selectedPacket.hReal}</div></div>
                  <div className="j-kv-cell"><div className="j-kv-k">Imag Component</div><div className="j-kv-v">{selectedPacket.hImag}</div></div>
                </div>
                <p className="j-detail-text" style={{ fontSize: 13 }}>{selectedPacket.explanation}</p>
              </div>
            </>
          )}

          {stageIdx === 2 && (
            <>
              <div className="j-detail-left">
                <h3 className="j-detail-title">03. RADIX Processing</h3>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: 8 }}>
                  {PROC_NODES.map((node) => (
                    <button
                      key={node.key}
                      className={`j-check-item ${selectedNode.key === node.key ? 'selected' : ''}`}
                      onClick={() => setSelectedNode(node)}
                    >
                      <span style={{ fontWeight: 600 }}>{node.title}</span>
                    </button>
                  ))}
                </div>
                <p className="j-detail-text">{selectedNode.role}</p>
                <button className="j-ctrl-btn" style={{ alignSelf: 'flex-start', marginTop: 'auto' }} onClick={() => onNavigate(selectedNode.nav)}>
                  {selectedNode.actionLabel} <ArrowRight size={13} />
                </button>
              </div>
              <div className="j-detail-right">
                <div className="j-kv-k">Live Pipeline Metrics</div>
                <div className="j-kv-table">
                  <div className="j-kv-cell"><div className="j-kv-k">Ingestion Runs</div><div className="j-kv-v">{formatNumber(overview?.total_ingestion_runs ?? 0)}</div></div>
                  <div className="j-kv-cell"><div className="j-kv-k">Records Processed</div><div className="j-kv-v">{formatNumber(overview?.total_records_processed ?? 0)}</div></div>
                  <div className="j-kv-cell"><div className="j-kv-k">Validated Datasets</div><div className="j-kv-v">{formatNumber(overview?.validated_datasets ?? 0)}</div></div>
                  <div className="j-kv-cell"><div className="j-kv-k">Quarantined Rows</div><div className="j-kv-v" style={{ color: '#b91c1c' }}>{formatNumber(overview?.total_rejected_records ?? 0)}</div></div>
                  <div className="j-kv-cell"><div className="j-kv-k">Avg Throughput</div><div className="j-kv-v">{formatNumber(overview?.avg_throughput_rps ?? 0)} /s</div></div>
                  <div className="j-kv-cell"><div className="j-kv-k">Catalog Datasets</div><div className="j-kv-v">{formatNumber(overview?.total_datasets ?? 0)}</div></div>
                </div>
              </div>
            </>
          )}

          {stageIdx === 3 && (
            <>
              <div className="j-detail-left">
                <h3 className="j-detail-title">04. SignalTrust Validation</h3>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                  {checkCategories.map((c, idx) => (
                    <button
                      key={c.name}
                      className={`j-check-item ${selectedCheckIdx === idx ? 'selected' : ''}`}
                      onClick={() => setSelectedCheckIdx(idx)}
                    >
                      <span>{c.name}</span>
                      <span className={tagClass(c.status)}>{c.status}</span>
                    </button>
                  ))}
                </div>
              </div>
              <div className="j-detail-right">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span className="j-kv-k">Category Detail</span>
                  <span className={tagClass(activeCheck.status)}>{activeCheck.status}</span>
                </div>
                <h4 style={{ margin: 0, fontSize: 15, fontWeight: 600 }}>{activeCheck.name}</h4>
                <p className="j-detail-text">{activeCheck.detail}</p>
                {latestReport && (
                  <div className="j-kv-table">
                    <div className="j-kv-cell"><div className="j-kv-k">Dataset</div><div className="j-kv-v">{latestReport.dataset_id}</div></div>
                    <div className="j-kv-cell"><div className="j-kv-k">Overall Score</div><div className="j-kv-v">{latestReport.overall_score.toFixed(1)} / 100</div></div>
                    <div className="j-kv-cell"><div className="j-kv-k">Category Findings</div><div className="j-kv-v">{activeCheck.matched.length}</div></div>
                    <div className="j-kv-cell"><div className="j-kv-k">Quarantined</div><div className="j-kv-v">{latestReport.rejected_records} rows</div></div>
                  </div>
                )}
                <button className="j-ctrl-btn" style={{ alignSelf: 'flex-start', marginTop: 'auto' }} onClick={() => onNavigate('quality', latestReport?.dataset_id)}>
                  Open Quality Check <ArrowRight size={13} />
                </button>
              </div>
            </>
          )}

          {stageIdx === 4 && (
            <>
              <div className="j-detail-left">
                <h3 className="j-detail-title">05. Trusted Data Output</h3>
                <p className="j-detail-text">
                  RADIX provides reproducible, quality-checked wireless datasets that can be used by researchers and downstream AI applications.
                </p>
                <div className="j-kv-table">
                  <div className="j-kv-cell"><div className="j-kv-k">Columnar Storage</div><div className="j-kv-v">Parquet (ZSTD)</div></div>
                  <div className="j-kv-cell"><div className="j-kv-k">Analytical Engine</div><div className="j-kv-v">DuckDB SQL</div></div>
                  <div className="j-kv-cell"><div className="j-kv-k">Dataset Version</div><div className="j-kv-v">{latestCleanDs ? `v${latestCleanDs.version}` : 'Tracked'}</div></div>
                  <div className="j-kv-cell"><div className="j-kv-k">Provenance</div><div className="j-kv-v">Manifest + SHA-256</div></div>
                </div>
                <div style={{ display: 'flex', gap: 10, marginTop: 'auto', flexWrap: 'wrap' }}>
                  <button className="j-ctrl-btn primary" onClick={() => onNavigate('explore', latestCleanDs?.dataset_id)}>
                    Explore validated datasets <ArrowRight size={13} />
                  </button>
                  <button className="j-ctrl-btn" onClick={() => onNavigate('export', latestCleanDs?.dataset_id)}>
                    Export for AI
                  </button>
                </div>
              </div>
              <div className="j-detail-right">
                <div className="j-kv-k">Downstream AI &amp; Research</div>
                {latestCleanDs ? (
                  <div className="j-kv-table">
                    <div className="j-kv-cell"><div className="j-kv-k">Dataset ID</div><div className="j-kv-v">{latestCleanDs.dataset_id}</div></div>
                    <div className="j-kv-cell"><div className="j-kv-k">Valid Observations</div><div className="j-kv-v">{formatNumber(latestCleanDs.row_count)}</div></div>
                    <div className="j-kv-cell"><div className="j-kv-k">Quality Score</div><div className="j-kv-v">{latestCleanDs.quality_score?.toFixed(1) ?? '—'} / 100</div></div>
                    <div className="j-kv-cell"><div className="j-kv-k">Export Formats</div><div className="j-kv-v">Parquet, CSV, NPZ, .pt</div></div>
                  </div>
                ) : (
                  <p className="j-detail-text">Clean datasets appear here once validated.</p>
                )}
              </div>
            </>
          )}
        </div>

        {/* Stage Prev / Next bar */}
        <div className="j-controls-bar">
          <button className="j-ctrl-btn" disabled={stageIdx === 0 || rolling} onClick={() => goToStage(stageIdx - 1)}>
            <ArrowLeft size={13} /> Previous
          </button>
          <span style={{ fontFamily: 'var(--mono)', fontSize: 11.5, color: '#737373' }}>
            Stage {stageIdx + 1} of {STAGES.length} · ← / → keys supported
          </span>
          <button className="j-ctrl-btn" disabled={stageIdx === STAGES.length - 1 || rolling} onClick={() => goToStage(stageIdx + 1)}>
            Next <ArrowRight size={13} />
          </button>
        </div>
      </div>
    </section>
  )
}
