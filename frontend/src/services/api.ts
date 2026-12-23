import type {
  AnalyticsSummary,
  DatasetRecord,
  ExperimentRecord,
  ExportRecord,
  HealthInfo,
  IngestionRun,
  LineageEdge,
  OverviewStats,
  ScenarioConfig,
  SignalTrustReport,
} from '../types/api'

const BASE = '/api/v1'

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, init)
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      if (body?.detail) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch {
      // ignore non-json error bodies
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

export const api = {
  health: () => req<HealthInfo>('/health'),
  overview: () => req<OverviewStats>('/overview'),

  listScenarios: () =>
    req<{ default_scenario: string; scenarios: Record<string, ScenarioConfig> }>('/simulation/scenarios'),
  runExperiment: (payload: Record<string, unknown>) =>
    req<{ manifest: Record<string, unknown>; pipeline_result: unknown }>('/experiments/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  listExperiments: () => req<ExperimentRecord[]>('/experiments'),

  uploadDataset: (formData: FormData) =>
    req<Record<string, unknown>>('/ingestion/upload', { method: 'POST', body: formData }),
  listIngestionRuns: () => req<IngestionRun[]>('/ingestion/runs'),

  listDatasets: (layer?: string) => req<DatasetRecord[]>(layer ? `/datasets?layer=${encodeURIComponent(layer)}` : '/datasets'),
  listDatasetVersions: (datasetId: string) => req<DatasetRecord[]>(`/datasets/${encodeURIComponent(datasetId)}/versions`),
  previewDataset: (datasetId: string, version?: number, limit = 40) =>
    req<{ dataset_id: string; version: number; columns: string[]; rows: Record<string, unknown>[]; total_rows: number }>(
      `/datasets/${encodeURIComponent(datasetId)}/preview?limit=${limit}${version ? `&version=${version}` : ''}`,
    ),
  runSql: (sql: string, limit = 200) =>
    req<{ columns: string[]; rows: Record<string, unknown>[]; row_count: number }>('/explorer/sql', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sql, limit }),
    }),

  listQualityReports: (datasetId?: string) =>
    req<SignalTrustReport[]>(datasetId ? `/quality/reports?dataset_id=${encodeURIComponent(datasetId)}` : '/quality/reports'),

  analyticsSummary: (datasetId?: string) =>
    req<AnalyticsSummary>(datasetId ? `/analytics/summary?dataset_id=${encodeURIComponent(datasetId)}` : '/analytics/summary'),
  iqSample: (datasetId: string, limit = 500) =>
    req<{
      dataset_id: string
      version: number
      data_origin: string
      tensor_shape: number[]
      has_complex: boolean
      points: Array<{ re: number; im: number; snr_db: number | null; power_db: number | null }>
      rejected_points: Array<{ re: number | null; im: number | null; reason: string; non_finite: boolean }>
    }>(`/analytics/iq-sample?dataset_id=${encodeURIComponent(datasetId)}&limit=${limit}`),

  listLineage: (datasetId?: string) =>
    req<LineageEdge[]>(datasetId ? `/lineage?dataset_id=${encodeURIComponent(datasetId)}` : '/lineage'),
  reproducibilityReport: (datasetId: string, version?: number) =>
    req<Record<string, unknown>>(
      `/lineage/${encodeURIComponent(datasetId)}/reproducibility${version ? `?version=${version}` : ''}`,
    ),

  createExport: (payload: Record<string, unknown>) =>
    req<ExportRecord>('/exports', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  listExports: () => req<ExportRecord[]>('/exports'),
  listOverrides: () => req<Record<string, unknown>[]>('/audits/overrides'),
  exportDownloadUrl: (exportId: string) => `${BASE}/exports/${encodeURIComponent(exportId)}/download`,
  runJourneyDemo: () =>
    req<{
      is_simulated_demo: boolean
      experiment_id: string
      injected_fault_summary: Record<string, number>
      ingestion: IngestionRun
      silver_dataset: DatasetRecord
      gold_dataset: DatasetRecord | null
      rejected_dataset: DatasetRecord | null
      quality_report: SignalTrustReport
    }>('/demo/run-journey', { method: 'POST' }),
}
