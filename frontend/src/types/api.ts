export type DataOriginType =
  | 'synthetic_simulation'
  | 'external_measurement'
  | 'external_synthetic'
  | 'aerial_test_vector'

export type ExportEligibilityStatus =
  | 'ready'
  | 'ready_with_warnings'
  | 'blocked'
  | 'overridden'

export interface HealthInfo {
  status: string
  app: string
  version: string
  gpu: {
    cuda_available: boolean
    device_name: string | null
    torch_version?: string
    total_vram_mb?: number
    error?: string
  }
  sionna: {
    installed: boolean
    version?: string
    error?: string
  }
  storage: StorageStats
}

export interface StorageStats {
  base_dir: string
  total_files: number
  total_bytes: number
  layers: Record<string, { files: number; bytes: number }>
}

export interface ExperimentRecord {
  experiment_id: string
  scenario_id: string
  generation_timestamp: string
  random_seed: number | null
  channel_model: string
  source_type: string
  data_origin: DataOriginType
  device_used: string
  execution_time_s: number
  record_count: number
  schema_version: string
  content_hash_sha256: string | null
  raw_file_path: string | null
  manifest_path: string
  manifest: Record<string, unknown>
}

export interface IngestionRun {
  ingestion_id: string
  source_type: string
  source_filename: string
  dataset_id: string | null
  dataset_version: number | null
  experiment_id: string | null
  scenario_id: string | null
  data_origin: DataOriginType
  status: string
  started_at: string
  finished_at: string | null
  duration_s: number | null
  rows_received: number
  rows_valid: number
  rows_rejected: number
  duplicates_detected: number
  missing_cells_detected: number
  raw_file_path: string | null
  raw_file_sha256: string | null
  raw_size_bytes: number
  error_message: string | null
  logs: string[]
  metadata: Record<string, unknown>
}

export interface DatasetRecord {
  dataset_id: string
  version: number
  name: string
  layer: 'raw' | 'silver' | 'gold' | 'rejected'
  source_type: string
  data_origin: DataOriginType
  experiment_id: string | null
  scenario_id: string | null
  ingestion_id: string | null
  parent_dataset_id: string | null
  parent_version: number | null
  storage_path: string
  file_format: string
  content_hash_sha256: string
  schema_version: string
  schema_json: { fields?: Array<{ name: string; dtype: string; nullable: boolean }> }
  row_count: number
  column_count: number
  size_bytes: number
  has_complex_values: boolean
  complex_columns: Array<{ name: string; real: string; imag: string }>
  tensor_shape: number[]
  quality_score: number | null
  export_eligibility: ExportEligibilityStatus | null
  created_at: string
  metadata: Record<string, unknown>
}

export interface ValidationIssue {
  rule_id: string
  category: string
  severity: 'info' | 'warning' | 'critical'
  message: string
  affected_count: number
  affected_ratio: number
  threshold: unknown
  observed_value: unknown
  sample_indices: number[]
  remediation: string
}

export interface DimensionScore {
  dimension: string
  score: number
  weight: number
  weighted_contribution: number
  method: string
  issues_count: number
}

export interface SignalTrustReport {
  report_id: string
  dataset_id: string
  dataset_version: number
  experiment_id: string | null
  evaluated_at: string
  contract_name: string
  data_origin: DataOriginType
  total_records: number
  valid_records: number
  rejected_records: number
  overall_score: number
  scoring_methodology: string
  scientific_validity_disclaimer: string
  dimension_scores: DimensionScore[]
  issues: ValidationIssue[]
  critical_count: number
  warning_count: number
  info_count: number
  passed: boolean
  export_eligibility: ExportEligibilityStatus
  drift_summary: Record<string, unknown>
  recommendations: string[]
}

export interface OverviewStats {
  total_datasets: number
  validated_datasets: number
  total_ingestion_runs: number
  total_records_processed: number
  total_rejected_records: number
  avg_throughput_rps: number
  total_experiments: number
  recent_experiments: ExperimentRecord[]
  recent_failures: Array<{
    ingestion_id: string
    source_filename: string
    status: string
    error_message: string | null
    started_at: string
  }>
  storage: StorageStats
}

export interface LineageEdge {
  edge_id: string
  parent_dataset_id: string | null
  parent_version: number | null
  child_dataset_id: string
  child_version: number
  transformation: string
  ingestion_id: string | null
  experiment_id: string | null
  random_seed: number | null
  software_versions: Record<string, string>
  created_at: string
  details: Record<string, unknown>
}

export interface ExportRecord {
  export_id: string
  dataset_id: string
  dataset_version: number
  export_format: string
  export_path: string
  manifest_path: string
  content_hash_sha256: string
  size_bytes: number
  row_count: number
  split_config: Record<string, unknown>
  eligibility_status: ExportEligibilityStatus
  override_applied: boolean
  override_reason: string | null
  created_at: string
  readiness_report: Record<string, unknown>
}

export interface AnalyticsSummary {
  active_dataset: {
    dataset_id: string
    version: number
    scenario_id: string | null
    experiment_id: string | null
    data_origin: DataOriginType
    is_simulated: boolean
    row_count: number
  } | null
  snr_distribution: Array<{
    snr_db: number | null
    sample_count: number
    mag_mean: number | null
    mag_std: number | null
    power_db_mean: number | null
    power_db_p50: number | null
    data_origin: string
  }>
  channel_magnitude_histogram: Array<{
    bin_start: number
    bin_end: number
    bin_label: string
    count: number
  }>
  power_db_histogram: Array<{
    bin_start: number
    bin_end: number
    bin_label: string
    count: number
  }>
  channel_stats: Record<string, number | null>
  scenario_comparison: Array<{
    scenario_id: string
    datasets: number
    total_rows: number
    total_bytes: number
    avg_quality_score: number | null
    data_origin: string
  }>
  experiment_comparison: Array<{
    experiment_id: string
    scenario_id: string
    channel_model: string
    device_used: string
    random_seed: number | null
    record_count: number
    execution_time_s: number | null
    records_per_sec: number | null
    data_origin: string
  }>
  quality_trends: Array<{
    report_id: string
    dataset_id: string
    dataset_version: number
    evaluated_at: string
    overall_score: number
    critical_count: number
    warning_count: number
    rejected_records: number
  }>
  anomaly_distribution: Array<{
    rule_id: string
    category: string
    severity: string
    occurrences: number
    total_affected: number
  }>
  processing_performance: Array<{
    ingestion_id: string
    source_type: string
    status: string
    rows_received: number
    rows_rejected: number
    duration_s: number | null
    throughput_rps: number | null
    started_at: string
  }>
  storage_efficiency: StorageStats
}

export interface ScenarioConfig {
  description: string
  channel_model: string
  carrier_frequency_hz: number
  subcarrier_spacing_hz: number
  num_subcarriers: number
  num_ofdm_symbols: number
  num_tx: number
  num_tx_ant: number
  num_rx: number
  num_rx_ant: number
  batch_size: number
  snr_db_range: number[]
  default_seed: number
  tdl_model?: string
  cdl_model?: string
  delay_spread_s?: number
  max_speed_mps?: number
}
