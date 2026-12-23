"""Canonical Pydantic v2 data contracts for RADIX."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class DataOriginType(str, Enum):
    SYNTHETIC_SIMULATION = "synthetic_simulation"
    EXTERNAL_MEASUREMENT = "external_measurement"
    EXTERNAL_SYNTHETIC = "external_synthetic"
    AERIAL_TEST_VECTOR = "aerial_test_vector"


class DataLayer(str, Enum):
    RAW = "raw"
    SILVER = "silver"
    GOLD = "gold"
    REJECTED = "rejected"


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class IngestionStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    COMPLETED_WITH_WARNINGS = "completed_with_warnings"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class ExportEligibilityStatus(str, Enum):
    READY = "ready"
    READY_WITH_WARNINGS = "ready_with_warnings"
    BLOCKED = "blocked"
    OVERRIDDEN = "overridden"


class ExperimentManifest(BaseModel):
    """Required manifest persisted for every generated or registered experiment."""

    experiment_id: str
    scenario_id: str
    generation_timestamp: str
    random_seed: int | None = None
    snr_db_config: list[float] = Field(default_factory=list)
    channel_model: str
    antenna_config: dict[str, Any] = Field(default_factory=dict)
    simulation_parameters: dict[str, Any] = Field(default_factory=dict)
    software_versions: dict[str, str] = Field(default_factory=dict)
    data_dimensions: dict[str, Any] = Field(default_factory=dict)
    tensor_shape: list[int] = Field(default_factory=list)
    tensor_axis_labels: list[str] = Field(default_factory=list)
    complex_dtype: str = "complex64"
    source_type: str = "sionna_phy"
    data_origin: DataOriginType = DataOriginType.SYNTHETIC_SIMULATION
    schema_version: str = "1.0.0"
    device_used: str = "cpu"
    execution_time_s: float = 0.0
    record_count: int = 0
    content_hash_sha256: str | None = None
    raw_file_path: str | None = None
    notes: str | None = None


class SimulationRequest(BaseModel):
    scenario_id: str = "3gpp_umi_ofdm_cdl"
    seed: int = 42
    snr_db_values: list[float] | None = None
    batch_size: int | None = Field(default=None, ge=1, le=64)
    num_subcarriers: int | None = Field(default=None, ge=8, le=256)
    num_ofdm_symbols: int | None = Field(default=None, ge=1, le=28)
    tdl_model: str | None = None
    cdl_model: str | None = None
    carrier_frequency_hz: float | None = Field(default=None, gt=0)
    delay_spread_s: float | None = Field(default=None, gt=0)
    max_speed_mps: float | None = Field(default=None, ge=0)
    device: Literal["auto", "cuda", "cpu"] = "auto"
    auto_run_pipeline: bool = True
    inject_faults: bool = False
    notes: str | None = None


class ValidationIssue(BaseModel):
    rule_id: str
    category: str
    severity: Severity
    message: str
    affected_count: int = 0
    affected_ratio: float = 0.0
    threshold: Any = None
    observed_value: Any = None
    sample_indices: list[int] = Field(default_factory=list)
    remediation: str = ""


class DimensionScore(BaseModel):
    dimension: str
    score: float = Field(ge=0.0, le=100.0)
    weight: float = Field(ge=0.0, le=1.0)
    weighted_contribution: float
    method: str
    issues_count: int = 0


class SignalTrustReport(BaseModel):
    """Transparent SignalTrust validation and quality report."""

    report_id: str
    dataset_id: str
    dataset_version: int
    experiment_id: str | None = None
    evaluated_at: str
    contract_name: str
    data_origin: DataOriginType
    total_records: int
    valid_records: int
    rejected_records: int
    overall_score: float = Field(ge=0.0, le=100.0)
    scoring_methodology: str
    scientific_validity_disclaimer: str = (
        "This score measures structural, numerical, temporal, and metadata conformance "
        "against configured rules. It does NOT prove scientific or physical validity."
    )
    dimension_scores: list[DimensionScore]
    issues: list[ValidationIssue]
    critical_count: int
    warning_count: int
    info_count: int
    passed: bool
    export_eligibility: ExportEligibilityStatus
    drift_summary: dict[str, Any] = Field(default_factory=dict)
    recommendations: list[str] = Field(default_factory=list)
    config_version: str = "1.0.0"


class IngestionRunRecord(BaseModel):
    ingestion_id: str
    source_type: str
    source_filename: str
    dataset_id: str | None = None
    dataset_version: int | None = None
    experiment_id: str | None = None
    scenario_id: str | None = None
    data_origin: DataOriginType
    status: IngestionStatus
    started_at: str
    finished_at: str | None = None
    duration_s: float | None = None
    rows_received: int = 0
    rows_valid: int = 0
    rows_rejected: int = 0
    duplicates_detected: int = 0
    missing_cells_detected: int = 0
    raw_file_path: str | None = None
    raw_file_sha256: str | None = None
    raw_size_bytes: int = 0
    error_message: str | None = None
    logs: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DatasetRecord(BaseModel):
    dataset_id: str
    version: int
    name: str
    layer: DataLayer
    source_type: str
    data_origin: DataOriginType
    experiment_id: str | None = None
    scenario_id: str | None = None
    ingestion_id: str | None = None
    parent_dataset_id: str | None = None
    parent_version: int | None = None
    storage_path: str
    file_format: str = "parquet"
    content_hash_sha256: str
    schema_version: str = "1.0.0"
    schema_json: dict[str, Any] = Field(default_factory=dict)
    row_count: int
    column_count: int
    size_bytes: int
    has_complex_values: bool = False
    complex_columns: list[dict[str, str]] = Field(default_factory=list)
    tensor_shape: list[int] = Field(default_factory=list)
    quality_score: float | None = None
    export_eligibility: ExportEligibilityStatus | None = None
    created_at: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class LineageEdge(BaseModel):
    edge_id: str
    parent_dataset_id: str | None = None
    parent_version: int | None = None
    child_dataset_id: str
    child_version: int
    transformation: str
    ingestion_id: str | None = None
    experiment_id: str | None = None
    software_versions: dict[str, str] = Field(default_factory=dict)
    random_seed: int | None = None
    created_at: str
    details: dict[str, Any] = Field(default_factory=dict)


class ExportRequest(BaseModel):
    dataset_id: str
    version: int | None = None
    export_format: Literal["parquet", "csv", "npz", "pt"] = "parquet"
    split_enabled: bool = False
    train_ratio: float = Field(default=0.7, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.15, ge=0.0, lt=1.0)
    test_ratio: float = Field(default=0.15, ge=0.0, lt=1.0)
    split_seed: int = 42
    allow_override: bool = False
    override_reason: str | None = None
    override_actor: str = "local_user"


class ReadinessReport(BaseModel):
    export_id: str
    dataset_id: str
    dataset_version: int
    schema_status: str
    missing_value_stats: dict[str, Any]
    quality_score: float | None
    data_dimensions: dict[str, Any]
    feature_metadata: list[dict[str, str]]
    source_provenance: dict[str, Any]
    export_eligibility: ExportEligibilityStatus
    export_status: str
    override_applied: bool = False
    override_audit_id: str | None = None
    generated_at: str


class ExportRecord(BaseModel):
    export_id: str
    dataset_id: str
    dataset_version: int
    export_format: str
    export_path: str
    manifest_path: str
    content_hash_sha256: str
    size_bytes: int
    row_count: int
    split_config: dict[str, Any] = Field(default_factory=dict)
    eligibility_status: ExportEligibilityStatus
    override_applied: bool = False
    override_reason: str | None = None
    created_at: str
    readiness_report: dict[str, Any] = Field(default_factory=dict)


class OverrideAuditRecord(BaseModel):
    audit_id: str
    dataset_id: str
    dataset_version: int
    action: str
    actor: str
    reason: str
    previous_status: str
    new_status: str
    created_at: str
    context: dict[str, Any] = Field(default_factory=dict)


class SqlQueryRequest(BaseModel):
    sql: str
    limit: int = Field(default=200, ge=1, le=5000)
