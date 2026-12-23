"""DuckDB-backed metadata catalog and analytical query engine for RADIX."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from backend.app.core.config import Settings, get_settings
from backend.app.schemas.contracts import (
    DatasetRecord,
    ExperimentManifest,
    ExportRecord,
    IngestionRunRecord,
    LineageEdge,
    OverrideAuditRecord,
    SignalTrustReport,
)


CATALOG_DDL = """
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id VARCHAR PRIMARY KEY,
    scenario_id VARCHAR NOT NULL,
    generation_timestamp VARCHAR NOT NULL,
    random_seed INTEGER,
    channel_model VARCHAR NOT NULL,
    source_type VARCHAR NOT NULL,
    data_origin VARCHAR NOT NULL,
    device_used VARCHAR NOT NULL,
    execution_time_s DOUBLE,
    record_count BIGINT,
    schema_version VARCHAR,
    content_hash_sha256 VARCHAR,
    raw_file_path VARCHAR,
    manifest_path VARCHAR,
    manifest_json VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS ingestion_runs (
    ingestion_id VARCHAR PRIMARY KEY,
    source_type VARCHAR NOT NULL,
    source_filename VARCHAR NOT NULL,
    dataset_id VARCHAR,
    dataset_version INTEGER,
    experiment_id VARCHAR,
    scenario_id VARCHAR,
    data_origin VARCHAR NOT NULL,
    status VARCHAR NOT NULL,
    started_at VARCHAR NOT NULL,
    finished_at VARCHAR,
    duration_s DOUBLE,
    rows_received BIGINT,
    rows_valid BIGINT,
    rows_rejected BIGINT,
    duplicates_detected BIGINT,
    missing_cells_detected BIGINT,
    raw_file_path VARCHAR,
    raw_file_sha256 VARCHAR,
    raw_size_bytes BIGINT,
    error_message VARCHAR,
    logs_json VARCHAR,
    metadata_json VARCHAR
);

CREATE TABLE IF NOT EXISTS datasets (
    dataset_id VARCHAR NOT NULL,
    version INTEGER NOT NULL,
    name VARCHAR NOT NULL,
    layer VARCHAR NOT NULL,
    source_type VARCHAR NOT NULL,
    data_origin VARCHAR NOT NULL,
    experiment_id VARCHAR,
    scenario_id VARCHAR,
    ingestion_id VARCHAR,
    parent_dataset_id VARCHAR,
    parent_version INTEGER,
    storage_path VARCHAR NOT NULL,
    file_format VARCHAR NOT NULL,
    content_hash_sha256 VARCHAR NOT NULL,
    schema_version VARCHAR NOT NULL,
    schema_json VARCHAR,
    row_count BIGINT NOT NULL,
    column_count INTEGER NOT NULL,
    size_bytes BIGINT NOT NULL,
    has_complex_values BOOLEAN NOT NULL,
    complex_columns_json VARCHAR,
    tensor_shape_json VARCHAR,
    quality_score DOUBLE,
    export_eligibility VARCHAR,
    created_at VARCHAR NOT NULL,
    metadata_json VARCHAR,
    PRIMARY KEY (dataset_id, version)
);

CREATE TABLE IF NOT EXISTS quality_reports (
    report_id VARCHAR PRIMARY KEY,
    dataset_id VARCHAR NOT NULL,
    dataset_version INTEGER NOT NULL,
    experiment_id VARCHAR,
    evaluated_at VARCHAR NOT NULL,
    contract_name VARCHAR NOT NULL,
    data_origin VARCHAR NOT NULL,
    total_records BIGINT NOT NULL,
    valid_records BIGINT NOT NULL,
    rejected_records BIGINT NOT NULL,
    overall_score DOUBLE NOT NULL,
    critical_count INTEGER NOT NULL,
    warning_count INTEGER NOT NULL,
    info_count INTEGER NOT NULL,
    passed BOOLEAN NOT NULL,
    export_eligibility VARCHAR NOT NULL,
    report_json VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS lineage_edges (
    edge_id VARCHAR PRIMARY KEY,
    parent_dataset_id VARCHAR,
    parent_version INTEGER,
    child_dataset_id VARCHAR NOT NULL,
    child_version INTEGER NOT NULL,
    transformation VARCHAR NOT NULL,
    ingestion_id VARCHAR,
    experiment_id VARCHAR,
    random_seed INTEGER,
    software_versions_json VARCHAR,
    created_at VARCHAR NOT NULL,
    details_json VARCHAR
);

CREATE TABLE IF NOT EXISTS exports (
    export_id VARCHAR PRIMARY KEY,
    dataset_id VARCHAR NOT NULL,
    dataset_version INTEGER NOT NULL,
    export_format VARCHAR NOT NULL,
    export_path VARCHAR NOT NULL,
    manifest_path VARCHAR NOT NULL,
    content_hash_sha256 VARCHAR NOT NULL,
    size_bytes BIGINT NOT NULL,
    row_count BIGINT NOT NULL,
    split_config_json VARCHAR,
    eligibility_status VARCHAR NOT NULL,
    override_applied BOOLEAN NOT NULL,
    override_reason VARCHAR,
    created_at VARCHAR NOT NULL,
    readiness_report_json VARCHAR
);

CREATE TABLE IF NOT EXISTS override_audit (
    audit_id VARCHAR PRIMARY KEY,
    dataset_id VARCHAR NOT NULL,
    dataset_version INTEGER NOT NULL,
    action VARCHAR NOT NULL,
    actor VARCHAR NOT NULL,
    reason VARCHAR NOT NULL,
    previous_status VARCHAR NOT NULL,
    new_status VARCHAR NOT NULL,
    created_at VARCHAR NOT NULL,
    context_json VARCHAR
);
"""


class CatalogStore:
    """Thread-safe DuckDB metadata catalog for RADIX."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.db_path: Path = self.settings.duckdb_file
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = duckdb.connect(str(self.db_path))
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(CATALOG_DDL)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _query_dicts(self, sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
        with self._lock:
            cursor = self._conn.execute(sql, params or [])
            cols = [d[0] for d in cursor.description]
            return [dict(zip(cols, row)) for row in cursor.fetchall()]

    def execute_readonly_sql(self, sql: str, limit: int = 200) -> dict[str, Any]:
        """Execute a safe read-only SELECT/WITH/DESCRIBE/SHOW query on DuckDB."""
        cleaned = sql.strip().rstrip(";")
        if not cleaned:
            raise ValueError("SQL query must not be empty.")
        first_token = cleaned.split()[0].upper()
        if first_token not in {"SELECT", "WITH", "DESCRIBE", "SHOW", "EXPLAIN", "SUMMARIZE"}:
            raise ValueError(
                f"Only read-only queries are permitted in Dataset Explorer (got {first_token})."
            )
        forbidden = (";", "INSERT ", "UPDATE ", "DELETE ", "DROP ", "ALTER ", "CREATE ", "COPY ", "ATTACH ", "DETACH ")
        upper = cleaned.upper()
        for kw in forbidden:
            if kw in upper:
                raise ValueError(f"Disallowed SQL token detected: {kw.strip()}")
        with self._lock:
            wrapped = f"SELECT * FROM ({cleaned}) AS _radix_q LIMIT {int(limit)}" if first_token in {"SELECT", "WITH"} else cleaned
            cursor = self._conn.execute(wrapped)
            cols = [d[0] for d in cursor.description]
            rows = cursor.fetchall()
            records = [
                {col: (None if val != val else val) for col, val in zip(cols, row)}
                for row in rows
            ]
            return {"columns": cols, "rows": records, "row_count": len(records)}

    # --- Experiments ---

    def upsert_experiment(self, manifest: ExperimentManifest, manifest_path: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO experiments (
                    experiment_id, scenario_id, generation_timestamp, random_seed,
                    channel_model, source_type, data_origin, device_used,
                    execution_time_s, record_count, schema_version,
                    content_hash_sha256, raw_file_path, manifest_path, manifest_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    manifest.experiment_id,
                    manifest.scenario_id,
                    manifest.generation_timestamp,
                    manifest.random_seed,
                    manifest.channel_model,
                    manifest.source_type,
                    manifest.data_origin.value,
                    manifest.device_used,
                    manifest.execution_time_s,
                    manifest.record_count,
                    manifest.schema_version,
                    manifest.content_hash_sha256,
                    manifest.raw_file_path,
                    manifest_path,
                    manifest.model_dump_json(),
                ],
            )

    def list_experiments(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self._query_dicts(
            "SELECT * FROM experiments ORDER BY generation_timestamp DESC LIMIT ?",
            [limit],
        )
        for r in rows:
            r["manifest"] = json.loads(r.pop("manifest_json"))
        return rows

    def get_experiment(self, experiment_id: str) -> dict[str, Any] | None:
        rows = self._query_dicts("SELECT * FROM experiments WHERE experiment_id = ?", [experiment_id])
        if not rows:
            return None
        r = rows[0]
        r["manifest"] = json.loads(r.pop("manifest_json"))
        return r

    # --- Ingestion Runs ---

    def save_ingestion_run(self, record: IngestionRunRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO ingestion_runs (
                    ingestion_id, source_type, source_filename, dataset_id, dataset_version,
                    experiment_id, scenario_id, data_origin, status, started_at, finished_at,
                    duration_s, rows_received, rows_valid, rows_rejected, duplicates_detected,
                    missing_cells_detected, raw_file_path, raw_file_sha256, raw_size_bytes,
                    error_message, logs_json, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    record.ingestion_id,
                    record.source_type,
                    record.source_filename,
                    record.dataset_id,
                    record.dataset_version,
                    record.experiment_id,
                    record.scenario_id,
                    record.data_origin.value,
                    record.status.value,
                    record.started_at,
                    record.finished_at,
                    record.duration_s,
                    record.rows_received,
                    record.rows_valid,
                    record.rows_rejected,
                    record.duplicates_detected,
                    record.missing_cells_detected,
                    record.raw_file_path,
                    record.raw_file_sha256,
                    record.raw_size_bytes,
                    record.error_message,
                    json.dumps(record.logs),
                    json.dumps(record.metadata, default=str),
                ],
            )

    def list_ingestion_runs(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self._query_dicts(
            "SELECT * FROM ingestion_runs ORDER BY started_at DESC LIMIT ?",
            [limit],
        )
        for r in rows:
            r["logs"] = json.loads(r.pop("logs_json") or "[]")
            r["metadata"] = json.loads(r.pop("metadata_json") or "{}")
        return rows

    def get_ingestion_run(self, ingestion_id: str) -> dict[str, Any] | None:
        rows = self._query_dicts("SELECT * FROM ingestion_runs WHERE ingestion_id = ?", [ingestion_id])
        if not rows:
            return None
        r = rows[0]
        r["logs"] = json.loads(r.pop("logs_json") or "[]")
        r["metadata"] = json.loads(r.pop("metadata_json") or "{}")
        return r

    def find_ingestion_by_hash(self, file_sha256: str) -> dict[str, Any] | None:
        rows = self._query_dicts(
            "SELECT * FROM ingestion_runs WHERE raw_file_sha256 = ? AND status IN ('completed', 'completed_with_warnings') LIMIT 1",
            [file_sha256],
        )
        if not rows:
            return None
        r = rows[0]
        r["logs"] = json.loads(r.pop("logs_json") or "[]")
        r["metadata"] = json.loads(r.pop("metadata_json") or "{}")
        return r

    # --- Datasets ---

    def next_dataset_version(self, dataset_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(version), 0) + 1 FROM datasets WHERE dataset_id = ?",
                [dataset_id],
            ).fetchone()
            return int(row[0]) if row else 1

    def register_dataset(self, record: DatasetRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO datasets (
                    dataset_id, version, name, layer, source_type, data_origin,
                    experiment_id, scenario_id, ingestion_id, parent_dataset_id, parent_version,
                    storage_path, file_format, content_hash_sha256, schema_version,
                    schema_json, row_count, column_count, size_bytes, has_complex_values,
                    complex_columns_json, tensor_shape_json, quality_score,
                    export_eligibility, created_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    record.dataset_id,
                    record.version,
                    record.name,
                    record.layer.value,
                    record.source_type,
                    record.data_origin.value,
                    record.experiment_id,
                    record.scenario_id,
                    record.ingestion_id,
                    record.parent_dataset_id,
                    record.parent_version,
                    record.storage_path,
                    record.file_format,
                    record.content_hash_sha256,
                    record.schema_version,
                    json.dumps(record.schema_json, default=str),
                    record.row_count,
                    record.column_count,
                    record.size_bytes,
                    record.has_complex_values,
                    json.dumps(record.complex_columns),
                    json.dumps(record.tensor_shape),
                    record.quality_score,
                    record.export_eligibility.value if record.export_eligibility else None,
                    record.created_at,
                    json.dumps(record.metadata, default=str),
                ],
            )

    def update_dataset_quality(
        self,
        dataset_id: str,
        version: int,
        quality_score: float,
        export_eligibility: str,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE datasets SET quality_score = ?, export_eligibility = ? WHERE dataset_id = ? AND version = ?",
                [quality_score, export_eligibility, dataset_id, version],
            )

    def _hydrate_dataset(self, r: dict[str, Any]) -> dict[str, Any]:
        r["schema_json"] = json.loads(r.pop("schema_json") or "{}")
        r["complex_columns"] = json.loads(r.pop("complex_columns_json") or "[]")
        r["tensor_shape"] = json.loads(r.pop("tensor_shape_json") or "[]")
        r["metadata"] = json.loads(r.pop("metadata_json") or "{}")
        return r

    def list_datasets(self, layer: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        if layer:
            rows = self._query_dicts(
                "SELECT * FROM datasets WHERE layer = ? ORDER BY created_at DESC LIMIT ?",
                [layer, limit],
            )
        else:
            rows = self._query_dicts(
                "SELECT * FROM datasets ORDER BY created_at DESC LIMIT ?",
                [limit],
            )
        return [self._hydrate_dataset(r) for r in rows]

    def get_dataset(self, dataset_id: str, version: int | None = None) -> dict[str, Any] | None:
        if version is None:
            rows = self._query_dicts(
                "SELECT * FROM datasets WHERE dataset_id = ? ORDER BY version DESC LIMIT 1",
                [dataset_id],
            )
        else:
            rows = self._query_dicts(
                "SELECT * FROM datasets WHERE dataset_id = ? AND version = ?",
                [dataset_id, version],
            )
        if not rows:
            return None
        return self._hydrate_dataset(rows[0])

    def list_dataset_versions(self, dataset_id: str) -> list[dict[str, Any]]:
        rows = self._query_dicts(
            "SELECT * FROM datasets WHERE dataset_id = ? ORDER BY version DESC",
            [dataset_id],
        )
        return [self._hydrate_dataset(r) for r in rows]

    # --- Quality Reports ---

    def save_quality_report(self, report: SignalTrustReport) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO quality_reports (
                    report_id, dataset_id, dataset_version, experiment_id, evaluated_at,
                    contract_name, data_origin, total_records, valid_records, rejected_records,
                    overall_score, critical_count, warning_count, info_count,
                    passed, export_eligibility, report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    report.report_id,
                    report.dataset_id,
                    report.dataset_version,
                    report.experiment_id,
                    report.evaluated_at,
                    report.contract_name,
                    report.data_origin.value,
                    report.total_records,
                    report.valid_records,
                    report.rejected_records,
                    report.overall_score,
                    report.critical_count,
                    report.warning_count,
                    report.info_count,
                    report.passed,
                    report.export_eligibility.value,
                    report.model_dump_json(),
                ],
            )

    def list_quality_reports(self, dataset_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        if dataset_id:
            rows = self._query_dicts(
                "SELECT * FROM quality_reports WHERE dataset_id = ? ORDER BY evaluated_at DESC LIMIT ?",
                [dataset_id, limit],
            )
        else:
            rows = self._query_dicts(
                "SELECT * FROM quality_reports ORDER BY evaluated_at DESC LIMIT ?",
                [limit],
            )
        return [json.loads(r["report_json"]) for r in rows]

    def get_latest_quality_report(self, dataset_id: str, version: int) -> dict[str, Any] | None:
        rows = self._query_dicts(
            "SELECT report_json FROM quality_reports WHERE dataset_id = ? AND dataset_version = ? ORDER BY evaluated_at DESC LIMIT 1",
            [dataset_id, version],
        )
        return json.loads(rows[0]["report_json"]) if rows else None

    # --- Lineage ---

    def add_lineage_edge(self, edge: LineageEdge) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO lineage_edges (
                    edge_id, parent_dataset_id, parent_version, child_dataset_id, child_version,
                    transformation, ingestion_id, experiment_id, random_seed,
                    software_versions_json, created_at, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    edge.edge_id,
                    edge.parent_dataset_id,
                    edge.parent_version,
                    edge.child_dataset_id,
                    edge.child_version,
                    edge.transformation,
                    edge.ingestion_id,
                    edge.experiment_id,
                    edge.random_seed,
                    json.dumps(edge.software_versions),
                    edge.created_at,
                    json.dumps(edge.details, default=str),
                ],
            )

    def list_lineage_edges(self, dataset_id: str | None = None, limit: int = 500) -> list[dict[str, Any]]:
        if dataset_id:
            rows = self._query_dicts(
                """
                SELECT * FROM lineage_edges
                WHERE child_dataset_id = ? OR parent_dataset_id = ?
                ORDER BY created_at DESC LIMIT ?
                """,
                [dataset_id, dataset_id, limit],
            )
        else:
            rows = self._query_dicts(
                "SELECT * FROM lineage_edges ORDER BY created_at DESC LIMIT ?",
                [limit],
            )
        for r in rows:
            r["software_versions"] = json.loads(r.pop("software_versions_json") or "{}")
            r["details"] = json.loads(r.pop("details_json") or "{}")
        return rows

    # --- Exports & Override Audits ---

    def save_export(self, record: ExportRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO exports (
                    export_id, dataset_id, dataset_version, export_format, export_path,
                    manifest_path, content_hash_sha256, size_bytes, row_count,
                    split_config_json, eligibility_status, override_applied,
                    override_reason, created_at, readiness_report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    record.export_id,
                    record.dataset_id,
                    record.dataset_version,
                    record.export_format,
                    record.export_path,
                    record.manifest_path,
                    record.content_hash_sha256,
                    record.size_bytes,
                    record.row_count,
                    json.dumps(record.split_config),
                    record.eligibility_status.value,
                    record.override_applied,
                    record.override_reason,
                    record.created_at,
                    json.dumps(record.readiness_report, default=str),
                ],
            )

    def list_exports(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self._query_dicts("SELECT * FROM exports ORDER BY created_at DESC LIMIT ?", [limit])
        for r in rows:
            r["split_config"] = json.loads(r.pop("split_config_json") or "{}")
            r["readiness_report"] = json.loads(r.pop("readiness_report_json") or "{}")
        return rows

    def save_override_audit(self, record: OverrideAuditRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO override_audit (
                    audit_id, dataset_id, dataset_version, action, actor, reason,
                    previous_status, new_status, created_at, context_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    record.audit_id,
                    record.dataset_id,
                    record.dataset_version,
                    record.action,
                    record.actor,
                    record.reason,
                    record.previous_status,
                    record.new_status,
                    record.created_at,
                    json.dumps(record.context, default=str),
                ],
            )

    def list_override_audits(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self._query_dicts("SELECT * FROM override_audit ORDER BY created_at DESC LIMIT ?", [limit])
        for r in rows:
            r["context"] = json.loads(r.pop("context_json") or "{}")
        return rows

    # --- Overview metrics ---

    def get_overview_stats(self) -> dict[str, Any]:
        with self._lock:
            ds_row = self._conn.execute(
                "SELECT COUNT(*), COUNT(CASE WHEN export_eligibility IN ('ready', 'ready_with_warnings') THEN 1 END) FROM datasets"
            ).fetchone()
            ing_row = self._conn.execute(
                """
                SELECT COUNT(*),
                       COALESCE(SUM(rows_received), 0),
                       COALESCE(SUM(rows_rejected), 0),
                       COALESCE(AVG(CASE WHEN duration_s > 0 THEN rows_received / duration_s END), 0.0)
                FROM ingestion_runs
                """
            ).fetchone()
            exp_row = self._conn.execute("SELECT COUNT(*) FROM experiments").fetchone()
            failures = self._query_dicts(
                """
                SELECT ingestion_id, source_filename, status, error_message, started_at
                FROM ingestion_runs
                WHERE status IN ('failed', 'interrupted')
                ORDER BY started_at DESC LIMIT 10
                """
            )
            recent_exps = self.list_experiments(limit=8)
            return {
                "total_datasets": int(ds_row[0]),
                "validated_datasets": int(ds_row[1]),
                "total_ingestion_runs": int(ing_row[0]),
                "total_records_processed": int(ing_row[1]),
                "total_rejected_records": int(ing_row[2]),
                "avg_throughput_rps": round(float(ing_row[3] or 0.0), 2),
                "total_experiments": int(exp_row[0]),
                "recent_experiments": recent_exps,
                "recent_failures": failures,
            }

    def query_parquet_df(self, parquet_path: Path, sql_template: str, limit: int | None = None) -> pd.DataFrame:
        """Run a DuckDB analytical query directly against a Parquet file."""
        escaped = parquet_path.as_posix().replace("'", "''")
        sql = sql_template.replace("{table}", f"read_parquet('{escaped}')")
        if limit is not None:
            sql = f"{sql} LIMIT {int(limit)}"
        with self._lock:
            return self._conn.execute(sql).fetchdf()

    def recover_interrupted_runs(self) -> int:
        """Mark any runs left in 'running' state after an unexpected shutdown as 'interrupted'."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT ingestion_id FROM ingestion_runs WHERE status = 'running'"
            ).fetchall()
            if not rows:
                return 0
            self._conn.execute(
                "UPDATE ingestion_runs SET status = 'interrupted', error_message = 'Process interrupted before completion' WHERE status = 'running'"
            )
            return len(rows)
