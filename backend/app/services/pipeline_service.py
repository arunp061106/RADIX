"""Core orchestration service tying Ingestion, SignalTrust, Transformation, Storage, and Lineage together."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.app.analytics.engine import WirelessAnalyticsEngine
from backend.app.core.config import Settings, get_settings
from backend.app.core.hashing import make_id, sha256_file, utc_now_iso
from backend.app.core.logging import get_logger
from backend.app.export.exporter import export_dataset
from backend.app.ingestion.adapters import IngestedPayload, load_dataset_by_source
from backend.app.lineage.tracker import build_reproducibility_report, record_lineage
from backend.app.schemas.contracts import (
    DataLayer,
    DataOriginType,
    DatasetRecord,
    ExperimentManifest,
    ExportRecord,
    ExportRequest,
    IngestionRunRecord,
    IngestionStatus,
    SimulationRequest,
)
from backend.app.storage.catalog import CatalogStore
from backend.app.storage.local import LocalStorageBackend
from backend.app.transformation.pipeline import build_gold_dataframe, build_silver_dataframe
from backend.app.validation.signaltrust import evaluate_dataset

logger = get_logger("pipeline_service")


def _schema_from_df(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "fields": [
            {"name": str(col), "dtype": str(dtype), "nullable": bool(df[col].isna().any())}
            for col, dtype in df.dtypes.items()
        ]
    }


def _detect_complex_columns(df: pd.DataFrame) -> list[dict[str, str]]:
    pairs: list[dict[str, str]] = []
    if {"h_real", "h_imag"}.issubset(df.columns):
        pairs.append({"name": "channel_coefficient", "real": "h_real", "imag": "h_imag"})
    return pairs


def _collect_software_versions() -> dict[str, str]:
    import platform
    import pyarrow as pa
    import duckdb
    import pydantic

    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pa.__version__,
        "duckdb": duckdb.__version__,
        "pydantic": pydantic.__version__,
    }
    try:
        import torch

        versions["torch"] = torch.__version__
        versions["cuda_available"] = str(torch.cuda.is_available())
    except Exception:
        pass
    try:
        import sionna

        versions["sionna"] = getattr(sionna, "__version__", "installed")
    except Exception:
        pass
    return versions


class RadixService:
    """High-level facade consumed by FastAPI routes, CLI scripts, and tests."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.storage = LocalStorageBackend(self.settings)
        self.catalog = CatalogStore(self.settings)
        self.analytics = WirelessAnalyticsEngine(self.catalog, self.storage)
        recovered = self.catalog.recover_interrupted_runs()
        if recovered:
            logger.warning(f"Recovered {recovered} interrupted ingestion run(s) on startup.")

    def ingest_file(
        self,
        file_path: Path,
        source_type: str = "auto",
        dataset_name: str | None = None,
        experiment_id: str | None = None,
        scenario_id: str | None = None,
        data_origin: DataOriginType | None = None,
        contract_name: str | None = None,
        baseline_dataset_id: str | None = None,
        allow_duplicate_file: bool = False,
        manifest: ExperimentManifest | None = None,
    ) -> dict[str, Any]:
        """Execute full Raw -> SignalTrust -> Silver -> Gold -> Lineage pipeline for a source file."""
        t0 = time.perf_counter()
        ingestion_id = make_id("ing")
        started_at = utc_now_iso()
        logs: list[str] = [f"[{started_at}] Starting ingestion {ingestion_id} for {file_path.name} (source={source_type})"]

        if not file_path.exists():
            raise FileNotFoundError(f"Source file does not exist: {file_path}")

        file_hash = sha256_file(file_path)
        file_size = file_path.stat().st_size

        # Duplicate ingestion protection
        if not allow_duplicate_file:
            existing = self.catalog.find_ingestion_by_hash(file_hash)
            if existing:
                logs.append(f"Duplicate file hash detected (matches ingestion {existing['ingestion_id']}).")
                run_rec = IngestionRunRecord(
                    ingestion_id=ingestion_id,
                    source_type=source_type,
                    source_filename=file_path.name,
                    experiment_id=experiment_id,
                    scenario_id=scenario_id,
                    data_origin=data_origin or DataOriginType.EXTERNAL_MEASUREMENT,
                    status=IngestionStatus.FAILED,
                    started_at=started_at,
                    finished_at=utc_now_iso(),
                    duration_s=round(time.perf_counter() - t0, 4),
                    raw_file_sha256=file_hash,
                    raw_size_bytes=file_size,
                    error_message=f"Duplicate file already ingested in run {existing['ingestion_id']}. Pass allow_duplicate_file=true to ingest a new version.",
                    logs=logs,
                )
                self.catalog.save_ingestion_run(run_rec)
                raise ValueError(run_rec.error_message)

        # Persist initial RUNNING record for recovery tracking
        init_rec = IngestionRunRecord(
            ingestion_id=ingestion_id,
            source_type=source_type,
            source_filename=file_path.name,
            experiment_id=experiment_id,
            scenario_id=scenario_id,
            data_origin=data_origin or DataOriginType.EXTERNAL_MEASUREMENT,
            status=IngestionStatus.RUNNING,
            started_at=started_at,
            raw_file_sha256=file_hash,
            raw_size_bytes=file_size,
            logs=logs,
        )
        self.catalog.save_ingestion_run(init_rec)

        try:
            # 1. Preserve immutable RAW copy
            raw_rel = f"raw/{ingestion_id}/{file_path.name}"
            raw_dest = self.storage.copy_file_atomic(file_path, raw_rel)
            logs.append(f"Stored immutable raw file at {raw_rel} (sha256={file_hash[:12]}...)")

            # 2. Load via source adapter
            payload: IngestedPayload = load_dataset_by_source(
                raw_dest,
                source_type=source_type,
                experiment_id=experiment_id,
                scenario_id=scenario_id,
                data_origin=data_origin,
            )
            eff_origin = data_origin or payload.data_origin
            eff_exp_id = experiment_id or (manifest.experiment_id if manifest else None) or payload.extracted_metadata.get("experiment_id") or ingestion_id
            eff_scen_id = scenario_id or (manifest.scenario_id if manifest else None) or payload.extracted_metadata.get("scenario_id") or "unspecified"
            eff_contract = contract_name or payload.contract_name
            raw_df = payload.dataframe
            logs.append(
                f"Adapter '{payload.source_type}' parsed {len(raw_df)} rows x {len(raw_df.columns)} cols "
                f"(origin={eff_origin.value}, contract={eff_contract})"
            )

            # Determine dataset ID and version
            base_slug = (dataset_name or file_path.stem).lower()
            base_slug = "".join(c if c.isalnum() or c == "_" else "_" for c in base_slug).strip("_")[:48] or "dataset"
            raw_ds_id = f"raw_{base_slug}"
            silver_ds_id = f"silver_{base_slug}"
            gold_ds_id = f"gold_{base_slug}"
            rejected_ds_id = f"rejected_{base_slug}"

            raw_ver = self.catalog.next_dataset_version(raw_ds_id)
            silver_ver = self.catalog.next_dataset_version(silver_ds_id)
            sw_versions = _collect_software_versions()

            # Register RAW dataset metadata record
            raw_record = DatasetRecord(
                dataset_id=raw_ds_id,
                version=raw_ver,
                name=f"{base_slug} (Raw)",
                layer=DataLayer.RAW,
                source_type=payload.source_type,
                data_origin=eff_origin,
                experiment_id=eff_exp_id,
                scenario_id=eff_scen_id,
                ingestion_id=ingestion_id,
                storage_path=raw_rel,
                file_format=file_path.suffix.lstrip(".").lower() or "raw",
                content_hash_sha256=file_hash,
                schema_version="1.0.0",
                schema_json=_schema_from_df(raw_df),
                row_count=int(len(raw_df)),
                column_count=int(len(raw_df.columns)),
                size_bytes=file_size,
                has_complex_values=bool(payload.complex_dtype or _detect_complex_columns(raw_df)),
                complex_columns=_detect_complex_columns(raw_df),
                tensor_shape=payload.tensor_shape,
                created_at=utc_now_iso(),
                metadata={
                    **payload.extracted_metadata,
                    "tensor_axis_labels": payload.tensor_axis_labels,
                    "complex_dtype": payload.complex_dtype,
                    "schema_version": "1.0.0",
                    "source_type": payload.source_type,
                },
            )
            self.catalog.register_dataset(raw_record)

            # Optional baseline for SignalTrust statistical drift comparison
            baseline_df = None
            if baseline_dataset_id:
                base_ds = self.catalog.get_dataset(baseline_dataset_id)
                if base_ds and base_ds["file_format"] == "parquet":
                    baseline_df = self.storage.read_parquet(base_ds["storage_path"])
                    logs.append(f"Loaded drift baseline dataset '{baseline_dataset_id}' v{base_ds['version']} ({len(baseline_df)} rows)")

            # 3. SignalTrust Validation
            val_meta = {
                "schema_version": "1.0.0",
                "source_type": payload.source_type,
                "tensor_shape": payload.tensor_shape,
                "complex_dtype": payload.complex_dtype,
            }
            val_result = evaluate_dataset(
                df=raw_df,
                dataset_id=silver_ds_id,
                dataset_version=silver_ver,
                data_origin=eff_origin,
                experiment_id=eff_exp_id,
                contract_name=eff_contract,
                metadata=val_meta,
                baseline_df=baseline_df,
                settings=self.settings,
            )
            report = val_result.report
            logs.append(
                f"SignalTrust score={report.overall_score} (critical={report.critical_count}, "
                f"warning={report.warning_count}, rejected={report.rejected_records}, eligibility={report.export_eligibility.value})"
            )

            # 4. Transform -> SILVER & REJECTED (never mutating raw)
            silver_df, rejected_df = build_silver_dataframe(
                raw_df=raw_df,
                rejected_mask=val_result.rejected_mask,
                experiment_id=eff_exp_id,
                scenario_id=eff_scen_id,
                ingestion_id=ingestion_id,
                data_origin=eff_origin.value,
            )

            # Save rejected records explicitly if any
            rejected_record = None
            if not rejected_df.empty:
                rej_ver = self.catalog.next_dataset_version(rejected_ds_id)
                rej_reasons = [
                    "; ".join(val_result.rejected_reasons.get(int(src_idx), ["validation_rule"]))
                    for src_idx in rejected_df["_source_row_idx"].tolist()
                ]
                rejected_df["_rejection_reason"] = rej_reasons
                rej_rel = f"rejected/{rejected_ds_id}/v{rej_ver}/data.parquet"
                _, rej_size, rej_hash = self.storage.write_parquet_atomic(
                    rej_rel,
                    rejected_df,
                    metadata={"radix_layer": "rejected", "ingestion_id": ingestion_id},
                )
                rejected_record = DatasetRecord(
                    dataset_id=rejected_ds_id,
                    version=rej_ver,
                    name=f"{base_slug} (Rejected)",
                    layer=DataLayer.REJECTED,
                    source_type=payload.source_type,
                    data_origin=eff_origin,
                    experiment_id=eff_exp_id,
                    scenario_id=eff_scen_id,
                    ingestion_id=ingestion_id,
                    parent_dataset_id=raw_ds_id,
                    parent_version=raw_ver,
                    storage_path=rej_rel,
                    file_format="parquet",
                    content_hash_sha256=rej_hash,
                    row_count=int(len(rejected_df)),
                    column_count=int(len(rejected_df.columns)),
                    size_bytes=rej_size,
                    has_complex_values=bool(_detect_complex_columns(rejected_df)),
                    complex_columns=_detect_complex_columns(rejected_df),
                    created_at=utc_now_iso(),
                    metadata={"reason_summary": f"{len(rejected_df)} quarantined records"},
                )
                self.catalog.register_dataset(rejected_record)
                record_lineage(
                    self.catalog,
                    child_dataset_id=rejected_ds_id,
                    child_version=rej_ver,
                    parent_dataset_id=raw_ds_id,
                    parent_version=raw_ver,
                    transformation="signaltrust_reject_isolation",
                    ingestion_id=ingestion_id,
                    experiment_id=eff_exp_id,
                    random_seed=manifest.random_seed if manifest else None,
                    software_versions=sw_versions,
                    details={"rejected_rows": int(len(rejected_df))},
                )

            # Save SILVER Parquet
            silver_rel = f"silver/{silver_ds_id}/v{silver_ver}/data.parquet"
            _, silver_size, silver_hash = self.storage.write_parquet_atomic(
                silver_rel,
                silver_df,
                metadata={
                    "radix_layer": "silver",
                    "data_origin": eff_origin.value,
                    "experiment_id": eff_exp_id,
                    "ingestion_id": ingestion_id,
                    "schema_version": "1.0.0",
                },
            )
            silver_record = DatasetRecord(
                dataset_id=silver_ds_id,
                version=silver_ver,
                name=f"{base_slug} (Silver)",
                layer=DataLayer.SILVER,
                source_type=payload.source_type,
                data_origin=eff_origin,
                experiment_id=eff_exp_id,
                scenario_id=eff_scen_id,
                ingestion_id=ingestion_id,
                parent_dataset_id=raw_ds_id,
                parent_version=raw_ver,
                storage_path=silver_rel,
                file_format="parquet",
                content_hash_sha256=silver_hash,
                schema_version="1.0.0",
                schema_json=_schema_from_df(silver_df),
                row_count=int(len(silver_df)),
                column_count=int(len(silver_df.columns)),
                size_bytes=silver_size,
                has_complex_values=bool(_detect_complex_columns(silver_df)),
                complex_columns=_detect_complex_columns(silver_df),
                tensor_shape=payload.tensor_shape,
                quality_score=report.overall_score,
                export_eligibility=report.export_eligibility,
                created_at=utc_now_iso(),
                metadata={
                    "contract_name": eff_contract,
                    "tensor_axis_labels": payload.tensor_axis_labels,
                    "complex_dtype": payload.complex_dtype,
                    "original_shape": payload.tensor_shape,
                },
            )
            self.catalog.register_dataset(silver_record)
            self.catalog.save_quality_report(report)
            record_lineage(
                self.catalog,
                child_dataset_id=silver_ds_id,
                child_version=silver_ver,
                parent_dataset_id=raw_ds_id,
                parent_version=raw_ver,
                transformation="standardize_raw_to_silver",
                ingestion_id=ingestion_id,
                experiment_id=eff_exp_id,
                random_seed=manifest.random_seed if manifest else None,
                software_versions=sw_versions,
                details={
                    "quality_score": report.overall_score,
                    "rows_valid": int(len(silver_df)),
                    "rows_rejected": int(len(rejected_df)),
                },
            )

            # 5. Transform -> GOLD analytical summary
            gold_record = None
            gold_df = build_gold_dataframe(silver_df)
            if not gold_df.empty:
                gold_ver = self.catalog.next_dataset_version(gold_ds_id)
                gold_rel = f"gold/{gold_ds_id}/v{gold_ver}/data.parquet"
                _, gold_size, gold_hash = self.storage.write_parquet_atomic(
                    gold_rel,
                    gold_df,
                    metadata={
                        "radix_layer": "gold",
                        "data_origin": eff_origin.value,
                        "experiment_id": eff_exp_id,
                        "parent_dataset_id": silver_ds_id,
                    },
                )
                gold_record = DatasetRecord(
                    dataset_id=gold_ds_id,
                    version=gold_ver,
                    name=f"{base_slug} (Gold Summary)",
                    layer=DataLayer.GOLD,
                    source_type=payload.source_type,
                    data_origin=eff_origin,
                    experiment_id=eff_exp_id,
                    scenario_id=eff_scen_id,
                    ingestion_id=ingestion_id,
                    parent_dataset_id=silver_ds_id,
                    parent_version=silver_ver,
                    storage_path=gold_rel,
                    file_format="parquet",
                    content_hash_sha256=gold_hash,
                    schema_version="1.0.0",
                    schema_json=_schema_from_df(gold_df),
                    row_count=int(len(gold_df)),
                    column_count=int(len(gold_df.columns)),
                    size_bytes=gold_size,
                    has_complex_values=False,
                    quality_score=report.overall_score,
                    export_eligibility=report.export_eligibility,
                    created_at=utc_now_iso(),
                    metadata={"aggregation_level": "experiment_scenario_snr"},
                )
                self.catalog.register_dataset(gold_record)
                record_lineage(
                    self.catalog,
                    child_dataset_id=gold_ds_id,
                    child_version=gold_ver,
                    parent_dataset_id=silver_ds_id,
                    parent_version=silver_ver,
                    transformation="aggregate_silver_to_gold",
                    ingestion_id=ingestion_id,
                    experiment_id=eff_exp_id,
                    random_seed=manifest.random_seed if manifest else None,
                    software_versions=sw_versions,
                    details={"summary_rows": int(len(gold_df))},
                )

            duration = round(time.perf_counter() - t0, 4)
            dup_count = sum(i.affected_count for i in report.issues if i.rule_id == "INT_DUPLICATE_RECORDS")
            missing_cells = int(raw_df.isna().sum().sum())
            status = (
                IngestionStatus.COMPLETED_WITH_WARNINGS
                if (report.warning_count > 0 or report.critical_count > 0)
                else IngestionStatus.COMPLETED
            )
            logs.append(f"Pipeline finished in {duration}s with status={status.value}.")

            done_rec = IngestionRunRecord(
                ingestion_id=ingestion_id,
                source_type=payload.source_type,
                source_filename=file_path.name,
                dataset_id=silver_ds_id,
                dataset_version=silver_ver,
                experiment_id=eff_exp_id,
                scenario_id=eff_scen_id,
                data_origin=eff_origin,
                status=status,
                started_at=started_at,
                finished_at=utc_now_iso(),
                duration_s=duration,
                rows_received=int(len(raw_df)),
                rows_valid=int(len(silver_df)),
                rows_rejected=int(len(rejected_df)),
                duplicates_detected=int(dup_count),
                missing_cells_detected=missing_cells,
                raw_file_path=raw_rel,
                raw_file_sha256=file_hash,
                raw_size_bytes=file_size,
                logs=logs,
                metadata={
                    "contract_name": eff_contract,
                    "quality_report_id": report.report_id,
                    "gold_dataset_id": gold_record.dataset_id if gold_record else None,
                    "rejected_dataset_id": rejected_record.dataset_id if rejected_record else None,
                },
            )
            self.catalog.save_ingestion_run(done_rec)

            return {
                "ingestion": done_rec.model_dump(),
                "raw_dataset": raw_record.model_dump(),
                "silver_dataset": silver_record.model_dump(),
                "gold_dataset": gold_record.model_dump() if gold_record else None,
                "rejected_dataset": rejected_record.model_dump() if rejected_record else None,
                "quality_report": report.model_dump(),
            }

        except Exception as exc:
            duration = round(time.perf_counter() - t0, 4)
            logs.append(f"ERROR: {exc}")
            fail_rec = IngestionRunRecord(
                ingestion_id=ingestion_id,
                source_type=source_type,
                source_filename=file_path.name,
                experiment_id=experiment_id,
                scenario_id=scenario_id,
                data_origin=data_origin or DataOriginType.EXTERNAL_MEASUREMENT,
                status=IngestionStatus.FAILED,
                started_at=started_at,
                finished_at=utc_now_iso(),
                duration_s=duration,
                raw_file_sha256=file_hash,
                raw_size_bytes=file_size,
                error_message=str(exc),
                logs=logs,
            )
            self.catalog.save_ingestion_run(fail_rec)
            raise

    def run_simulation_experiment(self, request: SimulationRequest) -> dict[str, Any]:
        """Generate a reproducible Sionna dataset, persist manifest, and optionally run full pipeline."""
        from backend.app.simulation.sionna_generator import generate_sionna_dataset

        out_dir = self.settings.manifests_dir / "staging"
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_path, manifest = generate_sionna_dataset(request, output_dir=out_dir, settings=self.settings)

        manifest_rel = f"manifests/{manifest.experiment_id}.json"
        manifest_path = self.storage.write_json_atomic(manifest_rel, manifest.model_dump(), allow_overwrite=True)
        self.catalog.upsert_experiment(manifest, self.storage.relative_str(manifest_path))

        pipeline_result = None
        if request.auto_run_pipeline:
            pipeline_result = self.ingest_file(
                file_path=npz_path,
                source_type="sionna_npz",
                dataset_name=f"{manifest.scenario_id}_seed{manifest.random_seed}",
                experiment_id=manifest.experiment_id,
                scenario_id=manifest.scenario_id,
                data_origin=DataOriginType.SYNTHETIC_SIMULATION,
                contract_name="canonical_channel_observation",
                allow_duplicate_file=True,
                manifest=manifest,
            )
        return {
            "manifest": manifest.model_dump(),
            "manifest_path": self.storage.relative_str(manifest_path),
            "pipeline_result": pipeline_result,
        }

    def preview_dataset(self, dataset_id: str, version: int | None = None, limit: int = 50) -> dict[str, Any]:
        ds = self.catalog.get_dataset(dataset_id, version=version)
        if not ds:
            raise KeyError(f"Dataset '{dataset_id}' (version={version}) not found.")
        p = self.storage.resolve(ds["storage_path"])
        if ds["file_format"] == "parquet":
            df = self.catalog.query_parquet_df(p, "SELECT * FROM {table}", limit=limit)
        elif ds["file_format"] == "csv":
            df = pd.read_csv(p, nrows=limit)
        else:
            payload = load_dataset_by_source(p, source_type=ds["source_type"])
            df = payload.dataframe.head(limit)
        # Convert NaN/Inf to JSON-safe None
        records = json.loads(df.replace([np.inf, -np.inf], np.nan).to_json(orient="records", date_format="iso"))
        return {
            "dataset_id": ds["dataset_id"],
            "version": ds["version"],
            "columns": list(df.columns),
            "rows": records,
            "total_rows": ds["row_count"],
        }

    def get_reproducibility(self, dataset_id: str, version: int | None = None) -> dict[str, Any]:
        return build_reproducibility_report(self.catalog, dataset_id, version=version)

    def export(self, request: ExportRequest) -> ExportRecord:
        return export_dataset(request, self.catalog, self.storage)
