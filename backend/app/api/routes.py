"""REST API routes for RADIX."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from backend.app.core.config import get_settings, get_simulation_config, get_validation_config
from backend.app.schemas.contracts import (
    DataOriginType,
    ExportRequest,
    SimulationRequest,
    SqlQueryRequest,
)
from backend.app.services.job_manager import JobManager
from backend.app.services.pipeline_service import RadixService

router = APIRouter(prefix="/api/v1")

_service: RadixService | None = None
_jobs = JobManager()


def get_service() -> RadixService:
    global _service
    if _service is None:
        _service = RadixService()
    return _service


@router.get("/health")
def health() -> dict[str, Any]:
    svc = get_service()
    gpu_info: dict[str, Any] = {"cuda_available": False, "device_name": None}
    try:
        import torch

        gpu_info["cuda_available"] = torch.cuda.is_available()
        gpu_info["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            gpu_info["device_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            gpu_info["total_vram_mb"] = round(props.total_memory / (1024 * 1024), 1)
    except Exception as exc:
        gpu_info["error"] = str(exc)

    sionna_info: dict[str, Any] = {"installed": False}
    try:
        import sionna

        sionna_info["installed"] = True
        sionna_info["version"] = getattr(sionna, "__version__", "unknown")
    except Exception as exc:
        sionna_info["error"] = str(exc)

    return {
        "status": "ok",
        "app": svc.settings.app_name,
        "version": svc.settings.app_version,
        "gpu": gpu_info,
        "sionna": sionna_info,
        "storage": svc.storage.get_storage_stats(),
    }


@router.get("/overview")
def overview() -> dict[str, Any]:
    svc = get_service()
    stats = svc.catalog.get_overview_stats()
    stats["storage"] = svc.storage.get_storage_stats()
    return stats


# --- Experiments & Simulation ---

@router.get("/simulation/scenarios")
def list_scenarios() -> dict[str, Any]:
    cfg = get_simulation_config()
    return {
        "default_scenario": cfg.get("default_scenario"),
        "scenarios": cfg.get("scenarios", {}),
    }


@router.post("/experiments/run")
def run_experiment(request: SimulationRequest) -> dict[str, Any]:
    svc = get_service()
    try:
        return svc.run_simulation_experiment(request)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/experiments")
def list_experiments(limit: int = Query(default=100, ge=1, le=500)) -> list[dict[str, Any]]:
    return get_service().catalog.list_experiments(limit=limit)


@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: str) -> dict[str, Any]:
    exp = get_service().catalog.get_experiment(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail=f"Experiment '{experiment_id}' not found.")
    return exp


# --- Ingestion ---

@router.post("/ingestion/upload")
async def upload_and_ingest(
    file: UploadFile = File(...),
    source_type: str = Form("auto"),
    dataset_name: str | None = Form(None),
    experiment_id: str | None = Form(None),
    scenario_id: str | None = Form(None),
    data_origin: str | None = Form(None),
    contract_name: str | None = Form(None),
    baseline_dataset_id: str | None = Form(None),
    allow_duplicate_file: bool = Form(False),
) -> dict[str, Any]:
    svc = get_service()
    settings = get_settings()
    filename = Path(file.filename or "upload.bin").name
    ext = Path(filename).suffix.lower()
    if ext not in settings.allowed_extension_set:
        raise HTTPException(
            status_code=400,
            detail=f"File extension '{ext}' is not allowed. Allowed: {sorted(settings.allowed_extension_set)}",
        )

    max_bytes = settings.max_upload_mb * 1024 * 1024
    tmp_dir = Path(tempfile.mkdtemp(prefix="radix_upload_"))
    tmp_path = tmp_dir / filename
    try:
        written = 0
        with tmp_path.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Upload exceeds configured limit of {settings.max_upload_mb} MB.",
                    )
                out.write(chunk)

        origin_enum = DataOriginType(data_origin) if data_origin else None
        return svc.ingest_file(
            file_path=tmp_path,
            source_type=source_type,
            dataset_name=dataset_name,
            experiment_id=experiment_id,
            scenario_id=scenario_id,
            data_origin=origin_enum,
            contract_name=contract_name,
            baseline_dataset_id=baseline_dataset_id,
            allow_duplicate_file=allow_duplicate_file,
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@router.get("/ingestion/runs")
def list_ingestion_runs(limit: int = Query(default=100, ge=1, le=500)) -> list[dict[str, Any]]:
    return get_service().catalog.list_ingestion_runs(limit=limit)


@router.get("/ingestion/runs/{ingestion_id}")
def get_ingestion_run(ingestion_id: str) -> dict[str, Any]:
    run = get_service().catalog.get_ingestion_run(ingestion_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Ingestion run '{ingestion_id}' not found.")
    return run


# --- Datasets & SQL Explorer ---

@router.get("/datasets")
def list_datasets(
    layer: str | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
) -> list[dict[str, Any]]:
    return get_service().catalog.list_datasets(layer=layer, limit=limit)


@router.get("/datasets/{dataset_id}")
def get_dataset(dataset_id: str, version: int | None = Query(default=None)) -> dict[str, Any]:
    ds = get_service().catalog.get_dataset(dataset_id, version=version)
    if not ds:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    return ds


@router.get("/datasets/{dataset_id}/versions")
def list_dataset_versions(dataset_id: str) -> list[dict[str, Any]]:
    return get_service().catalog.list_dataset_versions(dataset_id)


@router.get("/datasets/{dataset_id}/preview")
def preview_dataset(
    dataset_id: str,
    version: int | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
) -> dict[str, Any]:
    try:
        return get_service().preview_dataset(dataset_id, version=version, limit=limit)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/explorer/sql")
def run_sql_query(request: SqlQueryRequest) -> dict[str, Any]:
    try:
        return get_service().catalog.execute_readonly_sql(request.sql, limit=request.limit)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"SQL execution error: {exc}") from exc


# --- SignalTrust Quality ---

@router.get("/quality/config")
def quality_config() -> dict[str, Any]:
    return get_validation_config()


@router.get("/quality/reports")
def list_quality_reports(
    dataset_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> list[dict[str, Any]]:
    return get_service().catalog.list_quality_reports(dataset_id=dataset_id, limit=limit)


@router.get("/quality/reports/{dataset_id}")
def get_latest_quality(dataset_id: str, version: int | None = Query(default=None)) -> dict[str, Any]:
    svc = get_service()
    ds = svc.catalog.get_dataset(dataset_id, version=version)
    if not ds:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    report = svc.catalog.get_latest_quality_report(ds["dataset_id"], ds["version"])
    if not report:
        raise HTTPException(status_code=404, detail="No SignalTrust report found for this dataset version.")
    return report


# --- Analytics ---

@router.get("/analytics/summary")
def analytics_summary(dataset_id: str | None = Query(default=None)) -> dict[str, Any]:
    try:
        return get_service().analytics.get_summary_analytics(dataset_id=dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/analytics/iq-sample")
def analytics_iq_sample(
    dataset_id: str = Query(...),
    limit: int = Query(default=500, ge=20, le=2000),
) -> dict[str, Any]:
    """Return real sampled complex (h_real, h_imag) points from Silver (and Rejected if present)."""
    svc = get_service()
    ds = svc.catalog.get_dataset(dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    p_path = svc.storage.resolve(ds["storage_path"])
    if ds["file_format"] != "parquet" or not p_path.exists():
        return {"dataset_id": dataset_id, "points": [], "rejected_points": [], "has_complex": False}

    fields = {f["name"] for f in svc.storage.read_parquet_schema(p_path)["fields"]}
    if not {"h_real", "h_imag"}.issubset(fields):
        return {"dataset_id": dataset_id, "points": [], "rejected_points": [], "has_complex": False}

    snr_expr = "snr_db" if "snr_db" in fields else "NULL AS snr_db"
    pow_expr = "h_power_db" if "h_power_db" in fields else "NULL AS h_power_db"
    df = svc.catalog.query_parquet_df(
        p_path,
        f"""
        SELECT h_real, h_imag, {snr_expr}, {pow_expr}
        FROM {{table}}
        WHERE h_real IS NOT NULL AND h_imag IS NOT NULL
          AND isfinite(h_real) AND isfinite(h_imag)
        USING SAMPLE {int(limit)} ROWS
        """,
    )
    points = [
        {
            "re": round(float(r["h_real"]), 5),
            "im": round(float(r["h_imag"]), 5),
            "snr_db": None if r["snr_db"] is None or r["snr_db"] != r["snr_db"] else round(float(r["snr_db"]), 2),
            "power_db": None if r["h_power_db"] is None or r["h_power_db"] != r["h_power_db"] else round(float(r["h_power_db"]), 2),
        }
        for r in df.to_dict(orient="records")
    ]

    # Check matching rejected dataset if it exists (finite anomalies only so chart stays readable)
    rejected_points: list[dict[str, Any]] = []
    rej_id = dataset_id.replace("silver_", "rejected_", 1)
    rej_ds = svc.catalog.get_dataset(rej_id)
    if rej_ds and rej_ds["file_format"] == "parquet":
        r_path = svc.storage.resolve(rej_ds["storage_path"])
        if r_path.exists():
            r_fields = {f["name"] for f in svc.storage.read_parquet_schema(r_path)["fields"]}
            if {"h_real", "h_imag"}.issubset(r_fields):
                reason_expr = "_rejection_reason" if "_rejection_reason" in r_fields else "'quarantined' AS _rejection_reason"
                rdf = svc.catalog.query_parquet_df(
                    r_path,
                    f"""
                    SELECT h_real, h_imag, {reason_expr}
                    FROM {{table}}
                    LIMIT 200
                    """,
                )
                for r in rdf.to_dict(orient="records"):
                    re_v, im_v = r["h_real"], r["h_imag"]
                    is_fin = (
                        re_v is not None and im_v is not None
                        and re_v == re_v and im_v == im_v
                        and abs(float(re_v)) < 1e9 and abs(float(im_v)) < 1e9
                    )
                    rejected_points.append(
                        {
                            "re": round(float(re_v), 4) if is_fin else None,
                            "im": round(float(im_v), 4) if is_fin else None,
                            "reason": str(r["_rejection_reason"]),
                            "non_finite": not is_fin,
                        }
                    )

    return {
        "dataset_id": ds["dataset_id"],
        "version": ds["version"],
        "data_origin": ds["data_origin"],
        "tensor_shape": ds.get("tensor_shape", []),
        "has_complex": True,
        "points": points,
        "rejected_points": rejected_points,
    }


# --- Lineage & Reproducibility ---

@router.get("/lineage")
def list_lineage(dataset_id: str | None = Query(default=None)) -> list[dict[str, Any]]:
    return get_service().catalog.list_lineage_edges(dataset_id=dataset_id)


@router.get("/lineage/{dataset_id}/reproducibility")
def reproducibility_report(dataset_id: str, version: int | None = Query(default=None)) -> dict[str, Any]:
    try:
        return get_service().get_reproducibility(dataset_id, version=version)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# --- Export & Audit ---

@router.post("/exports")
def create_export(request: ExportRequest) -> dict[str, Any]:
    try:
        return get_service().export(request).model_dump()
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/exports")
def list_exports(limit: int = Query(default=100, ge=1, le=500)) -> list[dict[str, Any]]:
    return get_service().catalog.list_exports(limit=limit)


@router.get("/exports/{export_id}/download")
def download_export(export_id: str) -> FileResponse:
    svc = get_service()
    exports = svc.catalog.list_exports(limit=500)
    match = next((e for e in exports if e["export_id"] == export_id), None)
    if not match:
        raise HTTPException(status_code=404, detail=f"Export '{export_id}' not found.")
    file_path = svc.storage.resolve(match["export_path"])
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Export artifact file missing on disk.")
    return FileResponse(path=str(file_path), filename=file_path.name)


@router.get("/audits/overrides")
def list_override_audits() -> list[dict[str, Any]]:
    return get_service().catalog.list_override_audits()


@router.get("/reports/benchmark")
def get_benchmark_report() -> dict[str, Any]:
    import json

    p = get_settings().reports_root / "benchmark_cpu_vs_gpu.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Benchmark report not found. Run scripts/benchmark_radix.py.")
    return json.loads(p.read_text(encoding="utf-8"))


@router.get("/reports/signaltrust-evaluation")
def get_signaltrust_evaluation() -> dict[str, Any]:
    import json

    p = get_settings().reports_root / "signaltrust_evaluation.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="SignalTrust evaluation report not found. Run scripts/evaluate_signaltrust.py.")
    return json.loads(p.read_text(encoding="utf-8"))


@router.get("/reports/ml-impact")
def get_ml_impact_report() -> dict[str, Any]:
    import json

    p = get_settings().reports_root / "ml_impact_report.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="ML impact report not found. Run scripts/train_channel_estimator.py.")
    return json.loads(p.read_text(encoding="utf-8"))


# --- Async Background Jobs ---

@router.post("/jobs/experiments")
def enqueue_experiment_job(request: SimulationRequest, background_tasks: BackgroundTasks) -> dict[str, Any]:
    svc = get_service()
    job = _jobs.create_job("simulation", f"Sionna {request.scenario_id} (seed={request.seed})")
    background_tasks.add_task(_jobs.run_job, job["job_id"], lambda: svc.run_simulation_experiment(request))
    return job


@router.post("/jobs/upload")
async def enqueue_upload_job(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    source_type: str = Form("auto"),
    dataset_name: str | None = Form(None),
    experiment_id: str | None = Form(None),
    scenario_id: str | None = Form(None),
    data_origin: str | None = Form(None),
    contract_name: str | None = Form(None),
    baseline_dataset_id: str | None = Form(None),
    allow_duplicate_file: bool = Form(False),
) -> dict[str, Any]:
    svc = get_service()
    settings = get_settings()
    filename = Path(file.filename or "upload.bin").name
    ext = Path(filename).suffix.lower()
    if ext not in settings.allowed_extension_set:
        raise HTTPException(status_code=400, detail=f"File extension '{ext}' is not allowed.")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    tmp_dir = Path(tempfile.mkdtemp(prefix="radix_async_up_"))
    tmp_path = tmp_dir / filename
    written = 0
    with tmp_path.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            written += len(chunk)
            if written > max_bytes:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise HTTPException(status_code=413, detail=f"Upload exceeds {settings.max_upload_mb} MB limit.")
            out.write(chunk)

    origin_enum = DataOriginType(data_origin) if data_origin else None
    job = _jobs.create_job("ingestion", f"Ingest {filename} ({source_type})")

    def _run():
        try:
            return svc.ingest_file(
                file_path=tmp_path,
                source_type=source_type,
                dataset_name=dataset_name,
                experiment_id=experiment_id,
                scenario_id=scenario_id,
                data_origin=origin_enum,
                contract_name=contract_name,
                baseline_dataset_id=baseline_dataset_id,
                allow_duplicate_file=allow_duplicate_file,
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    background_tasks.add_task(_jobs.run_job, job["job_id"], _run)
    return job


@router.get("/jobs")
def list_jobs(limit: int = Query(default=50, ge=1, le=200)) -> list[dict[str, Any]]:
    return _jobs.list_jobs(limit=limit)


@router.get("/jobs/{job_id}")
def get_job_status(job_id: str) -> dict[str, Any]:
    job = _jobs.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


@router.post("/demo/run-journey")
def run_journey_demo() -> dict[str, Any]:
    """Generate a controlled simulated RF fixture with known issues and execute the real RADIX pipeline.

    Explicitly tagged as synthetic/simulated demo data. All returned counts, failed rules,
    duration, and output paths come from the actual backend execution.
    """
    import tempfile
    import numpy as np
    import pandas as pd
    from backend.app.core.hashing import make_id

    svc = get_service()
    rng = np.random.default_rng(2026)
    n_clean = 1000
    demo_exp_id = make_id("demo")
    df = pd.DataFrame(
        {
            "sample_id": [f"RF-{1000 + i}" for i in range(n_clean)],
            "experiment_id": [demo_exp_id] * n_clean,
            "scenario_id": ["radix_journey_demo"] * n_clean,
            "snr_db": np.round(rng.choice([-5.0, 0.0, 5.0, 10.0, 15.0, 20.0], size=n_clean), 2),
            "h_real": np.round(rng.normal(0.0, 0.707, size=n_clean), 5),
            "h_imag": np.round(rng.normal(0.0, 0.707, size=n_clean), 5),
            "timestamp_utc": pd.date_range("2026-12-23T12:00:00Z", periods=n_clean, freq="50ms").strftime(
                "%Y-%m-%dT%H:%M:%S.%fZ"
            ),
        }
    )

    # Inject controlled, documented quality problems
    # 1) Invalid numerical values (NaN / Inf)
    for idx in (12, 48, 95, 140, 210, 315):
        df.loc[idx, "h_real"] = np.nan
    for idx in (22, 165, 290, 410):
        df.loc[idx, "h_imag"] = np.inf
    # 2) Extreme SNR / magnitude outliers
    for idx in (77, 188, 360, 520):
        df.loc[idx, "snr_db"] = 135.0
    for idx in (110, 455, 680):
        df.loc[idx, "h_real"] = 240.0
    # 3) Missing measurement (SNR null)
    for idx in (55, 250, 495, 720, 815):
        df.loc[idx, "snr_db"] = np.nan
    # 4) Inconsistent metadata (mismatched experiment_id)
    for idx in (130, 390, 610):
        df.loc[idx, "experiment_id"] = "exp_legacy_unknown"
    # 5) Invalid timestamp
    for idx in (275, 580):
        df.loc[idx, "timestamp_utc"] = "INVALID_TS"
    # 6) Duplicate observations (append 10 exact duplicates)
    dups = df.iloc[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]].copy()
    df = pd.concat([df, dups], ignore_index=True)

    tmp_dir = Path(tempfile.mkdtemp(prefix="radix_demo_"))
    csv_path = tmp_dir / f"{demo_exp_id}_simulated_rf.csv"
    try:
        df.to_csv(csv_path, index=False)
        pipeline_res = svc.ingest_file(
            file_path=csv_path,
            source_type="csv",
            dataset_name=f"journey_demo",
            experiment_id=demo_exp_id,
            scenario_id="radix_journey_demo",
            data_origin=DataOriginType.EXTERNAL_SYNTHETIC,
            contract_name="canonical_channel_observation",
            allow_duplicate_file=True,
        )
        return {
            "is_simulated_demo": True,
            "experiment_id": demo_exp_id,
            "injected_fault_summary": {
                "invalid_numerical_nan_inf": 10,
                "out_of_range_snr_or_magnitude": 7,
                "missing_snr_values": 5,
                "inconsistent_metadata": 3,
                "invalid_timestamps": 2,
                "duplicate_records": 10,
            },
            "ingestion": pipeline_res["ingestion"],
            "silver_dataset": pipeline_res["silver_dataset"],
            "gold_dataset": pipeline_res["gold_dataset"],
            "rejected_dataset": pipeline_res["rejected_dataset"],
            "quality_report": pipeline_res["quality_report"],
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
