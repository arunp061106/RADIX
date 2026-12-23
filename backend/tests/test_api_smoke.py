"""API smoke & integration tests for RADIX FastAPI endpoints."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.api import routes as api_routes
from backend.app.api.main import create_app
from backend.app.core.config import Settings
from backend.app.services.pipeline_service import RadixService


@pytest.fixture()
def api_client(tmp_path: Path, monkeypatch):
    repo_root = Path(__file__).resolve().parents[2]
    data_dir = tmp_path / "data"
    settings = Settings(
        data_dir=str(data_dir),
        config_dir=str(repo_root / "configs"),
        reports_dir=str(tmp_path / "reports"),
        duckdb_path=str(data_dir / "catalog" / "radix.duckdb"),
    )
    settings.ensure_directories()
    svc = RadixService(settings=settings)
    monkeypatch.setattr(api_routes, "_service", svc)
    app = create_app()
    with TestClient(app) as client:
        yield client
    svc.catalog.close()


def test_health_overview_scenarios(api_client: TestClient):
    h = api_client.get("/api/v1/health")
    assert h.status_code == 200
    assert h.json()["app"] == "RADIX"

    ov = api_client.get("/api/v1/overview")
    assert ov.status_code == 200
    assert ov.json()["total_datasets"] == 0

    sc = api_client.get("/api/v1/simulation/scenarios")
    assert sc.status_code == 200
    assert "3gpp_umi_ofdm_cdl" in sc.json()["scenarios"]


def test_upload_quality_explorer_analytics_export_flow(api_client: TestClient):
    rng = np.random.default_rng(7)
    n = 50
    df = pd.DataFrame(
        {
            "sample_id": [f"api_s_{i}" for i in range(n)],
            "experiment_id": ["api_exp"] * n,
            "scenario_id": ["api_scen"] * n,
            "snr_db": rng.choice([0.0, 5.0, 10.0, 15.0], size=n),
            "h_real": rng.normal(0, 0.7, size=n),
            "h_imag": rng.normal(0, 0.7, size=n),
        }
    )
    buf = BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)

    up = api_client.post(
        "/api/v1/ingestion/upload",
        files={"file": ("api_sample.csv", buf, "text/csv")},
        data={"source_type": "csv", "dataset_name": "api_rf", "data_origin": "external_measurement"},
    )
    assert up.status_code == 200, up.text
    silver_id = up.json()["silver_dataset"]["dataset_id"]

    # Reject unsupported extension
    bad_ext = api_client.post(
        "/api/v1/ingestion/upload",
        files={"file": ("bad.exe", BytesIO(b"MZ"), "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    # Check quality report & overview
    qr = api_client.get(f"/api/v1/quality/reports/{silver_id}")
    assert qr.status_code == 200
    assert qr.json()["passed"] is True

    ov = api_client.get("/api/v1/overview")
    assert ov.json()["total_records_processed"] == 50

    # SQL explorer
    sq = api_client.post("/api/v1/explorer/sql", json={"sql": "SELECT dataset_id, layer FROM datasets"})
    assert sq.status_code == 200
    assert sq.json()["row_count"] >= 2

    bad_sql = api_client.post("/api/v1/explorer/sql", json={"sql": "DELETE FROM datasets"})
    assert bad_sql.status_code == 400

    # Analytics & Lineage
    an = api_client.get(f"/api/v1/analytics/summary?dataset_id={silver_id}")
    assert an.status_code == 200
    assert an.json()["channel_stats"]["n"] == 50

    lin = api_client.get(f"/api/v1/lineage/{silver_id}/reproducibility")
    assert lin.status_code == 200
    assert lin.json()["dataset_id"] == silver_id

    # Export & download
    ex = api_client.post(
        "/api/v1/exports",
        json={"dataset_id": silver_id, "export_format": "csv", "split_enabled": True},
    )
    assert ex.status_code == 200, ex.text
    export_id = ex.json()["export_id"]
    dl = api_client.get(f"/api/v1/exports/{export_id}/download")
    assert dl.status_code == 200
    assert len(dl.content) > 50


def test_async_background_upload_job(api_client: TestClient):
    df = pd.DataFrame(
        {
            "sample_id": [f"j_{i}" for i in range(25)],
            "experiment_id": ["job_exp"] * 25,
            "scenario_id": ["job_scen"] * 25,
            "snr_db": [10.0] * 25,
            "h_real": [0.5] * 25,
            "h_imag": [-0.5] * 25,
        }
    )
    buf = BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)

    enq = api_client.post(
        "/api/v1/jobs/upload",
        files={"file": ("async_sample.csv", buf, "text/csv")},
        data={"source_type": "csv", "dataset_name": "async_rf"},
    )
    assert enq.status_code == 200
    job_id = enq.json()["job_id"]
    status = api_client.get(f"/api/v1/jobs/{job_id}")
    assert status.status_code == 200
    assert status.json()["status"] in {"pending", "running", "completed"}
