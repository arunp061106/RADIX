"""Comprehensive automated test suite for RADIX (non-GPU core pipeline, SignalTrust, storage, analytics, export, API)."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.schemas.contracts import DataOriginType, ExportEligibilityStatus, ExportRequest, Severity
from backend.app.services.pipeline_service import RadixService
from backend.app.validation.signaltrust import evaluate_dataset


@pytest.fixture()
def radix_env(tmp_path: Path) -> tuple[Settings, RadixService]:
    repo_root = Path(__file__).resolve().parents[2]
    data_dir = tmp_path / "data"
    reports_dir = tmp_path / "reports"
    settings = Settings(
        data_dir=str(data_dir),
        config_dir=str(repo_root / "configs"),
        reports_dir=str(reports_dir),
        duckdb_path=str(data_dir / "catalog" / "radix.duckdb"),
    )
    settings.ensure_directories()
    svc = RadixService(settings=settings)
    yield settings, svc
    svc.catalog.close()


def _make_valid_channel_df(n: int = 120, seed: int = 42, with_timestamps: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    h_real = rng.normal(0.0, 0.707, size=n)
    h_imag = rng.normal(0.0, 0.707, size=n)
    df = pd.DataFrame(
        {
            "sample_id": [f"exp1_{i}" for i in range(n)],
            "experiment_id": ["exp_test_01"] * n,
            "scenario_id": ["test_umi"] * n,
            "snr_db": rng.choice([-5.0, 0.0, 5.0, 10.0, 15.0], size=n),
            "h_real": h_real,
            "h_imag": h_imag,
        }
    )
    if with_timestamps:
        df["timestamp_utc"] = pd.date_range("2026-01-01T00:00:00Z", periods=n, freq="100ms").strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    return df


def test_valid_csv_ingestion_and_complex_roundtrip(tmp_path: Path, radix_env):
    _, svc = radix_env
    df = _make_valid_channel_df(100, seed=7, with_timestamps=True)
    csv_path = tmp_path / "valid_rf.csv"
    df.to_csv(csv_path, index=False)

    res = svc.ingest_file(
        csv_path,
        source_type="csv",
        dataset_name="valid_rf",
        experiment_id="exp_test_01",
        scenario_id="test_umi",
        data_origin=DataOriginType.EXTERNAL_MEASUREMENT,
    )
    assert res["ingestion"]["status"] == "completed"
    assert res["ingestion"]["rows_received"] == 100
    assert res["ingestion"]["rows_rejected"] == 0
    assert res["quality_report"]["passed"] is True
    assert res["quality_report"]["overall_score"] >= 90.0

    # Verify lossless complex values preserved in Silver Parquet
    silver_df = svc.storage.read_parquet(res["silver_dataset"]["storage_path"])
    np.testing.assert_allclose(silver_df["h_real"].to_numpy(), df["h_real"].to_numpy(), atol=1e-12)
    np.testing.assert_allclose(silver_df["h_imag"].to_numpy(), df["h_imag"].to_numpy(), atol=1e-12)
    assert res["gold_dataset"] is not None
    assert res["gold_dataset"]["row_count"] > 0


def test_signaltrust_detects_invalid_schema():
    df = pd.DataFrame({"foo": [1, 2, 3], "bar": [4, 5, 6]})
    res = evaluate_dataset(
        df=df,
        dataset_id="bad_schema",
        dataset_version=1,
        data_origin=DataOriginType.EXTERNAL_MEASUREMENT,
        contract_name="canonical_channel_observation",
        metadata={"schema_version": "1.0.0", "source_type": "csv"},
    )
    assert not res.report.passed
    assert any(i.rule_id == "STRUCT_MISSING_COLUMNS" and i.severity == Severity.CRITICAL for i in res.report.issues)
    assert res.report.export_eligibility == ExportEligibilityStatus.BLOCKED


def test_signaltrust_detects_nulls_nan_inf_duplicates_and_snr_range(tmp_path: Path, radix_env):
    _, svc = radix_env
    df = _make_valid_channel_df(60, seed=11)
    # Inject controlled corruptions
    df.loc[2, "h_real"] = np.inf
    df.loc[5, "h_imag"] = np.nan
    df.loc[9, "snr_db"] = 999.0
    df.loc[15, "h_real"] = 500.0
    dup_row = df.iloc[[0]].copy()
    df = pd.concat([df, dup_row], ignore_index=True)

    corrupted_path = tmp_path / "corrupted.parquet"
    df.to_parquet(corrupted_path, index=False)

    res = svc.ingest_file(
        corrupted_path,
        source_type="parquet",
        dataset_name="corrupted_test",
        experiment_id="exp_test_01",
    )
    report = res["quality_report"]
    rule_ids = {i["rule_id"] for i in report["issues"]}
    assert "VAL_INFINITE_H_REAL" in rule_ids or "WIRELESS_INVALID_COMPLEX_COEFF" in rule_ids
    assert "VAL_SNR_OUT_OF_RANGE" in rule_ids
    assert "WIRELESS_EXTREME_CHANNEL_MAGNITUDE" in rule_ids
    assert "INT_DUPLICATE_RECORDS" in rule_ids
    assert report["rejected_records"] >= 5
    assert report["export_eligibility"] == "blocked"
    assert res["rejected_dataset"] is not None
    assert res["rejected_dataset"]["row_count"] >= 5


def test_signaltrust_temporal_checks_out_of_order_and_gap():
    df = _make_valid_channel_df(30, seed=3, with_timestamps=True)
    # Swap timestamps to break monotonicity and inject big gap
    ts = pd.to_datetime(df["timestamp_utc"], utc=True)
    ts.iloc[10] = ts.iloc[2]
    ts.iloc[25:] = ts.iloc[25:] + pd.Timedelta(seconds=60)
    df["timestamp_utc"] = ts.dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    res = evaluate_dataset(
        df=df,
        dataset_id="temp_test",
        dataset_version=1,
        data_origin=DataOriginType.EXTERNAL_MEASUREMENT,
        contract_name="canonical_channel_observation",
        metadata={"schema_version": "1.0.0", "source_type": "csv"},
    )
    rule_ids = {i.rule_id for i in res.report.issues}
    assert "TEMP_OUT_OF_ORDER" in rule_ids
    assert "TEMP_TIMESTAMP_GAPS" in rule_ids


def test_numpy_complex_and_aerial_hdf5_adapters(tmp_path: Path, radix_env):
    _, svc = radix_env
    rng = np.random.default_rng(99)
    # Complex NumPy array (.npy)
    arr = (rng.normal(0, 0.7, (2, 2, 16)) + 1j * rng.normal(0, 0.7, (2, 2, 16))).astype(np.complex64)
    npy_path = tmp_path / "complex_h.npy"
    np.save(npy_path, arr)

    npy_res = svc.ingest_file(npy_path, source_type="numpy", dataset_name="npy_complex")
    assert npy_res["silver_dataset"]["row_count"] == arr.size
    assert npy_res["silver_dataset"]["tensor_shape"] == [2, 2, 16]
    silver_npy = svc.storage.read_parquet(npy_res["silver_dataset"]["storage_path"])
    rebuilt = silver_npy["h_real"].to_numpy() + 1j * silver_npy["h_imag"].to_numpy()
    np.testing.assert_allclose(rebuilt, arr.reshape(-1), atol=1e-6)

    # NVIDIA Aerial / cuPHY-style HDF5 compound ('re', 'im') test vector
    compound_dtype = np.dtype([("re", np.float32), ("im", np.float32)])
    iq_compound = np.empty((2, 12, 4), dtype=compound_dtype)
    iq_compound["re"] = rng.normal(0, 0.5, (2, 12, 4)).astype(np.float32)
    iq_compound["im"] = rng.normal(0, 0.5, (2, 12, 4)).astype(np.float32)
    h5_path = tmp_path / "TVnr_test_gNB_PUSCH.h5"
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("rx_iq_data", data=iq_compound)
        f.create_dataset("n_rx", data=np.array([2], dtype=np.int32))
        f.create_dataset("n_prb", data=np.array([1], dtype=np.int32))

    h5_res = svc.ingest_file(h5_path, source_type="aerial_hdf5", dataset_name="aerial_tv_pusch")
    assert h5_res["silver_dataset"]["data_origin"] == "aerial_test_vector"
    assert h5_res["silver_dataset"]["row_count"] == 2 * 12 * 4
    assert h5_res["silver_dataset"]["tensor_shape"] == [2, 12, 4]


def test_versioning_duplicate_protection_and_lineage(tmp_path: Path, radix_env):
    _, svc = radix_env
    df = _make_valid_channel_df(40, seed=5)
    p = tmp_path / "ver.csv"
    df.to_csv(p, index=False)

    r1 = svc.ingest_file(p, source_type="csv", dataset_name="ver_ds", experiment_id="exp_test_01")
    assert r1["silver_dataset"]["version"] == 1

    # Duplicate hash rejected unless explicitly allowed
    with pytest.raises(ValueError, match="Duplicate file already ingested"):
        svc.ingest_file(p, source_type="csv", dataset_name="ver_ds", experiment_id="exp_test_01")

    r2 = svc.ingest_file(p, source_type="csv", dataset_name="ver_ds", experiment_id="exp_test_01", allow_duplicate_file=True)
    assert r2["silver_dataset"]["version"] == 2

    repro = svc.get_reproducibility("silver_ver_ds", version=2)
    assert repro["dataset_id"] == "silver_ver_ds"
    assert repro["version"] == 2
    assert len(repro["ancestors"]) >= 1
    assert len(repro["lineage_edges"]) >= 2


def test_analytics_and_export_gate_with_override_audit(tmp_path: Path, radix_env):
    _, svc = radix_env
    # Clean dataset exports without override
    good_df = _make_valid_channel_df(80, seed=21)
    good_p = tmp_path / "good.csv"
    good_df.to_csv(good_p, index=False)
    good_res = svc.ingest_file(good_p, source_type="csv", dataset_name="good_exp", experiment_id="exp_test_01")

    summary = svc.analytics.get_summary_analytics(good_res["silver_dataset"]["dataset_id"])
    assert summary["channel_stats"]["n"] == 80
    assert len(summary["snr_distribution"]) >= 1

    exp_rec = svc.export(
        ExportRequest(
            dataset_id=good_res["silver_dataset"]["dataset_id"],
            version=1,
            export_format="npz",
            split_enabled=True,
            split_seed=123,
        )
    )
    assert exp_rec.export_format == "npz"
    assert exp_rec.split_config["enabled"] is True
    assert (svc.storage.resolve(exp_rec.manifest_path)).exists()

    # Blocked dataset refuses export without override, succeeds with audited override
    bad_df = _make_valid_channel_df(40, seed=22)
    bad_df.loc[0, "snr_db"] = 500.0
    bad_p = tmp_path / "bad_gate.csv"
    bad_df.to_csv(bad_p, index=False)
    bad_res = svc.ingest_file(bad_p, source_type="csv", dataset_name="bad_gate", experiment_id="exp_test_01")
    assert bad_res["quality_report"]["export_eligibility"] == "blocked"

    with pytest.raises(PermissionError):
        svc.export(ExportRequest(dataset_id=bad_res["silver_dataset"]["dataset_id"], version=1, export_format="parquet"))

    overridden = svc.export(
        ExportRequest(
            dataset_id=bad_res["silver_dataset"]["dataset_id"],
            version=1,
            export_format="parquet",
            allow_override=True,
            override_reason="Approved for diagnostic inspection only",
            override_actor="qa_engineer",
        )
    )
    assert overridden.override_applied is True
    assert overridden.eligibility_status == ExportEligibilityStatus.OVERRIDDEN
    audits = svc.catalog.list_override_audits()
    assert len(audits) == 1
    assert audits[0]["actor"] == "qa_engineer"


def test_interrupted_run_recovery(radix_env):
    settings, svc = radix_env
    # Insert a simulated stuck RUNNING ingestion run
    svc.catalog._conn.execute(
        """
        INSERT INTO ingestion_runs (
            ingestion_id, source_type, source_filename, data_origin, status, started_at
        ) VALUES ('ing_stuck_1', 'csv', 'stuck.csv', 'external_measurement', 'running', '2026-01-01T00:00:00Z')
        """
    )
    recovered = svc.catalog.recover_interrupted_runs()
    assert recovered == 1
    run = svc.catalog.get_ingestion_run("ing_stuck_1")
    assert run["status"] == "interrupted"


def test_sql_explorer_blocks_mutations(radix_env):
    _, svc = radix_env
    res = svc.catalog.execute_readonly_sql("SELECT COUNT(*) AS cnt FROM datasets")
    assert res["row_count"] == 1
    with pytest.raises(ValueError, match="Only read-only"):
        svc.catalog.execute_readonly_sql("DROP TABLE datasets")


def test_drift_detection_between_runs():
    base_df = _make_valid_channel_df(200, seed=1)
    shifted_df = _make_valid_channel_df(200, seed=2)
    shifted_df["h_real"] = shifted_df["h_real"] * 4.0 + 3.0
    shifted_df["h_imag"] = shifted_df["h_imag"] * 4.0 + 3.0

    res = evaluate_dataset(
        df=shifted_df,
        dataset_id="drift_test",
        dataset_version=1,
        data_origin=DataOriginType.SYNTHETIC_SIMULATION,
        contract_name="canonical_channel_observation",
        metadata={"schema_version": "1.0.0", "source_type": "sionna_npz"},
        baseline_df=base_df,
    )
    assert res.report.drift_summary["compared_to_baseline"] is True
    assert any(i.rule_id.startswith("DRIFT_") for i in res.report.issues)
