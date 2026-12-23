"""GPU/CPU reproducibility tests for NVIDIA Sionna 2.2+ generator in RADIX."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backend.app.schemas.contracts import SimulationRequest
from backend.app.simulation.sionna_generator import generate_sionna_dataset


def test_sionna_tdl_reproducibility_same_seed(tmp_path: Path):
    req = SimulationRequest(
        scenario_id="3gpp_tdl_ofdm",
        seed=42,
        batch_size=2,
        num_subcarriers=16,
        num_ofdm_symbols=4,
        snr_db_values=[0.0, 10.0],
        device="auto",
        auto_run_pipeline=False,
    )
    p1, m1 = generate_sionna_dataset(req, output_dir=tmp_path / "run1")
    p2, m2 = generate_sionna_dataset(req, output_dir=tmp_path / "run2")

    assert m1.channel_model == "TDL-A"
    assert m1.tensor_shape == m2.tensor_shape
    assert m1.data_origin.value == "synthetic_simulation"
    assert m1.random_seed == 42

    with np.load(p1, allow_pickle=False) as d1, np.load(p2, allow_pickle=False) as d2:
        h1 = np.asarray(d1["h_freq"])
        h2 = np.asarray(d2["h_freq"])
        assert np.iscomplexobj(h1)
        np.testing.assert_allclose(h1, h2, rtol=1e-5, atol=1e-6)


def test_sionna_cdl_mimo_generation_preserves_shape(tmp_path: Path):
    req = SimulationRequest(
        scenario_id="3gpp_umi_ofdm_cdl",
        seed=7,
        batch_size=1,
        num_subcarriers=16,
        num_ofdm_symbols=4,
        snr_db_values=[5.0],
        device="auto",
        auto_run_pipeline=False,
    )
    p, m = generate_sionna_dataset(req, output_dir=tmp_path / "cdl")
    assert m.channel_model == "CDL-B"
    assert len(m.tensor_shape) == 7
    assert m.tensor_shape[-2:] == [4, 16]
    with np.load(p, allow_pickle=False) as d:
        h = np.asarray(d["h_freq"])
        assert h.dtype == np.complex64
        assert np.all(np.isfinite(h))


def test_sionna_with_injected_faults_caught_by_signaltrust(tmp_path: Path):
    from backend.app.core.config import Settings
    from backend.app.services.pipeline_service import RadixService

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
    try:
        res = svc.run_simulation_experiment(
            SimulationRequest(
                scenario_id="3gpp_tdl_ofdm",
                seed=42,
                batch_size=2,
                num_subcarriers=16,
                num_ofdm_symbols=4,
                snr_db_values=[0.0, 10.0],
                device="auto",
                auto_run_pipeline=True,
                inject_faults=True,
            )
        )
        qr = res["pipeline_result"]["quality_report"]
        assert qr["passed"] is False
        assert qr["overall_score"] < 100.0
        assert qr["critical_count"] >= 2
        assert qr["rejected_records"] >= 3
        assert qr["export_eligibility"] == "blocked"
    finally:
        svc.catalog.close()


def test_sionna_rt_ray_tracing_street_canyon(tmp_path: Path):
    req = SimulationRequest(
        scenario_id="ray_tracing_street_canyon",
        seed=42,
        batch_size=1,
        num_subcarriers=16,
        num_ofdm_symbols=4,
        snr_db_values=[10.0],
        device="auto",
        auto_run_pipeline=False,
    )
    p, m = generate_sionna_dataset(req, output_dir=tmp_path / "rt")
    assert m.channel_model == "RT-simple_street_canyon"
    assert "ray_tracing_summary" in m.simulation_parameters
    assert m.simulation_parameters["ray_tracing_summary"]["total_valid_paths_traced"] > 0
    with np.load(p, allow_pickle=False) as d:
        h = np.asarray(d["h_freq"])
        assert h.dtype == np.complex64
        assert np.all(np.isfinite(h))
