"""Generate controlled sample external/corrupted/Aerial-format datasets and ingest via RADIX."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import numpy as np
import pandas as pd

from backend.app.schemas.contracts import DataOriginType, SimulationRequest
from backend.app.services.pipeline_service import RadixService


def main() -> int:
    svc = RadixService()
    sample_dir = ROOT / "data" / "manifests" / "sample_inputs"
    sample_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    # 1. Reproducible Sionna simulations (2 scenarios for comparison)
    print("[1/4] Running Sionna 3GPP TDL OFDM simulation...")
    tdl_res = svc.run_simulation_experiment(
        SimulationRequest(
            scenario_id="3gpp_tdl_ofdm",
            seed=42,
            batch_size=4,
            snr_db_values=[-5.0, 0.0, 5.0, 10.0, 15.0],
            device="auto",
            notes="Baseline synthetic TDL-A channel run for RADIX verification",
        )
    )
    print("  -> Experiment:", tdl_res["manifest"]["experiment_id"], "device:", tdl_res["manifest"]["device_used"], "rows:", tdl_res["manifest"]["record_count"])

    print("[2/4] Running Sionna 3GPP CDL MIMO OFDM simulation...")
    cdl_res = svc.run_simulation_experiment(
        SimulationRequest(
            scenario_id="3gpp_umi_ofdm_cdl",
            seed=101,
            batch_size=2,
            snr_db_values=[0.0, 5.0, 10.0, 15.0, 20.0],
            device="auto",
            notes="Synthetic CDL-B 2x2 MIMO channel run",
        )
    )
    print("  -> Experiment:", cdl_res["manifest"]["experiment_id"], "device:", cdl_res["manifest"]["device_used"], "rows:", cdl_res["manifest"]["record_count"])

    # 2. Controlled external RF CSV (with timestamps)
    print("[3/4] Creating & ingesting synthetic external-format CSV + Aerial HDF5 TV...")
    n = 300
    h_r = rng.normal(0.0, 0.65, size=n)
    h_i = rng.normal(0.0, 0.65, size=n)
    ext_df = pd.DataFrame(
        {
            "sample_id": [f"ext_rf_{i}" for i in range(n)],
            "experiment_id": ["ext_campus_demo"] * n,
            "scenario_id": ["sub6_field_format_demo"] * n,
            "snr_db": rng.uniform(0.0, 25.0, size=n).round(2),
            "h_real": h_r,
            "h_imag": h_i,
            "timestamp_utc": pd.date_range("2026-12-01T10:00:00Z", periods=n, freq="250ms").strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        }
    )
    ext_csv = sample_dir / "external_rf_format_demo.csv"
    ext_df.to_csv(ext_csv, index=False)
    svc.ingest_file(
        ext_csv,
        source_type="csv",
        dataset_name="external_rf_demo",
        experiment_id="ext_campus_demo",
        scenario_id="sub6_field_format_demo",
        data_origin=DataOriginType.EXTERNAL_SYNTHETIC,
        allow_duplicate_file=True,
    )

    # Aerial/cuPHY-style compound ('re', 'im') HDF5 test vector sample
    compound_dtype = np.dtype([("re", np.float32), ("im", np.float32)])
    iq = np.empty((2, 24, 14), dtype=compound_dtype)
    iq["re"] = rng.normal(0.0, 0.707, size=(2, 24, 14)).astype(np.float32)
    iq["im"] = rng.normal(0.0, 0.707, size=(2, 24, 14)).astype(np.float32)
    h5_path = sample_dir / "TVnr_radix_gNB_PUSCH_sample.h5"
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("rx_iq_data", data=iq)
        f.create_dataset("n_rx", data=np.array([2], dtype=np.int32))
        f.create_dataset("n_prb", data=np.array([2], dtype=np.int32))
        f.create_dataset("mu", data=np.array([1], dtype=np.int32))
        f.create_dataset("cell_id", data=np.array([42], dtype=np.int32))
    svc.ingest_file(
        h5_path,
        source_type="aerial_hdf5",
        dataset_name="aerial_pusch_tv_sample",
        experiment_id="aerial_tv_demo_01",
        scenario_id="3gpp_pusch_tv_format",
        allow_duplicate_file=True,
    )

    # 3. Controlled corrupted dataset to prove SignalTrust detection & quarantine
    print("[4/4] Creating & ingesting controlled corrupted dataset for SignalTrust...")
    bad_df = ext_df.iloc[:120].copy()
    bad_df.loc[3, "h_real"] = np.inf
    bad_df.loc[7, "h_imag"] = np.nan
    bad_df.loc[12, "snr_db"] = 140.0
    bad_df.loc[20, "h_real"] = 250.0
    bad_df.loc[25, "timestamp_utc"] = "not-a-timestamp"
    bad_df = pd.concat([bad_df, bad_df.iloc[[0, 1, 2]]], ignore_index=True)
    bad_csv = sample_dir / "signaltrust_corrupted_demo.csv"
    bad_df.to_csv(bad_csv, index=False)
    bad_res = svc.ingest_file(
        bad_csv,
        source_type="csv",
        dataset_name="corrupted_validation_demo",
        experiment_id="st_corrupt_demo",
        scenario_id="fault_injection_test",
        data_origin=DataOriginType.EXTERNAL_SYNTHETIC,
        allow_duplicate_file=True,
    )
    print(
        f"  -> SignalTrust caught {bad_res['quality_report']['critical_count']} critical, "
        f"{bad_res['quality_report']['warning_count']} warning, quarantined {bad_res['quality_report']['rejected_records']} rows, "
        f"score={bad_res['quality_report']['overall_score']}, eligibility={bad_res['quality_report']['export_eligibility']}"
    )
    print("Done! Catalog summary:", svc.catalog.get_overview_stats()["total_datasets"], "datasets registered.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
