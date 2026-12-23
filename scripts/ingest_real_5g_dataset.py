"""Download & ingest a real open-source 5G cellular measurement dataset (uccmisl/5Gdataset).

Preserves the real-world measurements explicitly tagged as DataOriginType.EXTERNAL_MEASUREMENT
and runs SignalTrust statistical drift comparison against a Sionna simulated baseline.
"""

from __future__ import annotations

import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from backend.app.schemas.contracts import DataOriginType
from backend.app.services.pipeline_service import RadixService

DATASET_ZIP_URL = "https://github.com/uccmisl/5Gdataset/raw/master/5G-production-dataset.zip"


def main() -> int:
    sample_dir = ROOT / "data" / "manifests" / "sample_inputs"
    sample_dir.mkdir(parents=True, exist_ok=True)
    out_csv = sample_dir / "real_5g_uccmisl_trace.csv"

    print("Downloading real 5G cellular trace archive from uccmisl/5Gdataset (~2.1 MB)...")
    req = urllib.request.Request(DATASET_ZIP_URL, headers={"User-Agent": "RADIX-Ingestor"})
    raw_bytes = urllib.request.urlopen(req, timeout=45).read()

    chosen_name = None
    df_raw = None
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv") and "__MACOSX" not in n]
        if not csv_names:
            raise RuntimeError("No CSV files found inside 5G-production-dataset.zip")
        chosen_name = csv_names[0]
        with zf.open(chosen_name) as f:
            df_raw = pd.read_csv(f, nrows=1500)

    print(f"Loaded real trace '{chosen_name}' ({len(df_raw)} rows, columns={list(df_raw.columns)[:10]})")

    # Standardize into RADIX external_tabular_rf contract without altering measured values
    col_map = {c.lower(): c for c in df_raw.columns}
    snr_col = col_map.get("snr") or col_map.get("sinr")
    rsrp_col = col_map.get("rsrp")
    ts_col = col_map.get("timestamp")

    df_out = pd.DataFrame(
        {
            "sample_id": [f"uccmisl_5g_{i}" for i in range(len(df_raw))],
            "experiment_id": ["real_5g_uccmisl_trace"] * len(df_raw),
            "scenario_id": ["real_5g_commercial_capture"] * len(df_raw),
            "snr_db": pd.to_numeric(df_raw[snr_col], errors="coerce") if snr_col else np.nan,
        }
    )
    if rsrp_col:
        df_out["rsrp_dbm"] = pd.to_numeric(df_raw[rsrp_col], errors="coerce")
    for extra in ("rsrq", "rssi", "dl_bitrate", "ul_bitrate", "speed", "networkmode"):
        if extra in col_map:
            df_out[extra] = df_raw[col_map[extra]]
    if ts_col:
        # G-NetTrack timestamps look like 2019.12.14_11.17.34
        parsed = pd.to_datetime(df_raw[ts_col], format="%Y.%m.%d_%H.%M.%S", errors="coerce", utc=True)
        if parsed.notna().any():
            df_out["timestamp_utc"] = parsed.dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    df_out.to_csv(out_csv, index=False)

    # Prefer uploading via live RADIX API if server is running (avoids DuckDB file lock)
    try:
        import httpx

        health = httpx.get("http://127.0.0.1:8000/api/v1/health", timeout=2.0)
        if health.status_code == 200:
            ds_list = httpx.get("http://127.0.0.1:8000/api/v1/datasets?layer=silver", timeout=5.0).json()
            baseline = next((d["dataset_id"] for d in ds_list if d["data_origin"] == "synthetic_simulation"), None)
            with out_csv.open("rb") as f:
                up = httpx.post(
                    "http://127.0.0.1:8000/api/v1/ingestion/upload",
                    files={"file": (out_csv.name, f, "text/csv")},
                    data={
                        "source_type": "csv",
                        "dataset_name": "real_5g_uccmisl",
                        "experiment_id": "real_5g_uccmisl_trace",
                        "scenario_id": "real_5g_commercial_capture",
                        "data_origin": DataOriginType.EXTERNAL_MEASUREMENT.value,
                        "contract_name": "external_tabular_rf",
                        "allow_duplicate_file": "true",
                        **({"baseline_dataset_id": baseline} if baseline else {}),
                    },
                    timeout=30.0,
                )
            up.raise_for_status()
            res = up.json()
            qr = res["quality_report"]
            print(
                json.dumps(
                    {
                        "mode": "live_api_upload",
                        "source_archive": DATASET_ZIP_URL,
                        "archive_member": chosen_name,
                        "dataset_id": res["silver_dataset"]["dataset_id"],
                        "data_origin": res["silver_dataset"]["data_origin"],
                        "rows_received": res["ingestion"]["rows_received"],
                        "rows_valid": res["ingestion"]["rows_valid"],
                        "rows_rejected": res["ingestion"]["rows_rejected"],
                        "quality_score": qr["overall_score"],
                        "drift_compared_to_sionna": qr["drift_summary"].get("compared_to_baseline"),
                        "drift_metrics": qr["drift_summary"].get("metrics", {}),
                    },
                    indent=2,
                )
            )
            return 0
    except Exception:
        pass

    svc = RadixService()
    try:
        # Find a Sionna Silver dataset to compare statistical drift against
        silver_list = svc.catalog.list_datasets(layer="silver", limit=50)
        baseline = next((d["dataset_id"] for d in silver_list if d["data_origin"] == "synthetic_simulation"), None)

        res = svc.ingest_file(
            file_path=out_csv,
            source_type="csv",
            dataset_name="real_5g_uccmisl",
            experiment_id="real_5g_uccmisl_trace",
            scenario_id="real_5g_commercial_capture",
            data_origin=DataOriginType.EXTERNAL_MEASUREMENT,
            contract_name="external_tabular_rf",
            baseline_dataset_id=baseline,
            allow_duplicate_file=True,
        )
        qr = res["quality_report"]
        print(
            json.dumps(
                {
                    "source_archive": DATASET_ZIP_URL,
                    "archive_member": chosen_name,
                    "dataset_id": res["silver_dataset"]["dataset_id"],
                    "data_origin": res["silver_dataset"]["data_origin"],
                    "rows_received": res["ingestion"]["rows_received"],
                    "rows_valid": res["ingestion"]["rows_valid"],
                    "rows_rejected": res["ingestion"]["rows_rejected"],
                    "quality_score": qr["overall_score"],
                    "drift_compared_to_sionna": qr["drift_summary"].get("compared_to_baseline"),
                    "drift_metrics": qr["drift_summary"].get("metrics", {}),
                },
                indent=2,
            )
        )
        return 0
    finally:
        svc.catalog.close()


if __name__ == "__main__":
    raise SystemExit(main())
