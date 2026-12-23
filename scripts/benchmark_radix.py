"""Comprehensive RADIX benchmark: CPU vs GPU + end-to-end pipeline latencies."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import duckdb
import numpy as np
import pandas as pd
import torch

from backend.app.schemas.contracts import DataOriginType
from backend.app.transformation.pipeline import build_gold_dataframe, build_silver_dataframe
from backend.app.validation.signaltrust import evaluate_dataset


def _run_complex_channel_workload(device: str, batch: int, n_sub: int, n_sym: int, iters: int) -> dict:
    dev = torch.device(device)
    torch.manual_seed(42)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    for _ in range(iters):
        h_r = torch.randn((batch, 2, 2, n_sym, n_sub), device=dev, dtype=torch.float32)
        h_i = torch.randn((batch, 2, 2, n_sym, n_sub), device=dev, dtype=torch.float32)
        h = torch.complex(h_r, h_i)
        x_r = torch.randn((batch, 1, 2, n_sym, n_sub), device=dev, dtype=torch.float32)
        x_i = torch.randn((batch, 1, 2, n_sym, n_sub), device=dev, dtype=torch.float32)
        x = torch.complex(x_r, x_i)
        y = torch.matmul(h.permute(0, 3, 4, 1, 2), x.permute(0, 3, 4, 2, 1))
        power_db = 10.0 * torch.log10(torch.clamp((y.real**2 + y.imag**2), min=1e-12))
        _ = torch.fft.ifft(h, dim=-1)
        _ = power_db.mean()
    if device == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = time.perf_counter() - t0
    peak_mem_mb = (
        round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 2)
        if device == "cuda"
        else None
    )
    total_elements = batch * 2 * 2 * n_sym * n_sub * iters
    return {
        "device": device,
        "iterations": iters,
        "total_complex_elements": total_elements,
        "elapsed_s": round(elapsed, 4),
        "elements_per_sec": round(total_elements / elapsed, 1),
        "peak_gpu_memory_mb": peak_mem_mb,
    }


def _benchmark_data_pipeline(n_rows: int = 50_000) -> dict:
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "sample_id": [f"bench_{i}" for i in range(n_rows)],
            "experiment_id": ["bench_exp"] * n_rows,
            "scenario_id": ["bench_scen"] * n_rows,
            "snr_db": rng.choice([-5.0, 0.0, 5.0, 10.0, 15.0, 20.0], size=n_rows),
            "h_real": rng.normal(0.0, 0.707, size=n_rows),
            "h_imag": rng.normal(0.0, 0.707, size=n_rows),
        }
    )

    with tempfile.TemporaryDirectory(prefix="radix_bench_") as td:
        tmp = Path(td)
        csv_path = tmp / "bench.csv"
        pq_path = tmp / "bench_silver.parquet"

        # CSV write + ingestion read latency
        df.to_csv(csv_path, index=False)
        csv_bytes = csv_path.stat().st_size
        t0 = time.perf_counter()
        raw_df = pd.read_csv(csv_path)
        ingest_s = time.perf_counter() - t0

        # SignalTrust validation latency
        t0 = time.perf_counter()
        val_res = evaluate_dataset(
            raw_df,
            dataset_id="bench_ds",
            dataset_version=1,
            data_origin=DataOriginType.SYNTHETIC_SIMULATION,
            experiment_id="bench_exp",
            metadata={"schema_version": "1.0.0", "source_type": "csv"},
        )
        validate_s = time.perf_counter() - t0

        # Silver + Gold transformation latency
        t0 = time.perf_counter()
        silver_df, _ = build_silver_dataframe(
            raw_df, val_res.rejected_mask, "bench_exp", "bench_scen", "ing_bench", "synthetic_simulation"
        )
        gold_df = build_gold_dataframe(silver_df)
        transform_s = time.perf_counter() - t0

        # Parquet ZSTD write + read round-trip latency
        t0 = time.perf_counter()
        silver_df.to_parquet(pq_path, index=False, compression="zstd")
        pq_write_s = time.perf_counter() - t0
        pq_bytes = pq_path.stat().st_size

        t0 = time.perf_counter()
        _ = pd.read_parquet(pq_path)
        pq_read_s = time.perf_counter() - t0

        # DuckDB analytical query latency directly over Parquet
        con = duckdb.connect(":memory:")
        t0 = time.perf_counter()
        con.execute(
            f"""
            SELECT snr_db, COUNT(*) AS n, AVG(h_magnitude) AS mag_mean,
                   PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY h_power_db) AS p95_db
            FROM read_parquet('{pq_path.as_posix()}')
            GROUP BY snr_db ORDER BY snr_db
            """
        ).fetchall()
        duckdb_query_s = time.perf_counter() - t0
        con.close()

        return {
            "row_count": n_rows,
            "gold_summary_rows": int(len(gold_df)),
            "csv_size_bytes": csv_bytes,
            "parquet_zstd_size_bytes": pq_bytes,
            "compression_ratio_vs_csv": round(csv_bytes / max(pq_bytes, 1), 2),
            "ingestion_read_s": round(ingest_s, 4),
            "ingestion_rps": round(n_rows / max(ingest_s, 1e-6), 1),
            "signaltrust_validation_s": round(validate_s, 4),
            "validation_rps": round(n_rows / max(validate_s, 1e-6), 1),
            "transform_silver_gold_s": round(transform_s, 4),
            "parquet_write_s": round(pq_write_s, 4),
            "parquet_read_s": round(pq_read_s, 4),
            "duckdb_agg_query_ms": round(duckdb_query_s * 1000.0, 2),
        }


def main() -> int:
    batch, n_sub, n_sym, iters = 32, 256, 14, 15
    print(f"Benchmarking complex MIMO-OFDM workload: batch={batch}, subcarriers={n_sub}, symbols={n_sym}, iters={iters}")
    _ = _run_complex_channel_workload("cpu", 4, 64, 14, 2)
    cpu_res = _run_complex_channel_workload("cpu", batch, n_sub, n_sym, iters)

    report: dict = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "workload": {"batch": batch, "subcarriers": n_sub, "symbols": n_sym, "iterations": iters},
        "cpu": cpu_res,
    }
    if torch.cuda.is_available():
        _ = _run_complex_channel_workload("cuda", 4, 64, 14, 3)
        gpu_res = _run_complex_channel_workload("cuda", batch, n_sub, n_sym, iters)
        report["gpu"] = gpu_res
        report["speedup_gpu_vs_cpu"] = round(cpu_res["elapsed_s"] / max(gpu_res["elapsed_s"], 1e-6), 2)

    print("Benchmarking 50,000-row RADIX data engineering pipeline...")
    report["data_pipeline"] = _benchmark_data_pipeline(50_000)

    out_path = ROOT / "reports" / "benchmark_cpu_vs_gpu.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved benchmark report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
