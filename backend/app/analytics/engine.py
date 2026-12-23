"""DuckDB SQL-driven wireless analytics engine for RADIX.

All queries run against actual stored Parquet datasets and DuckDB catalog tables.
Simulated datasets are explicitly tagged so synthetic results are never confused
with real-world RF measurements.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from backend.app.storage.catalog import CatalogStore
from backend.app.storage.local import LocalStorageBackend


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    if np.isnan(f) or np.isinf(f):
        return None
    return round(f, 5)


class WirelessAnalyticsEngine:
    def __init__(self, catalog: CatalogStore, storage: LocalStorageBackend) -> None:
        self.catalog = catalog
        self.storage = storage

    def get_summary_analytics(self, dataset_id: str | None = None) -> dict[str, Any]:
        """Compute comprehensive SQL-backed wireless & pipeline analytics."""
        silver_datasets = self.catalog.list_datasets(layer="silver", limit=100)
        if dataset_id:
            target = self.catalog.get_dataset(dataset_id)
            if not target:
                raise KeyError(f"Dataset '{dataset_id}' not found.")
            active_ds = target
        else:
            active_ds = silver_datasets[0] if silver_datasets else None

        result: dict[str, Any] = {
            "active_dataset": (
                {
                    "dataset_id": active_ds["dataset_id"],
                    "version": active_ds["version"],
                    "scenario_id": active_ds.get("scenario_id"),
                    "experiment_id": active_ds.get("experiment_id"),
                    "data_origin": active_ds["data_origin"],
                    "is_simulated": active_ds["data_origin"] == "synthetic_simulation",
                    "row_count": active_ds["row_count"],
                }
                if active_ds
                else None
            ),
            "snr_distribution": [],
            "channel_magnitude_histogram": [],
            "power_db_histogram": [],
            "channel_stats": {},
            "scenario_comparison": [],
            "experiment_comparison": [],
            "quality_trends": [],
            "anomaly_distribution": [],
            "processing_performance": [],
            "storage_efficiency": self.storage.get_storage_stats(),
        }

        # 1. Per-dataset SQL analytics via DuckDB over Parquet
        if active_ds and active_ds["file_format"] == "parquet":
            p_path = self.storage.resolve(active_ds["storage_path"])
            if p_path.exists():
                schema_fields = {f["name"] for f in self.storage.read_parquet_schema(p_path)["fields"]}
                if "snr_db" in schema_fields:
                    agg_mag = "AVG(h_magnitude) AS mag_mean, STDDEV_POP(h_magnitude) AS mag_std," if "h_magnitude" in schema_fields else "NULL AS mag_mean, NULL AS mag_std,"
                    agg_pow = "AVG(h_power_db) AS power_db_mean, PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY h_power_db) AS power_db_p50," if "h_power_db" in schema_fields else "NULL AS power_db_mean, NULL AS power_db_p50,"
                    snr_df = self.catalog.query_parquet_df(
                        p_path,
                        f"""
                        SELECT
                            ROUND(snr_db, 2) AS snr_db,
                            COUNT(*) AS sample_count,
                            {agg_mag}
                            {agg_pow}
                            MIN(_data_origin) AS data_origin
                        FROM {{table}}
                        WHERE snr_db IS NOT NULL
                        GROUP BY 1
                        ORDER BY 1 ASC
                        """,
                    )
                    result["snr_distribution"] = [
                        {
                            "snr_db": _safe_float(r["snr_db"]),
                            "sample_count": int(r["sample_count"]),
                            "mag_mean": _safe_float(r["mag_mean"]),
                            "mag_std": _safe_float(r["mag_std"]),
                            "power_db_mean": _safe_float(r["power_db_mean"]),
                            "power_db_p50": _safe_float(r["power_db_p50"]),
                            "data_origin": r["data_origin"],
                        }
                        for r in snr_df.to_dict(orient="records")
                    ]

                if {"h_real", "h_imag", "h_magnitude", "h_power_db"}.issubset(schema_fields):
                    stats_df = self.catalog.query_parquet_df(
                        p_path,
                        """
                        SELECT
                            COUNT(*) AS n,
                            AVG(h_real) AS h_real_mean,
                            STDDEV_POP(h_real) AS h_real_std,
                            AVG(h_imag) AS h_imag_mean,
                            STDDEV_POP(h_imag) AS h_imag_std,
                            AVG(h_magnitude) AS mag_mean,
                            STDDEV_POP(h_magnitude) AS mag_std,
                            MIN(h_magnitude) AS mag_min,
                            MAX(h_magnitude) AS mag_max,
                            PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY h_magnitude) AS mag_p95,
                            AVG(h_power_linear) AS power_linear_mean,
                            AVG(h_power_db) AS power_db_mean,
                            PERCENTILE_CONT(0.05) WITHIN GROUP (ORDER BY h_power_db) AS power_db_p05,
                            PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY h_power_db) AS power_db_p50,
                            PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY h_power_db) AS power_db_p95
                        FROM {table}
                        """,
                    )
                    if not stats_df.empty:
                        row = stats_df.iloc[0].to_dict()
                        result["channel_stats"] = {k: (int(v) if k == "n" else _safe_float(v)) for k, v in row.items()}

                    # Histogram of magnitude (20 bins via DuckDB)
                    mag_vals = self.catalog.query_parquet_df(
                        p_path,
                        "SELECT h_magnitude FROM {table} WHERE h_magnitude IS NOT NULL AND isfinite(h_magnitude) USING SAMPLE 50000 ROWS",
                    )
                    if not mag_vals.empty:
                        counts, edges = np.histogram(mag_vals["h_magnitude"].to_numpy(dtype=np.float64), bins=20)
                        result["channel_magnitude_histogram"] = [
                            {
                                "bin_start": round(float(edges[i]), 4),
                                "bin_end": round(float(edges[i + 1]), 4),
                                "bin_label": f"{edges[i]:.2f}–{edges[i+1]:.2f}",
                                "count": int(counts[i]),
                            }
                            for i in range(len(counts))
                        ]

                    pdb_vals = self.catalog.query_parquet_df(
                        p_path,
                        "SELECT h_power_db FROM {table} WHERE h_power_db IS NOT NULL AND isfinite(h_power_db) USING SAMPLE 50000 ROWS",
                    )
                    if not pdb_vals.empty:
                        counts, edges = np.histogram(pdb_vals["h_power_db"].to_numpy(dtype=np.float64), bins=20)
                        result["power_db_histogram"] = [
                            {
                                "bin_start": round(float(edges[i]), 2),
                                "bin_end": round(float(edges[i + 1]), 2),
                                "bin_label": f"{edges[i]:.1f}",
                                "count": int(counts[i]),
                            }
                            for i in range(len(counts))
                        ]

        # 2. Scenario & Experiment comparisons from catalog + gold summaries
        experiments = self.catalog.list_experiments(limit=50)
        result["experiment_comparison"] = [
            {
                "experiment_id": e["experiment_id"],
                "scenario_id": e["scenario_id"],
                "channel_model": e["channel_model"],
                "device_used": e["device_used"],
                "random_seed": e["random_seed"],
                "record_count": e["record_count"],
                "execution_time_s": _safe_float(e["execution_time_s"]),
                "records_per_sec": (
                    round(float(e["record_count"]) / float(e["execution_time_s"]), 1)
                    if e["execution_time_s"] and e["execution_time_s"] > 0
                    else None
                ),
                "data_origin": e["data_origin"],
            }
            for e in experiments
        ]

        scen_map: dict[str, dict[str, Any]] = {}
        for ds in silver_datasets:
            sc = ds.get("scenario_id") or "unknown"
            entry = scen_map.setdefault(
                sc,
                {"scenario_id": sc, "datasets": 0, "total_rows": 0, "total_bytes": 0, "scores": [], "data_origin": ds["data_origin"]},
            )
            entry["datasets"] += 1
            entry["total_rows"] += int(ds["row_count"])
            entry["total_bytes"] += int(ds["size_bytes"])
            if ds.get("quality_score") is not None:
                entry["scores"].append(float(ds["quality_score"]))
        result["scenario_comparison"] = [
            {
                "scenario_id": v["scenario_id"],
                "datasets": v["datasets"],
                "total_rows": v["total_rows"],
                "total_bytes": v["total_bytes"],
                "avg_quality_score": round(sum(v["scores"]) / len(v["scores"]), 2) if v["scores"] else None,
                "data_origin": v["data_origin"],
            }
            for v in scen_map.values()
        ]

        # 3. Quality trends & anomaly distribution from SignalTrust reports
        reports = self.catalog.list_quality_reports(limit=100)
        result["quality_trends"] = [
            {
                "report_id": r["report_id"],
                "dataset_id": r["dataset_id"],
                "dataset_version": r["dataset_version"],
                "evaluated_at": r["evaluated_at"],
                "overall_score": r["overall_score"],
                "critical_count": r["critical_count"],
                "warning_count": r["warning_count"],
                "rejected_records": r["rejected_records"],
            }
            for r in reversed(reports)
        ]

        issue_counts: dict[str, dict[str, Any]] = {}
        for r in reports:
            for iss in r.get("issues", []):
                if iss["severity"] == "info":
                    continue
                key = iss["rule_id"]
                item = issue_counts.setdefault(
                    key,
                    {"rule_id": key, "category": iss["category"], "severity": iss["severity"], "occurrences": 0, "total_affected": 0},
                )
                item["occurrences"] += 1
                item["total_affected"] += int(iss.get("affected_count", 0))
        result["anomaly_distribution"] = sorted(
            issue_counts.values(), key=lambda x: x["total_affected"], reverse=True
        )

        # 4. Ingestion processing performance
        runs = self.catalog.list_ingestion_runs(limit=50)
        result["processing_performance"] = [
            {
                "ingestion_id": run["ingestion_id"],
                "source_type": run["source_type"],
                "status": run["status"],
                "rows_received": run["rows_received"],
                "rows_rejected": run["rows_rejected"],
                "duration_s": _safe_float(run["duration_s"]),
                "throughput_rps": (
                    round(run["rows_received"] / run["duration_s"], 1)
                    if run["duration_s"] and run["duration_s"] > 0
                    else None
                ),
                "started_at": run["started_at"],
            }
            for run in reversed(runs)
        ]

        return result
