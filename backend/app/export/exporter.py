"""ML-ready dataset export and readiness reporting for RADIX."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.app.core.hashing import make_id, sha256_file, utc_now_iso
from backend.app.schemas.contracts import (
    ExportEligibilityStatus,
    ExportRecord,
    ExportRequest,
    OverrideAuditRecord,
    ReadinessReport,
)
from backend.app.storage.catalog import CatalogStore
from backend.app.storage.local import LocalStorageBackend


def _deterministic_split_indices(n: int, train_ratio: float, val_ratio: float, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    n_train = max(1, min(n - 1 if n > 1 else n, n_train))
    n_val = max(0, min(n - n_train, n_val))
    return {
        "train": perm[:n_train],
        "val": perm[n_train : n_train + n_val],
        "test": perm[n_train + n_val :],
    }


def export_dataset(
    request: ExportRequest,
    catalog: CatalogStore,
    storage: LocalStorageBackend,
) -> ExportRecord:
    """Export a validated dataset with manifest, readiness report, and optional split."""
    total_ratio = request.train_ratio + request.val_ratio + request.test_ratio
    if request.split_enabled and abs(total_ratio - 1.0) > 0.01:
        raise ValueError(f"Split ratios must sum to 1.0 (got {total_ratio:.4f}).")

    dataset = catalog.get_dataset(request.dataset_id, version=request.version)
    if not dataset:
        raise KeyError(f"Dataset '{request.dataset_id}' (version={request.version}) not found.")

    quality = catalog.get_latest_quality_report(dataset["dataset_id"], dataset["version"])
    eligibility_str = dataset.get("export_eligibility") or (
        quality["export_eligibility"] if quality else ExportEligibilityStatus.READY_WITH_WARNINGS.value
    )
    eligibility = ExportEligibilityStatus(eligibility_str)

    override_applied = False
    override_audit_id: str | None = None
    if eligibility == ExportEligibilityStatus.BLOCKED:
        if not request.allow_override:
            raise PermissionError(
                f"Dataset '{dataset['dataset_id']}' v{dataset['version']} is BLOCKED from export due to "
                "critical SignalTrust failures. Provide allow_override=true and a documented override_reason."
            )
        if not request.override_reason or len(request.override_reason.strip()) < 5:
            raise ValueError("Explicit override requires a meaningful override_reason (min 5 characters).")
        override_applied = True
        override_audit_id = make_id("ovr")
        audit = OverrideAuditRecord(
            audit_id=override_audit_id,
            dataset_id=dataset["dataset_id"],
            dataset_version=dataset["version"],
            action="export_override",
            actor=request.override_actor,
            reason=request.override_reason.strip(),
            previous_status=eligibility.value,
            new_status=ExportEligibilityStatus.OVERRIDDEN.value,
            created_at=utc_now_iso(),
            context={
                "export_format": request.export_format,
                "quality_report_id": quality["report_id"] if quality else None,
            },
        )
        catalog.save_override_audit(audit)
        eligibility = ExportEligibilityStatus.OVERRIDDEN

    src_path = storage.resolve(dataset["storage_path"])
    df = storage.read_parquet(src_path)
    export_id = make_id("expout")
    export_dir = storage.base_dir / "exports" / export_id
    export_dir.mkdir(parents=True, exist_ok=True)

    split_config: dict[str, Any] = {"enabled": request.split_enabled}
    splits: dict[str, np.ndarray] | None = None
    if request.split_enabled and len(df) > 1:
        splits = _deterministic_split_indices(len(df), request.train_ratio, request.val_ratio, request.split_seed)
        split_config.update(
            {
                "train_ratio": request.train_ratio,
                "val_ratio": request.val_ratio,
                "test_ratio": request.test_ratio,
                "seed": request.split_seed,
                "counts": {k: int(len(v)) for k, v in splits.items()},
            }
        )

    fmt = request.export_format
    primary_file: Path
    if fmt == "parquet":
        primary_file = export_dir / f"{dataset['dataset_id']}_v{dataset['version']}.parquet"
        df.to_parquet(primary_file, index=False, compression="zstd")
        if splits:
            for name, idxs in splits.items():
                if len(idxs) > 0:
                    df.iloc[idxs].to_parquet(export_dir / f"{name}.parquet", index=False, compression="zstd")
    elif fmt == "csv":
        primary_file = export_dir / f"{dataset['dataset_id']}_v{dataset['version']}.csv"
        df.to_csv(primary_file, index=False)
        if splits:
            for name, idxs in splits.items():
                if len(idxs) > 0:
                    df.iloc[idxs].to_csv(export_dir / f"{name}.csv", index=False)
    elif fmt == "npz":
        primary_file = export_dir / f"{dataset['dataset_id']}_v{dataset['version']}.npz"
        arrays: dict[str, np.ndarray] = {}
        if {"h_real", "h_imag"}.issubset(df.columns):
            h_complex = (
                df["h_real"].to_numpy(dtype=np.float32)
                + 1j * df["h_imag"].to_numpy(dtype=np.float32)
            )
            arrays["h_complex"] = h_complex
        for col in ("snr_db", "h_magnitude", "h_phase_rad", "h_power_linear", "h_power_db"):
            if col in df.columns:
                arrays[col] = df[col].to_numpy(dtype=np.float32)
        if not arrays:
            for col in df.select_dtypes(include=[np.number]).columns:
                arrays[col] = df[col].to_numpy(dtype=np.float32)
        if splits:
            for name, idxs in splits.items():
                arrays[f"{name}_indices"] = idxs
        np.savez_compressed(primary_file, **arrays)
    elif fmt == "pt":
        import torch

        primary_file = export_dir / f"{dataset['dataset_id']}_v{dataset['version']}.pt"
        tensors: dict[str, Any] = {"columns": list(df.columns)}
        if {"h_real", "h_imag"}.issubset(df.columns):
            h_r = torch.tensor(df["h_real"].to_numpy(dtype=np.float32))
            h_i = torch.tensor(df["h_imag"].to_numpy(dtype=np.float32))
            tensors["h_complex"] = torch.complex(h_r, h_i)
        for col in ("snr_db", "h_magnitude", "h_phase_rad", "h_power_linear", "h_power_db"):
            if col in df.columns:
                tensors[col] = torch.tensor(df[col].to_numpy(dtype=np.float32))
        if splits:
            tensors["splits"] = {k: torch.tensor(v, dtype=torch.long) for k, v in splits.items()}
        tensors["provenance"] = {
            "dataset_id": dataset["dataset_id"],
            "version": dataset["version"],
            "experiment_id": dataset.get("experiment_id"),
            "data_origin": dataset["data_origin"],
            "schema_version": dataset["schema_version"],
        }
        torch.save(tensors, primary_file)
    else:
        raise ValueError(f"Unsupported export format: {fmt}")

    content_hash = sha256_file(primary_file)
    size_bytes = primary_file.stat().st_size

    missing_stats = {
        col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0
    }
    feature_meta = [
        {"name": str(col), "dtype": str(dtype)} for col, dtype in df.dtypes.items()
    ]
    readiness = ReadinessReport(
        export_id=export_id,
        dataset_id=dataset["dataset_id"],
        dataset_version=dataset["version"],
        schema_status="valid" if not quality or quality["critical_count"] == 0 else "critical_failures",
        missing_value_stats={
            "total_missing_cells": int(df.isna().sum().sum()),
            "columns_with_missing": missing_stats,
        },
        quality_score=dataset.get("quality_score"),
        data_dimensions={
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "original_tensor_shape": dataset.get("tensor_shape", []),
        },
        feature_metadata=feature_meta,
        source_provenance={
            "source_type": dataset["source_type"],
            "data_origin": dataset["data_origin"],
            "experiment_id": dataset.get("experiment_id"),
            "ingestion_id": dataset.get("ingestion_id"),
            "parent_dataset_id": dataset.get("parent_dataset_id"),
            "content_hash_sha256": dataset["content_hash_sha256"],
        },
        export_eligibility=eligibility,
        export_status="exported_with_override" if override_applied else "exported",
        override_applied=override_applied,
        override_audit_id=override_audit_id,
        generated_at=utc_now_iso(),
    )

    manifest_path = export_dir / "manifest.json"
    manifest_payload = {
        "export_id": export_id,
        "dataset_id": dataset["dataset_id"],
        "dataset_version": dataset["version"],
        "export_format": fmt,
        "primary_file": primary_file.name,
        "content_hash_sha256": content_hash,
        "split_config": split_config,
        "readiness_report": readiness.model_dump(),
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2, default=str), encoding="utf-8")

    record = ExportRecord(
        export_id=export_id,
        dataset_id=dataset["dataset_id"],
        dataset_version=dataset["version"],
        export_format=fmt,
        export_path=storage.relative_str(primary_file),
        manifest_path=storage.relative_str(manifest_path),
        content_hash_sha256=content_hash,
        size_bytes=size_bytes,
        row_count=int(len(df)),
        split_config=split_config,
        eligibility_status=eligibility,
        override_applied=override_applied,
        override_reason=request.override_reason,
        created_at=utc_now_iso(),
        readiness_report=readiness.model_dump(),
    )
    catalog.save_export(record)
    return record
