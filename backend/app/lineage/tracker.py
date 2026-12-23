"""Lineage and reproducibility reporting helpers for RADIX."""

from __future__ import annotations

from typing import Any

from backend.app.core.hashing import make_id, utc_now_iso
from backend.app.schemas.contracts import LineageEdge
from backend.app.storage.catalog import CatalogStore


def record_lineage(
    catalog: CatalogStore,
    child_dataset_id: str,
    child_version: int,
    transformation: str,
    parent_dataset_id: str | None = None,
    parent_version: int | None = None,
    ingestion_id: str | None = None,
    experiment_id: str | None = None,
    random_seed: int | None = None,
    software_versions: dict[str, str] | None = None,
    details: dict[str, Any] | None = None,
) -> LineageEdge:
    edge = LineageEdge(
        edge_id=make_id("lin"),
        parent_dataset_id=parent_dataset_id,
        parent_version=parent_version,
        child_dataset_id=child_dataset_id,
        child_version=child_version,
        transformation=transformation,
        ingestion_id=ingestion_id,
        experiment_id=experiment_id,
        random_seed=random_seed,
        software_versions=software_versions or {},
        created_at=utc_now_iso(),
        details=details or {},
    )
    catalog.add_lineage_edge(edge)
    return edge


def build_reproducibility_report(
    catalog: CatalogStore,
    dataset_id: str,
    version: int | None = None,
) -> dict[str, Any]:
    """Answer origin, experiment, transformations, validations, version & reproducibility questions."""
    dataset = catalog.get_dataset(dataset_id, version=version)
    if not dataset:
        raise KeyError(f"Dataset '{dataset_id}' (version={version}) not found.")

    experiment = catalog.get_experiment(dataset["experiment_id"]) if dataset.get("experiment_id") else None
    ingestion = catalog.get_ingestion_run(dataset["ingestion_id"]) if dataset.get("ingestion_id") else None
    quality = catalog.get_latest_quality_report(dataset["dataset_id"], dataset["version"])
    edges = catalog.list_lineage_edges(dataset["dataset_id"])

    # Walk ancestors across lineage graph
    ancestors: list[dict[str, Any]] = []
    visited = {(dataset["dataset_id"], dataset["version"])}
    queue = [(dataset.get("parent_dataset_id"), dataset.get("parent_version"))]
    while queue:
        pid, pver = queue.pop(0)
        if not pid or (pid, pver) in visited:
            continue
        parent = catalog.get_dataset(pid, version=pver)
        if not parent:
            continue
        visited.add((pid, pver))
        ancestors.append(
            {
                "dataset_id": parent["dataset_id"],
                "version": parent["version"],
                "layer": parent["layer"],
                "content_hash_sha256": parent["content_hash_sha256"],
                "storage_path": parent["storage_path"],
            }
        )
        queue.append((parent.get("parent_dataset_id"), parent.get("parent_version")))

    manifest = experiment["manifest"] if experiment else None
    reproducible = bool(
        manifest
        and manifest.get("random_seed") is not None
        and manifest.get("software_versions")
        and dataset.get("content_hash_sha256")
    )

    return {
        "dataset_id": dataset["dataset_id"],
        "version": dataset["version"],
        "layer": dataset["layer"],
        "data_origin": dataset["data_origin"],
        "source_type": dataset["source_type"],
        "content_hash_sha256": dataset["content_hash_sha256"],
        "schema_version": dataset["schema_version"],
        "experiment_id": dataset.get("experiment_id"),
        "experiment_manifest": manifest,
        "ingestion_run": ingestion,
        "latest_quality_summary": {
            "report_id": quality["report_id"],
            "overall_score": quality["overall_score"],
            "passed": quality["passed"],
            "critical_count": quality["critical_count"],
            "warning_count": quality["warning_count"],
            "export_eligibility": quality["export_eligibility"],
        } if quality else None,
        "ancestors": ancestors,
        "lineage_edges": edges,
        "reproducibility": {
            "is_fully_reproducible": reproducible,
            "has_random_seed": bool(manifest and manifest.get("random_seed") is not None),
            "has_software_versions": bool(manifest and manifest.get("software_versions")),
            "has_content_hash": bool(dataset.get("content_hash_sha256")),
            "reason": (
                "Manifest contains random seed, simulation parameters, software versions, and SHA-256 hash."
                if reproducible
                else "External or incomplete provenance metadata; exact regeneration not guaranteed."
            ),
        },
        "generated_at": utc_now_iso(),
    }
