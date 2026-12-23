"""Abstract storage backend interface for RADIX.

Allows swapping local filesystem storage for object storage (S3/MinIO/GCS)
in future deployments without changing pipeline or service logic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import pandas as pd


class StorageBackend(ABC):
    @abstractmethod
    def write_bytes_atomic(self, relative_path: str, data: bytes) -> Path:
        """Atomically persist raw bytes without partial writes."""

    @abstractmethod
    def write_json_atomic(self, relative_path: str, payload: dict[str, Any]) -> Path:
        """Atomically persist a JSON document."""

    @abstractmethod
    def write_parquet_atomic(
        self,
        relative_path: str,
        df: pd.DataFrame,
        compression: str = "zstd",
        compression_level: int = 3,
        metadata: dict[str, str] | None = None,
    ) -> tuple[Path, int, str]:
        """Atomically write a Parquet file and return (path, size_bytes, sha256)."""

    @abstractmethod
    def read_parquet(self, path_or_rel: str | Path) -> pd.DataFrame:
        """Read a Parquet file into a DataFrame."""

    @abstractmethod
    def exists(self, relative_path: str) -> bool:
        """Check whether a relative storage object exists."""

    @abstractmethod
    def resolve(self, relative_path: str | Path) -> Path:
        """Resolve a storage path to a concrete local Path."""

    @abstractmethod
    def get_storage_stats(self) -> dict[str, Any]:
        """Return size and file counts across RADIX data layers."""
