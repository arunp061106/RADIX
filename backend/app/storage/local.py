"""Local filesystem implementation of RADIX StorageBackend with atomic writes."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from backend.app.core.config import Settings, get_settings
from backend.app.core.hashing import sha256_file
from backend.app.storage.base import StorageBackend


class LocalStorageBackend(StorageBackend):
    """Stores RADIX artifacts safely on the local filesystem using atomic replace."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_directories()
        self.base_dir = self.settings.data_root.resolve()

    def resolve(self, relative_path: str | Path) -> Path:
        p = Path(relative_path)
        if p.is_absolute():
            return p.resolve()
        candidate = (self.base_dir / p).resolve()
        # Prevent path traversal outside data_root when relative
        try:
            candidate.relative_to(self.base_dir)
        except ValueError as exc:
            raise ValueError(f"Unsafe storage path outside data root: {relative_path}") from exc
        return candidate

    def relative_str(self, path: Path) -> str:
        resolved = path.resolve()
        try:
            return resolved.relative_to(self.base_dir).as_posix()
        except ValueError:
            return resolved.as_posix()

    def exists(self, relative_path: str) -> bool:
        return self.resolve(relative_path).exists()

    def _atomic_write_file(self, target: Path, writer_fn) -> Path:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.stem}_", suffix=".tmp", dir=str(target.parent))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            writer_fn(tmp_path)
            os.replace(str(tmp_path), str(target))
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return target

    def write_bytes_atomic(self, relative_path: str, data: bytes) -> Path:
        target = self.resolve(relative_path)
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite existing immutable file: {target}")

        def _write(tmp: Path) -> None:
            tmp.write_bytes(data)

        return self._atomic_write_file(target, _write)

    def copy_file_atomic(self, src: Path, relative_path: str) -> Path:
        target = self.resolve(relative_path)
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite existing immutable file: {target}")

        def _write(tmp: Path) -> None:
            with src.open("rb") as r, tmp.open("wb") as w:
                while chunk := r.read(1024 * 1024):
                    w.write(chunk)

        return self._atomic_write_file(target, _write)

    def write_json_atomic(self, relative_path: str, payload: dict[str, Any], allow_overwrite: bool = False) -> Path:
        target = self.resolve(relative_path)
        if target.exists() and not allow_overwrite:
            raise FileExistsError(f"Refusing to overwrite existing file: {target}")

        def _write(tmp: Path) -> None:
            with tmp.open("w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, default=str)

        return self._atomic_write_file(target, _write)

    def write_parquet_atomic(
        self,
        relative_path: str,
        df: pd.DataFrame,
        compression: str = "zstd",
        compression_level: int = 3,
        metadata: dict[str, str] | None = None,
        allow_overwrite: bool = False,
    ) -> tuple[Path, int, str]:
        target = self.resolve(relative_path)
        if target.exists() and not allow_overwrite:
            raise FileExistsError(f"Refusing to overwrite existing dataset file: {target}")

        table = pa.Table.from_pandas(df, preserve_index=False)
        if metadata:
            existing = table.schema.metadata or {}
            merged = {**existing, **{k.encode("utf-8"): str(v).encode("utf-8") for k, v in metadata.items()}}
            table = table.replace_schema_metadata(merged)

        def _write(tmp: Path) -> None:
            pq.write_table(
                table,
                tmp,
                compression=compression,
                compression_level=compression_level,
                row_group_size=100_000,
                use_dictionary=True,
            )

        written = self._atomic_write_file(target, _write)
        return written, written.stat().st_size, sha256_file(written)

    def read_parquet(self, path_or_rel: str | Path) -> pd.DataFrame:
        p = self.resolve(path_or_rel)
        return pq.read_table(p).to_pandas()

    def read_parquet_schema(self, path_or_rel: str | Path) -> dict[str, Any]:
        p = self.resolve(path_or_rel)
        schema = pq.read_schema(p)
        fields = [
            {"name": field.name, "type": str(field.type), "nullable": field.nullable}
            for field in schema
        ]
        meta = {}
        if schema.metadata:
            for k, v in schema.metadata.items():
                key = k.decode("utf-8", errors="ignore")
                if key == "pandas":
                    continue
                meta[key] = v.decode("utf-8", errors="ignore")
        return {"fields": fields, "metadata": meta}

    def get_storage_stats(self) -> dict[str, Any]:
        layers = ("raw", "silver", "gold", "rejected", "catalog", "manifests", "exports")
        layer_stats: dict[str, dict[str, int]] = {}
        total_bytes = 0
        total_files = 0
        for layer in layers:
            d = self.base_dir / layer
            if not d.exists():
                layer_stats[layer] = {"files": 0, "bytes": 0}
                continue
            files = [f for f in d.rglob("*") if f.is_file()]
            size = sum(f.stat().st_size for f in files)
            layer_stats[layer] = {"files": len(files), "bytes": size}
            total_bytes += size
            total_files += len(files)
        return {
            "base_dir": str(self.base_dir),
            "total_files": total_files,
            "total_bytes": total_bytes,
            "layers": layer_stats,
        }
