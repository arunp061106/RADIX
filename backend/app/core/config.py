"""Central configuration loader for RADIX."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _detect_project_root() -> Path:
    # backend/app/core/config.py -> project root is 3 levels up
    return Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Environment-backed runtime settings for RADIX."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="RADIX_",
        extra="ignore",
    )

    app_name: str = "RADIX"
    app_version: str = "0.1.0"
    environment: str = "development"
    log_level: str = "INFO"

    project_root: Path = Field(default_factory=_detect_project_root)
    data_dir: str = "data"
    config_dir: str = "configs"
    reports_dir: str = "reports"

    api_host: str = "127.0.0.1"
    api_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    max_upload_mb: int = 100
    allowed_extensions: str = ".csv,.parquet,.npz,.npy,.h5,.hdf5,.json"

    preferred_device: str = "auto"
    max_gpu_batch_size: int = 32
    duckdb_path: str = "data/catalog/radix.duckdb"

    def resolve_path(self, relative_or_abs: str | Path) -> Path:
        p = Path(relative_or_abs)
        if p.is_absolute():
            return p
        return (self.project_root / p).resolve()

    @property
    def data_root(self) -> Path:
        return self.resolve_path(self.data_dir)

    @property
    def raw_dir(self) -> Path:
        return self.data_root / "raw"

    @property
    def silver_dir(self) -> Path:
        return self.data_root / "silver"

    @property
    def gold_dir(self) -> Path:
        return self.data_root / "gold"

    @property
    def rejected_dir(self) -> Path:
        return self.data_root / "rejected"

    @property
    def catalog_dir(self) -> Path:
        return self.data_root / "catalog"

    @property
    def manifests_dir(self) -> Path:
        return self.data_root / "manifests"

    @property
    def exports_dir(self) -> Path:
        return self.data_root / "exports"

    @property
    def config_root(self) -> Path:
        return self.resolve_path(self.config_dir)

    @property
    def reports_root(self) -> Path:
        return self.resolve_path(self.reports_dir)

    @property
    def duckdb_file(self) -> Path:
        return self.resolve_path(self.duckdb_path)

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def allowed_extension_set(self) -> set[str]:
        return {e.strip().lower() for e in self.allowed_extensions.split(",") if e.strip()}

    def ensure_directories(self) -> None:
        for directory in (
            self.raw_dir,
            self.silver_dir,
            self.gold_dir,
            self.rejected_dir,
            self.catalog_dir,
            self.manifests_dir,
            self.exports_dir,
            self.reports_root,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def load_yaml_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration file must contain a YAML mapping: {path}")
    return data


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings


def get_simulation_config(settings: Settings | None = None) -> dict[str, Any]:
    cfg = settings or get_settings()
    return load_yaml_config(cfg.config_root / "simulation.yaml")


def get_validation_config(settings: Settings | None = None) -> dict[str, Any]:
    cfg = settings or get_settings()
    return load_yaml_config(cfg.config_root / "validation.yaml")


def get_storage_config(settings: Settings | None = None) -> dict[str, Any]:
    cfg = settings or get_settings()
    return load_yaml_config(cfg.config_root / "storage.yaml")
