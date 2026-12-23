"""FastAPI entry point for RADIX (serves both REST API and merged React SPA)."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.app.api.routes import router
from backend.app.core.config import get_settings
from backend.app.core.logging import configure_logging


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title="RADIX API",
        description=(
            "End-to-end wireless data engineering, SignalTrust quality validation, "
            "lineage, analytics, and ML-ready export platform powered by NVIDIA Sionna, "
            "PyTorch, Parquet, and DuckDB."
        ),
        version=settings.app_version,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)

    dist_dir = (settings.project_root / "frontend" / "dist").resolve()
    assets_dir = dist_dir / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="radix_assets")

    index_file = dist_dir / "index.html"

    @app.get("/")
    def root():
        if index_file.exists():
            return FileResponse(str(index_file))
        return {
            "platform": settings.app_name,
            "version": settings.app_version,
            "docs": "/docs",
            "health": "/api/v1/health",
        }

    @app.get("/{full_path:path}")
    def spa_fallback(full_path: str):
        if full_path.startswith(("api/", "docs", "redoc", "openapi.json")):
            raise HTTPException(status_code=404, detail="Not found")
        if dist_dir.exists():
            candidate = (dist_dir / full_path).resolve()
            try:
                candidate.relative_to(dist_dir)
                if candidate.is_file():
                    return FileResponse(str(candidate))
            except ValueError:
                pass
            if index_file.exists():
                return FileResponse(str(index_file))
        raise HTTPException(status_code=404, detail="Frontend build not found. Run npm run build in frontend/.")

    return app


app = create_app()
