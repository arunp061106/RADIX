"""Thread-safe async background job tracker for RADIX."""

from __future__ import annotations

import threading
from typing import Any, Callable

from backend.app.core.hashing import make_id, utc_now_iso


class JobManager:
    """Tracks FastAPI BackgroundTasks jobs without blocking HTTP requests."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def create_job(self, job_type: str, description: str) -> dict[str, Any]:
        job_id = make_id("job")
        record = {
            "job_id": job_id,
            "job_type": job_type,
            "description": description,
            "status": "pending",
            "created_at": utc_now_iso(),
            "started_at": None,
            "finished_at": None,
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = record
        return dict(record)

    def run_job(self, job_id: str, fn: Callable[[], Any]) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id]["status"] = "running"
                self._jobs[job_id]["started_at"] = utc_now_iso()
        try:
            res = fn()
            with self._lock:
                self._jobs[job_id]["status"] = "completed"
                self._jobs[job_id]["finished_at"] = utc_now_iso()
                self._jobs[job_id]["result"] = res
        except Exception as exc:
            with self._lock:
                self._jobs[job_id]["status"] = "failed"
                self._jobs[job_id]["finished_at"] = utc_now_iso()
                self._jobs[job_id]["error"] = str(exc)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return dict(j) if j else None

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._jobs.values())
        items.sort(key=lambda x: x["created_at"], reverse=True)
        return [dict(x) for x in items[:limit]]
