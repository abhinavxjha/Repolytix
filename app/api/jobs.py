from __future__ import annotations

import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Callable

from app.api.models import JobRecord, JobStatus, NotFoundError


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class BackgroundJobManager:
    """Thread-safe background job runner with tenant-scoped status tracking."""

    def __init__(self, max_workers: int = 2) -> None:
        if max_workers <= 0:
            raise ValueError("max_workers must be positive.")
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="repolytix-job",
        )
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._futures: dict[str, Future[None]] = {}

    def submit(
        self,
        *,
        tenant_id: str,
        repository_id: str,
        job_type: str,
        task: Callable[..., dict],
        with_progress: bool = False,
    ) -> JobRecord:
        job_id = uuid.uuid4().hex
        now = _utc_now()
        record = JobRecord(
            job_id=job_id,
            tenant_id=tenant_id,
            repository_id=repository_id,
            job_type=job_type,
            status=JobStatus.QUEUED,
            created_at=now,
            updated_at=now,
        )

        with self._lock:
            self._jobs[job_id] = record

        def runner() -> None:
            self._update(job_id, status=JobStatus.RUNNING)
            try:
                def report(stage: str):
                    self._update(job_id, status=JobStatus.RUNNING, progress=stage)

                output = task(report) if with_progress else task()
                self._update(
                    job_id,
                    status=JobStatus.SUCCEEDED,
                    result=output,
                    error=None,
                )
            except Exception as exc:
                self._update(
                    job_id,
                    status=JobStatus.FAILED,
                    error=str(exc),
                )

        future = self._executor.submit(runner)
        with self._lock:
            self._futures[job_id] = future
        return record

    def get(self, job_id: str, *, tenant_id: str) -> JobRecord:
        with self._lock:
            record = self._jobs.get(job_id)
        if record is None or record.tenant_id != tenant_id:
            raise NotFoundError(f"Job '{job_id}' not found.")
        return record

    def list_jobs(
        self,
        *,
        tenant_id: str,
        repository_id: str | None = None,
    ) -> tuple[JobRecord, ...]:
        with self._lock:
            items = [
                job
                for job in self._jobs.values()
                if job.tenant_id == tenant_id
                and (repository_id is None or job.repository_id == repository_id)
            ]
        items.sort(key=lambda j: (j.created_at, j.job_id))
        return tuple(items)

    def wait(self, job_id: str, timeout: float | None = 30.0) -> None:
        with self._lock:
            future = self._futures.get(job_id)
        if future is not None:
            future.result(timeout=timeout)

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)

    def _update(
        self,
        job_id: str,
        *,
        status: JobStatus,
        progress: str | None = None,
        result: dict | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            prev = self._jobs.get(job_id)
            if prev is None:
                return
            self._jobs[job_id] = JobRecord(
                job_id=prev.job_id,
                tenant_id=prev.tenant_id,
                repository_id=prev.repository_id,
                job_type=prev.job_type,
                status=status,
                created_at=prev.created_at,
                updated_at=_utc_now(),
                error=error,
                result=result,
                progress=progress,
            )

