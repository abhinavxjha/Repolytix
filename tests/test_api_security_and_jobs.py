from __future__ import annotations

import pytest

from app.api import (
    BackgroundJobManager,
    JobStatus,
    NotFoundError,
    RateLimitError,
    SlidingWindowRateLimiter,
)


def test_sliding_window_rate_limiter_enforces_and_resets():
    now = [100.0]
    limiter = SlidingWindowRateLimiter(
        max_requests=2,
        window_seconds=10.0,
        clock=lambda: now[0],
    )

    limiter.check("client-1")
    limiter.check("client-1")
    assert limiter.remaining("client-1") == 0
    assert limiter.remaining("client-2") == 2

    with pytest.raises(RateLimitError):
        limiter.check("client-1")

    # Separate client is unaffected.
    limiter.check("client-2")

    # Advance past window expiry -> quota resets.
    now[0] = 111.0
    assert limiter.remaining("client-1") == 2
    limiter.check("client-1")


def test_background_job_manager_lifecycle_and_tenant_isolation():
    manager = BackgroundJobManager(max_workers=2)
    try:
        ok_job = manager.submit(
            tenant_id="tenant-a",
            repository_id="repo-1",
            job_type="index_repository",
            task=lambda: {"chunks": 5},
        )
        manager.wait(ok_job.job_id)
        done = manager.get(ok_job.job_id, tenant_id="tenant-a")
        assert done.status == JobStatus.SUCCEEDED
        assert done.result == {"chunks": 5}
        assert done.to_dict()["status"] == "succeeded"

        # Another tenant cannot see tenant-a's job.
        with pytest.raises(NotFoundError):
            manager.get(ok_job.job_id, tenant_id="tenant-b")
        assert manager.list_jobs(tenant_id="tenant-b") == ()

        fail_job = manager.submit(
            tenant_id="tenant-a",
            repository_id="repo-1",
            job_type="index_repository",
            task=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        manager.wait(fail_job.job_id)
        failed = manager.get(fail_job.job_id, tenant_id="tenant-a")
        assert failed.status == JobStatus.FAILED
        assert "boom" in (failed.error or "")
    finally:
        manager.shutdown(wait=True)

