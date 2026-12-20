from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum


# ============================================================
# Exceptions (with HTTP-friendly status semantics)
# ============================================================


class APIError(Exception):
    """Base backend API error."""

    status_code: int = 500


class BadRequestError(APIError):
    status_code: int = 400


class AuthError(APIError):
    status_code: int = 401


class NotFoundError(APIError):
    status_code: int = 404


class ConflictError(APIError):
    status_code: int = 409


class RateLimitError(APIError):
    status_code: int = 429


# ============================================================
# Auth, Config & Job Models
# ============================================================


@dataclass(frozen=True, slots=True)
class AuthContext:
    """Authenticated caller identity used for tenant isolation."""

    tenant_id: str
    api_key_id: str


class JobStatus(str, Enum):
    """Lifecycle status of an asynchronous backend job."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class JobRecord:
    """Snapshot of a background indexing/analysis job."""

    job_id: str
    tenant_id: str
    repository_id: str
    job_type: str
    status: JobStatus
    created_at: str
    updated_at: str
    error: str | None = None
    result: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RepositoryRecord:
    """Metadata for a repository registered with Repolytix."""

    repository_id: str
    tenant_id: str
    name: str
    source_url: str | None
    local_path: str
    created_at: str
    indexed: bool = False
    chunk_count: int = 0
    module_count: int = 0
    last_indexed_at: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BackendConfig:
    """Configuration for the backend API service."""

    require_auth: bool = False
    rate_limit_requests: int = 60
    rate_limit_window_seconds: float = 60.0
    max_worker_threads: int = 2
    default_tenant_id: str = "default"

    def __post_init__(self) -> None:
        if self.rate_limit_requests <= 0:
            raise ValueError("rate_limit_requests must be positive.")
        if self.rate_limit_window_seconds <= 0:
            raise ValueError("rate_limit_window_seconds must be positive.")
        if self.max_worker_threads <= 0:
            raise ValueError("max_worker_threads must be positive.")
        if not self.default_tenant_id.strip():
            raise ValueError("default_tenant_id cannot be empty.")

