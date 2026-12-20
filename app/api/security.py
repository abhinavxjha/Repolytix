from __future__ import annotations

import hashlib
import hmac
import threading
import time
from collections import deque
from typing import Callable, Mapping

from app.api.models import AuthContext, AuthError, RateLimitError


class APIKeyAuthenticator:
    """
    Constant-time API-key authenticator mapping keys to isolated tenant IDs.

    Keys are stored internally as SHA-256 digests so raw secrets are not held
    beyond initialization.
    """

    def __init__(
        self,
        api_keys_to_tenants: Mapping[str, str] | None = None,
        *,
        require_auth: bool = False,
        default_tenant_id: str = "default",
    ) -> None:
        self._require_auth = require_auth
        self._default_tenant_id = default_tenant_id
        self._key_table: list[tuple[str, str, str]] = []  # (digest, key_id, tenant_id)

        if api_keys_to_tenants:
            for raw_key, tenant_id in api_keys_to_tenants.items():
                if not raw_key or not tenant_id.strip():
                    continue
                digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
                key_id = digest[:10]
                self._key_table.append((digest, key_id, tenant_id.strip()))

    def authenticate(self, api_key: str | None) -> AuthContext:
        if not api_key or not api_key.strip():
            if self._require_auth:
                raise AuthError("Missing API key.")
            return AuthContext(
                tenant_id=self._default_tenant_id,
                api_key_id="anonymous",
            )

        candidate_digest = hashlib.sha256(api_key.strip().encode("utf-8")).hexdigest()
        matched_context: AuthContext | None = None

        # Compare against every entry using constant-time digest comparison.
        for stored_digest, key_id, tenant_id in self._key_table:
            if hmac.compare_digest(candidate_digest, stored_digest):
                matched_context = AuthContext(tenant_id=tenant_id, api_key_id=key_id)

        if matched_context is None:
            raise AuthError("Invalid API key.")
        return matched_context


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window rate limiter."""

    def __init__(
        self,
        max_requests: int = 60,
        window_seconds: float = 60.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if max_requests <= 0:
            raise ValueError("max_requests must be positive.")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def check(self, client_key: str) -> None:
        """Record a request for `client_key` or raise `RateLimitError`."""
        now = self._clock()
        cutoff = now - self._window_seconds

        with self._lock:
            bucket = self._buckets.setdefault(client_key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self._max_requests:
                raise RateLimitError(
                    f"Rate limit exceeded ({self._max_requests} requests per "
                    f"{self._window_seconds:g}s)."
                )
            bucket.append(now)

    def remaining(self, client_key: str) -> int:
        now = self._clock()
        cutoff = now - self._window_seconds
        with self._lock:
            bucket = self._buckets.get(client_key)
            if not bucket:
                return self._max_requests
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            return max(0, self._max_requests - len(bucket))

