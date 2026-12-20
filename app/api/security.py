from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable

from app.api.models import RateLimitError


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

