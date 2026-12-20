from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TimingSummary:
    count: int
    total_ms: float
    avg_ms: float
    max_ms: float


class MetricsRegistry:
    """Thread-safe in-process counters and timing summaries for observability."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, int] = defaultdict(int)
        self._timings: dict[str, list[float]] = defaultdict(list)

    def increment(self, name: str, value: int = 1) -> None:
        with self._lock:
            self._counters[name] += value

    def observe_ms(self, name: str, duration_ms: float) -> None:
        with self._lock:
            self._timings[name].append(float(duration_ms))

    def snapshot(self) -> dict:
        with self._lock:
            counters = dict(sorted(self._counters.items()))
            timings = {
                name: TimingSummary(
                    count=len(vals),
                    total_ms=round(sum(vals), 3),
                    avg_ms=round(sum(vals) / len(vals), 3),
                    max_ms=round(max(vals), 3),
                )
                for name, vals in sorted(self._timings.items())
                if vals
            }
        return {
            "counters": counters,
            "timings": {
                k: {
                    "count": v.count,
                    "total_ms": v.total_ms,
                    "avg_ms": v.avg_ms,
                    "max_ms": v.max_ms,
                }
                for k, v in timings.items()
            },
        }

