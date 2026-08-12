"""
Minimal in-memory LLMOps metrics tracker.

This is intentionally simple (no external metrics DB) so the skeleton runs
standalone. When this service is folded into a companion project's Docker stack,
swap `_store` for a Postgres table (e.g. `api_metrics`) or a Prometheus
client without changing any router code — everything funnels through
`record()` and `snapshot()` below.
"""

from __future__ import annotations

import time
from collections import defaultdict
from threading import Lock

_START_TIME = time.time()
_lock = Lock()

_counts: dict[str, int] = defaultdict(int)
_latency_sum_ms: dict[str, float] = defaultdict(float)
_grounded_count = 0
_grounded_total = 0


def record(endpoint: str, latency_ms: float) -> None:
    with _lock:
        _counts[endpoint] += 1
        _latency_sum_ms[endpoint] += latency_ms


def record_grounding(grounded: bool) -> None:
    global _grounded_count, _grounded_total
    with _lock:
        _grounded_total += 1
        if grounded:
            _grounded_count += 1


def snapshot() -> dict:
    with _lock:
        total = sum(_counts.values())
        avg_latency = {ep: round(_latency_sum_ms[ep] / _counts[ep], 2) for ep in _counts if _counts[ep]}
        grounding_rate = round(_grounded_count / _grounded_total, 4) if _grounded_total else None
        return {
            "total_requests": total,
            "requests_by_endpoint": dict(_counts),
            "avg_latency_ms_by_endpoint": avg_latency,
            "grounding_rate": grounding_rate,
            "uptime_seconds": round(time.time() - _START_TIME, 1),
        }
