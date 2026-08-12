from __future__ import annotations

import pytest

pytestmark = pytest.mark.integration


def test_health_endpoint_reports_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_metrics_endpoint_reflects_prior_traffic(client):
    # Generate a known request first so /metrics has something to report.
    client.post("/sentiment", json={"texts": ["Test metrics tracking"]})
    resp = client.get("/metrics")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_requests"] >= 1
    assert "/sentiment" in body["requests_by_endpoint"]
    assert body["avg_latency_ms_by_endpoint"]["/sentiment"] >= 0
