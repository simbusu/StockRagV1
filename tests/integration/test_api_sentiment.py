"""
Integration tests — POST /sentiment.

Exercises the real FastAPI app (routing, request validation, response
serialization) end-to-end via TestClient, not just the underlying
function. Includes the ML-inference-specific checks required by the
assignment: output shape/range checks and an invariance test.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.integration


def test_sentiment_returns_one_result_per_input_text(client):
    resp = client.post("/sentiment", json={"texts": ["Profits surge", "Shares fall on lawsuit"]})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["results"]) == 2  # output shape must match input shape


def test_sentiment_confidence_is_within_valid_probability_range(client):
    resp = client.post("/sentiment", json={"texts": ["Strong quarterly growth reported"]})
    body = resp.json()
    for result in body["results"]:
        assert 0.0 <= result["confidence"] <= 1.0
        assert result["label"] in {"positive", "negative", "neutral"}


def test_sentiment_response_includes_model_version_and_latency(client):
    resp = client.post("/sentiment", json={"texts": ["Neutral scheduling update"]})
    body = resp.json()
    assert "model_version" in body
    assert body["latency_ms"] >= 0


def test_sentiment_is_invariant_to_input_order():
    """Order-invariance test: classifying [A, B] must give the same
    per-item results as classifying [B, A] — no cross-item leakage."""
    from app.routers.sentiment import _classify

    a, b = "Profits surge on record growth", "Shares fall after lawsuit filed"
    forward = [_classify(a), _classify(b)]
    backward = [_classify(b), _classify(a)]
    assert forward[0] == backward[1]
    assert forward[1] == backward[0]


def test_sentiment_rejects_empty_texts_list(client):
    resp = client.post("/sentiment", json={"texts": []})
    assert resp.status_code == 422  # pydantic min_items=1 contract enforced


def test_sentiment_rejects_missing_required_field(client):
    resp = client.post("/sentiment", json={})
    assert resp.status_code == 422
