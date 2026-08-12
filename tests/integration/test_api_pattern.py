"""
Integration tests — POST /pattern-classify.

Covers ML-inference-specific checks (output shape/range, invalid-input
handling) for the CV pattern classification endpoint.
"""

from __future__ import annotations

import io

import pytest
from PIL import Image

pytestmark = pytest.mark.integration

_LABELS = {"BOS_BULLISH", "BOS_BEARISH", "CHOCH_BULLISH", "CHOCH_BEARISH", "NONE"}


def _fake_png_bytes(color=(20, 120, 200)) -> bytes:
    img = Image.new("RGB", (224, 224), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_pattern_classify_returns_a_known_label(client):
    resp = client.post(
        "/pattern-classify",
        files={"file": ("chart.png", _fake_png_bytes(), "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_label"] in _LABELS


def test_pattern_classify_confidence_is_within_valid_range(client):
    resp = client.post(
        "/pattern-classify",
        files={"file": ("chart.png", _fake_png_bytes(), "image/png")},
    )
    body = resp.json()
    assert 0.0 <= body["confidence"] <= 1.0


def test_pattern_classify_all_scores_cover_the_full_label_set(client):
    resp = client.post(
        "/pattern-classify",
        files={"file": ("chart.png", _fake_png_bytes(), "image/png")},
    )
    body = resp.json()
    assert set(body["all_scores"].keys()) == _LABELS
    # Scores should behave like a probability distribution over labels.
    total = sum(body["all_scores"].values())
    assert 0.95 <= total <= 1.05


def test_pattern_classify_rejects_non_image_payload(client):
    resp = client.post(
        "/pattern-classify",
        files={"file": ("notes.txt", b"this is not an image", "text/plain")},
    )
    assert resp.status_code == 400


def test_pattern_classify_is_deterministic_for_the_stub_backend(client):
    """Directional/invariance check: with no fine-tuned model loaded
    (stub backend, this sandbox's actual state), the same input image
    must produce the same prediction across repeated calls."""
    payload = _fake_png_bytes()
    first = client.post("/pattern-classify", files={"file": ("a.png", payload, "image/png")}).json()
    second = client.post("/pattern-classify", files={"file": ("b.png", payload, "image/png")}).json()
    assert first["predicted_label"] == second["predicted_label"]
