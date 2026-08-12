from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

# Keep the store away from a real/shared Chroma DB — isolate test runs.
os.environ.setdefault("CHROMA_DB_DIR", "/tmp/stock_rag_chroma_db_test")

from app.main import app  # noqa: E402  (import after env var set on purpose)


@pytest.fixture(scope="session")
def client() -> TestClient:
    return TestClient(app)
