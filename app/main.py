"""
Stock Market Intelligence Assistant — API skeleton.

Standalone FastAPI microservice for AIMLCZG546 Assignment 2
(Group 114), mirroring the `data_api.py` pattern from a companion
Nifty 50 Buy/Sell Recommendation System so this service can later be added
as one more block in that project's docker-compose.yml.

Run locally:
    uvicorn app.main:app --reload --port 8010

Interactive docs:
    http://localhost:8010/docs
"""

from __future__ import annotations

import time

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.metrics import snapshot
from app.models.schemas import MetricsResponse
from app.routers import admin, chat, ner, pattern, sentiment, summarize

_START_TIME = time.time()

app = FastAPI(
    title="Stock Market Intelligence Assistant",
    description=(
        "Standalone AI module adding a qualitative (NLP + CV) layer on top of "
        "a companion Nifty 50 Buy/Sell Recommendation System. "
        "See the Assignment 2 report for full sub-task rationale."
    ),
    version="0.1.0-skeleton",
)

# Wide-open CORS for local development / demo only — tighten before any
# real deployment (mirror whatever policy the companion dashboard project uses).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router)
app.include_router(sentiment.router)
app.include_router(summarize.router)
app.include_router(ner.router)
app.include_router(pattern.router)
app.include_router(admin.router)


@app.get("/health", tags=["ops"])
def health() -> dict:
    return {"status": "ok", "uptime_seconds": round(time.time() - _START_TIME, 1)}


@app.get("/metrics", response_model=MetricsResponse, tags=["ops"])
def metrics() -> MetricsResponse:
    """LLMOps dashboard data — request counts, latency, grounding rate."""
    return MetricsResponse(**snapshot())


@app.get("/", tags=["ops"])
def root() -> dict:
    return {
        "service": "Stock Market Intelligence Assistant",
        "status": (
            "3 of 5 sub-tasks real & fine-tuned (chat, sentiment, pattern-classify); "
            "2 functional stubs (summarize, ner)"
        ),
        "endpoints": [
            "/chat",
            "/sentiment",
            "/summarize",
            "/ner",
            "/pattern-classify",
            "/health",
            "/metrics",
            "/admin/refresh",
            "/admin/refresh-status",
            "/docs",
        ],
    }
