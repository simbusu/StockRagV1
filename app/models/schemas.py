"""
Pydantic request/response schemas for the Stock Market Intelligence Assistant.

Kept in one module (rather than per-router) so the shapes are easy to see and
review as a whole — this is the actual "API contract" of the service.
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field


class _NoProtectedNamespace(BaseModel):
    """Base class silencing pydantic's 'model_*' protected-namespace warning
    for fields like `model_version` that are semantically about ML models,
    not this library's own internals."""

    model_config = ConfigDict(protected_namespaces=())


# ── /chat (Sub-task 1 — RAG Question Answering) ─────────────────────────────


class ChatRequest(BaseModel):
    question: str = Field(..., json_schema_extra={"example": "Why is Reliance stock down today?"})
    tickers: List[str] = Field(
        default_factory=list,
        description="One or more NSE tickers, e.g. ['RELIANCE.NS']. Empty = infer from question.",
    )
    top_k: int = Field(default=10, ge=1, le=25)


class RetrievedChunk(BaseModel):
    ticker: str
    source: str
    text: str
    score: Optional[float] = None


class ChatResponse(BaseModel):
    answer: str
    tickers_used: List[str]
    retrieved_chunks: List[RetrievedChunk]
    grounded: bool = Field(
        description="Heuristic flag: did the answer's key claims trace back to retrieved_chunks?"
    )
    latency_ms: float


# ── /sentiment (Sub-task 2) ──────────────────────────────────────────────────


class SentimentRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=50)
    ticker: Optional[str] = None


class SentimentResult(BaseModel):
    text: str
    label: str  # positive | negative | neutral
    confidence: float


class SentimentResponse(_NoProtectedNamespace):
    results: List[SentimentResult]
    model_version: str
    latency_ms: float


# ── /summarize (Sub-task 3) ──────────────────────────────────────────────────


class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=50)
    max_length: int = Field(default=150, ge=30, le=500)
    document_type: Optional[str] = Field(
        default=None, description="e.g. 'earnings_call', 'annual_report', 'news'"
    )


class SummarizeResponse(BaseModel):
    summary: str
    input_char_count: int
    summary_char_count: int
    latency_ms: float


# ── /ner (Sub-task 4 — stretch) ──────────────────────────────────────────────


class NERRequest(BaseModel):
    text: str


class NEREntity(BaseModel):
    text: str
    label: str  # ORG, TICKER, PERSON, etc.
    start: int
    end: int


class NERResponse(BaseModel):
    entities: List[NEREntity]
    latency_ms: float


# ── /pattern-classify (Sub-task 5 — Computer Vision) ─────────────────────────


class PatternClassifyResponse(_NoProtectedNamespace):
    predicted_label: str  # e.g. BOS_BULLISH, CHOCH_BEARISH, HH, HL, LH, LL, NONE
    confidence: float
    all_scores: dict
    model_version: str
    latency_ms: float


# ── /metrics (LLMOps) ─────────────────────────────────────────────────────────


class MetricsResponse(BaseModel):
    total_requests: int
    requests_by_endpoint: dict
    avg_latency_ms_by_endpoint: dict
    grounding_rate: Optional[float] = None
    uptime_seconds: float
