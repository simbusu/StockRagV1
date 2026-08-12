"""
POST /chat — Sub-task 1: RAG Question Answering.

Real implementation — wraps app/rag/pipeline.ask(), which ports
RAG_Nifty50_Prototypev2_executed.ipynb's retrieval + generation logic
(ChromaDB retrieval, Ollama generation when reachable, extractive
no-hallucination-by-construction fallback otherwise), plus the grounding
fix described in app/rag/generate.py.

Run `python -m app.rag.seed_demo_data` once before trying this endpoint if
no real ingestion has been run yet (see app/rag/ingest.py for real
yfinance-backed ingestion, to be run wherever network access allows it).
"""

from __future__ import annotations

import logging
import time

from fastapi import APIRouter

from app.metrics import record, record_grounding
from app.models.schemas import ChatRequest, ChatResponse, RetrievedChunk
from app.rag import pipeline

logger = logging.getLogger("routers.chat")
router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    start = time.perf_counter()

    tickers = req.tickers or []  # empty -> pipeline/prompt will say "no data" rather than guess
    logger.info("Chat request received: tickers=%s top_k=%d", tickers, req.top_k)

    result = pipeline.ask(question=req.question, tickers=tickers, top_k=req.top_k)

    record_grounding(result["grounded"])
    if not result["grounded"]:
        logger.warning(
            "Ungrounded answer produced for question=%r tickers=%s — flagged in grounding_rate metric.",
            req.question,
            tickers,
        )

    latency_ms = (time.perf_counter() - start) * 1000
    record("/chat", latency_ms)

    return ChatResponse(
        answer=result["answer"],
        tickers_used=result["tickers_used"],
        retrieved_chunks=[RetrievedChunk(**c) for c in result["retrieved_chunks"]],
        grounded=result["grounded"],
        latency_ms=round(latency_ms, 2),
    )
