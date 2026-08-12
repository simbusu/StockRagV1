"""
Top-level RAG pipeline — the real logic behind POST /chat.

THREE-TIER generation (see app/rag/generate.py for full detail on each):
  1. Ollama (llama3.2:3b) — if a local server is running
  2. Local distilbart-cnn-12-6 — reuses the model already loaded for
     /summarize, no new download or RAM cost
  3. Extractive — quotes retrieved evidence directly, cannot hallucinate

Retrieval (ChromaDB, top_k, tickers_used, retrieved_chunks) is IDENTICAL
regardless of which generation tier ends up producing the answer text.
"""

from __future__ import annotations

import logging

from app.rag import generate, store

logger = logging.getLogger("rag.pipeline")


def ask(question: str, tickers: list[str], top_k: int = 10) -> dict:
    ticker_results = [store.retrieve_for_ticker(t, question, k=top_k) for t in tickers]

    missing = [t for t, r in zip(tickers, ticker_results) if r is None]
    if missing:
        logger.info("No ingested data for: %s", missing)

    tickers_with_data = generate.get_tickers_with_data(ticker_results)

    answer = None
    generation_backend = None

    # Tier 1: Ollama
    try:
        prompt, _ = generate.build_prompt(question, ticker_results)
        answer = generate.call_ollama(prompt)
        generation_backend = f"ollama/{generate.OLLAMA_MODEL}"
    except generate.OllamaUnavailable as exc:
        logger.info("Ollama unavailable (%s) — trying local summarizer tier.", exc)

    # Tier 2: local distilbart, reused from /summarize
    if answer is None:
        answer = generate.generate_with_local_summarizer(question, ticker_results)
        if answer is not None:
            generation_backend = "local-generation/distilbart-cnn-12-6 (reused from /summarize)"

    # Tier 3: extractive, last resort — cannot hallucinate by construction
    if answer is None:
        logger.info("Local summarizer unavailable/empty — falling back to extractive answer.")
        answer = generate.extractive_fallback_answer(question, ticker_results, tickers_with_data)
        generation_backend = "extractive-fallback (no-hallucination-by-construction)"

    grounded = generate.grounding_check(answer, tickers_with_data)

    retrieved_chunks = []
    for r in ticker_results:
        if r is None:
            continue
        for text, meta in zip(r["chunks"], r["metadatas"]):
            retrieved_chunks.append(
                {"ticker": r["ticker"], "source": meta.get("source", "unknown"), "text": text, "score": None}
            )

    if missing:
        note = f"\n\n[Note: no ingested data for {', '.join(missing)} — not included above.]"
        answer += note

    logger.info("Answered via: %s", generation_backend)

    return {
        "answer": answer,
        "tickers_used": tickers_with_data,
        "retrieved_chunks": retrieved_chunks,
        "grounded": grounded,
        "generation_backend": generation_backend,
    }
