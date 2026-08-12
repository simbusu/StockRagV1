"""
Per-ticker ChromaDB vector store — same design as
`RAG_Nifty50_Prototypev2_executed.ipynb`: one Chroma collection per ticker,
REPLACED (not appended) on each ingestion run, so each ticker's collection
is always a single coherent "as of" snapshot.

Persisted to disk under CHROMA_DB_DIR so it survives process restarts —
mirrors the notebook's Google-Drive persistence, just pointed at a local
volume instead (swap the path for a mounted volume once this runs in
Docker alongside a companion project's stack).
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import List, Optional

import chromadb

from app.rag.embeddings import (
    EMBEDDER_BACKEND,
    _TfidfFallbackEmbedder,
    get_embedder,
)

logger = logging.getLogger("rag.store")

CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR", "/tmp/stock_rag_chroma_db")
chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)

_shared_embedder = get_embedder()
_is_fallback_backend = isinstance(_shared_embedder, _TfidfFallbackEmbedder)
_per_ticker_fallback_embedders: dict[str, _TfidfFallbackEmbedder] = {}


def collection_name_for(ticker: str) -> str:
    return "rag_" + ticker.replace(".", "_").replace("&", "and").replace("-", "_")


def _vectorizer_path(ticker: str) -> str:
    vec_dir = os.path.join(CHROMA_DB_DIR, "tfidf_vectorizers")
    os.makedirs(vec_dir, exist_ok=True)
    return os.path.join(vec_dir, f"{collection_name_for(ticker)}.pkl")


def _embedder_for(ticker: str):
    """Real backend: one shared embedder (fixed-dim regardless of ticker).
    Fallback backend: one TF-IDF vectorizer per ticker, lazily reloaded from
    disk if this process hasn't fitted it yet (see embeddings.py docstring
    for why dimensionality can't be shared across tickers or processes)."""
    if not _is_fallback_backend:
        return _shared_embedder
    if ticker not in _per_ticker_fallback_embedders:
        embedder = _TfidfFallbackEmbedder()
        embedder.load(_vectorizer_path(ticker))  # no-op if nothing saved yet
        _per_ticker_fallback_embedders[ticker] = embedder
    return _per_ticker_fallback_embedders[ticker]


def ingest_ticker(ticker: str, docs: List[dict], as_of: Optional[str] = None) -> int:
    """
    docs: list of {"text": str, "source": str} — already-built document
    blocks (see app/rag/ingest.py builders). Chunking is assumed done by
    the caller (or docs are already chunk-sized).

    Returns the number of chunks stored.
    """
    as_of = as_of or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    name = collection_name_for(ticker)

    try:
        chroma_client.delete_collection(name)
    except Exception:
        pass  # didn't exist yet — fine

    collection = chroma_client.create_collection(
        name, metadata={"ticker": ticker, "ingested_at": as_of, "backend": EMBEDDER_BACKEND}
    )

    if not docs:
        logger.warning("[%s] no documents to ingest", ticker)
        return 0

    embedder = _embedder_for(ticker)
    texts = [d["text"] for d in docs]
    if isinstance(embedder, _TfidfFallbackEmbedder):
        embedder.fit_corpus(texts)
        embedder.save(_vectorizer_path(ticker))
    vectors = embedder.encode(texts)

    collection.add(
        ids=[f"{ticker}_{i}" for i in range(len(docs))],
        embeddings=vectors,
        documents=texts,
        metadatas=[{"source": d.get("source", "unknown"), "ticker": ticker} for d in docs],
    )
    return len(docs)


def retrieve_for_ticker(ticker: str, question: str, k: int = 10) -> Optional[dict]:
    name = collection_name_for(ticker)
    try:
        collection = chroma_client.get_collection(name)
    except Exception:
        return None  # no ingested data for this ticker — caller must not fabricate an answer

    embedder = _embedder_for(ticker)
    query_vector = embedder.encode([question])
    n_results = min(k, collection.count()) or 1

    result = collection.query(query_embeddings=query_vector, n_results=n_results)
    metadata = collection.metadata or {}

    chunks = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    return {
        "ticker": ticker,
        "ingested_at": metadata.get("ingested_at", "unknown"),
        "chunks": chunks,
        "metadatas": metadatas,
    }


def has_data_for(ticker: str) -> bool:
    try:
        chroma_client.get_collection(collection_name_for(ticker))
        return True
    except Exception:
        return False
