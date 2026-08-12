"""
Embedding backend for the RAG pipeline.

Real deployment (Colab / your machine, with internet + HF access):
    Uses `sentence-transformers` — same model as
    `RAG_Nifty50_Prototypev2_executed.ipynb` (all-MiniLM-L6-v2), so a
    ChromaDB store built by that notebook is directly queryable from here.

This sandbox (no Hugging Face network access):
    Falls back automatically to a per-ticker TF-IDF vectorizer (scikit-learn,
    pure local computation). Same `.encode(list_of_str) -> list[list[float]]`
    interface either way, so `store.py` and `pipeline.py` never need to know
    which backend is active.

The active backend is exposed as `EMBEDDER_BACKEND` for the /metrics and
demo output, so it's never silently ambiguous which one answered a query.
"""

from __future__ import annotations

import logging
from typing import List

logger = logging.getLogger("rag.embeddings")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

EMBEDDER_BACKEND = "uninitialized"


class _SentenceTransformerEmbedder:
    """Real backend — identical model to the Colab prototype."""

    def __init__(self):
        from sentence_transformers import SentenceTransformer  # noqa: local import, optional dep

        self._model = SentenceTransformer(EMBEDDING_MODEL)

    def encode(self, texts: List[str]) -> List[List[float]]:
        return self._model.encode(texts).tolist()


class _TfidfFallbackEmbedder:
    """
    Local fallback — no network required.

    IMPORTANT LIMITATION: TF-IDF vector dimensionality depends on the
    vocabulary of whatever corpus it was fit on. This implementation keeps
    one fitted vectorizer per collection (per ticker) and always re-fits it
    on ingestion, so document vectors and later query vectors stay
    dimensionally consistent *within a ticker's collection* — but vectors
    are NOT comparable across tickers or across separate ingestion runs.
    The fitted vectorizer is pickled to disk (see save/load) so a fresh
    process (e.g. the API server started after a separate seeding script
    ran) can still query what was already ingested, instead of silently
    fitting a new, incompatible vocabulary on the query text alone.
    This is fine for a same-machine demo; it is not a production embedding
    strategy. Swap to the real backend for anything beyond that.
    """

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer_cls = TfidfVectorizer
        self._fitted_vectorizer = None  # set on first .fit_corpus() call

    def fit_corpus(self, corpus: List[str]) -> None:
        vec = self._vectorizer_cls(max_features=384, stop_words="english")
        vec.fit(corpus if corpus else ["placeholder document"])
        self._fitted_vectorizer = vec

    def encode(self, texts: List[str]) -> List[List[float]]:
        if self._fitted_vectorizer is None:
            self.fit_corpus(texts)
        return self._fitted_vectorizer.transform(texts).toarray().tolist()

    def save(self, path: str) -> None:
        import pickle

        with open(path, "wb") as f:
            pickle.dump(self._fitted_vectorizer, f)

    def load(self, path: str) -> bool:
        import os
        import pickle

        if not os.path.exists(path):
            return False
        with open(path, "rb") as f:
            self._fitted_vectorizer = pickle.load(f)
        return True


def get_embedder():
    """
    Returns a ready-to-use embedder. Tries the real backend first; falls
    back to TF-IDF and logs a clear warning so it's never mistaken for the
    real thing in a demo.
    """
    global EMBEDDER_BACKEND
    try:
        embedder = _SentenceTransformerEmbedder()
        EMBEDDER_BACKEND = f"sentence-transformers ({EMBEDDING_MODEL})"
        logger.info("Using real embedding backend: %s", EMBEDDER_BACKEND)
        return embedder
    except Exception as exc:
        logger.warning(
            "sentence-transformers unavailable (%s) — falling back to local "
            "TF-IDF embedder. This is a same-session-only fallback; see "
            "_TfidfFallbackEmbedder docstring.",
            exc,
        )
        EMBEDDER_BACKEND = "tfidf-fallback (no HF network)"
        return _TfidfFallbackEmbedder()
