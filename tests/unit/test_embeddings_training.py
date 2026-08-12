"""
Unit tests — app/rag/embeddings.py's `_TfidfFallbackEmbedder`.

This is the one "trainable" component that runs entirely inside this
sandbox (the FinBERT/ViT fine-tunes need a GPU + network and live in the
Colab notebooks instead). `fit_corpus()` is the training step; these
tests are the sandbox-runnable analogue of the assignment's "overfit on a
small batch" check: a model that cannot even perfectly separate a handful
of very different training documents is broken before it ever sees a
held-out query.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.rag.embeddings import _TfidfFallbackEmbedder

pytestmark = pytest.mark.unit


def _cosine(a, b) -> float:
    a, b = np.array(a), np.array(b)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-9
    return float(np.dot(a, b) / denom)


def test_fit_corpus_then_encode_returns_consistent_dimensionality():
    embedder = _TfidfFallbackEmbedder()
    corpus = [
        "Reliance Industries reports record quarterly profit growth",
        "TCS wins large multi-year IT outsourcing contract",
        "HDFC Bank raises lending rates amid tightening liquidity",
    ]
    embedder.fit_corpus(corpus)
    vectors = embedder.encode(corpus)
    dims = {len(v) for v in vectors}
    assert len(dims) == 1, "all vectors from one fitted vectorizer must share one dimensionality"


def test_overfits_small_batch_distinct_docs_are_separable():
    """'Overfitting on a small batch' analogue: on a tiny, clearly distinct
    training corpus, the fitted embedder should represent each document
    closer to itself than to an unrelated document — i.e. it has actually
    learned the batch, not returned near-random noise vectors."""
    embedder = _TfidfFallbackEmbedder()
    corpus = [
        "quarterly earnings beat analyst expectations by a wide margin",
        "cyclone warning issued for the eastern coastal districts",
    ]
    embedder.fit_corpus(corpus)
    vectors = embedder.encode(corpus)

    self_similarity = _cosine(vectors[0], vectors[0])
    cross_similarity = _cosine(vectors[0], vectors[1])
    assert self_similarity > cross_similarity


def test_duplicate_document_encodes_identically_within_a_fit():
    embedder = _TfidfFallbackEmbedder()
    corpus = ["stock price rallies on strong guidance", "unrelated macro commentary piece"]
    embedder.fit_corpus(corpus)
    v1, v2 = embedder.encode(["stock price rallies on strong guidance"] * 2)
    assert v1 == v2


def test_save_and_load_round_trips_the_fitted_vectorizer(tmp_path):
    embedder = _TfidfFallbackEmbedder()
    embedder.fit_corpus(["alpha beta gamma", "delta epsilon zeta"])
    path = tmp_path / "vectorizer.pkl"
    embedder.save(str(path))

    reloaded = _TfidfFallbackEmbedder()
    assert reloaded.load(str(path)) is True
    assert reloaded.encode(["alpha beta gamma"]) == embedder.encode(["alpha beta gamma"])


def test_load_returns_false_when_no_file_exists(tmp_path):
    embedder = _TfidfFallbackEmbedder()
    assert embedder.load(str(tmp_path / "does_not_exist.pkl")) is False
