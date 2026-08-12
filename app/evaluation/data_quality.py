"""
Data-quality metrics (Assignment II, Objective 2.8b).

Two metrics implemented against the documents produced by
`app/rag/ingest.py` / `app/rag/seed_demo_data.py` before they are handed to
`app/rag/store.py` for embedding + storage:

1. Schema validation rate — fraction of documents that satisfy the
   `IngestedDocument` contract (non-empty text, known source type,
   non-empty ticker). Mirrors the kind of check a `pydantic`/`pandera`
   validation step would run at the ingestion boundary in production.
2. Missing/degenerate-value rate — fraction of documents whose `text`
   field is empty, whitespace-only, or below a minimum useful length
   (a document with 3 characters of text is technically "present" but
   useless for retrieval, so a pure null-check would miss it).

A basic drift signal (`vocabulary_overlap`) is also included: the
Jaccard overlap between the token vocabulary of a new ingestion batch and
a previously stored "reference" batch. A sharp drop signals the
incoming documents are about a very different topic than what the
embedder/index was tuned on — the same idea as the assignment's
"drift detection" example, kept intentionally simple (no extra
dependency) since a full statistical drift test is out of scope here.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import List

from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger("evaluation.data_quality")

MIN_TEXT_LENGTH = 15  # chars — shorter than this is not useful RAG context
_ALLOWED_SOURCES = {"news", "key_stats", "analyst_recommendations", "demo_synthetic", "unknown"}


class IngestedDocument(BaseModel):
    text: str = Field(..., min_length=1)
    source: str
    ticker: str = Field(..., min_length=1)


@dataclass
class DataQualityReport:
    n_documents: int
    schema_validation_rate: float
    missing_value_rate: float
    invalid_documents: List[str]


def schema_validation_rate(docs: List[dict]) -> tuple[float, List[str]]:
    if not docs:
        return 0.0, []
    failures = []
    for i, doc in enumerate(docs):
        try:
            validated = IngestedDocument(**doc)
            if validated.source not in _ALLOWED_SOURCES:
                failures.append(f"doc[{i}]: unrecognized source '{validated.source}'")
        except ValidationError as exc:
            failures.append(f"doc[{i}]: {exc.errors()[0]['msg']}")
    rate = 1 - (len(failures) / len(docs))
    return round(rate, 4), failures


def missing_value_rate(docs: List[dict]) -> float:
    if not docs:
        return 0.0
    degenerate = 0
    for doc in docs:
        text = (doc.get("text") or "").strip()
        if len(text) < MIN_TEXT_LENGTH:
            degenerate += 1
    return round(degenerate / len(docs), 4)


def vocabulary_overlap(reference_docs: List[dict], new_docs: List[dict]) -> float:
    """Jaccard overlap of token vocabularies — simple drift proxy.
    1.0 = identical vocabulary, 0.0 = completely disjoint topics."""

    def _vocab(docs: List[dict]) -> set:
        tokens = set()
        for doc in docs:
            tokens |= set(re.findall(r"[a-zA-Z]{3,}", (doc.get("text") or "").lower()))
        return tokens

    ref_vocab, new_vocab = _vocab(reference_docs), _vocab(new_docs)
    if not ref_vocab or not new_vocab:
        return 0.0
    return round(len(ref_vocab & new_vocab) / len(ref_vocab | new_vocab), 4)


def evaluate_data_quality(docs: List[dict]) -> DataQualityReport:
    rate, failures = schema_validation_rate(docs)
    miss_rate = missing_value_rate(docs)
    logger.info(
        "Data quality: n=%d schema_validation_rate=%.3f missing_value_rate=%.3f",
        len(docs),
        rate,
        miss_rate,
    )
    return DataQualityReport(
        n_documents=len(docs),
        schema_validation_rate=rate,
        missing_value_rate=miss_rate,
        invalid_documents=failures,
    )
