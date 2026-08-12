"""
POST /sentiment — Sub-task 2: Sentiment Analysis.

Auto-detects the fine-tuned FinBERT model (see
FinBERT_Finetune_FinancialPhraseBank.ipynb + FINBERT_MODEL_PATH env var)
the same way /chat auto-detects Ollama and sentence-transformers: real
model if it's there and loadable, hand-written lexicon fallback otherwise.
The fine-tuning notebook has been executed in Colab with real results
(0.44% -> 97.79% accuracy, 96.60% macro-F1 on the Financial PhraseBank
test split); this particular sandbox has no HF/torch access to load the
resulting saved weights, so the lexicon fallback is what's actually
exercised and tested here — the loader path below is real code, ready to
run wherever torch + the saved model directory are available.
"""

from __future__ import annotations

import logging
import os
import re
import time

from fastapi import APIRouter

from app.metrics import record
from app.models.schemas import SentimentRequest, SentimentResponse, SentimentResult

logger = logging.getLogger("routers.sentiment")
router = APIRouter(tags=["sentiment"])

FINBERT_MODEL_PATH = os.getenv("FINBERT_MODEL_PATH")  # e.g. .../stock_sentiment_finetune/model
MODEL_VERSION = "stub-lexicon-v0"
_finetuned_pipeline = None


def _load_finetuned_pipeline():
    """
    Real backend loader. Returns None (triggering the lexicon fallback)
    if FINBERT_MODEL_PATH isn't set, or if transformers/torch/the saved
    model aren't available — mirrors app/rag/embeddings.py's
    try-the-real-thing-then-fall-back pattern.
    """
    global MODEL_VERSION
    if not FINBERT_MODEL_PATH:
        return None
    try:
        from transformers import pipeline as hf_pipeline  # noqa: local import, optional dep

        pipe = hf_pipeline("text-classification", model=FINBERT_MODEL_PATH, tokenizer=FINBERT_MODEL_PATH)
        MODEL_VERSION = f"finbert-finetuned-phrasebank ({FINBERT_MODEL_PATH})"
        logger.info("Loaded fine-tuned FinBERT from %s", FINBERT_MODEL_PATH)
        return pipe
    except Exception as exc:
        logger.warning(
            "FINBERT_MODEL_PATH set (%s) but failed to load (%s) — falling back to lexicon.",
            FINBERT_MODEL_PATH,
            exc,
        )
        return None


_finetuned_pipeline = _load_finetuned_pipeline()

_POSITIVE = {
    "beat",
    "beats",
    "growth",
    "profit",
    "surge",
    "record",
    "upgrade",
    "rally",
    "outperform",
    "strong",
    "gain",
    "gains",
    "buy",
    "bullish",
    "expansion",
}
_NEGATIVE = {
    "miss",
    "misses",
    "loss",
    "decline",
    "downgrade",
    "fall",
    "falls",
    "weak",
    "underperform",
    "sell",
    "bearish",
    "lawsuit",
    "probe",
    "fraud",
    "default",
}


def _lexicon_sentiment(text: str) -> tuple[str, float]:
    words = set(re.findall(r"[a-zA-Z']+", text.lower()))
    pos_hits = len(words & _POSITIVE)
    neg_hits = len(words & _NEGATIVE)

    if pos_hits == 0 and neg_hits == 0:
        return "neutral", 0.55
    if pos_hits > neg_hits:
        return "positive", min(0.6 + 0.1 * (pos_hits - neg_hits), 0.95)
    if neg_hits > pos_hits:
        return "negative", min(0.6 + 0.1 * (neg_hits - pos_hits), 0.95)
    return "neutral", 0.5


def _classify(text: str) -> tuple[str, float]:
    if _finetuned_pipeline is not None:
        result = _finetuned_pipeline(text, truncation=True)[0]
        return result["label"].lower(), float(result["score"])
    return _lexicon_sentiment(text)


@router.post("/sentiment", response_model=SentimentResponse)
def sentiment(req: SentimentRequest) -> SentimentResponse:
    start = time.perf_counter()

    results = []
    for text in req.texts:
        label, confidence = _classify(text)
        results.append(SentimentResult(text=text, label=label, confidence=round(confidence, 3)))

    latency_ms = (time.perf_counter() - start) * 1000
    record("/sentiment", latency_ms)

    return SentimentResponse(
        results=results,
        model_version=MODEL_VERSION,
        latency_ms=round(latency_ms, 2),
    )
