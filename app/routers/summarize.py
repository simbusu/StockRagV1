"""
POST /summarize — Sub-task 3: Summarization.

UPDATED: now tries a real, lightweight pretrained summarization model
(sshleifer/distilbart-cnn-12-6, ~306MB — a distilled BART, deliberately
chosen over the full facebook/bart-large-cnn (~1.6GB) because this VM
has limited disk/RAM and is already running two similarly-sized models,
FinBERT and ViT).

This is NOT fine-tuned by us — used as-is, off-the-shelf, which is
enough to satisfy "identify appropriate models to implement the selected
sub-tasks" (item 4 of the brief) without a new training run.

SAFE-PATCH DESIGN: if the model fails to download/load for any reason
(no network, out of memory, etc.), this falls back to exactly the
extractive (leading-sentences) behavior that was already running — no
behavior change, no crash, same response shape either way.
"""

from __future__ import annotations

import logging
import re
import time

from fastapi import APIRouter

from app.metrics import record
from app.models.schemas import SummarizeRequest, SummarizeResponse

logger = logging.getLogger("routers.summarize")
router = APIRouter(tags=["summarize"])

SUMMARY_MODEL_NAME = "sshleifer/distilbart-cnn-12-6"
MODEL_VERSION = "extractive-stub-v0"
_summarizer_pipeline = None


def _load_summarizer_pipeline():
    """Real backend loader. Returns None (extractive fallback) if
    transformers/torch aren't available or the model fails to load."""
    global MODEL_VERSION
    try:
        from transformers import pipeline as hf_pipeline  # noqa: local import, optional dep

        pipe = hf_pipeline("summarization", model=SUMMARY_MODEL_NAME)
        MODEL_VERSION = f"distilbart-cnn-12-6 ({SUMMARY_MODEL_NAME})"
        logger.info("Loaded pretrained summarization model: %s", SUMMARY_MODEL_NAME)
        return pipe
    except Exception as exc:
        logger.warning(
            "Could not load summarization model (%s) — falling back to extractive summary.",
            exc,
        )
        return None


_summarizer_pipeline = _load_summarizer_pipeline()


def _extractive_stub(text: str, max_length: int) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    summary = ""
    for sentence in sentences:
        if len(summary) + len(sentence) > max_length:
            break
        summary += (" " if summary else "") + sentence
    return summary or text[:max_length]


def _clean_and_trim(summary: str, max_length_chars: int) -> str:
    """
    Two real issues found testing against the deployed model, fixed here:
      1. BART's tokenizer decoding leaves a space before punctuation
         ("year on year .") — collapsed back to normal spacing.
      2. The model is only given an approximate TOKEN budget (chars/4),
         so it can still overshoot the caller's actual character limit,
         and simply hard-truncating cuts it off mid-sentence ("Analysts
         have"). Instead, trim back to the last complete sentence that
         fits within max_length_chars.
    """
    summary = re.sub(r"\s+([.,;:!?])", r"\1", summary)

    if len(summary) <= max_length_chars:
        return summary.strip()

    sentences = re.split(r"(?<=[.!?])\s+", summary)
    trimmed = ""
    for s in sentences:
        candidate = (trimmed + " " + s).strip() if trimmed else s
        if len(candidate) > max_length_chars:
            break
        trimmed = candidate
    return trimmed.strip() or summary[:max_length_chars].rsplit(" ", 1)[0]


def _model_summary(text: str, max_length_chars: int) -> str | None:
    if _summarizer_pipeline is None:
        return None
    try:
        # HF summarization max_length/min_length are in TOKENS, not
        # characters — approximate token budget from the requested char
        # budget (~4 chars/token is a reasonable English average), with
        # sane floors so very small max_length requests don't error out.
        approx_max_tokens = max(20, min(200, max_length_chars // 4))
        approx_min_tokens = max(5, approx_max_tokens // 3)

        result = _summarizer_pipeline(
            text,
            max_length=approx_max_tokens,
            min_length=approx_min_tokens,
            truncation=True,  # BART's ~1024-token input limit — long inputs are truncated, not chunked
            do_sample=False,
        )
        raw_summary = result[0]["summary_text"].strip()
        return _clean_and_trim(raw_summary, max_length_chars)
    except Exception as exc:
        logger.warning(
            "Summarization inference failed (%s) — falling back to extractive summary for this request.", exc
        )
        return None


@router.post("/summarize", response_model=SummarizeResponse)
def summarize(req: SummarizeRequest) -> SummarizeResponse:
    start = time.perf_counter()

    summary = _model_summary(req.text, req.max_length)
    if summary is None:
        summary = _extractive_stub(req.text, req.max_length)

    latency_ms = (time.perf_counter() - start) * 1000
    record("/summarize", latency_ms)

    return SummarizeResponse(
        summary=summary,
        input_char_count=len(req.text),
        summary_char_count=len(summary),
        latency_ms=round(latency_ms, 2),
    )
