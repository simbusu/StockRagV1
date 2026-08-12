"""
POST /pattern-classify — Sub-task 5: Candlestick Pattern Classification (CV).

Auto-detects the fine-tuned ViT/ResNet classifier (see
Candlestick_Pattern_ViT_Finetune.ipynb + PATTERN_MODEL_PATH env var) the
same way /sentiment auto-detects fine-tuned FinBERT and /chat auto-detects
Ollama: real model if it's there and loadable, uniform-probability stub
otherwise. The fine-tuning notebook has been executed in Colab with real
results (7.96% -> 72.64% accuracy, 59.26% macro-F1 over 1,005
programmatically-labeled chart images across 10 tickers); this particular
sandbox has no HF/torch access to load the resulting saved weights, so
the uniform stub path is what's actually exercised here — the loader
below is real code, ready to run wherever torch + the saved model
directory are available.

Labels come from a rule-based swing-point/BOS/CHoCH detector over OHLC
data (candlestick_cv/labeling/swing_structure.py) — not manual annotation.
See the accompanying Assignment 2 report for the taxonomy definition and
the important caveat: this is pattern *recognition*, not a predictive
claim, kept separate from any statistically-validated Buy/Sell signal.
"""

from __future__ import annotations

import io
import logging
import os
import time

from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image

from app.metrics import record
from app.models.schemas import PatternClassifyResponse

logger = logging.getLogger("routers.pattern")
router = APIRouter(tags=["pattern"])

_LABELS = ["BOS_BULLISH", "BOS_BEARISH", "CHOCH_BULLISH", "CHOCH_BEARISH", "NONE"]

PATTERN_MODEL_PATH = os.getenv("PATTERN_MODEL_PATH")  # e.g. .../candlestick_pattern_finetune/model
MODEL_VERSION = "stub-uniform-v0"
_finetuned_model = None
_finetuned_processor = None


def _load_finetuned_model():
    """Real backend loader. Returns (None, None) — triggering the uniform
    stub fallback — if PATTERN_MODEL_PATH isn't set, or if
    transformers/torch/the saved model aren't available."""
    global MODEL_VERSION
    if not PATTERN_MODEL_PATH:
        return None, None
    try:
        from transformers import AutoImageProcessor, AutoModelForImageClassification  # noqa: local import

        processor = AutoImageProcessor.from_pretrained(PATTERN_MODEL_PATH)
        model = AutoModelForImageClassification.from_pretrained(PATTERN_MODEL_PATH)
        model.eval()
        MODEL_VERSION = f"vit-candlestick-bos-choch ({PATTERN_MODEL_PATH})"
        logger.info("Loaded fine-tuned pattern classifier from %s", PATTERN_MODEL_PATH)
        return model, processor
    except Exception as exc:
        logger.warning(
            "PATTERN_MODEL_PATH set (%s) but failed to load (%s) — falling back to uniform stub.",
            PATTERN_MODEL_PATH,
            exc,
        )
        return None, None


_finetuned_model, _finetuned_processor = _load_finetuned_model()


def _classify(image: Image.Image) -> tuple[str, float, dict]:
    if _finetuned_model is not None:
        import torch  # noqa: local import, only needed on the real path

        inputs = _finetuned_processor(image.convert("RGB"), return_tensors="pt")
        with torch.no_grad():
            logits = _finetuned_model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]
        id2label = _finetuned_model.config.id2label
        all_scores = {id2label[i]: round(float(p), 3) for i, p in enumerate(probs)}
        predicted_label = max(all_scores, key=all_scores.get)
        return predicted_label, all_scores[predicted_label], all_scores

    all_scores = {label: round(1 / len(_LABELS), 3) for label in _LABELS}
    return "NONE", all_scores["NONE"], all_scores


@router.post("/pattern-classify", response_model=PatternClassifyResponse)
async def pattern_classify(file: UploadFile = File(...)) -> PatternClassifyResponse:
    start = time.perf_counter()

    raw = await file.read()
    try:
        image = Image.open(io.BytesIO(raw))
        image.verify()
        image = Image.open(io.BytesIO(raw))  # re-open: .verify() invalidates the handle
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Not a valid image: {exc}") from exc

    predicted_label, confidence, all_scores = _classify(image)

    latency_ms = (time.perf_counter() - start) * 1000
    record("/pattern-classify", latency_ms)

    return PatternClassifyResponse(
        predicted_label=predicted_label,
        confidence=confidence,
        all_scores=all_scores,
        model_version=MODEL_VERSION,
        latency_ms=round(latency_ms, 2),
    )
