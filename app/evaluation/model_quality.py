"""
Model-quality metrics (Assignment II, Objective 2.8a).

Two metrics are implemented, both against the /sentiment classifier
(the lexicon fallback that is actually exercised in this sandbox — the
same functions run unchanged against the fine-tuned FinBERT pipeline once
FINBERT_MODEL_PATH is set, since `_classify()` is the shared entry point):

1. Accuracy + macro-F1 on a small hand-labeled financial-phrase test set.
   Macro-F1 (not just accuracy) matters here because "neutral" phrases
   dominate financial news, so a classifier that always predicts
   "neutral" would still score high accuracy while being useless.
2. Confidence calibration gap: mean predicted confidence vs. actual
   accuracy. A well-calibrated model's average confidence should track
   its actual hit rate; a large gap means the confidence score is not
   trustworthy for downstream use (e.g. thresholding low-confidence
   predictions for human review).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, List, Tuple

from sklearn.metrics import accuracy_score, f1_score

logger = logging.getLogger("evaluation.model_quality")

# Small hand-labeled test set. Not exhaustive — this is a smoke-level
# regression check, not a substitute for the FinBERT fine-tune notebook's
# own held-out evaluation on the full Financial PhraseBank test split.
LABELED_TEST_SET: List[Tuple[str, str]] = [
    ("Company beats earnings expectations with record profit growth", "positive"),
    ("Stock rallies after strong quarterly results", "positive"),
    ("Shares surge on bullish analyst upgrade", "positive"),
    ("Revenue miss triggers sharp decline in share price", "negative"),
    ("Company under fraud probe as shares fall", "negative"),
    ("Analyst downgrade sends stock lower amid weak guidance", "negative"),
    ("The company will announce results on Thursday", "neutral"),
    ("The board held its scheduled quarterly meeting", "neutral"),
    ("Trading volume was in line with the 30-day average", "neutral"),
]


@dataclass
class ModelQualityReport:
    accuracy: float
    macro_f1: float
    mean_confidence: float
    calibration_gap: float
    n_samples: int


def evaluate_model_quality(
    classify_fn: Callable[[str], Tuple[str, float]],
    labeled_set: List[Tuple[str, str]] = LABELED_TEST_SET,
) -> ModelQualityReport:
    """
    classify_fn: any callable matching `(text) -> (label, confidence)` —
    e.g. `app.routers.sentiment._classify`, so this same function evaluates
    the lexicon fallback today and the fine-tuned FinBERT pipeline later
    with zero changes.
    """
    if not labeled_set:
        raise ValueError("labeled_set must be non-empty")

    y_true, y_pred, confidences = [], [], []
    for text, true_label in labeled_set:
        pred_label, confidence = classify_fn(text)
        y_true.append(true_label)
        y_pred.append(pred_label)
        confidences.append(confidence)

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    mean_confidence = sum(confidences) / len(confidences)
    calibration_gap = abs(mean_confidence - accuracy)

    logger.info(
        "Model quality: accuracy=%.3f macro_f1=%.3f mean_confidence=%.3f calibration_gap=%.3f (n=%d)",
        accuracy,
        macro_f1,
        mean_confidence,
        calibration_gap,
        len(labeled_set),
    )

    return ModelQualityReport(
        accuracy=round(accuracy, 4),
        macro_f1=round(macro_f1, 4),
        mean_confidence=round(mean_confidence, 4),
        calibration_gap=round(calibration_gap, 4),
        n_samples=len(labeled_set),
    )


if __name__ == "__main__":
    from app.routers.sentiment import _classify

    report = evaluate_model_quality(_classify)
    print(report)
