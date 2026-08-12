"""
Model quality tests (Assignment II, Objective 2.8a) built on top of
app/evaluation/model_quality.py.

Thresholds are deliberately loose — the lexicon fallback is a stand-in for
the fine-tuned FinBERT model, so this is a regression floor ("did we
break the baseline"), not a claim of production-grade accuracy.
"""

from __future__ import annotations

import pytest

from app.evaluation.model_quality import LABELED_TEST_SET, evaluate_model_quality
from app.routers.sentiment import _classify

pytestmark = pytest.mark.model_quality


def test_model_quality_report_has_expected_fields():
    report = evaluate_model_quality(_classify)
    assert report.n_samples == len(LABELED_TEST_SET)
    assert 0.0 <= report.accuracy <= 1.0
    assert 0.0 <= report.macro_f1 <= 1.0
    assert 0.0 <= report.mean_confidence <= 1.0


def test_lexicon_baseline_beats_random_guessing():
    """Regression floor: 3-class random guessing scores ~0.33 accuracy;
    the lexicon classifier must clear that baseline on the labeled set."""
    report = evaluate_model_quality(_classify)
    assert report.accuracy > 0.33


def test_model_quality_raises_on_empty_labeled_set():
    with pytest.raises(ValueError):
        evaluate_model_quality(_classify, labeled_set=[])
