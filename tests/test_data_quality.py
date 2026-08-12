"""
Data validation tests (Assignment II, Objective 6 — "data validation
tests" as one of the >=2 required test types) built on top of
app/evaluation/data_quality.py's metrics.
"""

from __future__ import annotations

import pytest

from app.evaluation.data_quality import (
    evaluate_data_quality,
    missing_value_rate,
    schema_validation_rate,
    vocabulary_overlap,
)

pytestmark = pytest.mark.data_quality

_GOOD_DOCS = [
    {
        "text": "Reliance Q1 net profit rose 12% year on year on strong refining margins.",
        "source": "news",
        "ticker": "RELIANCE.NS",
    },
    {
        "text": "Key stats for TCS.NS as of 2026-08-01: P/E 28.4, Market Cap 14.2T",
        "source": "key_stats",
        "ticker": "TCS.NS",
    },
]

_BAD_DOCS = [
    {"text": "", "source": "news", "ticker": "RELIANCE.NS"},  # empty text -> schema failure
    {"text": "ok", "source": "news", "ticker": "TCS.NS"},  # too short -> missing-value flag
    {
        "text": "Valid looking document text here",
        "source": "news",
        "ticker": "",
    },  # empty ticker -> schema failure
]


def test_schema_validation_rate_is_perfect_for_clean_docs():
    rate, failures = schema_validation_rate(_GOOD_DOCS)
    assert rate == 1.0
    assert failures == []


def test_schema_validation_rate_flags_structurally_invalid_docs():
    rate, failures = schema_validation_rate(_BAD_DOCS)
    assert rate < 1.0
    assert len(failures) >= 2


def test_missing_value_rate_is_zero_for_clean_docs():
    assert missing_value_rate(_GOOD_DOCS) == 0.0


def test_missing_value_rate_flags_short_or_empty_text():
    rate = missing_value_rate(_BAD_DOCS)
    assert rate > 0.0


def test_evaluate_data_quality_end_to_end_report():
    report = evaluate_data_quality(_GOOD_DOCS + _BAD_DOCS)
    assert report.n_documents == 5
    assert 0.0 <= report.schema_validation_rate <= 1.0
    assert 0.0 <= report.missing_value_rate <= 1.0
    assert len(report.invalid_documents) >= 1


def test_empty_document_list_does_not_crash():
    report = evaluate_data_quality([])
    assert report.n_documents == 0
    assert report.schema_validation_rate == 0.0


def test_vocabulary_overlap_is_high_for_similar_topics():
    reference = [{"text": "quarterly earnings report profit revenue growth guidance"}]
    similar = [{"text": "quarterly earnings profit growth outlook guidance strong"}]
    overlap = vocabulary_overlap(reference, similar)
    assert overlap > 0.3


def test_vocabulary_overlap_is_low_for_unrelated_topics_drift_signal():
    reference = [{"text": "quarterly earnings report profit revenue growth guidance"}]
    unrelated = [{"text": "cyclone warning coastal district evacuation weather alert"}]
    overlap = vocabulary_overlap(reference, unrelated)
    assert overlap < 0.2  # simulates a data-drift alert threshold
