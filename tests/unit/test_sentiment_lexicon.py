"""Unit tests — app/routers/sentiment.py's pure `_lexicon_sentiment` function.

Pure-function unit tests: no FastAPI, no network, no I/O.
"""

from __future__ import annotations

import pytest

from app.routers.sentiment import _lexicon_sentiment

pytestmark = pytest.mark.unit


def test_positive_words_yield_positive_label():
    label, confidence = _lexicon_sentiment("Company beats estimates, profit surges")
    assert label == "positive"
    assert 0.0 <= confidence <= 1.0


def test_negative_words_yield_negative_label():
    label, confidence = _lexicon_sentiment("Shares fall sharply after downgrade and lawsuit")
    assert label == "negative"
    assert 0.0 <= confidence <= 1.0


def test_no_signal_words_yield_neutral():
    label, confidence = _lexicon_sentiment("The meeting is scheduled for Thursday")
    assert label == "neutral"


def test_balanced_positive_and_negative_yields_neutral():
    label, _ = _lexicon_sentiment("The stock beats estimates but faces a lawsuit")
    assert label == "neutral"


def test_confidence_is_always_bounded():
    """Regression guard: the hand-tuned +0.1-per-extra-hit formula must
    never push confidence outside a valid probability range, however many
    lexicon hits a text contains."""
    text = "beat beats growth profit surge record upgrade rally outperform strong gain buy bullish"
    _, confidence = _lexicon_sentiment(text)
    assert 0.0 <= confidence <= 1.0


def test_case_insensitivity():
    lower_label, _ = _lexicon_sentiment("stock rallies on strong growth")
    upper_label, _ = _lexicon_sentiment("STOCK RALLIES ON STRONG GROWTH")
    assert lower_label == upper_label == "positive"


def test_empty_string_is_neutral():
    label, confidence = _lexicon_sentiment("")
    assert label == "neutral"
