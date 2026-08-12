"""
Unit tests — candlestick_cv/labeling/swing_structure.py.

This module generates the TRAINING LABELS for the CV pattern classifier
(sub-task 5), so validating it is effectively validating the training-data
pipeline: if the label generator is wrong, the fine-tuned model in
Candlestick_Pattern_ViT_Finetune.ipynb learns wrong labels no matter how
well it trains. This is the automated version of the manual check
described in the project README (synthetic zigzag with a known
uptrend->downtrend reversal).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "candlestick_cv"))

from labeling.swing_structure import (  # noqa: E402
    classify_swing_labels,
    detect_bos_choch,
    find_fractal_swings,
)

pytestmark = pytest.mark.unit


def _make_zigzag_df() -> pd.DataFrame:
    """A hand-built OHLC series with an obvious uptrend, a swing high,
    a pullback, then a break BELOW the prior swing low — i.e. a real
    trend reversal a human chartist would agree on."""
    closes = [
        100,
        102,
        104,
        106,
        108,
        110,  # uptrend leg 1
        109,
        107,
        106,  # pullback (forms a swing high at 110)
        108,
        110,
        112,
        114,
        116,  # continuation (BOS bullish expected)
        114,
        111,
        108,
        105,  # sharp reversal down
        102,
        99,
        96,
        93,  # breaks below the prior swing low -> CHoCH bearish
    ]
    df = pd.DataFrame(
        {
            "Open": closes,
            "High": [c + 1 for c in closes],
            "Low": [c - 1 for c in closes],
            "Close": closes,
        },
        index=pd.date_range("2026-01-01", periods=len(closes), freq="D"),
    )
    return df


@pytest.fixture(scope="module")
def zigzag_df() -> pd.DataFrame:
    return _make_zigzag_df()


def test_find_fractal_swings_alternates_high_and_low(zigzag_df):
    swings = find_fractal_swings(zigzag_df, k=2)
    kinds = [s.kind for s in swings]
    # Structurally, swings must strictly alternate high/low/high/low...
    for a, b in zip(kinds, kinds[1:]):
        assert a != b, "consecutive swings of the same kind indicate a labeling bug"


def test_find_fractal_swings_detects_at_least_one_high_and_low(zigzag_df):
    swings = find_fractal_swings(zigzag_df, k=2)
    kinds = {s.kind for s in swings}
    assert "high" in kinds
    assert "low" in kinds


def test_classify_swing_labels_uses_known_taxonomy(zigzag_df):
    swings = find_fractal_swings(zigzag_df, k=2)
    labeled = classify_swing_labels(swings)
    seen_labels = {s.label for s in labeled if s.label is not None}
    assert seen_labels.issubset({"HH", "HL", "LH", "LL"})


def test_detect_bos_choch_only_uses_known_event_taxonomy(zigzag_df):
    swings = find_fractal_swings(zigzag_df, k=2)
    events = detect_bos_choch(zigzag_df, swings)
    assert set(events.unique()).issubset(
        {"BOS_BULLISH", "BOS_BEARISH", "CHOCH_BULLISH", "CHOCH_BEARISH", "NONE"}
    )


def test_detect_bos_choch_flags_the_reversal(zigzag_df):
    """The hand-built series has an unambiguous break below the prior
    swing low near the end — the label generator must not classify this
    obvious reversal as NONE everywhere."""
    swings = find_fractal_swings(zigzag_df, k=2)
    events = detect_bos_choch(zigzag_df, swings)
    assert (events != "NONE").any(), "label generator found no structural events at all"


def test_empty_dataframe_does_not_crash():
    empty = pd.DataFrame({"Open": [], "High": [], "Low": [], "Close": []})
    swings = find_fractal_swings(empty, k=2)
    assert swings == []
    events = detect_bos_choch(empty, swings)
    assert len(events) == 0
