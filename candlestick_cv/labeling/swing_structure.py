"""
swing_structure.py — rule-based market-structure label generator.

Implements the taxonomy defined in the Problem Statement §9:
  - Swing High / Swing Low, classified as HH, HL, LH, LL relative to the
    preceding swing point of the same type
  - Break of Structure (BOS): a body-close beyond the prior swing point in
    the direction of the prevailing trend (continuation)
  - Change of Character (CHoCH): the first body-close beyond the prior
    swing point AGAINST the prevailing trend (possible reversal signal)

This is the exact "rule-based label generation from raw OHLC" pattern
already used in a companion project's feature_engineer.py
(compute_candlestick_patterns) — same spirit, extended to multi-candle
market structure instead of single/double/triple-candle shapes. No manual
annotation is needed: every image the CV classifier trains on is labeled
automatically by this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import pandas as pd

SwingType = Literal["HH", "HL", "LH", "LL"]
EventType = Literal["BOS_BULLISH", "BOS_BEARISH", "CHOCH_BULLISH", "CHOCH_BEARISH", "NONE"]


@dataclass
class SwingPoint:
    index: int  # row position in the dataframe
    price: float
    kind: str  # "high" or "low"
    label: Optional[SwingType] = None


def find_fractal_swings(df: pd.DataFrame, k: int = 2) -> list[SwingPoint]:
    """
    A bar is a swing high if its High is strictly greater than the High of
    the k bars on each side; symmetric definition for swing lows. Standard
    "fractal" swing-point definition (k=2 -> 5-bar fractal).
    """
    highs, lows = df["High"].values, df["Low"].values
    n = len(df)
    swings: list[SwingPoint] = []

    for i in range(k, n - k):
        window_h = highs[i - k : i + k + 1]
        window_l = lows[i - k : i + k + 1]
        if highs[i] == window_h.max() and (window_h == highs[i]).sum() == 1:
            swings.append(SwingPoint(index=i, price=highs[i], kind="high"))
        if lows[i] == window_l.min() and (window_l == lows[i]).sum() == 1:
            swings.append(SwingPoint(index=i, price=lows[i], kind="low"))

    swings.sort(key=lambda s: s.index)
    return _dedupe_consecutive_same_kind(swings)


def _dedupe_consecutive_same_kind(swings: list[SwingPoint]) -> list[SwingPoint]:
    """A single bar can occasionally register as both, and consecutive same-
    kind swings can appear from the raw fractal scan; collapse runs of the
    same kind down to the single most extreme point, so the sequence
    strictly alternates high/low/high/low as real market structure requires."""
    if not swings:
        return swings
    result: list[SwingPoint] = [swings[0]]
    for s in swings[1:]:
        if s.kind == result[-1].kind:
            if s.kind == "high" and s.price > result[-1].price:
                result[-1] = s
            elif s.kind == "low" and s.price < result[-1].price:
                result[-1] = s
            # else: keep existing, less extreme new point is discarded
        else:
            result.append(s)
    return result


def classify_swing_labels(swings: list[SwingPoint]) -> list[SwingPoint]:
    """Assigns HH/LH to swing highs and HL/LL to swing lows, each relative
    to the most recent PRIOR swing point of the same kind."""
    last_high: Optional[SwingPoint] = None
    last_low: Optional[SwingPoint] = None

    for s in swings:
        if s.kind == "high":
            if last_high is not None:
                s.label = "HH" if s.price > last_high.price else "LH"
            last_high = s
        else:
            if last_low is not None:
                s.label = "HL" if s.price > last_low.price else "LL"
            last_low = s
    return swings


def detect_bos_choch(df: pd.DataFrame, swings: list[SwingPoint]) -> pd.Series:
    """
    Walks forward bar-by-bar. Maintains the most recent CONFIRMED swing
    high/low and the prevailing trend. A body-close beyond that level:
      - same direction as prevailing trend (or trend undetermined) -> BOS
      - opposite direction to prevailing trend -> CHoCH, and trend flips

    Returns a Series aligned to df.index with one of:
    BOS_BULLISH, BOS_BEARISH, CHOCH_BULLISH, CHOCH_BEARISH, NONE
    """
    events = pd.Series("NONE", index=df.index, dtype=object)
    closes = df["Close"].values

    swings_by_index = {s.index: s for s in swings}
    trend: Optional[str] = None  # "bullish" | "bearish" | None
    last_high: Optional[SwingPoint] = None
    last_low: Optional[SwingPoint] = None

    for i in range(len(df)):
        if i in swings_by_index:
            s = swings_by_index[i]
            if s.kind == "high":
                last_high = s
            else:
                last_low = s
            continue  # the swing-forming bar itself doesn't also fire a break

        close = closes[i]

        if last_high is not None and close > last_high.price:
            if trend in (None, "bullish"):
                events.iloc[i] = "BOS_BULLISH"
            else:
                events.iloc[i] = "CHOCH_BULLISH"
            trend = "bullish"
            # this break itself becomes the new reference high going forward
            last_high = SwingPoint(index=i, price=close, kind="high")

        elif last_low is not None and close < last_low.price:
            if trend in (None, "bearish"):
                events.iloc[i] = "BOS_BEARISH"
            else:
                events.iloc[i] = "CHOCH_BEARISH"
            trend = "bearish"
            last_low = SwingPoint(index=i, price=close, kind="low")

    return events


def label_dataframe(df: pd.DataFrame, k: int = 2) -> pd.DataFrame:
    """
    Convenience entrypoint: returns a copy of df with two new columns —
    `swing_label` (HH/HL/LH/LL/None, only populated on swing-point bars)
    and `structure_event` (BOS_BULLISH/BOS_BEARISH/CHOCH_BULLISH/
    CHOCH_BEARISH/NONE, populated on every bar).
    """
    out = df.reset_index(drop=True).copy()
    swings = find_fractal_swings(out, k=k)
    swings = classify_swing_labels(swings)

    swing_label_col = pd.Series(None, index=out.index, dtype=object)
    for s in swings:
        swing_label_col.iloc[s.index] = s.label
    out["swing_label"] = swing_label_col

    out["structure_event"] = detect_bos_choch(out, swings)
    return out
