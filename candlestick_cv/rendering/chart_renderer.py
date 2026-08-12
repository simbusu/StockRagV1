"""
chart_renderer.py — renders a fixed-size candlestick chart image for a
window of bars ending at a given index. This is what the CV classifier
actually sees: a chart crop, labeled with whatever structure_event (or
NONE) occurred on its last bar.

Deliberately matplotlib/mplfinance only (no network, no external assets),
so this runs identically here, in Colab, or in the FastAPI service.
"""

from __future__ import annotations

import io
import os

import matplotlib

matplotlib.use("Agg")  # headless — no display backend needed
import matplotlib.pyplot as plt
import mplfinance as mpf
import pandas as pd

WINDOW_SIZE = 30  # bars of context shown per chart crop
IMAGE_SIZE_PX = (224, 224)  # matches standard ViT/ResNet input size


def render_window(df: pd.DataFrame, end_index: int, window: int = WINDOW_SIZE) -> "plt.Figure":
    """
    df must have columns Open/High/Low/Close (Volume optional) and a
    DatetimeIndex (mplfinance requirement). Renders bars
    [end_index - window + 1, end_index] inclusive.
    """
    start = max(0, end_index - window + 1)
    chunk = df.iloc[start : end_index + 1]

    fig, ax = plt.subplots(figsize=(IMAGE_SIZE_PX[0] / 100, IMAGE_SIZE_PX[1] / 100), dpi=100)
    mpf.plot(
        chunk,
        type="candle",
        ax=ax,
        style="yahoo",
        axisoff=True,
        tight_layout=True,
    )
    return fig


def save_window_png(df: pd.DataFrame, end_index: int, out_path: str, window: int = WINDOW_SIZE) -> None:
    fig = render_window(df, end_index, window=window)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=100, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def window_to_png_bytes(df: pd.DataFrame, end_index: int, window: int = WINDOW_SIZE) -> bytes:
    fig = render_window(df, end_index, window=window)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    return buf.read()
