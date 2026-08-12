"""
generate_training_dataset.py — end-to-end: fetch OHLC -> label with
swing_structure.py -> render chart crops with chart_renderer.py ->
write a labels.csv the fine-tuning notebook loads directly.

Real ingestion (needs yfinance/network — run in Colab or locally,
same as the RAG notebook's ingestion cells):
    python generate_training_dataset.py --tickers RELIANCE.NS TCS.NS ... --real

This sandbox (no network) — synthetic demo dataset instead, so the
rendering + labeling + dataset-writing code path is fully exercised and
tested even without live data:
    python generate_training_dataset.py --synthetic
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "labeling"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "rendering"))
from chart_renderer import WINDOW_SIZE, save_window_png  # noqa: E402
from swing_structure import label_dataframe  # noqa: E402

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
IMAGES_DIR = os.path.join(OUTPUT_DIR, "images")


def fetch_real_ohlc(ticker: str, period: str = "2y") -> pd.DataFrame:
    """Requires network access to Yahoo Finance."""
    import yfinance as yf  # local import: optional dep, only needed for real runs

    df = yf.Ticker(ticker).history(period=period)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    return df


def synthetic_ohlc(ticker: str, n: int = 300, seed: int = 0) -> pd.DataFrame:
    """No-network stand-in with the same shape as fetch_real_ohlc's output,
    for exercising the rest of the pipeline in this sandbox."""
    rng = np.random.default_rng(seed)
    n_legs = 20
    leg_len = max(4, n // n_legs)
    directions = rng.choice([1, -1], size=n_legs)
    deltas = []
    for d in directions:
        deltas += list(d * rng.uniform(0.6, 1.8, leg_len))
    close = 100 + np.cumsum(deltas)
    open_ = close.copy()
    open_[1:] = close[:-1]
    jitter_h = rng.uniform(0.05, 0.4, len(close))
    jitter_l = rng.uniform(0.05, 0.4, len(close))
    high = np.maximum(open_, close) + jitter_h
    low = np.minimum(open_, close) - jitter_l
    dates = pd.date_range("2024-01-01", periods=len(close), freq="B")
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close}, index=dates)


def build_dataset_for_ticker(
    ticker: str, df: pd.DataFrame, writer: "csv._writer", max_none_per_ticker: int = 20
) -> int:
    """Renders one image per event bar (BOS/CHoCH) plus a capped random
    sample of NONE bars, so the dataset isn't overwhelmingly NONE-labeled
    (structure events are rare relative to total bars by construction)."""
    dated = df.copy()
    labeled = label_dataframe(dated.reset_index(drop=True))
    labeled.index = dated.index  # keep DatetimeIndex for mplfinance

    n_written = 0
    event_rows = labeled[labeled["structure_event"] != "NONE"]
    none_rows = labeled[labeled["structure_event"] == "NONE"].sample(
        n=min(max_none_per_ticker, len(labeled)), random_state=0
    )

    for idx, row in pd.concat([event_rows, none_rows]).sort_index().iterrows():
        pos = labeled.index.get_loc(idx)
        if pos < WINDOW_SIZE - 1:
            continue  # not enough left-context yet for a full window
        label = row["structure_event"]
        fname = f"{ticker.replace('.', '_')}_{pos}_{label}.png"
        out_path = os.path.join(IMAGES_DIR, fname)
        save_window_png(dated, pos, out_path)
        writer.writerow([fname, ticker, pos, label])
        n_written += 1

    return n_written


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", nargs="*", default=["RELIANCE.NS", "TCS.NS", "SBIN.NS"])
    parser.add_argument("--real", action="store_true", help="fetch real data via yfinance (needs network)")
    parser.add_argument("--synthetic", action="store_true", help="use synthetic OHLC (no network needed)")
    args = parser.parse_args()

    if not args.real and not args.synthetic:
        args.synthetic = True  # sensible default in a no-network environment

    os.makedirs(IMAGES_DIR, exist_ok=True)
    labels_path = os.path.join(OUTPUT_DIR, "labels.csv")

    total = 0
    with open(labels_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "ticker", "bar_index", "label"])
        for i, ticker in enumerate(args.tickers):
            if args.real:
                df = fetch_real_ohlc(ticker)
            else:
                df = synthetic_ohlc(ticker, seed=i)
            n = build_dataset_for_ticker(ticker, df, writer)
            print(f"[{ticker}] wrote {n} labeled chart images")
            total += n

    print(f"\nDone. {total} images written to {IMAGES_DIR}")
    print(f"Labels file: {labels_path}")


if __name__ == "__main__":
    main()
