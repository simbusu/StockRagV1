"""
ingest_all.py — real ingestion across the full Nifty 50 (49-ticker) list,
reusing the exact STOCKS list from a companion project's config.py so both
projects stay consistent about what "the Nifty 50" means.

⚠️ RATE LIMITING: Yahoo Finance aggressively rate-limits rapid sequential
requests (HTTP 429), especially from cloud/datacenter IPs. A first run
across all 49 tickers with a 1-second delay returned 0 real chunks for
EVERY ticker — every call hit a 429. Fixed two ways: app/rag/ingest.py
now uses a shared session with automatic retry/backoff on 429, AND the
default delay here is 4 seconds (not 1) — for 49 tickers that's ~3-4
minutes total, which is the actual cost of not getting rate-limited into
uselessness. If you still see many "0 real chunks" results, increase
--delay further (e.g. 8-10s) or run a smaller --limit batch at a time.

Unlike seed_demo_data.py (a handful of hand-written synthetic documents,
used only because the original dev sandbox had no internet access), this
pulls REAL news/key-stats/analyst-recommendation data via yfinance for
every ticker — this is the real deal, meant to run wherever there's
actual internet access (this VM, Colab, your laptop).

Design for repeated use, not just a one-time load: store.ingest_ticker()
REPLACES (not appends) each ticker's ChromaDB collection on every run, so
simply re-running this script on a schedule is how the RAG "improves on
new data" — each run overwrites stale news/stats with the latest pull,
rather than accumulating duplicates forever. See the cron setup in
RUNBOOK.md for automating this.

Run:
    python -m app.rag.ingest_all                    # all 49 tickers
    python -m app.rag.ingest_all --tickers RELIANCE.NS TCS.NS   # subset
    python -m app.rag.ingest_all --limit 10          # first N only (quick test)
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timezone

from app.rag.ingest import ingest_ticker_live

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("rag.ingest_all")

# Exact list from a companion project's config.py STOCKS — kept as a literal copy
# here (rather than importing across projects) so this service has no
# hard dependency on a companion project's codebase being present at the same
# path. Keep these two lists in sync manually if a companion project's list changes.
NIFTY_50_TICKERS = [
    "RELIANCE.NS",
    "HDFCBANK.NS",
    "BHARTIARTL.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "TCS.NS",
    "BAJFINANCE.NS",
    "LT.NS",
    "HINDUNILVR.NS",
    "SUNPHARMA.NS",
    "MARUTI.NS",
    "ADANIPORTS.NS",
    "INFY.NS",
    "ADANIENT.NS",
    "AXISBANK.NS",
    "TITAN.NS",
    "KOTAKBANK.NS",
    "M&M.NS",
    "ITC.NS",
    "NTPC.NS",
    "ULTRACEMCO.NS",
    "HCLTECH.NS",
    "BEL.NS",
    "BAJAJFINSV.NS",
    "JSWSTEEL.NS",
    "ONGC.NS",
    "BAJAJ-AUTO.NS",
    "ETERNAL.NS",
    "COALINDIA.NS",
    "POWERGRID.NS",
    "ASIANPAINT.NS",
    "SHRIRAMFIN.NS",
    "TATASTEEL.NS",
    "GRASIM.NS",
    "HINDALCO.NS",
    "INDIGO.NS",
    "EICHERMOT.NS",
    "SBILIFE.NS",
    "TRENT.NS",
    "WIPRO.NS",
    "JIOFIN.NS",
    "TECHM.NS",
    "APOLLOHOSP.NS",
    "TATAMOTORS.NS",
    "HDFCLIFE.NS",
    "CIPLA.NS",
    "DRREDDY.NS",
    "MAXHEALTH.NS",
    "TATACONSUM.NS",
]


def ingest_all(tickers: list[str], delay_s: float = 4.0) -> dict:
    """
    Sequential ingestion with a delay between tickers — see the module
    docstring's rate-limiting note for why 4s is the default (1s got
    every single ticker rate-limited to zero real data on a first run).

    One ticker failing (delisted, renamed, transient network error, or
    persistent rate-limiting even after retries) does NOT stop the run —
    logged and skipped, matching a companion project's own config.py note about
    ETERNAL.NS / TATAMOTORS.NS being uncertain after 2025 corporate
    actions.

    IMPORTANT: a ticker that returns 0 chunks is NOT counted as
    succeeded, even though no exception was raised — an earlier version
    of this function did count it as success, which silently masked a
    total rate-limiting failure across all 49 tickers (every call
    returned 0 chunks with no exception, and the summary read "49
    succeeded"). Zero chunks now goes into `no_data`, a third bucket
    distinct from both `succeeded` and `failed`.
    """
    started_at = datetime.now(timezone.utc)
    results = {"succeeded": [], "no_data": [], "failed": [], "started_at": started_at.isoformat()}

    for i, ticker in enumerate(tickers, 1):
        try:
            n_chunks = ingest_ticker_live(ticker)
            if n_chunks > 0:
                results["succeeded"].append({"ticker": ticker, "chunks": n_chunks})
                logger.info("[%d/%d] %s: ingested %d chunks", i, len(tickers), ticker, n_chunks)
            else:
                results["no_data"].append({"ticker": ticker})
                logger.warning(
                    "[%d/%d] %s: 0 chunks returned (likely rate-limited — no exception was "
                    "raised, but no real data came back either) — NOT counted as success",
                    i,
                    len(tickers),
                    ticker,
                )
        except Exception as exc:
            results["failed"].append({"ticker": ticker, "error": str(exc)})
            logger.warning("[%d/%d] %s: FAILED (%s) — skipping", i, len(tickers), ticker, exc)
        time.sleep(delay_s)

    results["finished_at"] = datetime.now(timezone.utc).isoformat()
    results["succeeded_count"] = len(results["succeeded"])
    results["no_data_count"] = len(results["no_data"])
    results["failed_count"] = len(results["failed"])
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tickers", nargs="*", default=None, help="specific tickers instead of the full Nifty 50 list"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="only ingest the first N tickers (quick test)"
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=4.0,
        help="seconds to sleep between tickers (increase if you see many 0-chunk results)",
    )
    args = parser.parse_args()

    tickers = args.tickers or NIFTY_50_TICKERS
    if args.limit:
        tickers = tickers[: args.limit]

    logger.info("Starting ingestion for %d tickers (delay=%.1fs between each)", len(tickers), args.delay)
    results = ingest_all(tickers, delay_s=args.delay)

    print(f"\n{'='*60}")
    print(
        f"Ingestion complete: {results['succeeded_count']} succeeded with real data, "
        f"{results['no_data_count']} returned 0 chunks (likely rate-limited), "
        f"{results['failed_count']} raised an error"
    )
    if results["no_data"]:
        print("\nTickers with 0 chunks (probably rate-limited — re-run these, or increase --delay):")
        for r in results["no_data"]:
            print(f"  {r['ticker']}")
    if results["failed"]:
        print("\nFailed tickers (investigate before relying on these in demos):")
        for f in results["failed"]:
            print(f"  {f['ticker']}: {f['error']}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
