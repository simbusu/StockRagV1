"""
Seed a few synthetic demo documents into the RAG store, purely so /chat can
be exercised end-to-end without network access to yfinance / NSE / BSE
(this sandbox can't reach them). This is NOT real ingestion — every value
below is fabricated and clearly labeled as such in the text itself.

Real ingestion (in Colab / your machine with internet) ports the builder
functions from RAG_Nifty50_Prototypev2_executed.ipynb — see
`ingest_ticker()` in app/rag/store.py, which those builders will call into.

Run:
    python -m app.rag.seed_demo_data
"""

from __future__ import annotations

from app.rag.store import ingest_ticker

DEMO_DOCS = {
    "RELIANCE.NS": [
        {
            "text": (
                "[SYNTHETIC DEMO DATA] News (as of 2026-07-01) for RELIANCE.NS: "
                "'Reliance Retail Q1 same-store sales grow 12% YoY'. Publisher: Demo Wire. "
                "Summary: Reliance's retail arm posted double-digit same-store sales growth, "
                "driven by grocery and fashion segments."
            ),
            "source": "demo:news",
        },
        {
            "text": (
                "[SYNTHETIC DEMO DATA] Key stats for RELIANCE.NS as of 2026-07-01: "
                "trailing P/E 22.1, forward P/E 18.4, market cap ₹19.8 lakh crore."
            ),
            "source": "demo:key_stats",
        },
        {
            "text": (
                "[SYNTHETIC DEMO DATA] Quarterly financials for RELIANCE.NS, Q1 FY27: "
                "revenue ₹2,64,905 crore, up 9.8% QoQ, driven by Jio and retail segments."
            ),
            "source": "demo:quarterly_financials",
        },
    ],
    "TCS.NS": [
        {
            "text": (
                "[SYNTHETIC DEMO DATA] News (as of 2026-07-01) for TCS.NS: "
                "'TCS wins large multi-year cloud transformation deal'. Publisher: Demo Wire. "
                "Summary: TCS announced a multi-year deal with a European bank to modernise "
                "its core banking infrastructure on the cloud."
            ),
            "source": "demo:news",
        },
        {
            "text": (
                "[SYNTHETIC DEMO DATA] Key stats for TCS.NS as of 2026-07-01: "
                "trailing P/E 27.3, forward P/E 24.9, dividend yield 1.8%."
            ),
            "source": "demo:key_stats",
        },
    ],
}


def seed_all() -> None:
    for ticker, docs in DEMO_DOCS.items():
        n = ingest_ticker(ticker, docs)
        print(f"[{ticker}] seeded {n} synthetic demo chunks")


if __name__ == "__main__":
    seed_all()
