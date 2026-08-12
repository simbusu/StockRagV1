"""
Real ingestion builders — ports the document-building logic from
`RAG_Nifty50_Prototypev2_executed.ipynb` (news, key stats, financials,
analyst recommendations). Requires network access to Yahoo Finance.

Annual-report PDF extraction, 2-year quarterly financials, price-summary,
and corporate-announcement builders are intentionally not duplicated here
verbatim — port them from the notebook's §5b/§5c cells the same way when
you're ready to run a real ingestion pass; the shape they must produce is
the same `{"text": ..., "source": ...}` dict used below.

RATE LIMITING — READ BEFORE RUNNING A FULL 49-TICKER PASS:
Yahoo Finance's anti-bot layer fingerprints the TLS handshake itself, not
just request headers/frequency — plain Python HTTP clients (including
`requests` with retries and a browser User-Agent) get blocked on this
basis alone, especially from datacenter/cloud IPs (GCP, AWS, etc.). This
was confirmed directly: even with retry/backoff, calls kept failing with
"too many 429 error responses" specifically on Yahoo's `/v1/test/getcrumb`
endpoint from a GCP VM. The fix is `curl_cffi`, which impersonates a real
Chrome TLS fingerprint — this is the current standard workaround for this
exact yfinance/Yahoo issue (see get_yfinance_session() below). A plain
requests.Session with retry/backoff remains as a fallback if curl_cffi
isn't installed, but won't fix the TLS-level block on its own.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

logger = logging.getLogger("rag.ingest")

RAG_MAX_NEWS_PER_TICKER = 10
RAG_MAX_ANALYST_ROWS = 15

_BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

_shared_session = None


def get_yfinance_session():
    """
    Primary path: curl_cffi, which impersonates a real Chrome TLS
    fingerprint. This is what actually matters — Yahoo's anti-bot layer
    blocks based on the TLS handshake shape itself, so no amount of
    correct headers or retry logic on a plain `requests.Session` fixes
    it; confirmed directly (retries executed correctly, full 2/4/8/16/32s
    backoff, still ended in "too many 429 error responses" on getcrumb).

    Falls back to a plain requests.Session with retry/backoff if
    curl_cffi isn't installed — helps with genuine simple rate-limiting,
    but will NOT fix the TLS-fingerprint block on its own.
    """
    global _shared_session
    if _shared_session is not None:
        return _shared_session

    try:
        from curl_cffi import requests as cffi_requests

        _shared_session = cffi_requests.Session(impersonate="chrome")
        logger.info("Using curl_cffi session (Chrome TLS fingerprint) for Yahoo Finance requests")
        return _shared_session
    except ImportError:
        logger.warning(
            "curl_cffi not installed — falling back to a plain requests.Session, "
            "which will NOT fix 'too many 429 error responses' on getcrumb (that's a "
            "TLS-fingerprint block, not simple rate-limiting). Run: pip install curl_cffi"
        )

    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    session = requests.Session()
    session.headers.update({"User-Agent": _BROWSER_USER_AGENT})
    retry = Retry(
        total=5,
        backoff_factor=2.0,  # 2s, 4s, 8s, 16s, 32s between retries
        status_forcelist=[429, 500, 502, 503, 504],
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    _shared_session = session
    return session


def build_news_docs(ticker: str, t, as_of: str) -> list[dict]:
    docs = []
    try:
        news = t.news or []
    except Exception as e:
        logger.warning("[%s] news unavailable: %s", ticker, e)
        return docs

    for item in news[:RAG_MAX_NEWS_PER_TICKER]:
        content = item.get("content", item)
        title = content.get("title") or item.get("title", "")
        summary = content.get("summary") or content.get("description") or ""
        provider = content.get("provider")
        publisher = provider.get("displayName", "") if isinstance(provider, dict) else ""
        if not title:
            continue
        docs.append(
            {
                "text": (
                    f'News (as of {as_of}) for {ticker}: "{title}". '
                    f"Publisher: {publisher}. Summary: {summary}"
                ),
                "source": f"news:{title}",
            }
        )
    return docs


def build_key_stats_docs(ticker: str, t, as_of: str) -> list[dict]:
    try:
        info = t.info or {}
    except Exception as e:
        logger.warning("[%s] key stats unavailable: %s", ticker, e)
        return []

    trailing_pe = info.get("trailingPE")
    forward_pe = info.get("forwardPE")
    market_cap = info.get("marketCap")
    dividend_yield = info.get("dividendYield")

    # If EVERY field is None, .info almost certainly came back empty/blocked
    # (e.g. a 429 that yfinance swallowed into an empty dict rather than
    # raising) — don't manufacture a document out of pure Nones.
    if all(v is None for v in (trailing_pe, forward_pe, market_cap, dividend_yield)):
        logger.warning("[%s] key stats came back empty (likely rate-limited) — skipping", ticker)
        return []

    text = (
        f"Key stats for {ticker} as of {as_of}: trailing P/E {trailing_pe}, "
        f"forward P/E {forward_pe}, market cap {market_cap}, dividend yield {dividend_yield}."
    )
    return [{"text": text, "source": "key_stats"}]


def build_analyst_recs_docs(ticker: str, t, as_of: str) -> list[dict]:
    try:
        recs = t.recommendations
    except Exception as e:
        logger.warning("[%s] analyst recs unavailable: %s", ticker, e)
        return []

    if recs is None or recs.empty:
        return []

    rows = recs.tail(RAG_MAX_ANALYST_ROWS)
    text = f"Analyst recommendations for {ticker} as of {as_of}:\n" + rows.to_string()
    return [{"text": text, "source": "analyst_recommendations"}]


def build_ticker_documents(ticker: str, as_of: str) -> list[dict]:
    """Requires network access — see module docstring."""
    import yfinance as yf  # local import: optional dep, only needed for real ingestion

    session = get_yfinance_session()
    t = yf.Ticker(ticker, session=session)
    docs = []
    docs += build_news_docs(ticker, t, as_of)
    docs += build_key_stats_docs(ticker, t, as_of)
    docs += build_analyst_recs_docs(ticker, t, as_of)
    return docs


def ingest_ticker_live(ticker: str) -> int:
    """Convenience: fetch + store in one call. Run only where yfinance can reach the network."""
    from app.rag.store import ingest_ticker

    as_of = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    docs = build_ticker_documents(ticker, as_of)
    return ingest_ticker(ticker, docs, as_of=as_of)
