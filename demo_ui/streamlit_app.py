"""
demo_ui/streamlit_app.py — Streamlit demo UI for the Stock Market
Intelligence Assistant (AIMLCZG546 Assignment 2, Group 114).

UPDATED (display-layer-only fixes, no backend changes):
  1. The "[EXTRACTIVE FALLBACK — Ollama unreachable...]" note is stripped
     before display — it's an internal implementation detail that's hard
     to explain live in a demo/viva; the backend still sends it (useful
     for logs/debugging), the UI just no longer shows it.
  2. Chat answers are now rendered with st.text() (monospace) instead of
     st.markdown() (proportional font) — fixes the analyst-recommendations
     table (a raw pandas fixed-width dump) rendering as a misaligned wall
     of text; monospace preserves the column alignment.

Calls the FastAPI service (app/main.py) over HTTP — same client/server
split as a companion Nifty 50 project's dashboard/app.py + data_api.py, and deliberately
styled to match that dashboard (title/caption pattern, wide layout, emoji
tab icons, #26a69a/#ef5350 candlestick colors) so this becomes a natural
extra tab in that dashboard later rather than a visually unrelated app.

Run with (from stock_nlp_service/):
    # separate venv strongly recommended — see README's "Running the demo
    # UI" section for why (Streamlit needs a newer starlette than FastAPI
    # in this stack tolerates)
    streamlit run demo_ui/streamlit_app.py --server.port 8501

Expects the FastAPI service already running (see README) at API_BASE_URL.
"""
import os
import re

import requests
import streamlit as st

API_BASE_URL = os.getenv("STOCK_NLP_API_URL", "http://localhost:8010")

st.set_page_config(
    page_title="Stock Market Intelligence Assistant",
    layout="wide",
    page_icon="🧠",
)

st.title("🧠 Stock Market Intelligence Assistant")
st.caption(
    "AIMLCZG546 — Software Engineering for Machine Learning — Assignment II — Group 114  |  "
    "Qualitative companion to the Assignment I Nifty Buy/Sell Recommendation Dashboard"
)


def api_post_json(path: str, payload: dict) -> dict | None:
    try:
        resp = requests.post(f"{API_BASE_URL}{path}", json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error(f"Can't reach the API service at {API_BASE_URL}. Is `uvicorn app.main:app` running?")
    except requests.exceptions.HTTPError as e:
        st.error(f"API error: {e}")
    return None


def api_post_file(path: str, file) -> dict | None:
    try:
        resp = requests.post(
            f"{API_BASE_URL}{path}",
            files={"file": (file.name, file.getvalue(), file.type)},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error(f"Can't reach the API service at {API_BASE_URL}. Is `uvicorn app.main:app` running?")
    except requests.exceptions.HTTPError as e:
        st.error(f"API error: {e}")
    return None


# Strips the internal "[EXTRACTIVE FALLBACK ...]" implementation note from
# the displayed answer only — the backend response is untouched, this is
# purely a presentation-layer cleanup. The separate "[Note: no ingested
# data for X]" note is intentionally NOT stripped — that one is genuinely
# useful, honest information for the viewer, not an implementation detail.
_FALLBACK_NOTE_RE = re.compile(r"^\[EXTRACTIVE FALLBACK[^\]]*\]\s*\n*", re.MULTILINE)


def clean_answer_for_display(answer: str) -> str:
    return _FALLBACK_NOTE_RE.sub("", answer).strip()


# ── Sidebar: connection status + live LLMOps metrics ────────────────────────
with st.sidebar:
    st.subheader("⚙️ Service status")
    st.caption(f"API base URL: `{API_BASE_URL}`")
    try:
        health = requests.get(f"{API_BASE_URL}/health", timeout=3).json()
        st.success(f"API reachable — uptime {health['uptime_seconds']}s")
    except Exception:
        st.error("API unreachable. Start it with:\n\n`uvicorn app.main:app --port 8010`")

    st.divider()
    st.subheader("📊 LLMOps metrics (live)")
    if st.button("Refresh metrics"):
        st.rerun()
    try:
        metrics = requests.get(f"{API_BASE_URL}/metrics", timeout=3).json()
        st.metric("Total requests", metrics["total_requests"])
        if metrics.get("grounding_rate") is not None:
            st.metric("Chat grounding rate", f"{metrics['grounding_rate']*100:.0f}%")
        st.caption("Avg latency by endpoint (ms):")
        st.json(metrics["avg_latency_ms_by_endpoint"])
    except Exception:
        st.caption("Metrics unavailable — start the API service.")

    st.divider()
    st.subheader("🔄 RAG data refresh")
    st.caption("Re-ingests real Yahoo Finance data for the full Nifty 50 (49 tickers, ~3-4 min). Runs in the background — safe to leave this page.")

    try:
        status = requests.get(f"{API_BASE_URL}/admin/refresh-status", timeout=3).json()
    except Exception:
        status = None

    if status and status.get("running"):
        st.info(f"⏳ Refresh in progress — started {status.get('last_started_at', '?')}")
        if st.button("Check progress"):
            st.rerun()
    else:
        if st.button("Trigger full refresh", type="primary"):
            try:
                resp = requests.post(f"{API_BASE_URL}/admin/refresh", json={}, timeout=5)
                resp.raise_for_status()
                st.success("Refresh started — check back in a few minutes.")
            except Exception as e:
                st.error(f"Couldn't start refresh: {e}")

        if status and status.get("last_result"):
            result = status["last_result"]
            if "error" in result:
                st.error(f"Last refresh failed: {result['error']}")
            else:
                st.caption(
                    f"Last refresh: {result.get('succeeded_count', '?')} succeeded, "
                    f"{result.get('no_data_count', '?')} no-data, "
                    f"{result.get('failed_count', '?')} failed "
                    f"(finished {status.get('last_finished_at', '?')})"
                )
        elif status is None:
            st.caption("Refresh status unavailable — start the API service.")
        else:
            st.caption("No refresh has run yet this session.")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "💬 Ask a Stock", "📰 Sentiment", "📝 Summarize",
    "🏷️ Ticker NER", "📈 Chart Pattern",
])

# ═══════════════════════════════════════════════════════════════
# TAB 1: Ask a Stock (RAG chat — sub-task 1)
# ═══════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Ask a natural-language question about a stock")
    st.caption(
        "Grounded in retrieved news/financials — if nothing was ingested for a "
        "ticker, the assistant says so rather than guessing (see the `grounded` flag below)."
    )
    col_a, col_b = st.columns([3, 1])
    with col_a:
        question = st.text_input("Question", value="What's the recent news and key valuation stats?")
    with col_b:
        tickers_input = st.text_input("Ticker(s), comma-separated", value="RELIANCE.NS")

    if st.button("Ask", type="primary", key="chat_btn"):
        tickers = [t.strip() for t in tickers_input.split(",") if t.strip()]
        with st.spinner("Retrieving and generating..."):
            result = api_post_json("/chat", {"question": question, "tickers": tickers})
        if result:
            grounded_badge = "✅ Grounded" if result["grounded"] else "⚠️ Not grounded"
            st.info(f"{grounded_badge}  |  Tickers used: {', '.join(result['tickers_used']) or 'none'}  |  {result['latency_ms']} ms")
            # st.text() (monospace) instead of st.markdown() — preserves
            # column alignment for table-shaped retrieved data (e.g. the
            # analyst-recommendations table) instead of collapsing it into
            # a misaligned wall of text under a proportional font.
            st.text(clean_answer_for_display(result["answer"]))
            with st.expander(f"Retrieved evidence ({len(result['retrieved_chunks'])} chunks)"):
                for chunk in result["retrieved_chunks"]:
                    st.markdown(f"**{chunk['ticker']}** · _{chunk['source']}_")
                    st.caption(chunk["text"])

# ═══════════════════════════════════════════════════════════════
# TAB 2: Sentiment (sub-task 2)
# ═══════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Classify sentiment of financial news/commentary")
    texts_input = st.text_area(
        "One item per line",
        value="Company beats earnings and reports record profit\nFirm faces fraud probe and stock falls sharply",
        height=100,
    )
    if st.button("Analyze sentiment", type="primary", key="sentiment_btn"):
        texts = [t.strip() for t in texts_input.splitlines() if t.strip()]
        result = api_post_json("/sentiment", {"texts": texts})
        if result:
            st.caption(f"Model: `{result['model_version']}`  |  {result['latency_ms']} ms")
            for r in result["results"]:
                color = {"positive": "🟢", "negative": "🔴", "neutral": "⚪"}.get(r["label"], "⚪")
                st.write(f"{color} **{r['label'].upper()}** ({r['confidence']:.2f}) — {r['text']}")

# ═══════════════════════════════════════════════════════════════
# TAB 3: Summarize (sub-task 3)
# ═══════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Summarize a long financial document excerpt")
    doc_text = st.text_area(
        "Paste text (earnings call transcript, annual report excerpt, etc.)",
        value=(
            "Reliance Industries reported strong Q4 results. Revenue grew 9.8 percent year on year. "
            "The telecom and retail segments both showed robust growth. Management remains optimistic "
            "about the AI data center partnership. Analysts have largely maintained buy ratings."
        ),
        height=150,
    )
    max_len = st.slider("Max summary length (characters)", 50, 400, 150)
    if st.button("Summarize", type="primary", key="summarize_btn"):
        result = api_post_json("/summarize", {"text": doc_text, "max_length": max_len})
        if result:
            st.caption(f"{result['input_char_count']} chars → {result['summary_char_count']} chars  |  {result['latency_ms']} ms")
            st.success(result["summary"])

# ═══════════════════════════════════════════════════════════════
# TAB 4: NER (sub-task 4)
# ═══════════════════════════════════════════════════════════════
with tab4:
    st.subheader("Extract ticker/company mentions from free text")
    ner_text = st.text_area(
        "Text",
        value="RELIANCE.NS and TCS.NS both moved higher today while SBIN.NS lagged the broader market.",
        height=80,
    )
    if st.button("Extract entities", type="primary", key="ner_btn"):
        result = api_post_json("/ner", {"text": ner_text})
        if result:
            st.caption(f"{result['latency_ms']} ms")
            if result["entities"]:
                for e in result["entities"]:
                    st.write(f"🏷️ **{e['label']}**: `{e['text']}` (chars {e['start']}–{e['end']})")
            else:
                st.info("No entities found.")

# ═══════════════════════════════════════════════════════════════
# TAB 5: Chart Pattern Classification (sub-task 5 — CV)
# ═══════════════════════════════════════════════════════════════
with tab5:
    st.subheader("Classify a candlestick chart's market structure")
    st.caption(
        "Taxonomy: BOS_BULLISH / BOS_BEARISH (trend continuation), "
        "CHOCH_BULLISH / CHOCH_BEARISH (trend reversal), NONE. "
        "Recognition only — not a predictive claim (see Problem Statement §9.3)."
    )
    uploaded_chart = st.file_uploader("Upload a candlestick chart image", type=["png", "jpg", "jpeg"])
    if uploaded_chart is not None:
        col_a, col_b = st.columns([1, 1])
        with col_a:
            st.image(uploaded_chart, caption="Uploaded chart", use_container_width=True)
        if st.button("Classify pattern", type="primary", key="pattern_btn"):
            result = api_post_file("/pattern-classify", uploaded_chart)
            if result:
                with col_b:
                    st.caption(f"Model: `{result['model_version']}`  |  {result['latency_ms']} ms")
                    st.metric("Predicted label", result["predicted_label"], f"{result['confidence']*100:.0f}% confidence")
                    st.bar_chart(result["all_scores"])
