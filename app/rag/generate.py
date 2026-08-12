"""
Generation layer for the RAG pipeline.

THREE-TIER generation, tried in order:
  1. Ollama (llama3.2:3b) — real chat-tuned LLM, if a local server is running.
  2. Local distilbart-cnn-12-6 — REUSES the exact same summarization model
     already loaded by app/routers/summarize.py (no new download, no extra
     RAM). Not chat/instruction-tuned, so it's framed as a summarization
     task over "Question + retrieved context" rather than a direct Q&A
     prompt, which is the honest way to get useful output from a model
     trained for document summarization rather than instruction-following.
  3. Extractive fallback — quotes retrieved evidence directly. Cannot
     hallucinate by construction (never generates new text), used only if
     both models above are unavailable/fail.

Retrieval itself (ChromaDB, top_k, tickers_used, retrieved_chunks) is
IDENTICAL across all three tiers — this file only changes how the final
answer text gets produced from whatever was already retrieved.

Also implements the grounding-rate fix motivated by the drift we saw in
the notebook's Test 2 (cross-ticker comparison inventing P/E figures for
banks that were never retrieved): the prompt/context explicitly enumerates
the ONLY tickers with retrieved context, and `grounding_check()` flags any
ticker symbol appearing in the answer that wasn't in that allowed set.
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional

import requests

logger = logging.getLogger("rag.generate")

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2:3b"
OLLAMA_TIMEOUT_S = 3  # fail fast — this is a liveness probe, not a real generation call


class OllamaUnavailable(Exception):
    pass


def build_prompt(question: str, ticker_results: List[Optional[dict]]) -> tuple[str, List[str]]:
    """Returns (prompt, tickers_with_data). Used for the Ollama tier."""
    context_blocks = []
    tickers_with_data = []

    for r in ticker_results:
        if r is None:
            continue
        tickers_with_data.append(r["ticker"])
        joined = "\n---\n".join(r["chunks"]) if r["chunks"] else "(no retrieved chunks)"
        context_blocks.append(f"### Context for {r['ticker']} (as of {r['ingested_at']})\n{joined}")

    context_text = "\n\n".join(context_blocks) if context_blocks else "(no context retrieved for any ticker)"
    allowed = ", ".join(tickers_with_data) if tickers_with_data else "none"

    prompt = f"""You are a financial research assistant. Answer ONLY using the context below.

STRICT RULES:
- The ONLY tickers you have data for are: {allowed}
- If the question asks about a company/ticker NOT in that list, say plainly that you don't have
  data for it — do NOT estimate, recall from general knowledge, or infer a plausible-sounding figure.
- Every number you state must come from the context below. Do not invent P/E ratios, prices, or
  growth figures for anything not explicitly present in the context.

{context_text}

Question: {question}

Answer:"""
    return prompt, tickers_with_data


def call_ollama(prompt: str) -> str:
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=OLLAMA_TIMEOUT_S,
        )
        resp.raise_for_status()
        return resp.json()["response"]
    except Exception as exc:
        raise OllamaUnavailable(str(exc)) from exc


def get_tickers_with_data(ticker_results: List[Optional[dict]]) -> List[str]:
    return [r["ticker"] for r in ticker_results if r is not None]


_NEWS_BOILERPLATE_RE = re.compile(
    r'^News \(as of [^)]+\) for [\w.]+: "([^"]*)"\. Publisher: [^.]*\.\s*Summary:\s*(.*)$',
    re.DOTALL,
)
_KEY_STATS_BOILERPLATE_RE = re.compile(r"^Key stats for [\w.]+ as of [^:]+:\s*(.*)$", re.DOTALL)
_ANALYST_BOILERPLATE_RE = re.compile(
    r"^Analyst recommendations for [\w.]+ as of [^:]+:\s*\n?(.*)$", re.DOTALL
)


def _strip_ingestion_boilerplate(text: str) -> str:
    """
    Chunks are stored with a formatting wrapper added at ingestion time
    (e.g. 'News (as of 2026-08-05) for RELIANCE.NS: "Title". Publisher:
    Reuters. Summary: ...') — useful for a human skimming the retrieved-
    evidence list, but found live that the summarizer sometimes just
    copies this wrapper almost verbatim into the answer instead of
    paraphrasing the actual content, since short wrapped sentences give
    it little else to work with. Stripped here, for the summarizer's
    input ONLY — the raw stored text (with the wrapper) is untouched
    everywhere else, including the retrieved_chunks evidence shown in
    the UI, so no transparency is lost, only redundant phrasing in the
    generated answer.
    """
    m = _NEWS_BOILERPLATE_RE.match(text)
    if m:
        title, summary = m.group(1).strip(), m.group(2).strip()
        return f"{title}. {summary}" if summary else title

    m = _KEY_STATS_BOILERPLATE_RE.match(text)
    if m:
        return m.group(1).strip()

    m = _ANALYST_BOILERPLATE_RE.match(text)
    if m:
        return m.group(1).strip()

    return text  # unrecognized format — leave as-is rather than risk mangling it


def _build_summarizer_input(
    question: str, ticker_results: List[Optional[dict]], max_chunks_per_ticker: int = 3
) -> str:
    """
    distilbart-cnn-12-6 is trained for document summarization, not
    instruction-following — so rather than a chat-style prompt, we frame
    this as "summarize this question-framed context block", which is the
    honest way to get useful output from this specific model's actual
    training objective. Quality is decent but not as sharp as a real
    chat-tuned LLM would give; that tradeoff is documented, not hidden.

    Only the top `max_chunks_per_ticker` retrieved chunks are used (not
    all of them) — found live that joining all 10 retrieved chunks made
    inference slow (~27s) and diluted the output (e.g. the analyst-
    recommendations numbers got squeezed out and cut off mid-sentence).
    ChromaDB already returns chunks ranked by relevance, so the top few
    are the most relevant ones anyway.
    """
    context_blocks = []
    for r in ticker_results:
        if r is None:
            continue
        top_chunks = r["chunks"][:max_chunks_per_ticker] if r["chunks"] else []
        cleaned = [_strip_ingestion_boilerplate(c) for c in top_chunks]
        joined = " ".join(cleaned)
        if joined:
            context_blocks.append(f"{r['ticker']}: {joined}")
    context_text = " ".join(context_blocks)
    return f"Question: {question} Relevant information: {context_text}"


def _clean_summary_text(summary: str) -> str:
    """Same fix as app/routers/summarize.py's _clean_and_trim — BART's
    tokenizer decoding leaves a space before punctuation ('Friday .')."""
    return re.sub(r"\s+([.,;:!?])", r"\1", summary).strip()


def generate_with_local_summarizer(question: str, ticker_results: List[Optional[dict]]) -> Optional[str]:
    """
    Tier 2. Reuses the already-loaded distilbart pipeline from
    app/routers/summarize.py (lazy import — avoids any import-order issues
    at startup, and avoids loading a second ~1.2GB copy of the same model
    into memory). Returns None (falls through to extractive) if that
    pipeline isn't loaded, if there's no retrieved context at all, or if
    inference fails for any reason.
    """
    tickers_with_data = get_tickers_with_data(ticker_results)
    if not tickers_with_data:
        return None  # nothing to summarize — let the caller produce the "no data" message

    try:
        from app.routers.summarize import _summarizer_pipeline  # local import: avoids circular/order issues
    except Exception as exc:
        logger.warning("Could not import the shared summarizer pipeline (%s) — skipping tier 2.", exc)
        return None

    if _summarizer_pipeline is None:
        return None  # summarize.py itself already fell back to extractive — nothing to reuse here

    input_text = _build_summarizer_input(question, ticker_results)
    try:
        result = _summarizer_pipeline(
            input_text,
            max_length=120,
            min_length=20,
            truncation=True,
            do_sample=False,
        )
        return _clean_summary_text(result[0]["summary_text"])
    except Exception as exc:
        logger.warning("Local summarizer generation failed (%s) — falling back to extractive answer.", exc)
        return None


def extractive_fallback_answer(
    question: str, ticker_results: List[Optional[dict]], tickers_with_data: List[str]
) -> str:
    """
    Tier 3, last resort: no-hallucination-by-construction fallback — never
    generates new claims, only surfaces the top retrieved chunk per ticker
    that has data, plus an explicit "no data" statement for anything else
    that was asked about.
    """
    if not tickers_with_data:
        return (
            "I don't have ingested data for any of the requested tickers, "
            "so I can't answer this grounded in real context."
        )

    parts = []
    for r in ticker_results:
        if r is None:
            continue
        top_chunk = r["chunks"][0] if r["chunks"] else "(no chunks retrieved)"
        parts.append(f"{r['ticker']}: {top_chunk}")
    return "\n".join(parts)


_TICKER_RE = re.compile(r"\b[A-Z]{2,10}\.NS\b")


def grounding_check(answer: str, tickers_with_data: List[str]) -> bool:
    """
    Heuristic grounding flag for the LLMOps metric: flags the answer as
    NOT grounded if it mentions a ticker symbol that wasn't in the
    retrieved/allowed set — this is exactly the failure mode observed in
    the notebook's cross-ticker comparison test.
    """
    mentioned = set(_TICKER_RE.findall(answer))
    allowed = set(tickers_with_data)
    ungrounded_tickers = mentioned - allowed
    return len(ungrounded_tickers) == 0
