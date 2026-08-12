"""
POST /ner — Sub-task 4: Named Entity Recognition.

UPDATED: now tries a real, lightweight pretrained NER model
(elastic/distilbert-base-cased-finetuned-conll03-english, ~260MB — a
distilled model, deliberately chosen over the full bert-base-NER because
this VM has limited disk/RAM and is already running two similarly-sized
models, FinBERT and ViT) to catch general ORG/PERSON/LOCATION entities.

This is NOT fine-tuned by us — it's used as-is, off-the-shelf, which is
enough to satisfy "identify appropriate models to implement the selected
sub-tasks" (item 4 of the brief) without needing a new training run.

The original regex ticker-matcher is KEPT and merged in, not replaced —
a general NER model trained on CoNLL-2003 news text won't reliably catch
NSE-style symbols like "RELIANCE.NS" (that capitalization+suffix pattern
doesn't look like the person/org names it was trained on), so the regex
pass still does real, necessary work for tickers specifically.

SAFE-PATCH DESIGN: if the model fails to download/load for any reason
(no network, out of memory, etc.), this falls back to exactly the
regex-only behavior that was already running — no behavior change,
no crash, same response shape either way.
"""

from __future__ import annotations

import logging
import re
import time

from fastapi import APIRouter

from app.metrics import record
from app.models.schemas import NEREntity, NERRequest, NERResponse

logger = logging.getLogger("routers.ner")
router = APIRouter(tags=["ner"])

_TICKER_RE = re.compile(r"\b[A-Z]{2,10}\.NS\b")

NER_MODEL_NAME = "elastic/distilbert-base-cased-finetuned-conll03-english"
MODEL_VERSION = "regex-only-v0"
_ner_pipeline = None


def _load_ner_pipeline():
    """Real backend loader. Returns None (regex-only fallback) if
    transformers/torch aren't available or the model fails to load."""
    global MODEL_VERSION
    try:
        from transformers import pipeline as hf_pipeline  # noqa: local import, optional dep

        pipe = hf_pipeline(
            "ner",
            model=NER_MODEL_NAME,
            aggregation_strategy="simple",  # merges word-pieces into whole entity spans
        )
        MODEL_VERSION = f"distilbert-conll03-ner ({NER_MODEL_NAME})"
        logger.info("Loaded pretrained NER model: %s", NER_MODEL_NAME)
        return pipe
    except Exception as exc:
        logger.warning(
            "Could not load NER model (%s) — falling back to regex-only ticker matching.",
            exc,
        )
        return None


_ner_pipeline = _load_ner_pipeline()


def _regex_ticker_entities(text: str) -> list[NEREntity]:
    return [
        NEREntity(text=m.group(), label="TICKER", start=m.start(), end=m.end())
        for m in _TICKER_RE.finditer(text)
    ]


def _model_entities(text: str) -> list[NEREntity]:
    if _ner_pipeline is None:
        return []
    try:
        raw = _ner_pipeline(text)
    except Exception as exc:
        logger.warning("NER inference failed (%s) — returning regex-only results for this request.", exc)
        return []

    # KNOWN BUG, FIXED HERE: this model's aggregation_strategy="simple"
    # does not reliably merge wordpiece continuations back into whole
    # words — confirmed live: "Mukesh Ambani" came back as three separate
    # entities ("Mu", "##kes", "##h Ambani") instead of one. Rather than
    # trust the pipeline's own reconstructed text (which carries the
    # broken "##" artifacts), we merge same-label adjacent/space-separated
    # fragments ourselves and re-slice the correct text directly out of
    # the ORIGINAL input string using the (correct) character offsets.
    merged: list[dict] = []
    for r in raw:
        r = {"entity_group": r["entity_group"], "start": int(r["start"]), "end": int(r["end"])}
        if merged:
            prev = merged[-1]
            gap = text[prev["end"] : r["start"]]
            if r["entity_group"] == prev["entity_group"] and gap in ("", " "):
                prev["end"] = r["end"]
                continue
        merged.append(r)

    return [
        NEREntity(text=text[m["start"] : m["end"]], label=m["entity_group"], start=m["start"], end=m["end"])
        for m in merged
    ]


def _merge_dedupe(regex_ents: list[NEREntity], model_ents: list[NEREntity]) -> list[NEREntity]:
    """Regex ticker matches take priority on overlapping spans (they're a
    stricter, more specific pattern for this domain than a general NER
    model's guess) — drop any model entity that overlaps a regex match."""

    def overlaps(a: NEREntity, b: NEREntity) -> bool:
        return a.start < b.end and b.start < a.end

    kept_model = [m for m in model_ents if not any(overlaps(m, r) for r in regex_ents)]
    merged = regex_ents + kept_model
    merged.sort(key=lambda e: e.start)
    return merged


@router.post("/ner", response_model=NERResponse)
def ner(req: NERRequest) -> NERResponse:
    start = time.perf_counter()

    regex_ents = _regex_ticker_entities(req.text)
    model_ents = _model_entities(req.text)
    entities = _merge_dedupe(regex_ents, model_ents)

    latency_ms = (time.perf_counter() - start) * 1000
    record("/ner", latency_ms)

    return NERResponse(entities=entities, latency_ms=round(latency_ms, 2))
