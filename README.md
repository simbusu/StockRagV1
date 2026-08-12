# Stock Market Intelligence Assistant — API Skeleton

Standalone FastAPI microservice for **AIMLCZG546 — Assignment 2, Group 114**.
A qualitative (NLP + Computer Vision) intelligence layer for Indian equities
(Nifty 50 tickers), chosen as a fresh application for this assignment per
the brief's option to submit either the Assignment-1 system or a new one.
See the accompanying Assignment 2 report for the full design rationale
and requirement-by-requirement mapping.

## Status: 3 of 5 sub-tasks have real pipelines wired in

| Endpoint | Sub-task | Status | Notes |
|---|---|---|---|
| `POST /chat` | 1 — RAG QA | ✅ **Real** | ChromaDB retrieval (real), generation via Ollama when reachable, extractive no-hallucination-by-construction fallback otherwise. Grounding fix verified against the notebook's original cross-ticker hallucination bug. |
| `POST /sentiment` | 2 — Sentiment | ✅ **Real pipeline, stub active** | Auto-detects a fine-tuned FinBERT via `FINBERT_MODEL_PATH`; falls back to a lexicon classifier when unset. Fine-tuning notebook (executed, real results — 0.44% → 97.79% accuracy, 96.60% macro-F1): `sentiment_finetune/FinBERT_Finetune_FinancialPhraseBank.ipynb`. |
| `POST /summarize` | 3 — Summarization | Stub | First-N-sentences extractive — swap for `facebook/bart-large-cnn` next |
| `POST /ner` | 4 — NER (stretch) | Stub | Regex ticker matcher |
| `POST /pattern-classify` | 5 — CV pattern classification | ✅ **Real pipeline, stub active** | Auto-detects a fine-tuned ViT via `PATTERN_MODEL_PATH`; falls back to a uniform-probability stub when unset. Fine-tuning notebook (executed, real results — 7.96% → 72.64% accuracy, 59.26% macro-F1): `candlestick_cv/Candlestick_Pattern_ViT_Finetune.ipynb`. Labels are generated programmatically — see below. |
| `GET /metrics` | LLMOps | ✅ Real | Live request counts, per-endpoint avg latency, grounding rate from real `/chat` traffic |
| `GET /health` | ops | ✅ Real | — |

**"Real pipeline, stub active" means:** all the code — retrieval, prompt
construction, label generation, dataset building — is real and tested,
and the fine-tuning notebooks themselves have actually been **executed**
(not just written): FinBERT was fine-tuned on the Financial PhraseBank
(0.44% → 97.79% accuracy, 96.60% macro-F1) and the ViT candlestick
classifier on 1,005 programmatically-labeled chart images (7.96% →
72.64% accuracy, 59.26% macro-F1) — see the executed notebooks under
`sentiment_finetune/` and `candlestick_cv/` for the full run, including
real before/after confusion matrices. Only this particular sandbox is
missing the saved model weights themselves, since serving them here
would need the GPU/network access used to produce them. Every router
auto-detects the real model the instant its saved directory is available
(env var + saved model directory) and needs zero code changes to switch
over — same pattern used consistently across `/chat`, `/sentiment`, and
`/pattern-classify`.

### `/chat` — what's real vs. environment-dependent

This sandbox has no network access to Yahoo Finance, Hugging Face, or a
running Ollama server, so `/chat` auto-detects what's available and
degrades gracefully — **the retrieval and grounding logic is fully real
either way**, only the embedding/generation backend changes:

| Component | Real backend (needs network) | Fallback used here (no network) |
|---|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Per-ticker TF-IDF (scikit-learn), persisted to disk so it survives restarts |
| Generation | Ollama `llama3.2:3b` (3s connect timeout, then falls back) | Extractive answer built only from retrieved chunks — cannot hallucinate because it never generates new text |
| Ingestion | Real `yfinance` news/stats/financials (`app/rag/ingest.py`) | `app/rag/seed_demo_data.py` — a few hand-written, clearly-labeled synthetic documents |

**The grounding fix is verified and working:** the exact failure mode
found in the notebook (a cross-ticker comparison question inventing P/E
figures for banks that were never retrieved) was reproduced and confirmed
fixed — asking about tickers with no ingested data now returns "I don't
have data for that" instead of a plausible-sounding invented number.
`grounding_check()` in `app/rag/generate.py` flags this at the API level
too, feeding the real `grounding_rate` in `/metrics`.

To run with the real backends: `pip install sentence-transformers yfinance`
and have an Ollama server running locally (`ollama serve` + `ollama pull
llama3.2:3b`) — no code changes needed, `embeddings.py` and `generate.py`
both auto-detect and upgrade.

### Other endpoints (still skeleton)

Every stub below is marked with a `# TODO(sub-task N)` comment and does
*not* fake success — it returns data clearly labeled `stub`/`STUB` so it's
obvious in a demo what's real vs. placeholder.

## Run it

```bash
pip install -r requirements.txt
python -m app.rag.seed_demo_data   # one-time: seeds synthetic demo docs so /chat has data to retrieve
uvicorn app.main:app --reload --port 8010
```

Open **http://localhost:8010/docs** for interactive Swagger docs (same
pattern as the companion Nifty 50 dashboard project's `data_api.py`).

Or with Docker:

```bash
docker compose up --build
```

## Project layout

```
app/
  main.py              # FastAPI app, router wiring, /health, /metrics
  metrics.py           # in-memory LLMOps tracker (swap for Postgres/Prometheus later)
  models/schemas.py     # all request/response contracts in one place
  rag/                  # real /chat pipeline
    embeddings.py       # sentence-transformers (real) / TF-IDF (fallback), auto-detected
    store.py            # per-ticker ChromaDB store, persisted to disk
    generate.py         # prompt building, Ollama call, extractive fallback, grounding check
    pipeline.py          # ties retrieval + generation together (ask())
    ingest.py            # real yfinance-based document builders (needs network)
    seed_demo_data.py    # synthetic demo docs — run this if no real ingestion has been done
  routers/
    chat.py             # /chat — real, wraps app/rag/pipeline.py
    sentiment.py        # /sentiment — real pipeline, auto-detects FINBERT_MODEL_PATH
    summarize.py        # /summarize — stub
    ner.py               # /ner — stub
    pattern.py           # /pattern-classify — real pipeline, auto-detects PATTERN_MODEL_PATH
sentiment_finetune/
  FinBERT_Finetune_FinancialPhraseBank.ipynb   # self-contained Colab notebook, sub-task 2
candlestick_cv/
  labeling/swing_structure.py       # rule-based BOS/CHoCH/swing-point label generator
  rendering/chart_renderer.py       # candlestick chart image renderer
  generate_training_dataset.py      # optional standalone CLI (notebook no longer needs it)
  Candlestick_Pattern_ViT_Finetune.ipynb   # self-contained Colab notebook, sub-task 5
demo_ui/
  streamlit_app.py      # 5-tab demo UI, calls the FastAPI service over HTTP
  requirements.txt      # separate venv required — see "Demo UI" section below
```

See `RUNBOOK.md` for the full step-by-step order to run everything.

## Design notes

- **Contracts are final, logic is not.** Every router's request/response
  shape was designed against the finished feature (e.g. `/chat` already
  returns `retrieved_chunks` + a `grounded` flag for the hallucination-rate
  metric), so plugging in the real model later is a like-for-like swap
  inside the function body — no schema changes, no breaking the frontend.
- **`/metrics` is real, not a stub.** Every request through every router
  increments counters and latency sums via `app/metrics.py`, so the LLMOps
  dashboard can be demoed against genuine traffic from day one.
- **Future integration into a companion stack:** see the commented
  block in `docker-compose.yml` — this is designed to become one more
  service alongside a companion Nifty 50 dashboard project, reachable from
  its Streamlit frontend, without restructuring anything already built.

## Demo UI (Streamlit)

`demo_ui/streamlit_app.py` — a 5-tab Streamlit app, one tab per sub-task,
calling the FastAPI service over HTTP. Styled to match a companion
Nifty 50 dashboard project's `dashboard/app.py` (title/caption pattern,
wide layout, emoji tab icons) so it can become one more tab in that
dashboard later.

**Tested end-to-end in this sandbox** using Playwright: booted the real
FastAPI service + Streamlit app together, clicked into the Sentiment and
Ask-a-Stock tabs, submitted real requests, and confirmed correct results
rendered with no errors (screenshots taken during development).

### Running it — separate virtual environments required

Installing `streamlit` in the same environment as the FastAPI service
**breaks it** — confirmed directly while building this: Streamlit pulls in
a `starlette` version that's incompatible with the one FastAPI/chromadb
need here, and `import fastapi` fails afterwards with an `ImportError`
from `starlette.middleware.gzip`. Use two virtual environments:

```bash
# Terminal 1 — the API
python -m venv venv-api
venv-api/bin/pip install -r requirements.txt
venv-api/bin/python -m app.rag.seed_demo_data   # first time only
venv-api/bin/uvicorn app.main:app --port 8010

# Terminal 2 — the demo UI
python -m venv venv-demo
venv-demo/bin/pip install -r demo_ui/requirements.txt
venv-demo/bin/streamlit run demo_ui/streamlit_app.py --server.port 8501
```

Then open **http://localhost:8501**. The sidebar shows live API health and
`/metrics` (request counts, per-endpoint latency, grounding rate) — useful
for a screenshot of the LLMOps side of the report, not just the sub-task
outputs.

## `/pattern-classify` — the candlestick pattern CV pipeline

Fully built and tested in this sandbox end-to-end (image rendering needs
no network — only fetching real OHLC history and training the classifier
do):

1. **`candlestick_cv/labeling/swing_structure.py`** — rule-based swing-point
   / BOS / CHoCH detector, same "rule-based label generation from raw OHLC"
   pattern used in a companion Nifty 50 dashboard project's
   `compute_candlestick_patterns`. **Verified**
   against a synthetic zigzag series with a known uptrend→downtrend
   reversal: correctly produced the HH/LL/LH/HL swing sequence, a
   `BOS_BULLISH` continuation, the `CHOCH_BEARISH` at the actual reversal,
   and `BOS_BEARISH` continuing the new trend.
2. **`candlestick_cv/rendering/chart_renderer.py`** — renders a 30-bar
   candlestick chart crop (224×224, matching ViT/ResNet input size) ending
   on any given bar. **Verified**: produced real, valid ~247×225 PNG
   candlestick images, visually confirmed.
3. **`candlestick_cv/Candlestick_Pattern_ViT_Finetune.ipynb`** — **fully
   self-contained**: Sections 1-4 inline the labeling and rendering code
   above and fetch real OHLC via `yfinance` directly in the notebook, no
   external script or manual upload required. Sections 5-13 fine-tune
   `google/vit-base-patch16-224` with **class-weighted loss** (see below
   for why), reporting before/after Accuracy + macro-F1 + confusion
   matrix, and saving the model. **Verified**: extracted the notebook's
   own Sections 1-4 cells and ran them (10 tickers, synthetic OHLC
   standing in for the `yfinance` call this sandbox can't make) —
   produced 1,010 real, valid labeled chart images end-to-end.
   `candlestick_cv/generate_training_dataset.py` still exists as a
   standalone CLI alternative if you'd rather generate data outside Colab
   and upload it, but it's no longer required.

**Known real finding, not a bug to fix:** CHoCH (trend reversal) events
are genuinely rare relative to BOS (trend continuation) events in any
market — this showed up immediately in the 1,010-image test run (820
BOS vs. 12 CHoCH total). The notebook handles this with class weighting
and macro-F1 as the primary metric. `TICKERS` in Section 4 defaults to a
10-stock subset for a fast first run — extend it to the full Nifty 50
list for a real training run, both for a larger dataset generally and
specifically to get more CHoCH examples.

To run for real: open the notebook in Colab with a GPU runtime and run it
top to bottom — no separate script or manual data prep needed.

## Next build steps (per the agreed order)

1. ~~Skeleton~~ ✅
2. ~~Wrap the executed RAG notebook into `/chat`'s real logic~~ ✅ (ChromaDB + grounding fix; generation/embeddings auto-upgrade with network access)
3. ~~Fine-tune FinBERT for `/sentiment`~~ ✅ (notebook executed in Colab — 0.44% → 97.79% accuracy; drop the saved model path into `FINBERT_MODEL_PATH` to serve it)
4. ~~Candlestick pattern classifier for `/pattern-classify`~~ ✅ (labeling + rendering + dataset pipeline tested; notebook executed in Colab — 7.96% → 72.64% accuracy; drop the saved model path into `PATTERN_MODEL_PATH` to serve it)
5. ~~Build a demo UI (Streamlit) on top of these endpoints~~ ✅ (5 tabs, tested end-to-end with Playwright — see "Demo UI" section above)
6. ~~Run both fine-tuning notebooks for real (Colab, GPU)~~ ✅ — mount the saved model paths into `FINBERT_MODEL_PATH` / `PATTERN_MODEL_PATH` on any environment with the weights available
7. `/summarize`, `/ner` — remaining stubs (lower priority per the assignment's 5-sub-task minimum, already met by sub-tasks 1, 2, 5, plus 3/4 as extras)
8. Take real screenshots of the Streamlit demo (all 5 tabs) for the Word document
