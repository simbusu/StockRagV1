# Run Order — Stock Market Intelligence Assistant

Two things can happen **in parallel**, and one thing must happen **after** both:

```
┌─────────────────────────────┐   ┌─────────────────────────────────┐
│  FinBERT notebook (Colab)   │   │  Candlestick ViT notebook (Colab)│
│  → saves model to Drive     │   │  → saves model to Drive          │
└──────────────┬───────────────┘   └───────────────┬───────────────────┘
               │                                    │
               └───────────────┬────────────────────┘
                                ▼
                  Copy both model folders locally
                                ▼
                    Run the FastAPI service
                                ▼
                    Run the Streamlit demo UI
                                ▼
                       Take screenshots
```

You do **not** have to wait for the notebooks to demo something — the API
and demo UI run fine on their fallbacks (lexicon sentiment, uniform-stub
pattern classifier) the moment they're started. Treat "run the notebooks"
as something that can happen whenever someone has Colab GPU time, and
"run the API + demo" as the thing you do repeatedly while developing.

---

## Step 1 — Run both fine-tuning notebooks in Colab (parallel, any order)

Open each in Colab, **Runtime → Change runtime type → T4 GPU**, then
**Runtime → Run all**.

- `sentiment_finetune/FinBERT_Finetune_FinancialPhraseBank.ipynb` — fully self-contained,
  downloads its own dataset. ~15-30 min on a T4.
- `candlestick_cv/Candlestick_Pattern_ViT_Finetune.ipynb` — fully
  self-contained, fetches its own OHLC data via `yfinance`. The notebook
  defaults to a 10-ticker subset for a fast first run (see Section 4) —
  extend `TICKERS` to the full Nifty 50 list for a larger, real
  (non-toy) dataset. ~20-40 min
  on a T4 depending on ticker count.

Each notebook ends by saving a model folder to Google Drive:

- FinBERT → `MyDrive/stock_sentiment_finetune/model/`
- ViT → `MyDrive/candlestick_pattern_finetune/model/`

**These two notebooks don't depend on each other or on anything below —
run them whenever, in either order, even on different days/machines.**

---

## Step 2 — Get the model folders onto whatever machine runs the API

Download both `model/` folders from Drive (right-click → Download, or
`gdown`/`rclone` if you prefer) onto the machine that will run
`uvicorn`. Doesn't need to be the same machine the Colab notebooks ran
on. Note the two local paths — you'll need them in Step 3.

*(Skip this step entirely to demo on fallbacks only — see "Quick demo
without waiting on Colab" at the bottom.)*

---

## Step 3 — Set up and run the FastAPI service

**Use a dedicated virtual environment** — do not reuse a Streamlit env
(see Step 4's warning).

```bash
cd stock_nlp_service
python -m venv venv-api
source venv-api/bin/activate        # Windows: venv-api\Scripts\activate
pip install -r requirements.txt
```

If Step 2 gave you real model folders, point the service at them
(otherwise skip — it runs fine without these, on fallbacks):

```bash
export FINBERT_MODEL_PATH=/path/to/stock_sentiment_finetune/model
export PATTERN_MODEL_PATH=/path/to/candlestick_pattern_finetune/model
```

Seed demo data for `/chat` (one-time — only needed if you haven't run
real ingestion; safe to re-run anytime):

```bash
python -m app.rag.seed_demo_data
```

Start the API:

```bash
uvicorn app.main:app --port 8010
```

Confirm it's up: open http://localhost:8010/docs — you should see all 6
sub-task endpoints listed. Leave this running in this terminal.

---

## Step 4 — Set up and run the Streamlit demo UI

**New terminal, separate virtual environment — this is required, not
optional.** Installing Streamlit into the same env as Step 3 breaks
FastAPI (confirmed: Streamlit pulls a `starlette` version incompatible
with FastAPI/chromadb here, and `import fastapi` fails afterward).

```bash
cd stock_nlp_service
python -m venv venv-demo
source venv-demo/bin/activate       # Windows: venv-demo\Scripts\activate
pip install -r demo_ui/requirements.txt
streamlit run demo_ui/streamlit_app.py --server.port 8501
```

Open http://localhost:8501. The sidebar should say "API reachable" — if
it says unreachable, Step 3's terminal isn't still running.

---

## Step 5 — Take screenshots for the Word document

With both servers running, click through all 6 tabs in the Streamlit app
and screenshot each one with a real result showing (question answered,
sentiment classified, image classified, etc.) — these go in the "content"
section of the report alongside the explanation of each sub-task.

Also screenshot the sidebar's LLMOps metrics panel after using a few
tabs — that's your evidence for the "measured metrics" requirement, not
just a list of which metrics you track.

---

## Quick demo without waiting on Colab

If you want to demo/screenshot *today* before the notebooks finish
training, just skip Steps 1-2 and go straight to Steps 3-5. Every
endpoint works on its fallback:

- `/chat` → real retrieval, extractive answer (or Ollama if you have it
  running locally — install separately, not part of this stack)
- `/sentiment` → lexicon classifier
- `/pattern-classify` → uniform-probability stub

The demo UI and `/metrics` panel look and behave identically either way
— only the `model_version` field in each response tells you which
backend answered. Swap in the real models later by re-running Step 3
with the env vars set; no other step changes.
