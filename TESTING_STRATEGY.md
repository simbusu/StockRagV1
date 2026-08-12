# Testing/Experimentation in Production & Security Considerations

_Assignment II — Objective 2, Task 9_

## 1. Testing/experimentation approach for production

The service already tracks per-endpoint request counts, latency, and a
`grounding_rate` for `/chat` via `app/metrics.py`, exposed at `GET
/metrics`. That is the foundation the approach below builds on — none of
this requires a new observability stack, just new *ways of routing
traffic* through the same instrumentation.

### Recommended approach: Shadow deployment, then canary release

**Stage 1 — Shadow deployment (silent validation).**
When a new model version is ready (e.g. a newly fine-tuned FinBERT
checkpoint, or a new `PATTERN_MODEL_PATH`), it is deployed alongside the
current production model but **does not serve real responses**. Every
live request is duplicated: the production model's answer is returned to
the user as usual, while the candidate model's output is computed
in parallel and only logged (extend `app/metrics.py` with a
`record_shadow_prediction(endpoint, production_output, candidate_output)`
call). This validates the candidate against real traffic patterns —
including edge cases the offline `LABELED_TEST_SET` in
`app/evaluation/model_quality.py` doesn't cover — with zero user-facing
risk, since the candidate's output is never actually served.

Compare the two models on:
- Agreement rate (`production_label == candidate_label`)
- Latency delta (candidate must not regress `avg_latency_ms_by_endpoint`)
- For `/chat` specifically: does the candidate's `grounding_rate` match
  or beat production's

**Stage 2 — Canary release (small-percentage rollout).**
Once shadow results look acceptable, the candidate is promoted to serve a
small slice of real traffic (e.g. 5%), decided per-request by a
consistent hash of a request identifier so the same user always lands on
the same variant. `app/metrics.py`'s `record()` already takes an
`endpoint` string — this needs one addition, tagging metrics with
`{endpoint}:candidate` vs. `{endpoint}:production` so `/metrics` naturally
splits the two cohorts without a schema change. If the canary's error
rate, latency, or grounding rate stays within an agreed tolerance for a
fixed observation window, the rollout percentage is increased in steps
(5% → 25% → 100%); if it regresses, traffic is routed back to 0% for the
candidate with no redeploy needed — just an environment variable flip
(mirrors the existing `FINBERT_MODEL_PATH` / `PATTERN_MODEL_PATH`
auto-detect pattern already used for model swaps in this codebase).

**Why not pure A/B testing here:** classic A/B testing (splitting users
into fixed cohorts and comparing an outcome like conversion) fits
product-decision experiments better than a model-swap decision.
Shadow-then-canary is the safer default for an ML-model upgrade
specifically, because the shadow stage catches correctness regressions
*before* any real user ever sees the candidate's output, which a
straight A/B test cannot do.

## 2. Security consideration

**Input validation to prevent adversarial/malformed inputs, applied at
two layers already present in this codebase:**

1. **Schema-level validation (Pydantic).** Every request body is already
   constrained by `app/models/schemas.py` — e.g. `SentimentRequest.texts`
   has `min_length=1, max_length=50`, preventing an empty-batch or an
   unbounded-batch resource-exhaustion request. `ChatRequest.top_k` is
   bounded `ge=1, le=25`, preventing a request from asking the retriever
   for an unreasonably large `n_results` against ChromaDB.
2. **Content-level validation for binary uploads.** `/pattern-classify`
   does not trust the `Content-Type` header or file extension — it
   actually opens the uploaded bytes with `PIL.Image.open(...).verify()`
   (see `app/routers/pattern.py`) and returns `400 Bad Request` for
   anything that isn't a genuinely decodable image. This blocks a classic
   attack pattern where a malicious payload (e.g. a zip bomb, or a
   polyglot file) is uploaded with a spoofed `image/png` content type to
   reach an image-processing pipeline it was never meant to reach —
   `test_pattern_classify_rejects_non_image_payload` in
   `tests/integration/test_api_pattern.py` locks this behavior in as a
   regression test.

**Additional considerations for a real deployment (not yet implemented,
flagged here per the assignment's "one security consideration" scope but
worth naming as follow-ups):**
- `app/main.py` currently sets `allow_origins=["*"]` in its CORS
  middleware — explicitly called out in the code comment as
  "local development / demo only"; this must be tightened to an allow-list
  of real frontend origins before any non-local deployment.
- Model/data access control: `FINBERT_MODEL_PATH` and `PATTERN_MODEL_PATH`
  are read from environment variables with no authentication on who can
  set them or on the `/admin/refresh` endpoint that triggers re-ingestion
  — in production this endpoint should sit behind an API key or internal-
  network-only rule, since it can trigger a full ChromaDB collection
  rebuild.
- Rate limiting is not currently implemented at the API layer (only
  `SentimentRequest`'s `max_length=50` softly bounds per-request cost) —
  a reverse-proxy-level rate limit (e.g. per-IP requests/minute) would be
  the next addition to prevent inference-cost abuse.
