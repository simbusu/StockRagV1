"""Model-quality and data-quality measurement utilities.

Kept separate from `app/routers` and `app/rag` on purpose: these functions
are not called on the request path, they are run offline / in CI / in
notebooks to produce the numbers quoted in the QA report. Separating
"measurement" from "serving" mirrors how a real MLOps setup keeps
evaluation jobs distinct from the inference service.
"""
