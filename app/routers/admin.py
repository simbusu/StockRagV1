"""
POST /admin/refresh — trigger real re-ingestion for one, several, or all
Nifty 50 tickers, without blocking the request (runs in a background
task since a full 49-ticker pull takes minutes, not milliseconds).

This is the "improves on new data" mechanism: because
app/rag/store.py's ingest_ticker() REPLACES each ticker's collection
rather than appending, calling this endpoint again later — hours or days
after the first ingestion — simply overwrites stale news/stats with
whatever is current at call time. Pair with a cron job (see RUNBOOK.md)
for fully automatic periodic refresh, or call it manually/from the demo
UI for an on-demand refresh.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, BackgroundTasks
from pydantic import BaseModel

from app.rag.ingest_all import NIFTY_50_TICKERS, ingest_all

logger = logging.getLogger("routers.admin")
router = APIRouter(prefix="/admin", tags=["admin"])

# Simple in-memory status tracker — one refresh job at a time is enough
# for a demo/assignment deployment; swap for a real job queue (Celery,
# RQ) before this ever needed to handle concurrent refresh requests.
_status = {
    "running": False,
    "last_started_at": None,
    "last_finished_at": None,
    "last_result": None,
}
_lock = threading.Lock()


class RefreshRequest(BaseModel):
    tickers: Optional[list[str]] = None  # None = full Nifty 50 list
    limit: Optional[int] = None  # quick test: only first N tickers


def _run_refresh(tickers: list[str]) -> None:
    with _lock:
        _status["running"] = True
        _status["last_started_at"] = datetime.now(timezone.utc).isoformat()
    try:
        result = ingest_all(tickers)
        with _lock:
            _status["last_result"] = result
    except Exception as exc:
        logger.exception("Background refresh failed")
        with _lock:
            _status["last_result"] = {"error": str(exc)}
    finally:
        with _lock:
            _status["running"] = False
            _status["last_finished_at"] = datetime.now(timezone.utc).isoformat()


@router.post("/refresh")
def trigger_refresh(req: RefreshRequest, background_tasks: BackgroundTasks) -> dict:
    if _status["running"]:
        return {"status": "already_running", "started_at": _status["last_started_at"]}

    tickers = req.tickers or NIFTY_50_TICKERS
    if req.limit:
        tickers = tickers[: req.limit]

    background_tasks.add_task(_run_refresh, tickers)
    return {"status": "started", "ticker_count": len(tickers)}


@router.get("/refresh-status")
def refresh_status() -> dict:
    return dict(_status)
