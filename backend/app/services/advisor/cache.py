"""Remembering what was asked, so the same question is not paid for twice.

The cache is not an optimisation here. It is what keeps the product deterministic once
the advisor is on. Without it, re-opening a plan could produce different advice for the
same file — not because anything changed, but because a model was asked again. With it,
the same file and the same goal give the same plan, and "the same plan on the same data
produces this digest every time", which the run screen already claims, stays true.

The key is `(dataset_id, payload_hash, model)`. The model is part of it because advice
from one model is not advice from another, and a changed `MLBENCHX_LLM_MODEL` should
ask again rather than silently reuse.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import AdvisorCall

__all__ = ["payload_hash", "lookup", "record_call", "calls_for_dataset", "usage"]


def payload_hash(payload: dict[str, Any]) -> str:
    """A stable digest of a payload.

    Canonical JSON — sorted keys, no incidental whitespace — so that two payloads that
    mean the same thing hash the same. A dictionary's insertion order is not part of
    what was asked.
    """
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def lookup(
    session: Session, dataset_id: str, digest: str, model: str
) -> AdvisorCall | None:
    """The most recent successful answer to this exact question, if there is one.

    Only `ok` and `cached` rows are returned. A row recording an error is a record that
    the call failed, not an answer; replaying it would make one bad night permanent.
    """
    return session.scalars(
        select(AdvisorCall)
        .where(
            AdvisorCall.dataset_id == dataset_id,
            AdvisorCall.payload_hash == digest,
            AdvisorCall.model == model,
            AdvisorCall.status.in_(("ok", "cached")),
        )
        .order_by(AdvisorCall.created_at.desc())
        .limit(1)
    ).first()


def record_call(
    session: Session,
    *,
    dataset_id: str,
    digest: str,
    model: str,
    request_payload: dict[str, Any],
    response_payload: dict[str, Any] | None = None,
    decisions: list[dict[str, Any]] | None = None,
    prompt_tokens: int = 0,
    response_tokens: int = 0,
    latency_ms: int = 0,
    status: str = "ok",
    error: str | None = None,
) -> AdvisorCall:
    """Write one consultation to the audit table.

    `error` is expected to have been through `gemini._safe_error`. This function does
    not scrub it again, because a second scrub in a second place is how a reader comes
    to believe the first one is optional.
    """
    row = AdvisorCall(
        id=uuid.uuid4().hex,
        dataset_id=dataset_id,
        payload_hash=digest,
        model=model,
        request_payload=request_payload,
        response_payload=response_payload,
        decisions=decisions or [],
        prompt_tokens=prompt_tokens,
        response_tokens=response_tokens,
        latency_ms=latency_ms,
        status=status,
        error=error,
        created_at=datetime.now(timezone.utc),
    )
    session.add(row)
    session.flush()
    return row


def calls_for_dataset(session: Session, dataset_id: str) -> int:
    """How many times the network was actually used for this dataset.

    Cache hits are excluded: they cost nothing and must not consume the budget, or a
    user editing one plan repeatedly would exhaust it without a single call being made.
    """
    rows = session.scalars(
        select(AdvisorCall.status).where(AdvisorCall.dataset_id == dataset_id)
    ).all()
    return sum(1 for status in rows if status in ("ok", "error", "rejected"))


def usage(session: Session) -> dict[str, int]:
    """Totals for the status endpoint. Counts only; never a payload, never a key."""
    rows = session.scalars(select(AdvisorCall.status)).all()
    return {
        "calls": sum(1 for s in rows if s in ("ok", "error", "rejected")),
        "cache_hits": sum(1 for s in rows if s == "cached"),
        "errors": sum(1 for s in rows if s == "error"),
    }
