"""The advisory layer: a second opinion that never gets the last word.

What this is for
----------------
Preprocessing decisions are made from statistics — how many distinct values, what share
is blank, how skewed. Statistics do not know what a column *means*. A column of
integers from 1 to 3 might be a class of ticket or a satisfaction rating or an error
code, and the right handling differs. A model that has seen a great many datasets has a
real chance of recognising which, from the name and the shape, and that is the one
thing it is asked.

What it is not for
------------------
Deciding anything. Everything it proposes is checked against the real file by
`arbitrate.py` and discarded if it does not hold up. The deterministic answer is always
computed, whether or not the advisor is consulted, so that turning this layer off
changes nothing about what the product does — it only removes a second opinion.

How it fails
------------
Silently, and in favour of the measurement. No key, no network, a timeout, malformed
JSON, a 500, an exhausted budget: every one of these ends with `used=False`, a reason
written for a person, and a plan identical to the one the deterministic path would have
produced. An advisory layer that can break the thing it advises is not advisory.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app import config
from app.plan import PreprocessingPlan
from app.services.advisor import cache, gemini
from app.services.advisor.arbitrate import Arbitration, arbitrate
from app.services.advisor.payload import build_payload
from app.services.advisor.problems import ProblemsAdvice, advise_problems
from app.services.advisor.prompt import Proposal

__all__ = [
    "advise_dataset",
    "advise_problems",
    "AdvisorResult",
    "AdvisorError",
    "ProblemsAdvice",
    "status",
    "build_payload",
]


class AdvisorError(RuntimeError):
    """Raised only by code that wants to handle a failure specifically.

    `advise_dataset` never raises it. It is here for callers that use the lower-level
    pieces directly, and for tests that want to be explicit about a failure path.
    """


@dataclass
class AdvisorResult:
    """What the advisor contributed, and what it cost.

    `used` is the field to read. False means every decision in the plan was measured —
    which is also the state when the layer is switched off, when there is no key, and
    when anything at all went wrong. `reason` then says which, in a sentence meant for
    the plan screen rather than a log.
    """

    available: bool
    used: bool
    reason: str = ""
    model: str = ""
    arbitration: Arbitration | None = None
    #: What was sent. Kept so the privacy claim can be checked by eye.
    request_payload: dict[str, Any] = field(default_factory=dict)
    cached: bool = False
    latency_ms: int = 0
    prompt_tokens: int = 0
    response_tokens: int = 0

    def summary(self) -> dict[str, Any]:
        """The `advisor` block of a plan view. Never contains a key or a payload."""
        decisions = (
            [d.as_dict() for d in self.arbitration.decisions] if self.arbitration else []
        )
        return {
            "available": self.available,
            "used": self.used,
            "reason": self.reason,
            "model": self.model if self.used else "",
            "cached": self.cached,
            "latency_ms": self.latency_ms,
            "tokens": {
                "prompt": self.prompt_tokens,
                "response": self.response_tokens,
            },
            "narrative": self.arbitration.narrative if self.arbitration else "",
            "warnings": list(self.arbitration.warnings) if self.arbitration else [],
            "flagged": dict(self.arbitration.flagged) if self.arbitration else {},
            "decisions": decisions,
        }


def status(session: Session | None = None) -> dict[str, Any]:
    """Whether the advisor can be used, and what it has done so far.

    Never returns the key, any part of it, or anything derived from it. `available`
    comes from `gemini.available`, which checks for the key's presence and says nothing
    else about it.
    """
    can, reason = gemini.available()
    out: dict[str, Any] = {
        "available": can,
        "enabled": config.LLM_ENABLED,
        "model": config.LLM_MODEL if can else "",
        "reason": reason,
        "calls": 0,
        "cache_hits": 0,
        "errors": 0,
    }
    if session is not None:
        out.update(cache.usage(session))
    return out


def _parse(text: str) -> Proposal:
    """Turn the model's reply into a validated `Proposal`.

    The API was given a `response_schema`, so this should always succeed. It is checked
    anyway, because "the API enforces it" is a claim about a service that this code
    cannot verify and should not depend on. A reply that will not parse is treated as
    no reply.
    """
    try:
        return Proposal.model_validate(json.loads(text))
    except (json.JSONDecodeError, ValidationError, TypeError) as exc:
        raise AdvisorError(f"the reply did not match the agreed shape: {exc}") from exc


def advise_dataset(
    session: Session,
    *,
    dataset_id: str,
    frame: pd.DataFrame,
    profiles: dict[str, Any],
    plan: PreprocessingPlan,
    deterministic_target: str,
    explicit_target: str | None = None,
    goal: str = "",
    filename: str = "",
    identifiers: dict[str, str] | None = None,
    health: dict[str, Any] | None = None,
    transport: Callable[[dict[str, Any]], Any] | None = None,
) -> AdvisorResult:
    """Consult the advisor about one dataset, and arbitrate whatever it says.

    Never raises. Every failure path returns an `AdvisorResult` with `used=False` and a
    reason, because the caller is in the middle of producing a plan for someone and the
    plan is already complete without this.

    Args:
        transport: for tests — anything callable that takes the payload and returns an
            object with `.text`. Defaults to the real Gemini call.
    """
    can, why = gemini.available()
    if not can:
        return AdvisorResult(available=False, used=False, reason=why)

    model = config.LLM_MODEL
    payload = build_payload(
        frame, profiles, goal=goal, filename=filename, identifiers=identifiers
    )
    digest = cache.payload_hash(payload)

    # --- the cache ------------------------------------------------------------------
    if config.LLM_CACHE_ENABLED:
        hit = cache.lookup(session, dataset_id, digest, model)
        if hit is not None and hit.response_payload:
            try:
                proposal = Proposal.model_validate(hit.response_payload)
            except ValidationError:
                proposal = None  # a stored reply from an older shape; ask again
            if proposal is not None:
                decided = arbitrate(
                    proposal, frame=frame, plan=plan,
                    deterministic_target=deterministic_target,
                    explicit_target=explicit_target, health=health,
                )
                cache.record_call(
                    session, dataset_id=dataset_id, digest=digest, model=model,
                    request_payload=payload, response_payload=hit.response_payload,
                    decisions=[d.as_dict() for d in decided.decisions], status="cached",
                )
                return AdvisorResult(
                    available=True, used=True, model=model, arbitration=decided,
                    request_payload=payload, cached=True,
                    reason="reused the answer already on file for this exact dataset "
                           "and question",
                )

    # --- the budget -----------------------------------------------------------------
    spent = cache.calls_for_dataset(session, dataset_id)
    if spent >= config.LLM_MAX_CALLS_PER_DATASET:
        return AdvisorResult(
            available=True, used=False, model=model, request_payload=payload,
            reason=(
                f"this dataset has already used its {config.LLM_MAX_CALLS_PER_DATASET} "
                "advisory calls, so the decisions below were measured from your file"
            ),
        )

    # --- the call -------------------------------------------------------------------
    send = transport or (lambda body: gemini.call_gemini(body, model=model))
    started = time.perf_counter()
    try:
        reply = send(payload)
        elapsed = int((time.perf_counter() - started) * 1000)
        proposal = _parse(getattr(reply, "text", "") or "")
    except Exception as exc:  # noqa: BLE001 - every failure degrades the same way
        elapsed = int((time.perf_counter() - started) * 1000)
        message = (
            gemini._safe_error(exc) if not isinstance(exc, AdvisorError) else str(exc)
        )
        cache.record_call(
            session, dataset_id=dataset_id, digest=digest, model=model,
            request_payload=payload, latency_ms=elapsed, status="error", error=message,
        )
        return AdvisorResult(
            available=True, used=False, model=model, request_payload=payload,
            latency_ms=elapsed,
            reason="the advisor could not be reached, so every decision below was "
                   "measured from your file",
        )

    decided = arbitrate(
        proposal, frame=frame, plan=plan,
        deterministic_target=deterministic_target,
        explicit_target=explicit_target, health=health,
    )
    cache.record_call(
        session, dataset_id=dataset_id, digest=digest, model=model,
        request_payload=payload,
        response_payload=proposal.model_dump(mode="json"),
        decisions=[d.as_dict() for d in decided.decisions],
        prompt_tokens=getattr(reply, "prompt_tokens", 0),
        response_tokens=getattr(reply, "response_tokens", 0),
        latency_ms=elapsed, status="ok",
    )
    return AdvisorResult(
        available=True, used=True, model=model, arbitration=decided,
        request_payload=payload, latency_ms=elapsed,
        prompt_tokens=getattr(reply, "prompt_tokens", 0),
        response_tokens=getattr(reply, "response_tokens", 0),
    )
