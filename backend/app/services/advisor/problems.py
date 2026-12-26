"""Wording the candidate problems — the one job statistics cannot do.

What this adds, and what it is not allowed to add
-------------------------------------------------
:mod:`app.services.problems` has already decided, from the file, which columns can be a
target and what kind of prediction each would be. That list is complete and it is
correct. What it cannot be is *recognisable*: "Predict the value of prev semester score
for each row" is accurate and reads like a machine wrote it, because a machine did, from
a column name and a dtype.

This module asks the advisor to reword that list and reorder it. It may not add to it.
Every returned entry is matched against the measured candidates by target name and by
measured kind, and anything that does not match is dropped — so there is no path by
which a model can invent a column, promote one the planner would refuse, or turn a
regression into a yes-or-no question. The worst a bad reply can do is leave the list
worded exactly as the deterministic path worded it, which is the no-key behaviour and is
always available.

Failing
-------
Like the rest of the advisory layer: silently, in favour of the measurement. No key, no
network, a timeout, a malformed reply, an exhausted budget — all of them end with the
measured list, a ``used=False`` and a reason written for a person. The screen that shows
the problems never waits on this and never breaks without it.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app import config
from app.services.advisor import cache, gemini
from app.services.advisor.payload import build_payload
from app.services.advisor.prompt import (
    PROBLEMS_INSTRUCTION,
    PROBLEMS_SCHEMA,
    ProblemsProposal,
)
from app.services.glassbox import ColumnProfile
from app.services.problems import Problem

__all__ = ["ProblemsAdvice", "advise_problems"]


@dataclass
class ProblemsAdvice:
    """What came back, and what was done with it.

    ``problems`` is always a usable list: the measured one when nothing was adopted, the
    reworded one when something was. A caller never has to decide which to fall back to.
    """

    problems: list[Problem]
    used: bool = False
    reason: str = ""
    subject: str = ""
    #: One entry per returned wording, saying whether it was adopted and why not.
    decisions: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: int = 0
    model: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "used": self.used,
            "reason": self.reason,
            "subject": self.subject,
            "decisions": self.decisions,
            "latency_ms": self.latency_ms,
            "model": self.model,
        }


def _candidate_payload(problems: list[Problem]) -> list[dict[str, Any]]:
    """The candidate list as the advisor sees it.

    Only what it needs to reword an entry: which column, what kind of prediction, and
    the tool's own title so it can leave it alone when the name means nothing. The
    caveats are not sent — they are measured sentences about the user's data and the
    advisor has no business rewriting them.
    """
    return [
        {"target": problem.target, "kind": problem.kind, "current_title": problem.title}
        for problem in problems
    ]


def _parse(text: str) -> ProblemsProposal:
    try:
        return ProblemsProposal.model_validate(json.loads(text))
    except (json.JSONDecodeError, ValidationError, TypeError) as exc:
        raise gemini.GeminiError(
            f"the reply did not match the agreed shape: {exc}"
        ) from exc


def _clean(text: str, limit: int) -> str:
    """One line, no markdown, bounded. The advisor's text is rendered as plain text."""
    out = " ".join(str(text or "").split())
    out = out.replace("**", "").replace("`", "")
    return out[:limit].strip()


def _arbitrate(
    measured: list[Problem], proposal: ProblemsProposal
) -> tuple[list[Problem], list[dict[str, Any]], bool]:
    """Adopt the wording that holds up, in the advisor's order, and say what did not.

    The adopted list is rebuilt from the measured ``Problem`` objects, never from the
    reply: a kept entry is the measured problem with two strings replaced. That is what
    makes it impossible for an adopted wording to carry a changed target or task — those
    fields are never read from the reply at all, only compared against it.

    A measured problem the advisor did not mention is kept, at the end, with its own
    wording. Silence is not a vote to remove something the file supports.
    """
    by_target = {problem.target: problem for problem in measured}
    decisions: list[dict[str, Any]] = []
    ordered: list[Problem] = []
    seen: set[str] = set()

    for entry in proposal.problems:
        target = str(entry.target or "")
        problem = by_target.get(target)

        if problem is None:
            decisions.append({
                "target": target,
                "adopted": False,
                "why": (
                    "no column of that name can be a target in this file, so there was "
                    "nothing to reword"
                ),
            })
            continue
        if target in seen:
            decisions.append({
                "target": target,
                "adopted": False,
                "why": "already listed once; a column cannot be two problems",
            })
            continue
        if entry.kind != problem.kind:
            decisions.append({
                "target": target,
                "adopted": False,
                "why": (
                    f"proposed as {entry.kind.replace('_', ' ')} where the file measures "
                    f"{problem.kind.replace('_', ' ')}"
                ),
            })
            continue

        title = _clean(entry.title, 160)
        usefulness = _clean(entry.usefulness, 300)
        if not title:
            # Ordered as the advisor asked, worded as the tool measured. Mentioning a
            # problem without rewording it is a real and useful answer.
            ordered.append(problem)
            seen.add(target)
            decisions.append({
                "target": target,
                "adopted": False,
                "why": "returned no title, so the measured wording stands",
            })
            continue

        problem.title = title
        problem.usefulness = usefulness
        problem.provenance = "advisor"
        ordered.append(problem)
        seen.add(target)
        decisions.append({"target": target, "adopted": True, "why": "", "title": title})

    # Anything the advisor passed over keeps its place at the end, in measured order.
    for problem in measured:
        if problem.target not in seen:
            ordered.append(problem)

    adopted_any = any(decision.get("adopted") for decision in decisions)
    return ordered, decisions, adopted_any


def advise_problems(
    session: Session,
    *,
    dataset_id: str,
    frame: pd.DataFrame,
    profiles: dict[str, ColumnProfile],
    measured: list[Problem],
    filename: str = "",
    transport: Any = None,
) -> ProblemsAdvice:
    """Reword and reorder the candidate problems, or return them exactly as measured.

    Never raises. Every failure path returns the measured list with ``used=False`` and a
    reason a person can read, because this is a screen the user is already looking at —
    an exception here would turn "we could not reach the advisor" into "the upload
    failed".
    """
    if not measured:
        return ProblemsAdvice(problems=measured, reason="there are no problems to word")

    if not config.LLM_ENABLED:
        return ProblemsAdvice(
            problems=measured,
            reason=(
                "The advisory layer is switched off, so these are worded from the "
                "file's own column names."
            ),
        )

    can, why = gemini.available() if transport is None else (True, "")
    if not can:
        return ProblemsAdvice(
            problems=measured,
            reason=(
                f"{why} These are worded from the file's own column names, which is "
                "plainer but never wrong."
            ),
        )

    spent = cache.calls_for_dataset(session, dataset_id)
    if spent >= config.LLM_MAX_CALLS_PER_DATASET:
        return ProblemsAdvice(
            problems=measured,
            reason=(
                f"This dataset has used its {config.LLM_MAX_CALLS_PER_DATASET} advisory "
                "calls, so these are worded from the file's own column names."
            ),
            model=config.LLM_MODEL,
        )

    payload = build_payload(frame, profiles, filename=filename)
    # The candidate list goes in the payload rather than the instruction, so it is
    # covered by the same hash the cache keys on: a file whose candidates changed is a
    # different question and must be asked again.
    payload["candidate_problems"] = _candidate_payload(measured)
    digest = cache.payload_hash(payload)
    model = config.LLM_MODEL

    if config.LLM_CACHE_ENABLED:
        hit = cache.lookup(session, dataset_id, digest, model)
        if hit is not None and hit.response_payload:
            try:
                proposal = ProblemsProposal.model_validate(hit.response_payload)
            except ValidationError:
                proposal = None
            if proposal is not None:
                ordered, decisions, adopted = _arbitrate(measured, proposal)
                return ProblemsAdvice(
                    problems=ordered,
                    used=adopted,
                    reason=(
                        "Worded by the advisor, from an answer already given for this "
                        "exact file."
                        if adopted
                        else "The advisor had nothing to add to the measured wording."
                    ),
                    subject=_clean(proposal.subject, 300),
                    decisions=decisions,
                    model=model,
                )

    started = time.perf_counter()
    try:
        send = transport or (
            lambda body: gemini.call_gemini(
                body,
                model=model,
                instruction=PROBLEMS_INSTRUCTION,
                schema=PROBLEMS_SCHEMA,
            )
        )
        reply = send(payload)
        proposal = _parse(getattr(reply, "text", "") or "")
    except Exception as exc:  # noqa: BLE001 - every failure degrades the same way
        latency = int((time.perf_counter() - started) * 1000)
        cache.record_call(
            session,
            dataset_id=dataset_id,
            digest=digest,
            model=model,
            request_payload=payload,
            response_payload=None,
            decisions=[],
            prompt_tokens=0,
            response_tokens=0,
            latency_ms=latency,
            status="error",
            error=str(exc),
        )
        return ProblemsAdvice(
            problems=measured,
            reason=(
                f"The advisor could not be reached ({exc}), so these are worded from "
                "the file's own column names."
            ),
            latency_ms=latency,
            model=model,
        )

    latency = int((time.perf_counter() - started) * 1000)
    ordered, decisions, adopted = _arbitrate(measured, proposal)
    cache.record_call(
        session,
        dataset_id=dataset_id,
        digest=digest,
        model=model,
        request_payload=payload,
        response_payload=proposal.model_dump(),
        decisions=decisions,
        prompt_tokens=reply.prompt_tokens,
        response_tokens=reply.response_tokens,
        latency_ms=latency,
        status="ok",
        error=None,
    )

    return ProblemsAdvice(
        problems=ordered,
        used=adopted,
        reason=(
            "Worded by the advisor and checked against your file: every column named "
            "here is one the tool had already measured as a possible target."
            if adopted
            else "The advisor had nothing to add to the measured wording."
        ),
        subject=_clean(proposal.subject, 300),
        decisions=decisions,
        latency_ms=latency,
        model=model,
    )
