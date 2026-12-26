"""A training job: its scratch space, its narration, and the two ways it can run.

Six models used to be fitted inside one HTTP request, in this process, in threads. They
can now be fitted by Celery workers instead, and two things that were free stop being
free the moment the work leaves this process.

**The fitted estimator.** The leaderboard is JSON and crosses a broker happily. The
fitted estimator does not: it is a live Python object, and the one that wins has to be
read again afterwards to be explained. So each worker writes its estimator to storage
and returns a key, and whichever process assembles the report loads the winner back.
See :func:`put_fitted`.

**The narration.** :mod:`app.progress` keeps events in a ring buffer in memory, which is
right for preprocessing — one process, one request, produced and consumed in the same
place. A worker writing to that buffer would be writing where nobody can read. So
training events go to a table, which every process can already reach whatever the broker
is, and which still holds the job's story after a restart.

The two executors — threads here, or Celery workers — produce the same job rows, the
same events and the same artifacts. That is the point of this module: the thread path is
not a degraded mode kept alive out of politeness, it is the one that works on a machine
with nothing installed, and it has to stay honest.
"""

from __future__ import annotations

import io
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Sequence

import joblib
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db import Run, TrainingEvent, TrainingJob
from app.storage import get_storage

__all__ = [
    "JobError",
    "TRAIN_PHASES",
    "create_job",
    "scratch_key",
    "put_fitted",
    "load_fitted",
    "discard_scratch",
    "record",
    "events_since",
    "job_view",
    "as_utc",
    "mark_running",
    "mark_finished",
    "mark_failed",
]


class JobError(Exception):
    """A job could not be started, or its scratch could not be read."""


def _iso(moment: datetime | None) -> str | None:
    """A timestamp the browser can read, always carrying its zone."""
    aware = as_utc(moment)
    return aware.isoformat() if aware else None


#: The phases a training job reports. Separate from the preprocessing vocabulary in
#: :data:`app.progress.PREPROCESS_PHASES` because they describe different work; they
#: share the event *shape* so one renderer can read both.
TRAIN_PHASES: frozenset[str] = frozenset(
    # `reuse` is a phase of its own rather than a kind of `assemble`, because it is the
    # one phase that reports work *not* happening. A reader scanning the narration for
    # why a job finished in 40 ms should find a line that says so.
    {"job", "queued", "fit", "score", "baseline", "assemble", "explain", "reuse"}
)

#: How many scratch objects one job may leave behind: an estimator and a background
#: frame per family. Bounded so a leak is visible rather than gradual.
_SCRATCH_KINDS = ("model", "frame")


# --------------------------------------------------------------------------------------
# Scratch space
# --------------------------------------------------------------------------------------


def scratch_key(job_id: str, family: str, kind: str) -> str:
    """Where one worker leaves something for whoever assembles the report.

    Deliberately **not** :func:`app.services.planning.artifact_key`. That function looks
    its name up in ``ARTIFACT_NAMES``, which is also the allow-list the public download
    route serves from — anything reachable through it is, by construction, something a
    user may fetch. A pickled estimator is not that. It lives under its own prefix, has
    no route, and is deleted when the job that made it is done.
    """
    if kind not in _SCRATCH_KINDS:
        raise JobError(f"There is no scratch object called {kind!r}.")
    if not job_id.isalnum() or not family.replace("_", "").isalnum():
        raise JobError("A scratch key is built from a job id and a family name.")
    return f"scratch/{job_id}/{family}.{kind}"


def put_fitted(job_id: str, family: str, model: Any, frame: pd.DataFrame | None) -> dict[str, str]:
    """Store one family's fitted estimator, and the rows it was fitted on.

    The frame goes with the model because SHAP needs a background sample, and the right
    background is the data this estimator actually saw — which, for a family that was
    capped and subsampled, is not the full training fold.
    """
    storage = get_storage()
    written: dict[str, str] = {}

    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    key = scratch_key(job_id, family, "model")
    storage.put(key, buffer.getvalue())
    written["model"] = key

    if frame is not None:
        parquet = io.BytesIO()
        frame.columns = [str(column) for column in frame.columns]
        frame.to_parquet(parquet, index=True)
        key = scratch_key(job_id, family, "frame")
        storage.put(key, parquet.getvalue())
        written["frame"] = key

    return written


def load_fitted(job_id: str, family: str) -> tuple[Any, pd.DataFrame | None]:
    """Read back what :func:`put_fitted` wrote.

    ``joblib.load`` unpickles, which is to say it executes what it reads. That is safe
    *here* and only here: the bytes were written minutes ago by this application's own
    worker, into storage this application owns, under a key no request can influence.
    Nothing user-supplied reaches this path. If scratch ever becomes writable by
    anything else, this stops being true and the estimator has to cross as data instead.
    """
    storage = get_storage()
    try:
        model = joblib.load(io.BytesIO(storage.get(scratch_key(job_id, family, "model"))))
    except Exception as exc:
        raise JobError(f"The fitted {family} model could not be read back: {exc}") from exc

    frame: pd.DataFrame | None = None
    try:
        frame = pd.read_parquet(io.BytesIO(storage.get(scratch_key(job_id, family, "frame"))))
    except Exception:
        # The background sample is an optimisation for the explanation, not a
        # requirement: `explain_model` falls back to the training fold.
        frame = None
    return model, frame


def discard_scratch(job_id: str, families: Sequence[str]) -> int:
    """Delete everything a job left in scratch. Returns how many objects went.

    Called whatever the outcome. Six pickled forests per job is not a rounding error,
    and a failed job has no more claim on the disk than a successful one.
    """
    storage = get_storage()
    removed = 0
    for family in families:
        for kind in _SCRATCH_KINDS:
            try:
                storage.delete(scratch_key(job_id, family, kind))
                removed += 1
            except Exception:
                # Already gone, or never written — a family that failed to fit has no
                # model. Nothing to report: this is cleanup, not a transaction.
                continue
    return removed


# --------------------------------------------------------------------------------------
# The job row
# --------------------------------------------------------------------------------------


def create_job(session: Session, run: Run, backend: str) -> TrainingJob:
    """Open a job against one run, queued and not yet started."""
    job = TrainingJob(
        id=uuid.uuid4().hex,
        run_id=run.id,
        status="queued",
        backend=backend,
    )
    session.add(job)
    session.flush()
    return job


def mark_running(session: Session, job: TrainingJob, dispatch_id: str | None = None) -> None:
    job.status = "running"
    job.started_at = datetime.now(timezone.utc)
    if dispatch_id:
        job.dispatch_id = dispatch_id
    session.flush()


def mark_finished(session: Session, job: TrainingJob, duration_ms: int) -> None:
    job.status = "succeeded"
    job.completed_at = datetime.now(timezone.utc)
    job.duration_ms = duration_ms
    session.flush()


def mark_failed(session: Session, job: TrainingJob, exc: BaseException) -> None:
    job.status = "failed"
    job.completed_at = datetime.now(timezone.utc)
    job.error = {
        # The message only. A traceback names filesystem paths and library internals,
        # and this field is served to the browser.
        "type": type(exc).__name__,
        "message": str(exc)[:2000],
    }
    session.flush()


def as_utc(moment: datetime | None) -> datetime | None:
    """Attach UTC to a timestamp that came back from the database without it.

    SQLAlchemy writes an aware datetime, and SQLite — which has no timestamp type —
    hands it back naive. Python then reads a naive datetime as **local time**, so
    ``.timestamp()`` on it is wrong by the machine's UTC offset. That is not an abstract
    risk: it first showed up here as a training job that took 19,800,330 ms, which is
    five and a half hours, which is exactly this machine's offset from UTC.
    """
    if moment is None:
        return None
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)


def job_view(job: TrainingJob) -> dict[str, Any]:
    """The job as the API serves it."""
    return {
        "id": job.id,
        "run_id": job.run_id,
        "status": job.status,
        "backend": job.backend,
        "dispatch_id": job.dispatch_id,
        "created_at": _iso(job.created_at),
        "started_at": _iso(job.started_at),
        "completed_at": _iso(job.completed_at),
        "duration_ms": job.duration_ms,
        "error": job.error,
    }


# --------------------------------------------------------------------------------------
# The narration
# --------------------------------------------------------------------------------------

#: How many times to retry a sequence number two writers chose at once.
_SEQ_ATTEMPTS = 8


def record(session: Session, job_id: str, event: dict[str, Any]) -> dict[str, Any]:
    """Append one event to a job's narration, and return it with its sequence number.

    Six workers narrate one job at the same time, so two of them can read the same
    ``max(seq)`` and try to write the same number. The unique constraint on
    ``(job_id, seq)`` is what makes that a collision rather than a silent overwrite, and
    this retries against it. Taking a lock instead would serialise six workers behind
    one row for the length of a fit.

    The sequence only has to be monotonic and gapless, not ordered by the instant the
    work happened — each event carries its own ``at`` for that, and under Celery the
    order events are *written* in is the order they finished, which is the order a
    reader wants anyway.
    """
    for attempt in range(_SEQ_ATTEMPTS):
        highest = session.scalar(
            select(func.max(TrainingEvent.seq)).where(TrainingEvent.job_id == job_id)
        )
        numbered = {**event, "seq": int(highest or 0) + 1}
        row = TrainingEvent(
            id=uuid.uuid4().hex,
            job_id=job_id,
            seq=numbered["seq"],
            event=numbered,
        )
        session.add(row)
        try:
            session.flush()
            return numbered
        except IntegrityError:
            session.rollback()
            if attempt == _SEQ_ATTEMPTS - 1:
                raise
    raise JobError("Could not find a free sequence number for this event.")


def events_since(session: Session, job_id: str, after: int = 0) -> list[dict[str, Any]]:
    """A job's events after ``after``, oldest first."""
    rows = session.scalars(
        select(TrainingEvent)
        .where(TrainingEvent.job_id == job_id, TrainingEvent.seq > after)
        .order_by(TrainingEvent.seq)
    ).all()
    return [row.event for row in rows]


def event(
    *,
    phase: str,
    subject: str,
    state: str,
    fact: str,
    evidence: dict[str, Any] | None = None,
    progress: dict[str, int] | None = None,
    at: float | None = None,
) -> dict[str, Any]:
    """Build one training event in the shape :mod:`app.progress` defines.

    Same fields, same meanings, so one component in the browser can render a run and a
    training job without knowing which it is looking at.
    """
    import time

    if phase not in TRAIN_PHASES:
        raise JobError(f"{phase!r} is not a training phase.")
    return {
        "at": at if at is not None else time.time(),
        "scope": "train",
        "phase": phase,
        "subject": subject,
        "state": state,
        "fact": fact,
        "evidence": evidence or {},
        "progress": progress,
    }


def is_terminal(one: dict[str, Any]) -> bool:
    """Whether this event ends the job's stream."""
    return one.get("phase") == "job" and one.get("state") in {"finished", "failed"}


def _json_safe(value: Any) -> Any:
    """Round-trip through JSON, so a numpy scalar cannot reach a JSON column."""
    return json.loads(json.dumps(value, default=str))
