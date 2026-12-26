"""What a run is doing, while it is doing it.

The step log in §5 is the record of a finished run. This is the same information while
the run is still happening, so an interface can show the work rather than a spinner.

One source, two renderings
--------------------------
Every event here is built by :func:`from_log_record` out of a §5 log record, at the
moment :func:`app.runner._record` appends it. Nothing is written twice and nothing is
rephrased: the sentence a reader sees move past during the run is the same string the
log shows afterwards, because it is the same string. An animation that narrated the run
from its own vocabulary would be a second description of the same events, free to drift
from the first, and the drift would be invisible — the log would look right and the
animation would look right, and only someone comparing them line by line would find it.
``tests/test_progress_stream.py`` is that someone.

A log, not a queue
------------------
Each stream keeps its last :data:`~app.config.PROGRESS_BUFFER` events, so a client that
connects late — which is the normal case, since a run can finish before a browser has
opened its connection — is handed the whole story rather than whatever happened after it
arrived. It is also what makes ``Last-Event-ID`` resumption work after a dropped
connection.

Across processes
----------------
This was a ring buffer in memory, guarded by a lock, and that was the right shape while
a run happened inside the request that asked for it: one process produced the events and
the same process served them. Runs are queued to Celery workers now. A worker has its
own memory, so the buffer was written in one process and read in another — which is to
say never read, and silently: the stage strip simply stopped moving while the run itself
worked perfectly.

So the store is :class:`~app.db.ProgressEvent`, a table, which is what the training
events table already does for the same reason. The functions below kept their exact
signatures through that change, because every caller was already asking the right
questions — "everything after this sequence number", "is this finished" — and only the
answers had to come from somewhere else.

The reader still polls rather than waiting on a condition: a poll is a hundred
milliseconds of latency on a progress bar and about ten lines of code.

Bounded
-------
Two ways, both swept on a throttle rather than on every event, because a sweep is a
query and the write path runs once per column. Each stream keeps its last
``PROGRESS_BUFFER`` events; events older than ``PROGRESS_TTL_SECONDS`` go entirely, as
do the oldest streams past ``PROGRESS_MAX_STREAMS``. Nothing here is the record of a run
— the §5 log artifact is, and the run writes it — so none of it is worth keeping once
the run is over and read.
"""

from __future__ import annotations

import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Sequence

from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError

from app.config import PROGRESS_BUFFER, PROGRESS_MAX_STREAMS, PROGRESS_TTL_SECONDS

__all__ = [
    "PREPROCESS_PHASES",
    "emit",
    "from_log_record",
    "publish_log_record",
    "since",
    "is_done",
    "known_streams",
    "reset",
]


#: The phases a preprocessing run can report.
#:
#: Wider than the illustrative list in the master prompt's §C1, which named
#: ``split|repair|impute|encode|scale|verify|fit|score|assemble|explain``. Three of those
#: describe training and arrive with the worker (``score``, ``assemble``, ``explain``);
#: ``scale`` is never a per-column event here because scaling is a global option applied
#: inside the fitted pipeline, so it is reported by ``fit``. Against that, a plan drops
#: columns, keeps columns and derives date parts, and those are three of the commonest
#: things a reader watches happen — naming them ``encode`` would have been a tidier list
#: and a less true one.
PREPROCESS_PHASES: frozenset[str] = frozenset(
    {
        "run", "repair", "split", "impute", "encode", "derive", "drop", "keep",
        "fit", "check", "verify", "assemble",
    }
)

#: ``stage`` in a §5 record, where it maps to a phase on its own.
_STAGE_PHASE: dict[str, str] = {
    "prepare": "repair",
    "split": "split",
    "fit": "fit",
    "checks": "check",
    "verify": "verify",
}

#: ``action`` prefixes, for the per-column stage where the action is what happened.
_ACTION_PHASE: tuple[tuple[str, str], ...] = (
    ("impute_", "impute"),
    ("encode_", "encode"),
    ("datetime_", "derive"),
    ("drop", "drop"),
)


#: How many times a writer retries a sequence number another writer took first. One
#: stream normally has one writer, so this is a guard rather than a hot path — but a run
#: publishes to its own id *and* to a client's token, and nothing stops two clients
#: naming the same token.
_SEQ_ATTEMPTS = 5

#: Seconds between sweeps. The write path runs once per column, and a sweep is three
#: queries; doing it on every event would cost more than the events do.
_SWEEP_EVERY = 60.0

#: Trim a stream back to ``PROGRESS_BUFFER`` every this many events, rather than on
#: every one. The bound a reader is promised is "a stream does not grow without end",
#: and holding to it exactly would mean a DELETE per column for no benefit — the extra
#: rows between trims are tens, not thousands.
_TRIM_EVERY = 50

_sweep_lock = threading.Lock()
_swept_at = 0.0


def _rows():
    """The model and a session factory, imported late.

    ``app.db`` imports configuration that imports this module's siblings, and importing
    it at module scope makes a cycle. It is also what keeps this module importable by
    anything that only wants :func:`from_log_record`.
    """
    from app.db import ProgressEvent, SessionLocal

    return ProgressEvent, SessionLocal


def _sweep(session, ProgressEvent) -> None:
    """Drop what nobody can still want, at most once every ``_SWEEP_EVERY`` seconds."""
    global _swept_at
    now = time.time()
    with _sweep_lock:
        if now - _swept_at < _SWEEP_EVERY:
            return
        _swept_at = now

    cutoff = datetime.now(timezone.utc) - timedelta(seconds=PROGRESS_TTL_SECONDS)
    session.execute(delete(ProgressEvent).where(ProgressEvent.created_at < cutoff))

    # The oldest streams past the cap, by their most recent event — so the stream being
    # written to right now is always among the ones kept.
    ranked = (
        select(ProgressEvent.stream_id)
        .group_by(ProgressEvent.stream_id)
        .order_by(func.max(ProgressEvent.created_at).desc())
        .offset(PROGRESS_MAX_STREAMS)
    )
    stale = list(session.scalars(ranked))
    if stale:
        session.execute(delete(ProgressEvent).where(ProgressEvent.stream_id.in_(stale)))
    session.commit()


def phase_of(stage: str, action: str) -> str:
    """Which phase a §5 record belongs to.

    The record says what stage it is in and what action it took; the phase is the one of
    those two that a reader watching would name. For everything but the per-column stage
    that is the stage. For a column it is the action, because "columns" is not a thing
    happening — filling a gap is.
    """
    direct = _STAGE_PHASE.get(stage)
    if direct is not None:
        return direct
    for prefix, phase in _ACTION_PHASE:
        if action.startswith(prefix):
            return phase
    return "keep"


def from_log_record(record: dict[str, Any], progress: dict[str, int] | None = None) -> dict[str, Any]:
    """Build the event for one §5 log record.

    ``fact`` is the record's own ``reason`` — the sentence the planner derived from the
    data — rather than anything written here. That is the whole point: see the module
    docstring.
    """
    column = record.get("column") or ""
    return {
        "at": time.time(),
        "scope": "preprocess",
        "phase": phase_of(str(record.get("stage", "")), str(record.get("action", ""))),
        "subject": column or str(record.get("step", "")),
        "state": "finished",
        "fact": str(record.get("reason", "")),
        "evidence": {
            "before": record.get("before", {}),
            "after": record.get("after", {}),
            "params": record.get("params", {}),
            "severity": record.get("severity", "info"),
            "overridden": bool(record.get("overridden", False)),
            "log_seq": record.get("seq"),
        },
        "progress": progress,
    }


def emit(stream_ids: Sequence[str], event: dict[str, Any]) -> None:
    """Append ``event`` to every named stream.

    Each stream numbers its own copy, because ``seq`` is what a client resumes from and
    two clients watching the same run through different ids must each see a contiguous
    run of numbers.
    """
    wanted = [one for one in dict.fromkeys(stream_ids) if one]
    if not wanted:
        return
    terminal = event.get("phase") == "run" and event.get("state") in {"finished", "failed"}

    ProgressEvent, SessionLocal = _rows()
    session = SessionLocal()
    try:
        for stream_id in wanted:
            for _ in range(_SEQ_ATTEMPTS):
                highest = session.scalar(
                    select(func.max(ProgressEvent.seq)).where(
                        ProgressEvent.stream_id == stream_id
                    )
                )
                seq = int(highest or 0) + 1
                session.add(
                    ProgressEvent(
                        id=uuid.uuid4().hex,
                        stream_id=stream_id,
                        seq=seq,
                        terminal=terminal,
                        event={**event, "seq": seq},
                    )
                )
                try:
                    session.commit()
                except IntegrityError:
                    # Someone else took this number. Read it again and go round.
                    session.rollback()
                    continue
                if seq > PROGRESS_BUFFER and seq % _TRIM_EVERY == 0:
                    session.execute(
                        delete(ProgressEvent).where(
                            ProgressEvent.stream_id == stream_id,
                            ProgressEvent.seq <= seq - PROGRESS_BUFFER,
                        )
                    )
                    session.commit()
                break
        _sweep(session, ProgressEvent)
    finally:
        session.close()


def publish_log_record(
    stream_ids: Sequence[str],
    record: dict[str, Any],
    progress: dict[str, int] | None = None,
) -> None:
    """Emit the event for a §5 log record. The seam `app.runner._record` calls."""
    if not stream_ids:
        return
    emit(stream_ids, from_log_record(record, progress))


def since(stream_id: str, after_seq: int = 0) -> list[dict[str, Any]]:
    """Events after ``after_seq``, oldest first.

    An unknown stream is empty rather than an error: a client is allowed to connect
    before the work that will fill it has started, which is the only way to watch a
    synchronous run from its beginning.
    """
    ProgressEvent, SessionLocal = _rows()
    session = SessionLocal()
    try:
        rows = session.scalars(
            select(ProgressEvent)
            .where(ProgressEvent.stream_id == stream_id, ProgressEvent.seq > after_seq)
            .order_by(ProgressEvent.seq)
        )
        return [row.event for row in rows]
    finally:
        session.close()


def is_done(stream_id: str) -> bool:
    """Whether this stream has seen its terminal event."""
    ProgressEvent, SessionLocal = _rows()
    session = SessionLocal()
    try:
        found = session.scalar(
            select(ProgressEvent.id)
            .where(ProgressEvent.stream_id == stream_id, ProgressEvent.terminal.is_(True))
            .limit(1)
        )
        return found is not None
    finally:
        session.close()


def known_streams() -> Iterable[str]:
    """Every stream currently buffered. For tests and the health counters."""
    ProgressEvent, SessionLocal = _rows()
    session = SessionLocal()
    try:
        return list(session.scalars(select(ProgressEvent.stream_id).distinct()))
    finally:
        session.close()


def reset() -> None:
    """Forget everything. For tests, which must not see each other's events."""
    global _swept_at
    ProgressEvent, SessionLocal = _rows()
    session = SessionLocal()
    try:
        session.execute(delete(ProgressEvent))
        session.commit()
    finally:
        session.close()
    with _sweep_lock:
        _swept_at = 0.0
