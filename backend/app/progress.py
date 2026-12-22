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

Buffers, not a queue
--------------------
Each stream keeps its last :data:`~app.config.PROGRESS_BUFFER` events, so a client that
connects late — which is the normal case, since a run can finish before a browser has
opened its connection — is handed the whole story rather than whatever happened after it
arrived. It is also what makes ``Last-Event-ID`` resumption work after a dropped
connection.

Threads
-------
Events are emitted from the thread FastAPI runs the synchronous execute endpoint in, and
read from the event loop serving the stream. The lock below is what makes that safe. The
reader polls rather than waiting on a condition: a poll is a hundred milliseconds of
latency on a progress bar and about ten lines of code, where handing an event across
threads into a running event loop is neither.

Memory
------
Streams are capped in number as well as in length, and the oldest is dropped when the cap
is reached. Without that, a long-lived server would accumulate one buffer per run it had
ever executed — a slow leak that nothing would notice until it mattered.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque
from typing import Any, Iterable, Sequence

from app.config import PROGRESS_BUFFER, PROGRESS_MAX_STREAMS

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


class _Stream:
    """One subscriber-visible sequence of events."""

    __slots__ = ("events", "next_seq", "done")

    def __init__(self) -> None:
        self.events: deque[dict[str, Any]] = deque(maxlen=PROGRESS_BUFFER)
        self.next_seq = 0
        self.done = False


_lock = threading.Lock()
_streams: "OrderedDict[str, _Stream]" = OrderedDict()


def _stream(stream_id: str) -> _Stream:
    """The buffer for ``stream_id``, creating it and evicting the oldest if needed.

    Called with the lock held.
    """
    existing = _streams.get(stream_id)
    if existing is not None:
        _streams.move_to_end(stream_id)
        return existing
    created = _Stream()
    _streams[stream_id] = created
    while len(_streams) > PROGRESS_MAX_STREAMS:
        _streams.popitem(last=False)
    return created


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
    if not stream_ids:
        return
    terminal = event.get("phase") == "run" and event.get("state") in {"finished", "failed"}
    with _lock:
        for stream_id in stream_ids:
            if not stream_id:
                continue
            stream = _stream(stream_id)
            stream.next_seq += 1
            stream.events.append({**event, "seq": stream.next_seq})
            if terminal:
                stream.done = True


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
    with _lock:
        stream = _streams.get(stream_id)
        if stream is None:
            return []
        _streams.move_to_end(stream_id)
        return [event for event in stream.events if event["seq"] > after_seq]


def is_done(stream_id: str) -> bool:
    """Whether this stream has seen its terminal event."""
    with _lock:
        stream = _streams.get(stream_id)
        return bool(stream and stream.done)


def known_streams() -> Iterable[str]:
    """Every stream currently buffered. For tests and the health counters."""
    with _lock:
        return list(_streams)


def reset() -> None:
    """Forget everything. For tests, which must not see each other's events."""
    with _lock:
        _streams.clear()
