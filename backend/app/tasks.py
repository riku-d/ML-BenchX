"""The Celery tasks, and the chord that arranges them.

Thin on purpose. Each task below is a few lines around a function in
:mod:`app.services.training_job`, which is the same function the thread path calls, so
"what a training job does" has one definition and "where it runs" has two.

The shape is §B2's: a group of six fits, and a callback that runs once they have all
reported. A chord rather than a chain because the six do not depend on each other, and
rather than a bare group because something has to rank them afterwards and the broker
is better at noticing they are all done than a poll loop would be.
"""

from __future__ import annotations

from typing import Any

from celery import chord
from kombu.exceptions import KombuError

from app.celery_app import celery
from app.services import training
from app.services.training_job import finish_job, fit_part

__all__ = ["fit_family_task", "finish_job_task", "QueueUnavailable", "dispatch_chord"]


@celery.task(name="mlbenchx.fit_family", bind=True, ignore_result=False)
def fit_family_task(self, job_id: str, run_id: str, family: str) -> dict[str, Any]:
    """Fit and score one family in this worker, and return a JSON-safe part.

    No retry. A family that fails has a reason recorded against it and a row in the
    leaderboard saying so, which is the honest outcome — retrying a
    `ValueError: Input contains NaN` three times produces the same error three times
    and delays the other five results while it does.
    """
    return fit_part(job_id, run_id, family)


@celery.task(name="mlbenchx.finish_job", bind=True, ignore_result=False)
def finish_job_task(self, parts: list[dict[str, Any]], job_id: str, run_id: str) -> dict[str, Any]:
    """Rank what the six workers produced, explain the winner, store the artifacts.

    Celery passes the group's results as the first argument, which is why the job and
    run ids come after it.
    """
    return finish_job(job_id, run_id, parts)


class QueueUnavailable(RuntimeError):
    """The work could not be handed to the workers.

    A boundary type, so the caller can tell "the queue is not there" apart from a bug in
    its own code without catching :class:`Exception`. It is needed because the failure
    arrives in several shapes and none of them is distinctive: a dead broker raises
    Kombu's :class:`OperationalError`, while a dead *result store* — which a chord
    touches first, since it must save its group before publishing anything — surfaces as
    a bare ``RuntimeError`` reading "Retry limit exceeded while trying to reconnect to
    the Celery result store backend". Catching ``RuntimeError`` at the call site would
    swallow real bugs; translating here does not.
    """


def dispatch_chord(job_id: str, run_id: str) -> str:
    """Put the six fits on the queue with a callback, and return the chord's id.

    Raises :class:`QueueUnavailable` if the broker or the result store cannot be
    reached. Nothing has been queued when that happens: the group is saved before the
    first task is published, so this fails whole rather than halfway.
    """
    header = [
        fit_family_task.s(job_id, run_id, family) for family in training.FAMILIES
    ]
    try:
        result = chord(header)(finish_job_task.s(job_id, run_id))
    except (KombuError, OSError, RuntimeError) as exc:
        raise QueueUnavailable(str(exc) or type(exc).__name__) from exc
    return str(result.id)
