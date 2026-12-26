"""The Celery application.

Imported by the workers, and lazily by the API when it dispatches. It is deliberately
thin: it configures a broker and a serializer and nothing else, because everything a
task actually does lives in :mod:`app.services.training_job`.

**The serializer is JSON, not pickle.** Celery's pickle serializer would let a task
accept a fitted estimator directly and save the trip through storage that
:func:`app.services.jobs.put_fitted` makes. It would also mean that anything able to put
a message on the broker could execute arbitrary code in a worker, which is the standard
way a Celery deployment is compromised. The trip through storage is cheap; this is not
a trade worth making.

**The broker.** Redis is what a deployment uses, and the default. A machine with neither
Redis nor a container runtime can still run the whole thing on Kombu's filesystem
transport, which needs nothing installed::

    MLBENCHX_BROKER_URL="filesystem://" \\
    MLBENCHX_BROKER_FOLDER=/tmp/mlbenchx-broker \\
    MLBENCHX_RESULT_BACKEND="db+sqlite:////tmp/mlbenchx-results.db" \\
    .venv/bin/celery -A app.celery_app.celery worker --concurrency=3 --loglevel=info

That is a development convenience, not a recommendation: the filesystem transport polls
directories and has no redelivery guarantees worth the name. It matters more than it did
when there was a thread executor to fall back on, because now a developer with no broker
has no way to train at all.
"""

from __future__ import annotations

import os
from pathlib import Path

from celery import Celery

from app.config import BROKER_URL, CELERY_TASK_TIME_LIMIT, RESULT_BACKEND, TRAINING_CONCURRENCY

__all__ = ["celery"]


def _transport_options() -> dict[str, object]:
    """Folders for the filesystem transport, created on demand.

    Kombu's filesystem transport refuses to start if the folders are missing, and the
    error it gives does not say so plainly. Nothing here runs for a Redis broker.
    """
    if not BROKER_URL.startswith("filesystem://"):
        return {}
    root = Path(os.environ.get("MLBENCHX_BROKER_FOLDER", "/tmp/mlbenchx-broker"))
    inbox, processed, control = root / "queue", root / "processed", root / "control"
    for folder in (root, inbox, processed, control):
        folder.mkdir(parents=True, exist_ok=True)
    return {
        "data_folder_in": str(inbox),
        "data_folder_out": str(inbox),
        "processed_folder": str(processed),
        "store_processed": False,
        # Named explicitly because Kombu's default for it is the *relative* path
        # "control", which it creates in whatever directory the worker was started
        # from. Starting a worker from `backend/` put two exchange files in the
        # repository.
        "control_folder": str(control),
    }


celery = Celery("mlbenchx", broker=BROKER_URL, backend=RESULT_BACKEND)

celery.conf.update(
    # Data in, data out. See the module docstring.
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    result_expires=3600,
    # A fit that will not end must not hold a worker for ever. The family is reported as
    # a timeout and the other five still produce a leaderboard.
    task_time_limit=CELERY_TASK_TIME_LIMIT,
    task_soft_time_limit=max(CELERY_TASK_TIME_LIMIT - 30, 60),
    # One task at a time per process, taken when the process is free rather than dealt
    # out in advance: the six fits take very different lengths of time, and prefetching
    # would leave one worker holding three slow families while another sat idle.
    worker_prefetch_multiplier=1,
    task_acks_late=True,
    worker_concurrency=TRAINING_CONCURRENCY,
    # One queue, carrying two kinds of work: the six model fits, and — since runs moved
    # off the web process — the preprocessing runs themselves. The name is older than
    # the second of those and is kept because it is what a deployment's worker command
    # names; what it routes is every task this application has.
    #
    # The honest limitation: they compete. A worker busy with six fits is not preparing
    # anybody's data, so a long training job delays a run that would have taken a
    # second. Two queues and two worker pools is the fix, and it is a configuration
    # change rather than a code one — `-Q` already takes a list.
    task_routes={"mlbenchx.*": {"queue": "training"}},
    task_default_queue="training",
    # Bounded, and short. Celery's default publish policy retries three times with a
    # growing interval and, on a broker that is simply down, each attempt waits out its
    # own connection timeout first — so an API request that should have returned in
    # milliseconds instead hangs long enough to read as the application having frozen.
    # Failing in under a second lets `dispatch` say "the queue could not be reached",
    # which is both true and actionable. A broker that is up but momentarily busy is
    # still covered: three tries is plenty for that, and it is not the case worth
    # tuning for.
    broker_transport_options={**_transport_options(), "socket_timeout": 3},
    broker_connection_timeout=3,
    task_publish_retry_policy={
        "max_retries": 2,
        "interval_start": 0,
        "interval_step": 0.2,
        "interval_max": 0.5,
    },
    # The *result store*, which is a separate connection from the broker and the one
    # that actually hangs. A chord has to save its group before any task is published,
    # so a dead result store fails first — and Celery's default policy there is twenty
    # reconnects, which measured 19.2 seconds before raising. The request is supposed to
    # return in milliseconds; nineteen seconds of silence is indistinguishable from a
    # hung server. Two tries, then say so.
    result_backend_transport_options={
        "retry_policy": {
            "max_retries": 2,
            "interval_start": 0,
            "interval_step": 0.2,
            "interval_max": 0.5,
        },
    },
    redis_socket_connect_timeout=2,
    redis_socket_timeout=2,
    redis_retry_on_timeout=False,
)

# Importing for the side effect of registering the tasks. Without this a worker started
# against this module has a broker, a backend and nothing to run.
celery.autodiscover_tasks(["app"], related_name="tasks", force=True)
