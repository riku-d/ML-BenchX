"""The Celery application.

Imported by the workers and, lazily, by the API when the Celery backend is in use. It
is deliberately thin: it configures a broker and a serializer and nothing else, because
everything a task actually does lives in :mod:`app.services.training_job`, where both
executors can reach it.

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
directories and has no redelivery guarantees worth the name. It is in here because being
able to *run* the parallel path on any machine is worth more than keeping the
configuration tidy.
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
    broker_transport_options=_transport_options(),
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
    task_routes={"mlbenchx.*": {"queue": "training"}},
    task_default_queue="training",
)

# Importing for the side effect of registering the tasks. Without this a worker started
# against this module has a broker, a backend and nothing to run.
celery.autodiscover_tasks(["app"], related_name="tasks", force=True)
