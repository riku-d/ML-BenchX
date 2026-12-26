"""Training as a job on the Celery workers.

There used to be two executors and this file's central claim was that you could not
tell them apart from their results. One of them is gone: training is Celery's alone now
that the application is multi-user, because the in-process path put six fits inside the
process answering HTTP. What survives is everything that was never about the choice —
that a job is a resource you can watch, replay and list, that every family is named
whatever became of it, and that the events arrive in a shape the interface can read.

Celery runs eagerly throughout the suite (see the autouse fixture in ``conftest.py``):
the tasks execute in-process, synchronously. That exercises the task graph, the chord's
shape and the arguments, and does **not** exercise a broker. The real thing was run
against worker processes by hand; this is the part that can live in a suite with
nothing installed.

Every job started here passes ``force``, which switches off Stage 8's reuse. These tests
share one run, so the first of them to train would fill the cache and every later one
would be answered from it — and a test that asserts something about training would then
be asserting it about a database lookup. Reuse has its own file, ``test_reuse.py``,
where it is the subject rather than an interference.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.db import SessionLocal, TrainingEvent, TrainingJob
from app.main import app
from app.services import jobs, training
from app.storage import StorageError, get_storage

FIXTURES = Path(__file__).parent / "fixtures"
TITANIC = FIXTURES / "titanic.csv"


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def run(client) -> dict:
    with TITANIC.open("rb") as handle:
        dataset = client.post(
            "/api/datasets", files={"file": ("titanic.csv", handle, "text/csv")}
        ).json()
    plan = client.post(
        f"/api/datasets/{dataset['id']}/plan", json={"goal": "predict Survived"}
    ).json()
    executed = client.post(f"/api/plans/{plan['id']}/run").json()
    assert executed["status"] == "succeeded", executed
    return executed


def wait_for(client, job_id: str, seconds: float = 90.0) -> dict:
    """Poll a job until it stops. The thread path runs off-request, so this is the wait."""
    deadline = time.time() + seconds
    while time.time() < deadline:
        state = client.get(f"/api/training-jobs/{job_id}").json()
        if state["status"] in {"succeeded", "failed"}:
            return state
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} did not finish in {seconds}s")


def stream(client, job_id: str, after: int = 0) -> list[dict]:
    headers = {"Last-Event-ID": str(after)} if after else {}
    body = client.get(f"/api/training-jobs/{job_id}/stream", headers=headers).text
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]


# --------------------------------------------------------------------------------------
# The claim
# --------------------------------------------------------------------------------------


def test_every_family_is_fitted_and_scored(client, run) -> None:
    """Six families in, six rows out, each with a number or a reason it has none."""
    job = client.post(
        f"/api/runs/{run['id']}/training-jobs", json={"force": True}
    ).json()
    assert wait_for(client, job["id"])["status"] == "succeeded"

    models = client.get(f"/api/runs/{run['id']}/models").json()
    assert {row["family"] for row in models["models"]} == set(training.FAMILIES)
    assert models["concurrency"]["executor"] == "celery"

    scored = {
        row["family"]: row["primary_metric_value"]
        for row in models["models"]
        if row["status"] == "succeeded"
    }
    assert len(scored) >= 1
    assert all(value is not None for value in scored.values())


def test_a_job_narrates_itself(client, run) -> None:
    job = client.post(
        f"/api/runs/{run['id']}/training-jobs", json={"force": True}
    ).json()
    wait_for(client, job["id"])
    events = stream(client, job["id"])

    phases = {event["phase"] for event in events}
    assert {event["scope"] for event in events} == {"train"}
    assert phases <= jobs.TRAIN_PHASES
    # The queue is named, because there is one.
    assert "queued" in phases
    assert {"fit", "score", "assemble", "baseline", "job"} <= phases
    # Every family is named, whatever became of it.
    named = {e["subject"] for e in events if e["phase"] == "score"}
    assert named == set(training.FAMILIES)
    assert events[-1]["phase"] == "job"
    assert events[-1]["state"] in {"finished", "failed"}


# --------------------------------------------------------------------------------------
# The job resource
# --------------------------------------------------------------------------------------


def test_the_post_hands_back_a_job_to_watch(client, run) -> None:
    """The POST's answer is a job resource, not a leaderboard — that is the point.

    Against real workers this returns while the six fits are still going, which is what
    lets the interface open the stream and show them arriving. Eagerly it cannot: the
    chord completes inside the dispatch call, so the status here is already terminal.
    What is still worth asserting, and is the same either way, is that the POST names a
    job, says which executor has it, and that the job can be fetched and streamed.
    """
    job = client.post(
        f"/api/runs/{run['id']}/training-jobs", json={"force": True}
    ).json()
    assert job["backend"] == "celery"
    assert job["id"]
    assert client.get(f"/api/training-jobs/{job['id']}").status_code == 200
    assert client.get(f"/api/training-jobs/{job['id']}/stream").status_code == 200
    wait_for(client, job["id"])


def test_a_finished_job_replays_and_closes(client, run) -> None:
    job = client.post(f"/api/runs/{run['id']}/training-jobs", json={"force": True}).json()
    wait_for(client, job["id"])
    first = stream(client, job["id"])
    assert first == stream(client, job["id"])
    resumed = stream(client, job["id"], after=3)
    assert [e["seq"] for e in resumed] == [e["seq"] for e in first if e["seq"] > 3]


def test_a_jobs_duration_is_a_duration(client, run) -> None:
    """Guarding a real bug: SQLite hands timestamps back naive, and Python reads a naive
    datetime as local time. The first measured job reported 19,800,330 ms — five and a
    half hours, this machine's offset from UTC."""
    job = client.post(f"/api/runs/{run['id']}/training-jobs", json={"force": True}).json()
    finished = wait_for(client, job["id"])
    assert 0 < finished["duration_ms"] < 300_000, finished
    assert finished["started_at"].endswith("+00:00")


def test_jobs_are_listed_for_their_run(client, run) -> None:
    for _ in range(2):
        job = client.post(
            f"/api/runs/{run['id']}/training-jobs", json={"force": True}
        ).json()
        wait_for(client, job["id"])
    listed = client.get(f"/api/runs/{run['id']}/training-jobs").json()
    assert len(listed["jobs"]) == 2
    assert all(one["status"] == "succeeded" for one in listed["jobs"])


def test_an_unfinished_run_cannot_be_trained(client) -> None:
    with TITANIC.open("rb") as handle:
        dataset = client.post(
            "/api/datasets", files={"file": ("titanic.csv", handle, "text/csv")}
        ).json()
    assert client.post(f"/api/runs/{dataset['id']}/training-jobs").status_code == 404
    assert client.get("/api/training-jobs/nope").status_code == 404
    assert client.get("/api/training-jobs/nope/stream").status_code == 404


def test_an_unknown_backend_is_refused(client, run) -> None:
    response = client.post(
        f"/api/runs/{run['id']}/training-jobs", json={"force": True, "backend": "magic"}
    )
    assert response.status_code == 400
    assert "magic" in response.json()["message"]


def test_the_removed_thread_executor_is_refused_by_name(client, run) -> None:
    """A client still asking for 'threads' is told it is gone, not quietly given Celery.

    Silently honouring it would be the worse failure: the caller would believe the work
    was happening in-process, and the one observable difference — that it no longer
    is — is exactly what they were asking about.
    """
    response = client.post(
        f"/api/runs/{run['id']}/training-jobs", json={"force": True, "backend": "threads"}
    )
    assert response.status_code == 400
    message = response.json()["message"]
    assert "threads" in message and "celery" in message.lower()


def test_a_dead_queue_is_translated_at_the_boundary() -> None:
    """Every shape of "the queue is not there" becomes one type.

    This is not tidiness. A dead broker raises Kombu's `OperationalError`, but a dead
    *result store* — which a chord touches first, because it must save its group before
    publishing anything — surfaces as a bare `RuntimeError`. Measured against a stopped
    Redis, that was the one that actually fired, after 19.2 seconds of reconnects.
    Catching `RuntimeError` at the call site would swallow real bugs, so the translation
    happens here instead.
    """
    from kombu.exceptions import OperationalError

    from app import tasks

    for raised in (
        OperationalError("broker is down"),
        RuntimeError("Retry limit exceeded while trying to reconnect to the Celery "
                     "result store backend."),
        OSError("connection refused"),
    ):
        def explode(*_a, **_k):
            raise raised

        original = tasks.chord
        tasks.chord = explode
        try:
            with pytest.raises(tasks.QueueUnavailable):
                tasks.dispatch_chord("job", "run")
        finally:
            tasks.chord = original


def test_an_unreachable_queue_is_reported_not_hung_on(client, run, monkeypatch) -> None:
    """With no in-process fallback left, a dead queue must fail loudly and quickly.

    The job is marked failed rather than left open, because a queue that is down will
    not come up because a row is waiting for it, and this codebase has already been
    bitten once by a job that read "running" for ever.
    """
    from app import tasks

    def refuse(*_args, **_kwargs):
        raise tasks.QueueUnavailable("nothing is listening")

    monkeypatch.setattr(tasks, "dispatch_chord", refuse)

    response = client.post(
        f"/api/runs/{run['id']}/training-jobs", json={"force": True}
    )
    assert response.status_code == 400
    assert "queue could not be reached" in response.json()["message"]

    # And the job it opened is closed, not abandoned mid-flight.
    listed = client.get(f"/api/runs/{run['id']}/training-jobs").json()["jobs"]
    assert listed[0]["status"] == "failed"
    assert "queue could not be reached" in listed[0]["error"]["message"]


# --------------------------------------------------------------------------------------
# Scratch — the estimators that cross between processes
# --------------------------------------------------------------------------------------


def test_scratch_is_not_reachable_through_the_download_allow_list() -> None:
    """A pickled estimator must not be fetchable. `artifact_key` is the download
    allow-list; scratch deliberately does not go through it."""
    from app.services.planning import ARTIFACT_NAMES, PlanningError, artifact_key

    assert "model" not in ARTIFACT_NAMES
    with pytest.raises(PlanningError):
        artifact_key("a" * 32, "model")
    assert jobs.scratch_key("a" * 32, "random_forest", "model").startswith("scratch/")


def test_a_scratch_key_cannot_be_talked_into_a_path() -> None:
    with pytest.raises(jobs.JobError):
        jobs.scratch_key("../etc", "random_forest", "model")
    with pytest.raises(jobs.JobError):
        jobs.scratch_key("a" * 32, "../../etc/passwd", "model")
    with pytest.raises(jobs.JobError):
        jobs.scratch_key("a" * 32, "random_forest", "secrets")


def test_a_job_leaves_no_estimators_behind(client, run) -> None:
    """Six pickled forests per job is not a rounding error."""
    job = client.post(f"/api/runs/{run['id']}/training-jobs", json={"force": True}).json()
    wait_for(client, job["id"])

    storage = get_storage()
    for family in training.FAMILIES:
        for kind in ("model", "frame"):
            with pytest.raises(StorageError):
                storage.get(jobs.scratch_key(job["id"], family, kind))


# --------------------------------------------------------------------------------------
# The narration, written by several processes at once
# --------------------------------------------------------------------------------------


def test_sequence_numbers_survive_concurrent_writers(client, run) -> None:
    """Six workers narrate one job at the same time and must not collide.

    The unique constraint on (job_id, seq) is what makes a collision a collision rather
    than a silent overwrite; `jobs.record` retries against it. This asserts the outcome:
    a gapless run of numbers, one per event.
    """
    job = client.post(f"/api/runs/{run['id']}/training-jobs", json={"force": True}).json()
    wait_for(client, job["id"])
    events = stream(client, job["id"])
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))


def test_events_outlive_the_process_that_wrote_them(client, run) -> None:
    """The reason these are a table and not a memory buffer: another process has to see
    them. A fresh session standing in for one."""
    job = client.post(f"/api/runs/{run['id']}/training-jobs", json={"force": True}).json()
    wait_for(client, job["id"])

    session = SessionLocal()
    try:
        seen = jobs.events_since(session, job["id"], 0)
        rows = session.query(TrainingEvent).filter_by(job_id=job["id"]).count()
        stored = session.get(TrainingJob, job["id"])
    finally:
        session.close()

    assert len(seen) == rows > 0
    assert stored is not None and stored.status == "succeeded"


def test_a_part_that_fails_does_not_sink_the_job(client, run, monkeypatch) -> None:
    """One pathological family must leave the other five with a leaderboard."""
    from app.services import training_job as module

    real = module.training.train_one

    def explode(family, *args, **kwargs):
        if family == "svm_rbf":
            raise RuntimeError("this kernel is unwell")
        return real(family, *args, **kwargs)

    monkeypatch.setattr(module.training, "train_one", explode)
    job = client.post(f"/api/runs/{run['id']}/training-jobs", json={"force": True}).json()
    assert wait_for(client, job["id"])["status"] == "succeeded"

    models = client.get(f"/api/runs/{run['id']}/models").json()
    rows = {row["family"]: row for row in models["models"]}
    assert len(rows) == len(training.FAMILIES)
    assert rows["svm_rbf"]["status"] == "failed"
    assert "unwell" in rows["svm_rbf"]["reason"]
    assert any(row["status"] == "succeeded" for row in models["models"])


# --------------------------------------------------------------------------------------
# What the report says about the executor
# --------------------------------------------------------------------------------------


def test_the_report_separates_fitting_from_the_executors_own_cost(client, run) -> None:
    """A speedup computed against the whole job reads as a claim parallelism made things
    worse. Measured under Celery: 150ms of fitting, 3.8s in the broker, ratio 0.07."""
    job = client.post(f"/api/runs/{run['id']}/training-jobs", json={"force": True}).json()
    wait_for(client, job["id"])
    concurrency = client.get(f"/api/runs/{run['id']}/models").json()["concurrency"]

    assert concurrency["fit_window_ms"] <= concurrency["wall_clock_ms"]
    assert concurrency["overhead_ms"] == (
        concurrency["wall_clock_ms"] - concurrency["fit_window_ms"]
    )
    assert concurrency["max_observed_overlap"] >= 1
    assert concurrency["speedup_vs_serial"] == pytest.approx(
        concurrency["summed_model_ms"] / concurrency["fit_window_ms"], rel=0.02
    )


def test_overlap_is_measured_on_a_clock_two_processes_share() -> None:
    """`perf_counter` has a per-process origin; spans measured with it are comparable
    between processes only by accident."""
    now = time.time()
    assert training._max_overlap([(now, now + 1), (now + 0.5, now + 1.5)]) == 2
    assert training._max_overlap([(now, now + 1), (now + 1, now + 2)]) == 1
    assert training._max_overlap([]) == 0
