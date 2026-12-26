"""Routes for the reviewable plan and the durable run.

These are the spec's §4 and §6 resources. They sit beside the two surfaces that already
exist rather than replacing either: :mod:`app.main`'s routes describe what the glass-box
*engine* did to a dataset in one call, :mod:`app.workspace`'s describe what the user is
doing with it in the editor, and these describe the **propose → review → execute** cycle
the specification is built around.

The shape of the cycle is the point:

``POST /api/datasets/{id}/plan``   propose, from the dataset — version 1
``GET  /api/datasets/{id}/plan``   the current version, with the list of versions
``GET  /api/plans/{plan_id}``      one version, exactly as it was stored
``PUT  /api/plans/{plan_id}``      review and edit — writes the **next** version
``POST /api/plans/{plan_id}/run``  execute that version, producing a run
``GET  /api/runs/{run_id}``        the run
``GET  /api/runs/{id}/artifacts/{name}``  one of its six artifacts

A ``PUT`` that writes a new row rather than updating one is the unusual choice here, and
it is what makes a run's claim about its plan true. If editing mutated the plan, a run
recorded last week would silently start describing this week's decisions, and the
artifact trail would be the only honest record left. Versions are cheap; a run that
cannot be explained is not.
"""

from __future__ import annotations

import asyncio
import io
import json
import re
import time
import zipfile
from typing import Any, AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import (
    Compilation,
    Dataset,
    Plan,
    PreprocessingRun,
    Run,
    SessionLocal,
    TrainingJob,
    Workspace,
    get_session,
)
from app import config, progress
from app.plan import ACTIONS_FOR_KIND
from app.services import advisor, jobs, planning, results, reuse, training_job
from app.services.ingest import IngestError, IngestResult, read_upload
from app.storage import StorageError, get_storage

router = APIRouter(tags=["plan"])


# --------------------------------------------------------------------------------------
# Request shapes
# --------------------------------------------------------------------------------------


class ProposeRequest(BaseModel):
    """What to plan for, in the user's own words or by naming the column."""

    goal: str = Field(default="", description="Plain-English description of the goal.")
    target: str | None = Field(default=None, description="Name the column directly.")
    options: dict[str, Any] | None = Field(
        default=None, description="Overrides for the pipeline-wide options."
    )


class RunRequest(BaseModel):
    """Options for one execution. Everything here is optional; the plan decides the rest."""

    stream: str | None = Field(
        default=None,
        description=(
            "A token the caller has already subscribed to at /api/progress/{token}, so "
            "it can watch this run from its first event. The run also publishes to its "
            "own id either way."
        ),
    )


class ColumnOverride(BaseModel):
    action: str
    params: dict[str, Any] | None = None


class EditRequest(BaseModel):
    """The user's changes to a plan. Produces the next version; changes nothing."""

    columns: dict[str, ColumnOverride] = Field(default_factory=dict)
    options: dict[str, Any] | None = None


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _get_dataset(dataset_id: str, session: Session) -> Dataset:
    dataset = session.get(Dataset, dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="No dataset with that id.")
    return dataset


def _ingest(dataset: Dataset) -> IngestResult:
    """Re-read the stored bytes. Ingestion is deterministic, so this is a cache-free read."""
    try:
        raw = get_storage().get(dataset.storage_key)
    except StorageError as exc:
        raise HTTPException(
            status_code=410,
            detail="The stored copy of that file is gone. Upload it again.",
        ) from exc
    try:
        return read_upload(raw, dataset.filename)
    except IngestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _get_plan(plan_id: str, session: Session) -> Plan:
    row = session.get(Plan, plan_id)
    if row is None:
        raise HTTPException(status_code=404, detail="No plan with that id.")
    return row


def plan_view(row: Plan, versions: list[Plan] | None = None) -> dict[str, Any]:
    """One plan, as the review screen renders it.

    ``actions_for_kind`` travels with the plan on purpose. The interface offers a
    dropdown per column and must offer exactly the actions that column can take — asking
    the client to hold that table would mean two copies of the rule, and the one in the
    browser would be the stale one.
    """
    view: dict[str, Any] = {
        "id": row.id,
        "dataset_id": row.dataset_id,
        "version": row.version,
        "parent_id": row.parent_id,
        "origin": row.origin,
        "target": row.target,
        "task": row.task,
        "n_columns": row.n_columns,
        "n_overridden": row.n_overridden,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
        "actions_for_kind": ACTIONS_FOR_KIND,
        **row.document,
    }
    if versions is not None:
        view["versions"] = [
            {
                "id": other.id,
                "version": other.version,
                "origin": other.origin,
                "n_overridden": other.n_overridden,
                "created_at": other.created_at,
            }
            for other in versions
        ]
    return view


def run_view(row: Run, detail: bool = True) -> dict[str, Any]:
    """One run. The shape Stage 4 will read across many runs — see Design.md §11.

    ``status`` is first because every other field is conditional on it: a failed run has
    no artifacts and no hash, and a consumer that reads them without checking would be
    treating a failure as a result.
    """
    view: dict[str, Any] = {
        "id": row.id,
        "status": row.status,
        "dataset_id": row.dataset_id,
        "plan_id": row.plan_id,
        "plan_version": row.plan_version,
        "created_at": row.created_at,
        "completed_at": row.completed_at,
        "duration_ms": row.duration_ms,
        "target": row.target,
        "task": row.task,
        "split": {
            "test_size": row.test_size,
            "seed": row.seed,
            "stratified": row.stratified,
            "train_rows": row.train_rows,
            "test_rows": row.test_rows,
        },
        "n_features": row.n_features,
        "output_hash": row.output_hash,
        "artifacts": sorted(row.artifacts or {}),
        "error": row.error,
    }
    if detail:
        view["warnings"] = row.warnings or []
        view["checks"] = row.checks or {}
        view["feature_schema"] = row.feature_schema or {}
    return view


# --------------------------------------------------------------------------------------
# Plan routes
# --------------------------------------------------------------------------------------


@router.post(
    "/api/datasets/{dataset_id}/plan",
    status_code=201,
    summary="Propose a preprocessing plan",
)
def propose_plan(
    dataset_id: str,
    request: ProposeRequest | None = None,
    session: Session = Depends(get_session),
) -> Any:
    """Decide what to do with every column, and say why — without executing anything.

    This is the route the specification's propose→review→execute cycle starts from, and
    the reason it exists separately from ``/preprocess``: a user is owed the chance to
    disagree with a decision before it is applied to their data.

    Proposing again writes a further version rather than replacing the current one, so a
    user who has edited a plan and then re-proposes still has their edits in the history.
    """
    dataset = _get_dataset(dataset_id, session)
    body = request or ProposeRequest()

    options = None
    if body.options:
        from app.plan import GlobalOptions

        try:
            options = GlobalOptions.model_validate(body.options)
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"Those pipeline options are not valid: {exc}"
            ) from exc

    ingested = _ingest(dataset)
    try:
        # The advisory layer is consulted here and nowhere else in the request path.
        # It cannot fail this call: `propose_with_advice` builds the deterministic plan
        # first and returns it unchanged if the advisor is off, absent or broken.
        plan, _advice = planning.propose_with_advice(
            ingested,
            session,
            dataset_id=dataset.id,
            goal=body.goal,
            target=body.target,
            options=options,
            filename=dataset.filename or "",
        )
    except planning.PlanningError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    row = planning.store_plan(session, dataset, plan)
    session.commit()
    return plan_view(row, planning.plan_versions(session, dataset_id))


@router.get("/api/datasets/{dataset_id}/plan", summary="The current plan")
def get_current_plan(
    dataset_id: str,
    version: int | None = None,
    session: Session = Depends(get_session),
) -> Any:
    """The newest version of this dataset's plan, or the one ``?version=`` names."""
    _get_dataset(dataset_id, session)
    versions = planning.plan_versions(session, dataset_id)
    if not versions:
        raise HTTPException(
            status_code=404,
            detail=(
                "No plan has been proposed for that dataset yet. POST to its /plan "
                "route first."
            ),
        )

    if version is None:
        row = versions[-1]
    else:
        row = next((p for p in versions if p.version == version), None)  # type: ignore[assignment]
        if row is None:
            raise HTTPException(
                status_code=404,
                detail=f"That dataset has no plan version {version}.",
            )
    return plan_view(row, versions)


@router.get("/api/plans/{plan_id}", summary="One plan version")
def get_plan(plan_id: str, session: Session = Depends(get_session)) -> Any:
    row = _get_plan(plan_id, session)
    return plan_view(row, planning.plan_versions(session, row.dataset_id))


@router.put("/api/plans/{plan_id}", status_code=201, summary="Edit a plan")
def edit_plan(
    plan_id: str,
    request: EditRequest,
    session: Session = Depends(get_session),
) -> Any:
    """Apply the user's changes, as a **new version**.

    ``201`` rather than ``200``: this creates a resource at a new id. The plan named in
    the URL is returned unchanged by a subsequent ``GET`` of it, which is what lets a
    run that used it keep meaning what it said.

    An action that makes no sense for a column's kind is a ``400`` here, before anything
    is stored — rather than a failure at execution with a message about dtypes.
    """
    parent = _get_plan(plan_id, session)
    dataset = _get_dataset(parent.dataset_id, session)

    try:
        edited = planning.apply_overrides(
            planning.plan_object(parent),
            columns={name: change.model_dump() for name, change in request.columns.items()},
            options=request.options,
        )
    except planning.PlanningError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    row = planning.store_plan(session, dataset, edited, parent=parent, origin="edited")
    session.commit()
    return plan_view(row, planning.plan_versions(session, dataset.id))


# --------------------------------------------------------------------------------------
# Run routes
# --------------------------------------------------------------------------------------


@router.post("/api/plans/{plan_id}/run", status_code=201, summary="Execute a plan")
def run_plan(
    plan_id: str,
    request: RunRequest | None = None,
    session: Session = Depends(get_session),
) -> Any:
    """Execute exactly this plan version, and store the run with its artifacts.

    Nothing is re-decided: the executor carries out the plan's column decisions and has
    no freedom to choose differently. That is what makes the review meaningful.

    A run that fails is stored as ``failed`` with its error and still returns ``201`` —
    the run resource was created, and the user needs to be able to read why it did not
    finish. Callers check ``status``; a failed run has no artifacts to read.

    **The work happens in a worker, not here.** This returns as soon as the run row
    exists and the task is queued, with a run whose status is ``queued`` — not when the
    data is prepared. Reading a large upload, imputing it, encoding it and hashing both
    folds is minutes of work on a big file, and doing it inside the request meant one
    person's upload occupied the process everybody else was waiting on.

    ``201`` and not ``202``: the run is a resource, it has an id, and it is readable at
    ``GET /api/runs/{id}`` the moment this returns. What has not happened yet is the
    work the run describes, which is what ``status`` is for.

    ``stream`` is how a caller watches this happen, and it still earns its place. The
    run id now comes back immediately, so ``GET /api/runs/{id}/stream`` would work — but
    a worker can start before the caller has subscribed, and the first events would be
    gone. A caller that wants to see the run from its first event subscribes to
    ``GET /api/progress/{token}`` with a token of its own *before* calling this, and
    passes that token here. Without one the run still publishes to its own id, and the
    run's stream replays it afterwards.
    """
    plan_row = _get_plan(plan_id, session)
    # Still checked here, where there is someone to answer: a plan whose dataset has
    # been deleted is a 404 now rather than a run that exists only to say so later.
    _get_dataset(plan_row.dataset_id, session)

    token = (request or RunRequest()).stream
    streams = (token,) if token else ()

    run = planning.create_run(session, plan_row)
    run_id = run.id

    # Committed before the task is published, for the reason `training_job.dispatch`
    # gives at greater length: a flush is invisible outside this transaction, and a
    # worker fast enough to pick the task up in the gap would look for this run and not
    # find it.
    session.commit()

    from app.tasks import QueueUnavailable, dispatch_run

    try:
        dispatch_run(run_id, streams)
    except QueueUnavailable as exc:
        planning.abandon_run(
            session,
            run,
            "The queue could not be reached, so this run was not started. Check that "
            "the broker is running and that MLBENCHX_BROKER_URL points at it.",
            streams=streams,
        )
        session.commit()
        # The run's own message, not the driver's: the driver's names a host and a port
        # and this is served to the browser.
        raise HTTPException(
            status_code=400, detail=(run.error or {}).get("message", "")
        ) from exc

    # Eagerly — and only eagerly — the task has already run to completion inside the
    # dispatch above, so the row on disk is further along than the one in this session.
    session.refresh(run)
    return run_view(run)


# --------------------------------------------------------------------------------------
# Watching a run happen
# --------------------------------------------------------------------------------------


def _sse(event: dict[str, Any]) -> str:
    """One Server-Sent Event frame.

    ``id`` is the stream's sequence number, which is what the browser sends back as
    ``Last-Event-ID`` when it reconnects, and what lets the replay below resume instead
    of repeating.
    """
    return f"id: {event['seq']}\nevent: progress\ndata: {json.dumps(event, default=str)}\n\n"


async def _events(stream_id: str, after: int, disconnected) -> AsyncIterator[str]:
    """Yield everything this stream has said, then everything it says next.

    Three ways this ends, and all three are ordinary: the run reports that it finished
    or failed; the client goes away; or nothing happens for
    :data:`~app.config.PROGRESS_STREAM_TIMEOUT_SECONDS`, which is the case where the
    work the token names never started. The three settings are read through the module
    rather than bound at import, so a test can shorten them without waiting out a real
    timeout.
    """
    cursor = after
    started = time.monotonic()
    last_spoke = started

    while True:
        if await disconnected():
            return

        batch = progress.since(stream_id, cursor)
        for event in batch:
            cursor = event["seq"]
            last_spoke = time.monotonic()
            yield _sse(event)
            if event.get("phase") == "run" and event.get("state") in {"finished", "failed"}:
                return

        now = time.monotonic()
        if not batch and progress.is_done(stream_id):
            # Everything was replayed and the terminal event was before our cursor:
            # there is nothing more coming.
            return
        if now - started > config.PROGRESS_STREAM_TIMEOUT_SECONDS:
            yield ": timed out waiting for this run\n\n"
            return
        if now - last_spoke >= config.PROGRESS_HEARTBEAT_SECONDS:
            last_spoke = now
            yield ": keep-alive\n\n"

        await asyncio.sleep(config.PROGRESS_POLL_SECONDS)


def _stream_response(stream_id: str, request: Request) -> StreamingResponse:
    """The SSE response for one stream id."""
    raw = request.headers.get("last-event-id", "0")
    after = int(raw) if raw.isdigit() else 0
    return StreamingResponse(
        _events(stream_id, after, request.is_disconnected),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            # nginx buffers a streaming response by default, which turns an event stream
            # into one long silence followed by everything at once.
            "X-Accel-Buffering": "no",
        },
    )


#: A stream id is a run id or a caller's token. Constrained because it is a dictionary
#: key in a process-wide map, and an unbounded one invites a caller to fill memory with
#: distinct keys.
_STREAM_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


@router.get("/api/runs/{run_id}/stream", summary="Watch or replay a run")
def stream_run(run_id: str, request: Request, session: Session = Depends(get_session)) -> Any:
    """Every event this run produced, then any it produces next.

    A finished run replays from the buffer and the response closes; there is no
    difference for the caller between watching and reading back, which is what keeps
    one renderer able to do both.
    """
    _get_run(run_id, session)
    return _stream_response(run_id, request)


@router.get("/api/progress/{stream_id}", summary="Watch a run by a token of your own")
def stream_token(stream_id: str, request: Request) -> Any:
    """The same stream, named by a token the caller chose before the work began.

    Deliberately not checked against anything: the token names work that has not started
    yet, so there is nothing to look it up in. An unknown token is an empty stream that
    closes on the timeout.
    """
    if not _STREAM_ID.match(stream_id):
        raise HTTPException(
            status_code=400,
            detail="A stream token is 8 to 64 letters, digits, dashes or underscores.",
        )
    return _stream_response(stream_id, request)


@router.get("/api/datasets/{dataset_id}/runs", summary="Runs for a dataset")
def list_runs(dataset_id: str, session: Session = Depends(get_session)) -> Any:
    """Every run of this dataset, newest first — successes and failures alike."""
    _get_dataset(dataset_id, session)
    rows = session.scalars(
        select(Run).where(Run.dataset_id == dataset_id).order_by(Run.created_at.desc())
    ).all()
    return {"dataset_id": dataset_id, "runs": [run_view(row, detail=False) for row in rows]}


# --------------------------------------------------------------------------------------
# Training and explainability routes — Stages 5 and 6
# --------------------------------------------------------------------------------------


def _get_run(run_id: str, session: Session) -> Run:
    run = session.get(Run, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="No run with that id.")
    return run


# --------------------------------------------------------------------------------------
# Training as a job
# --------------------------------------------------------------------------------------


class TrainingJobRequest(BaseModel):
    """Whether to reuse a stored result, and which executor should run this job."""

    backend: str | None = Field(
        default=None,
        description=(
            "'celery', which hands each family to a worker process, and is the only "
            "executor. Kept so that a client still asking for the removed in-process "
            "'threads' executor is told so rather than quietly given this one."
        ),
    )
    force: bool = Field(
        default=False,
        description=(
            "Train even if this exact table has already been trained for this target "
            "and task. Default false, which serves the stored leaderboard instead."
        ),
    )


@router.post(
    "/api/runs/{run_id}/training-jobs",
    status_code=202,
    summary="Start training the six families as a job",
)
def start_training_job(
    run_id: str,
    request: TrainingJobRequest | None = None,
    session: Session = Depends(get_session),
) -> Any:
    """Open a training job for this run and set it going.

    Returns ``202`` as soon as the work is under way, with a job to watch — not when
    the leaderboard is ready. This is the only way to train: nothing fits a model inside
    a request any more, so a large table occupies a worker rather than the process
    everybody else is waiting on.

    ``202`` and not ``201`` because nothing has been created yet but the job itself. A
    caller that wants the leaderboard polls the job, or reads the run's artifacts once
    it has succeeded.
    """
    run = _get_run(run_id, session)
    try:
        ask = request or TrainingJobRequest()
        job = training_job.dispatch(session, run, ask.backend, force=ask.force)
    except jobs.JobError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    session.commit()
    return jobs.job_view(job)


def _get_job(job_id: str, session: Session) -> TrainingJob:
    job = session.get(TrainingJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"There is no training job {job_id!r}.")
    return job


@router.get("/api/runs/{run_id}/reuse", summary="Has this experiment been run before?")
def read_reuse(run_id: str, session: Session = Depends(get_session)) -> Any:
    """Whether training this run would be answered from the database.

    Asked before the user commits to training, so the button can say "show the stored
    result" rather than "train six models" and nobody is surprised by a leaderboard that
    appeared in 40 ms. ``available`` false is the ordinary case and carries a reason, so
    a screen can explain *why* nothing is being reused rather than staying silent.
    """
    run = _get_run(run_id, session)
    dataset = session.get(Dataset, run.dataset_id)

    if dataset is None or not dataset.content_hash:
        return {
            "available": False,
            "reason": (
                "This dataset was uploaded before results could be reused, so it has no "
                "content fingerprint. Training it once will give the next person one."
            ),
        }

    cached = reuse.lookup(
        session, dataset.content_hash, run.target, run.task, dataset.fingerprint_version
    )
    if cached is None:
        return {
            "available": False,
            "reason": (
                f"Nobody has trained this exact table to predict {run.target} yet. "
                "The six families will be fitted, and the result kept so the next person "
                "does not wait."
            ),
        }

    return {"available": True, **reuse.describe(cached)}


@router.get("/api/training-jobs/{job_id}", summary="One training job")
def read_training_job(job_id: str, session: Session = Depends(get_session)) -> Any:
    """The job's current state. Poll this, or watch its stream."""
    return jobs.job_view(_get_job(job_id, session))


@router.get("/api/runs/{run_id}/training-jobs", summary="Training jobs for this run")
def list_training_jobs(run_id: str, session: Session = Depends(get_session)) -> Any:
    """Every training job of this run, newest first — successes and failures alike."""
    _get_run(run_id, session)
    rows = session.scalars(
        select(TrainingJob)
        .where(TrainingJob.run_id == run_id)
        .order_by(TrainingJob.created_at.desc())
    ).all()
    return {"run_id": run_id, "jobs": [jobs.job_view(row) for row in rows]}


async def _job_events(job_id: str, after: int, disconnected) -> AsyncIterator[str]:
    """Yield a training job's narration, as its workers write it.

    Reads the table rather than a memory buffer, because the events are written by
    processes this one shares no memory with. Each poll opens its own short session: a
    request-scoped one is closed when the handler returns, which for a streaming
    response is before a single event has been sent.
    """
    cursor = after
    started = time.monotonic()
    last_spoke = started

    while True:
        if await disconnected():
            return

        session = SessionLocal()
        try:
            batch = jobs.events_since(session, job_id, cursor)
        finally:
            session.close()

        for one in batch:
            cursor = one["seq"]
            last_spoke = time.monotonic()
            yield _sse(one)
            if jobs.is_terminal(one):
                return

        now = time.monotonic()
        if now - started > config.PROGRESS_STREAM_TIMEOUT_SECONDS:
            yield ": timed out waiting for this job\n\n"
            return
        if now - last_spoke >= config.PROGRESS_HEARTBEAT_SECONDS:
            last_spoke = now
            yield ": keep-alive\n\n"

        await asyncio.sleep(config.PROGRESS_POLL_SECONDS)


@router.get("/api/training-jobs/{job_id}/stream", summary="Watch or replay a training job")
def stream_training_job(
    job_id: str, request: Request, session: Session = Depends(get_session)
) -> Any:
    """Every event this job produced, then any it produces next.

    A finished job replays from the table and closes, exactly as a run's stream does, so
    one renderer can watch either and a job that finished while nobody was looking is
    not lost.
    """
    _get_job(job_id, session)
    raw = request.headers.get("last-event-id", "0")
    after = int(raw) if raw.isdigit() else 0
    return StreamingResponse(
        _job_events(job_id, after, request.is_disconnected),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/api/runs/{run_id}/models", summary="The leaderboard for this run")
def read_models(run_id: str, session: Session = Depends(get_session)) -> Any:
    """The stored leaderboard, or a 404 saying training has not been run yet.

    A 404 rather than an empty leaderboard: "no models have been trained" and "six
    models were trained and all scored zero" are different facts, and an empty list
    would let a caller confuse them.
    """
    run = _get_run(run_id, session)
    payload = results.stored_results(run, "models")
    if payload is None:
        raise HTTPException(
            status_code=404,
            detail=(
                "No models have been trained for this run yet. Start a training job "
                "with POST /api/runs/{run_id}/training-jobs first."
            ),
        )
    return payload


@router.get("/api/runs/{run_id}/explanation", summary="The winning model's explanation")
def read_explanation(run_id: str, session: Session = Depends(get_session)) -> Any:
    """The stored explanation of the top model.

    The payload names its own method (``shap_tree``, ``shap_linear`` or
    ``permutation``) and carries an ``is_shap`` boolean, so a caller cannot render a
    SHAP heading over permutation importances.
    """
    run = _get_run(run_id, session)
    payload = results.stored_results(run, "explain")
    if payload is None:
        raise HTTPException(
            status_code=404,
            detail=(
                "No explanation has been produced for this run yet. Start a training "
                "job with POST /api/runs/{run_id}/training-jobs first."
            ),
        )
    return payload


def _bundle_readme(run: Run, models: dict[str, Any] | None, explain: dict[str, Any] | None) -> str:
    """A plain-text index of what is in the archive, written from the run itself.

    Generated rather than templated: every figure below is read from the run and its
    artifacts, so a README that says six models were trained is a README of an archive
    in which six models were trained.
    """
    lines = [
        "ML-BenchX — run bundle",
        "=" * 48,
        "",
        f"run id        : {run.id}",
        f"dataset id    : {run.dataset_id}",
        f"plan          : {run.plan_id} (version {run.plan_version})",
        f"target        : {run.target}",
        f"task          : {run.task}",
        f"split         : {run.train_rows} train / {run.test_rows} held out, "
        f"test_size={run.test_size}, seed={run.seed}, stratified={run.stratified}",
        f"features      : {run.n_features}",
        f"output hash   : {run.output_hash}",
        "",
        "Files",
        "-" * 48,
        "train.parquet      prepared training fold, target column included",
        "test.parquet       prepared held-out fold, target column included",
        "plan.json          every per-column decision, as reviewed",
        "schema.json        the inference contract for this pipeline",
        "log.json           the full execution log, step by step",
        "pipeline.joblib    the fitted scikit-learn ColumnTransformer",
        "pipeline.py        standalone Python that reproduces the preparation",
    ]

    if models:
        lines += [
            "models.json        the leaderboard: six families, held-out scores",
            "",
            "Models",
            "-" * 48,
            f"ranked by     : {models.get('primary_metric')}",
            f"best family   : {models.get('best_family')}",
            f"concurrency   : {models.get('concurrency', {}).get('max_observed_overlap')} of "
            f"{models.get('concurrency', {}).get('workers')} workers observed running at once",
            "",
        ]
        for row in models.get("models", []):
            if row.get("status") == "succeeded":
                lines.append(
                    f"  {row.get('rank')}. {row.get('label'):<24} "
                    f"{models.get('primary_metric')}={row.get('primary_metric_value'):.4f}"
                    f"  rows={row.get('n_train_rows_used')}"
                    + ("  [sampled]" if row.get("sampled") else "")
                )
            else:
                lines.append(
                    f"  -  {row.get('label'):<24} {row.get('status')}: {row.get('reason', '')[:90]}"
                )
        lines.append("")
        lines.append(
            "Scores are measured on the held-out fold, which no transformer was fitted "
            "on. A family with no score has a reason, never a zero."
        )
    else:
        lines.append("")
        lines.append("No models were trained for this run.")

    if explain and explain.get("status") == "succeeded":
        lines += [
            "",
            "explanation.json   global feature importance for the winning model",
            "",
            "Explanation",
            "-" * 48,
            f"method        : {explain.get('method')} ({explain.get('method_label')})",
            f"genuine SHAP  : {explain.get('is_shap')}",
            f"explainer     : {explain.get('explainer')}",
            f"sampling      : {explain.get('sampling_note')}",
        ]
        if explain.get("fallback_reason"):
            lines.append(f"note          : {explain['fallback_reason']}")

    lines += ["", "Generated by ML-BenchX. Local-first, single user.", ""]
    return "\n".join(lines)


@router.get("/api/runs/{run_id}/bundle.zip", summary="Download everything for this run")
def download_bundle(run_id: str, session: Session = Depends(get_session)) -> Any:
    """Every artifact this run produced, in one archive, with a generated README.

    The same bytes the individual download route serves — read from storage rather than
    recomputed, so the archive cannot disagree with what the screen showed.

    An artifact that is missing is skipped rather than failing the download: a run whose
    models were never trained still has data, a plan and a log worth taking away, and
    the README says what is and is not there.
    """
    run = _get_run(run_id, session)
    if run.status != "succeeded":
        raise HTTPException(
            status_code=400,
            detail=f"This run's status is {run.status!r}; it produced no artifacts to bundle.",
        )

    storage = get_storage()
    buffer = io.BytesIO()
    included: list[str] = []

    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, key in sorted((run.artifacts or {}).items()):
            if name not in planning.ARTIFACT_NAMES:
                continue
            try:
                archive.writestr(planning.ARTIFACT_NAMES[name], storage.get(key))
                included.append(name)
            except StorageError:
                # A stranded key is a storage problem, not a reason to refuse the
                # other six files. The README records what made it in.
                continue

        models = results.stored_results(run, "models")
        explain = results.stored_results(run, "explain")
        archive.writestr("README.txt", _bundle_readme(run, models, explain))
        archive.writestr(
            "run.json",
            json.dumps(run_view(run), indent=2, default=str),
        )

    return Response(
        content=buffer.getvalue(),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="mlbenchx_run_{run.id[:12]}.zip"',
            "X-Artifacts-Included": ",".join(included),
        },
    )


@router.get("/api/runs/{run_id}/artifacts/{name}", summary="Download one artifact")
def get_artifact(run_id: str, name: str, session: Session = Depends(get_session)) -> Any:
    """One of the six artifacts, by name.

    The name is looked up in :data:`~app.services.planning.ARTIFACT_NAMES` rather than
    placed into a path, so an unknown name is a 404 and a path cannot be named at all.
    """
    run = session.get(Run, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="No run with that id.")
    if name not in planning.ARTIFACT_NAMES:
        raise HTTPException(
            status_code=404,
            detail=(
                f"There is no artifact called {name!r}. This run has: "
                + ", ".join(sorted(run.artifacts or {}))
            ),
        )
    key = (run.artifacts or {}).get(name)
    if not key:
        raise HTTPException(
            status_code=404,
            detail=(
                f"That run produced no {name} artifact."
                + (" It did not finish: " + (run.error or {}).get("message", "")
                   if run.status == "failed" else "")
            ),
        )

    try:
        payload = get_storage().get(key)
    except StorageError as exc:
        raise HTTPException(
            status_code=410, detail="That artifact is no longer stored."
        ) from exc

    return Response(
        content=payload,
        media_type=planning.ARTIFACT_MEDIA[name],
        headers={
            "Content-Disposition": (
                f'attachment; filename="{planning.ARTIFACT_NAMES[name]}"'
            )
        },
    )


# --------------------------------------------------------------------------------------
# Deleting a dataset
# --------------------------------------------------------------------------------------


def _storage_keys_of(dataset: Dataset, session: Session) -> list[str]:
    """Every stored object that belongs to this dataset and nothing else.

    Collected *before* the rows are deleted, because the rows are the only record of
    where the bytes are. Anything missed here becomes an orphaned file — wasted space,
    not a correctness problem — which is the right way round for this to fail.
    """
    keys: list[str] = [dataset.storage_key]

    for run in session.scalars(select(Run).where(Run.dataset_id == dataset.id)).all():
        keys.extend((run.artifacts or {}).values())

    for legacy in session.scalars(
        select(PreprocessingRun).where(PreprocessingRun.dataset_id == dataset.id)
    ).all():
        if legacy.pipeline_key:
            keys.append(legacy.pipeline_key)
        keys.append(f"runs/{legacy.id}/prepared_train.csv")

    workspace_ids = session.scalars(
        select(Workspace.id).where(Workspace.dataset_id == dataset.id)
    ).all()
    if workspace_ids:
        for compilation in session.scalars(
            select(Compilation).where(Compilation.workspace_id.in_(workspace_ids))
        ).all():
            if compilation.output_key:
                keys.append(compilation.output_key)

    # Stable and de-duplicated, so the response is the same every time and a key shared
    # by two rows is not reported twice.
    return sorted(set(keys))


@router.delete("/api/datasets/{dataset_id}", summary="Delete a dataset")
def delete_dataset(dataset_id: str, session: Session = Depends(get_session)) -> Any:
    """Remove a dataset, everything derived from it, and its stored bytes.

    **Ordering is the design decision here.** The database rows go first and are
    committed; the files are removed afterwards. The other order is worse in a way that
    matters: a storage failure after the rows are gone leaves unreferenced bytes on
    disk, which costs space, while a database failure after the files are gone leaves
    rows pointing at data that no longer exists — a dataset that lists, profiles and
    then fails at the moment someone tries to use it.

    So a partial failure here always lands on the recoverable side, and the response
    says which keys survived rather than reporting a clean delete it did not perform.

    Cascades do the rest: the profile, the legacy preprocessing runs and their logs, the
    workspace with its compilations and history, and every plan with its runs all go
    with it. Nothing belonging to another dataset is touched — each cascade is keyed on
    this dataset's id.
    """
    dataset = _get_dataset(dataset_id, session)
    keys = _storage_keys_of(dataset, session)
    filename = dataset.filename

    try:
        session.delete(dataset)
        session.commit()
    except Exception as exc:
        session.rollback()
        raise HTTPException(
            status_code=500,
            detail=(
                "That dataset could not be removed, so nothing was changed. "
                f"({type(exc).__name__})"
            ),
        ) from exc

    storage = get_storage()
    orphaned: list[str] = []
    for key in keys:
        try:
            storage.delete(key)
        except Exception:
            if storage.exists(key):
                orphaned.append(key)

    return {
        "deleted": True,
        "dataset_id": dataset_id,
        "filename": filename,
        "artifacts_removed": len(keys) - len(orphaned),
        # Named rather than hidden: these are files the application has lost track of,
        # and a caller that is cleaning up needs to know they are still there.
        "artifacts_orphaned": orphaned,
    }


# --------------------------------------------------------------------------------------
# The advisory layer
# --------------------------------------------------------------------------------------


@router.get("/api/advisor/status", summary="Whether the advisory layer is in use")
def advisor_status(session: Session = Depends(get_session)) -> Any:
    """Report whether the advisor is available, and what it has cost so far.

    Returns counts and a sentence. It never returns the API key, any part of it, or
    anything from which it could be reconstructed — `available` is a boolean derived
    from the key's presence, and that is the only thing in this response the key
    influences.
    """
    return advisor.status(session)


@router.post(
    "/api/datasets/{dataset_id}/advisor/dismiss",
    summary="Go back to the measured target",
)
def dismiss_advice(
    dataset_id: str, session: Session = Depends(get_session)
) -> Any:
    """Revert to the target the deterministic detector chose, and stop re-offering.

    This is the revert that C5 requires: an advisory decision a user disagrees with must
    be undoable in one action, and the deterministic answer is always computed and
    recorded precisely so that this is possible without re-running anything.

    A new plan version is written rather than the current one edited, for the same
    reason every other edit writes one — a user who dismisses advice and then changes
    their mind still has the plan that took it.
    """
    dataset = _get_dataset(dataset_id, session)
    current = planning.current_plan(session, dataset_id)
    if current is None:
        raise HTTPException(
            status_code=404, detail="There is no plan for this dataset to revert."
        )

    block = (current.document or {}).get("advisor") or {}
    measured = (block.get("target") or {}).get("deterministic")
    if not measured:
        raise HTTPException(
            status_code=400,
            detail="This plan was measured from your file; there is no advice to dismiss.",
        )

    ingested = _ingest(dataset)
    try:
        plan = planning.propose_for_dataset(
            ingested, goal="", target=measured, options=None
        )
    except planning.PlanningError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    plan.advisor = {
        "available": block.get("available", False),
        "used": False,
        "dismissed": True,
        "reason": (
            f"You went back to {measured}, the column measured from your file. The "
            "advisor is not consulted again for this dataset unless you ask."
        ),
        "model": "",
        "cached": False,
        "latency_ms": 0,
        "tokens": {"prompt": 0, "response": 0},
        "narrative": "",
        "warnings": [],
        "flagged": {},
        "decisions": [],
        "target": {
            "deterministic": measured,
            "adopted": measured,
            "proposed": (block.get("target") or {}).get("proposed"),
        },
    }
    row = planning.store_plan(session, dataset, plan, parent=current, origin="edited")
    session.commit()
    return plan_view(row, planning.plan_versions(session, dataset_id))
