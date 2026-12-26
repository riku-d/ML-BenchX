"""Propose, store, edit and execute a preprocessing plan.

:mod:`app.plan` decides and :mod:`app.runner` executes. Neither knows about databases,
storage or HTTP, and that is deliberate — it is what lets the planner be tested with a
DataFrame and nothing else. This module is the seam: it turns a stored dataset into a
plan, keeps the versions, runs one of them, and writes down what came out.

Three rules shape it.

**A stored plan is immutable.** Editing one writes a new row with the next version
rather than changing the row a run may already point at. "This run used that plan" then
survives every later edit, which is the whole reason the run records a version number
instead of a foreign key alone.

**A run is consistent or it is failed.** Artifacts are written first and the row is
marked ``succeeded`` only once every one of them is stored, in a single commit. A row
therefore never names a file that is not there. If anything raises along the way the run
is recorded as ``failed`` with the error — kept, not deleted, because a user needs to
read why.

**Nothing is re-decided at execution time.** The run executes the plan document exactly
as stored. Re-proposing from the dataset at execution would mean the user approved one
thing and another ran.
"""

from __future__ import annotations

import io
import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Sequence

import joblib
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app import progress
from app.services import advisor
from app.services.health import assess
from app.db import Dataset, Plan, Run
from app.plan import GlobalOptions, PreprocessingPlan, propose
from app.services.glassbox import profile_frame
from app.runner import RunResult, execute
from app.services.ingest import IngestResult
from app.services.screening import identifier_screen, target_leakage_screen
from app.services.target import describe_task, detect_target
from app.storage import get_storage

__all__ = [
    "ARTIFACT_NAMES",
    "PlanningError",
    "propose_for_dataset",
    "store_plan",
    "current_plan",
    "plan_object",
    "apply_overrides",
    "create_run",
    "abandon_run",
    "read_dataset_frame",
    "carry_out",
    "execute_run",
    "artifact_key",
    "delete_run_artifacts",
]

#: Artifact name -> the filename it is stored under. The names are the contract: §6 of
#: the spec asks for these by name, and `GET /api/runs/{id}/artifacts/{name}` serves
#: exactly this set and nothing else, so a traversal attempt cannot name a file outside
#: it — the name is looked up here rather than interpolated into a path.
ARTIFACT_NAMES: dict[str, str] = {
    "plan": "plan.json",
    "schema": "schema.json",
    "log": "log.json",
    "pipeline": "pipeline.joblib",
    "train": "train.parquet",
    "test": "test.parquet",
    "script": "pipeline.py",
    #: Stage 5 and 6, written by `services/results.py` after the run itself finished.
    #: They are artifacts of the same run rather than a separate resource because they
    #: describe the same prepared data — and because adding them here means the existing
    #: download route and the existing `run.artifacts` list carry them with no new
    #: surface to maintain.
    "models": "models.json",
    "explain": "explanation.json",
}

#: Which media type each artifact is served as.
ARTIFACT_MEDIA: dict[str, str] = {
    "plan": "application/json",
    "schema": "application/json",
    "log": "application/json",
    "pipeline": "application/octet-stream",
    "train": "application/vnd.apache.parquet",
    "test": "application/vnd.apache.parquet",
    "script": "text/x-python",
    "models": "application/json",
    "explain": "application/json",
}


class PlanningError(Exception):
    """Something the user can fix, phrased as a sentence to show them."""


# --------------------------------------------------------------------------------------
# Proposing
# --------------------------------------------------------------------------------------


def propose_for_dataset(
    ingested: IngestResult,
    goal: str = "",
    target: str | None = None,
    options: GlobalOptions | None = None,
) -> PreprocessingPlan:
    """Work out the target, then propose a plan for every column of the dataset.

    The screens run inside :func:`~app.plan.propose`, on its training fold, for the
    reason that function's docstring gives: a screen is a measurement, and a measurement
    taken over the held-out rows is a decision informed by data the model will be tested
    on.
    """
    frame = ingested.frame
    try:
        guess = detect_target(frame, goal or "", target)
    except ValueError as exc:
        raise PlanningError(str(exc)) from exc

    if frame[guess.column].notna().sum() == 0:
        raise PlanningError(
            f"Every row is blank in {guess.column}, so there is nothing to predict. "
            "Choose a different column."
        )

    task = describe_task(frame[guess.column])

    try:
        return propose(
            frame,
            target=guess.column,
            task=task,
            options=options,
            column_mapping=ingested.column_mapping,
            screeners=[identifier_screen, target_leakage_screen],
        )
    except ValueError as exc:
        raise PlanningError(str(exc)) from exc


def propose_with_advice(
    ingested: IngestResult,
    session: Session,
    *,
    dataset_id: str,
    goal: str = "",
    target: str | None = None,
    options: GlobalOptions | None = None,
    filename: str = "",
    transport: Callable[[dict[str, Any]], Any] | None = None,
) -> tuple[PreprocessingPlan, dict[str, Any]]:
    """Propose a plan, then let the advisory layer have its say about it.

    The deterministic plan is built **first and in full**, exactly as
    :func:`propose_for_dataset` builds it. Only then is the advisor consulted, and only
    its surviving proposals are applied on top. That ordering is the whole design: at
    every moment there is a complete, defensible plan, and the advisory layer can only
    ever modify one — never be the thing that produces one. If this function's second
    half were deleted the product would still work.

    Returns the plan and the ``advisor`` block for the plan view. The block is always
    present and always truthful about whether anything was used.
    """
    plan = propose_for_dataset(ingested, goal=goal, target=target, options=options)
    deterministic_target = plan.target

    advice = advisor.advise_dataset(
        session,
        dataset_id=dataset_id,
        frame=ingested.frame,
        profiles=profile_frame(ingested.frame),
        plan=plan,
        deterministic_target=deterministic_target,
        explicit_target=target,
        goal=goal,
        filename=filename,
        health=dict(assess(ingested.frame, deterministic_target)),
        transport=transport,
    )

    summary = advice.summary()
    summary["target"] = {
        "deterministic": deterministic_target,
        "adopted": plan.target,
        "proposed": None,
    }

    if not advice.used or advice.arbitration is None:
        plan.advisor = summary
        return plan, summary

    decided = advice.arbitration
    proposed_target = next(
        (d.proposed for d in decided.decisions if d.field == "target"), None
    )
    summary["target"]["proposed"] = proposed_target

    # A different target means a different problem, so the plan is rebuilt around it
    # rather than patched. Patching would leave the old target sitting in the features
    # and the new one scaled like one.
    if decided.target != plan.target:
        plan = propose_for_dataset(
            ingested, goal=goal, target=decided.target, options=options
        )
        summary["target"]["adopted"] = plan.target

    # Surviving column intents, each labelled so the interface can show where it came
    # from. `override` is deliberately not used: it marks a column as the *user's*
    # decision, and this is not that.
    for name, (action, sentence) in decided.column_intents.items():
        column = plan.for_column(name)
        if column is None or column.action == action:
            # Recorded even when it changes nothing, so "the advisor agreed" is visible.
            if column is not None and sentence:
                column.advisor_reason = sentence
            continue
        column.action = action  # type: ignore[assignment]
        column.provenance = "advised"
        column.advisor_reason = sentence

    # Flags raise a column's prominence and nothing more. Nothing is dropped here.
    for name, sentence in decided.flagged.items():
        column = plan.for_column(name)
        if column is not None and not column.advisor_reason:
            column.advisor_reason = sentence

    summary["task"] = {
        "deterministic": plan.task,
        "adopted": plan.task,
        "proposed": next(
            (d.proposed for d in decided.decisions if d.field == "task"), None
        ),
    }
    plan.advisor = summary
    return plan, summary


# --------------------------------------------------------------------------------------
# Storing and versioning
# --------------------------------------------------------------------------------------


def _next_version(session: Session, dataset_id: str) -> int:
    rows = session.scalars(
        select(Plan.version).where(Plan.dataset_id == dataset_id)
    ).all()
    return (max(rows) + 1) if rows else 1


def store_plan(
    session: Session,
    dataset: Dataset,
    plan: PreprocessingPlan,
    parent: Plan | None = None,
    origin: str = "proposed",
) -> Plan:
    """Write a plan as a new, immutable version of this dataset's plan.

    ``version`` is one past the highest this dataset has, so versions are dense and
    ordered per dataset rather than globally — a user reading "version 3" is counting
    their own edits, not everyone's.
    """
    document = plan.model_dump(mode="json")
    now = datetime.now(timezone.utc)
    row = Plan(
        id=uuid.uuid4().hex,
        dataset_id=dataset.id,
        version=_next_version(session, dataset.id),
        parent_id=parent.id if parent else None,
        target=plan.target,
        task=plan.task,
        origin=origin,
        n_columns=len(plan.columns),
        n_overridden=sum(1 for column in plan.columns if column.overridden),
        document=document,
        updated_at=now,
    )
    session.add(row)
    session.flush()
    return row


def current_plan(session: Session, dataset_id: str) -> Plan | None:
    """The newest version of this dataset's plan, or ``None`` if none was proposed."""
    return session.scalars(
        select(Plan)
        .where(Plan.dataset_id == dataset_id)
        .order_by(Plan.version.desc())
        .limit(1)
    ).first()


def plan_versions(session: Session, dataset_id: str) -> list[Plan]:
    """Every version of this dataset's plan, oldest first."""
    return list(
        session.scalars(
            select(Plan).where(Plan.dataset_id == dataset_id).order_by(Plan.version)
        ).all()
    )


def plan_object(row: Plan) -> PreprocessingPlan:
    """Reconstruct the domain object from a stored row.

    Validated on the way back rather than trusted: a document that cannot be rebuilt
    into a plan must fail here, where the error names the field, rather than halfway
    through an execution.
    """
    try:
        return PreprocessingPlan.model_validate(row.document)
    except Exception as exc:  # pragma: no cover - a corrupt row is not reachable by API
        raise PlanningError(
            f"Plan {row.id} (version {row.version}) could not be read back: {exc}"
        ) from exc


def apply_overrides(
    plan: PreprocessingPlan,
    columns: dict[str, dict[str, Any]] | None = None,
    options: dict[str, Any] | None = None,
) -> PreprocessingPlan:
    """Return a new plan with the user's changes applied, or raise on an invalid one.

    Works on a copy. The caller stores the result as a new version, and the plan it was
    derived from is left exactly as it was — which is what makes an earlier run's
    reference to it still true.

    Every override is validated by :meth:`~app.plan.PreprocessingPlan.override`, which
    refuses an action that makes no sense for the column's kind. Validation happens here,
    before anything is stored, so an invalid edit is a 400 rather than a stored plan that
    fails at execution with a message about dtypes.
    """
    edited = plan.model_copy(deep=True)

    for name, change in (columns or {}).items():
        action = change.get("action")
        if not action:
            raise PlanningError(f"No action given for column {name!r}.")
        try:
            edited.override(name, action, change.get("params"))
        except KeyError as exc:
            raise PlanningError(str(exc).strip("'")) from exc
        except ValueError as exc:
            raise PlanningError(str(exc)) from exc

    if options:
        try:
            edited.options = GlobalOptions.model_validate({
                **edited.options.model_dump(),
                **options,
            })
        except Exception as exc:
            raise PlanningError(f"Those pipeline options are not valid: {exc}") from exc

    return edited


# --------------------------------------------------------------------------------------
# Executing
# --------------------------------------------------------------------------------------


def artifact_key(run_id: str, name: str) -> str:
    """The storage key for one artifact of one run.

    Both halves are constrained: ``run_id`` is a 32-character hex uuid this module
    generated, and ``name`` is looked up in :data:`ARTIFACT_NAMES` rather than
    interpolated, so a caller cannot name a path. ``storage`` validates the key again on
    the way in, which is the layer that actually enforces it.
    """
    if name not in ARTIFACT_NAMES:
        raise PlanningError(f"There is no artifact called {name!r}.")
    return f"runs/{run_id}/{ARTIFACT_NAMES[name]}"


def _to_parquet(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    # Column names reaching parquet must be strings; one-hot output can produce
    # non-string labels when the source categories were numeric.
    frame.columns = [str(c) for c in frame.columns]
    frame.to_parquet(buffer, index=True)
    return buffer.getvalue()


def _script_for(result: RunResult, ingested: IngestResult | None) -> bytes:
    """The standalone script that reproduces this run.

    Stored as an artifact rather than offered as a separate call, because it is part of
    what the run *is*: the run's claim is that these decisions produced this data, and
    the script is the form of that claim a user can execute themselves. It carries the
    engine's own definitions, so running it reproduces the run's output hash exactly —
    see :mod:`app.plan_codegen`.
    """
    from app.codegen import SourceFormat
    from app.plan_codegen import generate_from_plan

    source = SourceFormat()
    numeric_columns: list[str] = []
    date_columns: list[str] = []
    if ingested is not None:
        source = SourceFormat(
            kind="csv" if not ingested.delimiter.startswith("n/a") else "excel",
            delimiter=ingested.delimiter,
            encoding=ingested.encoding,
        )
        numeric_columns = ingested.numeric_columns
        date_columns = ingested.datetime_columns

    return generate_from_plan(
        result.plan,
        source=source,
        run_id=result.schema.get("run_id", "") or "this run",
        numeric_columns=numeric_columns,
        date_columns=date_columns,
    ).encode("utf-8")


def _write_artifacts(
    run_id: str,
    result: RunResult,
    ingested: IngestResult | None = None,
    streams: Sequence[str] = (),
) -> dict[str, str]:
    """Store every artifact, and return ``{name: key}``.

    Raises before returning if any one of them fails, so the caller never records a
    partial set. Nothing is written to the database until this has returned.

    Each artifact is built when its turn comes rather than all of them up front, and is
    announced as it lands. Measured on a 36,000-row file, this is where most of a run's
    wall-clock goes — serialising two parquet frames and pickling a fitted pipeline cost
    several times what the fitting did — and before this it was the one stretch of a run
    that reported nothing at all. A progress stream that goes quiet for the longest part
    of the work is telling the user the thing has hung.
    """
    storage = get_storage()
    train = result.X_train.copy()
    train[result.plan.target] = result.y_train
    test = result.X_test.copy()
    test[result.plan.target] = result.y_test

    builders: dict[str, Callable[[], bytes]] = {
        "plan": lambda: json.dumps(
            result.plan.model_dump(mode="json"), indent=2
        ).encode("utf-8"),
        "schema": lambda: json.dumps(result.schema, indent=2).encode("utf-8"),
        "log": lambda: json.dumps(result.log, indent=2, default=str).encode("utf-8"),
        "pipeline": lambda: _dump_pipeline(result),
        "train": lambda: _to_parquet(train),
        "test": lambda: _to_parquet(test),
        "script": lambda: _script_for(result, ingested),
    }

    written: dict[str, str] = {}
    total = len(builders)
    for position, (name, build) in enumerate(builders.items(), start=1):
        payload = build()
        key = artifact_key(run_id, name)
        storage.put(key, payload)
        written[name] = key
        progress.emit(
            streams,
            {
                "at": time.time(),
                "scope": "preprocess",
                "phase": "assemble",
                "subject": name,
                "state": "finished",
                "fact": f"Wrote the {name} artifact — {len(payload):,} bytes.",
                "evidence": {"artifact": name, "bytes": len(payload), "key": key},
                "progress": {"done": position, "total": total},
            },
        )
    return written


def _dump_pipeline(result: RunResult) -> bytes:
    buffer = io.BytesIO()
    joblib.dump(result.pipeline, buffer)
    return buffer.getvalue()


def create_run(session: Session, plan_row: Plan) -> Run:
    """Open a run row for this plan version, before any work is handed to a worker.

    The row exists, with an id, before anything is queued. That id is the whole reason
    this is a separate step: it is also the run's progress stream id, so the caller gets
    back something it can watch rather than a promise it has to wait on. It is written
    and committed by the request; the work is done elsewhere.

    ``queued`` and not ``running``, because at this point nothing is running — the task
    is in a broker and may sit there behind other people's work. A row that said
    ``running`` while it waited would be the kind of small lie this application is built
    not to tell; the worker sets ``running`` when it actually starts.
    """
    plan = plan_object(plan_row)
    run = Run(
        id=uuid.uuid4().hex,
        dataset_id=plan_row.dataset_id,
        plan_id=plan_row.id,
        plan_version=plan_row.version,
        status="queued",
        target=plan.target,
        task=plan.task,
        seed=plan.options.seed,
        test_size=plan.options.test_size,
    )
    session.add(run)
    session.flush()
    return run


def read_dataset_frame(dataset: Dataset) -> IngestResult:
    """Re-read a dataset's stored bytes into a frame.

    Ingestion is deterministic, so this is a cache-free read rather than a copy kept
    somewhere. It happens in the worker now: reading and parsing a large upload is
    itself minutes of work on a big file, and doing it in the process answering HTTP
    was half of what made a run block the server.
    """
    from app.services.ingest import read_upload

    return read_upload(get_storage().get(dataset.storage_key), dataset.filename)


def _record_failure(
    session: Session, run: Run, watching: Sequence[str], exc: BaseException
) -> Run:
    """Mark a run failed, say why on its stream, and leave the row readable.

    Shared by both things that can go wrong inside a worker — the file not being
    readable, and the plan not being executable — so a run that failed looks the same
    to the interface whichever it was.
    """
    run.status = "failed"
    run.completed_at = datetime.now(timezone.utc)
    run.error = {
        "type": type(exc).__name__,
        # The message only. A traceback names filesystem paths and library
        # internals, and this field is served to the browser.
        "message": str(exc)[:2000],
    }
    session.commit()
    progress.emit(
        watching,
        {
            "at": time.time(),
            "scope": "preprocess",
            "phase": "run",
            "subject": run.id,
            "state": "failed",
            "fact": f"The run stopped: {str(exc)[:400]}",
            "evidence": {"run_id": run.id, "type": type(exc).__name__},
            "progress": None,
        },
    )
    return run


def abandon_run(
    session: Session, run: Run, reason: str, streams: Sequence[str] = ()
) -> Run:
    """Close a run that was never handed to a worker, with a reason on its row.

    The queue being unreachable is the case this exists for. The row has already been
    created and committed by then — the client may well be holding its id — so leaving
    it ``queued`` for ever would be the worst of the options: a run that looks like it
    is about to start and never will.
    """
    watching: tuple[str, ...] = tuple(dict.fromkeys([run.id, *streams]))
    return _record_failure(session, run, watching, PlanningError(reason))


def carry_out(
    session: Session,
    run: Run,
    plan_row: Plan,
    frame: pd.DataFrame,
    ingested: IngestResult | None = None,
    streams: Sequence[str] = (),
) -> Run:
    """Execute one already-created run and record its artifacts.

    Everything here happens in a worker process. The run row is set ``running`` as this
    begins and becomes ``succeeded`` only after every artifact is stored, so a worker
    that dies mid-run leaves a row that plainly says it never finished rather than no
    evidence at all.

    Args:
        streams: progress stream ids to publish to besides the run's own id, for a
            caller that subscribed to a token of its own before the run was queued.
    """
    plan = plan_object(plan_row)
    run_id = run.id
    watching: tuple[str, ...] = tuple(dict.fromkeys([run_id, *streams]))

    # Committed, not flushed, and that distinction is load-bearing. Progress events are
    # rows now, written by this same process on its own connection — and an open write
    # transaction here would lock the database against every one of them for the length
    # of the run. SQLite would time out and the narration would be lost; PostgreSQL
    # would merely hold a row lock nobody needs. Each step commits what it knows and
    # lets go.
    run.status = "running"
    session.commit()

    # Announced before anything happens, and carrying what the interface needs to lay
    # out the work it is about to watch: how many columns there are to account for, and
    # what is being predicted.
    progress.emit(
        watching,
        {
            "at": time.time(),
            "scope": "preprocess",
            "phase": "run",
            "subject": run_id,
            "state": "started",
            "fact": (
                f"Running the plan for {plan.target!r} — {plan.task} — over "
                f"{len(frame):,} row(s) and {len(plan.columns)} column(s)."
            ),
            "evidence": {
                "run_id": run_id,
                "target": plan.target,
                "task": plan.task,
                "rows": int(len(frame)),
                "columns": len(plan.columns),
                "plan_version": plan_row.version,
            },
            "progress": None,
        },
    )

    try:
        result = execute(frame, plan, run_id=run_id, streams=streams)
        artifacts = _write_artifacts(run_id, result, ingested, streams=watching)
    except Exception as exc:
        return _record_failure(session, run, watching, exc)

    run.status = "succeeded"
    run.completed_at = datetime.now(timezone.utc)
    run.duration_ms = result.duration_ms
    run.stratified = result.stratified
    run.train_rows = int(len(result.X_train))
    run.test_rows = int(len(result.X_test))
    run.n_features = int(result.X_train.shape[1])

    # Measured on a 36,000-row file this is the single longest step in a run — longer
    # than the fitting — because it reads both prepared frames through SHA-256. It is
    # also the step that makes §6's determinism claim checkable rather than asserted,
    # so it is worth both the time and saying out loud.
    #
    # Announced before it starts as well as after it finishes, which nothing else here
    # needs: every other step reports a fact once the fact exists, and is quick enough
    # that the gap does not read as a stall. This one is a second and a half of silence
    # on a large file, and silence is the thing a progress stream exists to prevent.
    progress.emit(
        watching,
        {
            "at": time.time(),
            "scope": "preprocess",
            "phase": "verify",
            "subject": "output_hash",
            "state": "started",
            "fact": (
                f"Hashing the {run.train_rows + run.test_rows:,} prepared rows, so this "
                "run can be compared against another."
            ),
            "evidence": {"rows": run.train_rows + run.test_rows},
            "progress": None,
        },
    )
    digest = result.output_hash
    progress.emit(
        watching,
        {
            "at": time.time(),
            "scope": "preprocess",
            "phase": "verify",
            "subject": "output_hash",
            "state": "finished",
            "fact": (
                "Hashed the prepared data. Any run of this plan version on this file "
                f"produces {digest[:12]}… — a different digest means something changed."
            ),
            "evidence": {"output_hash": digest},
            "progress": None,
        },
    )
    run.output_hash = digest
    run.feature_schema = result.schema
    run.warnings = result.warnings
    run.checks = result.checks
    run.artifacts = artifacts
    session.commit()
    progress.emit(
        watching,
        {
            "at": time.time(),
            "scope": "preprocess",
            "phase": "run",
            "subject": run_id,
            "state": "finished",
            "fact": (
                f"Finished in {result.duration_ms:,} ms. {run.train_rows:,} training "
                f"row(s) and {run.test_rows:,} held-out row(s), {run.n_features} "
                "feature(s) out."
            ),
            "evidence": {
                "run_id": run_id,
                "duration_ms": result.duration_ms,
                "train_rows": run.train_rows,
                "test_rows": run.test_rows,
                "n_features": run.n_features,
                "output_hash": run.output_hash,
            },
            "progress": None,
        },
    )
    return run


def execute_run(run_id: str, streams: Sequence[str] = ()) -> str:
    """Carry out one queued run, in whatever process picked it up, and say how it ended.

    The worker entry point. It opens its own session because it does not share one with
    the request that queued the run — that request is long over — and it commits,
    because nothing else is going to.

    Everything that can fail is turned into a failed *run* rather than a raised
    exception: a file that has gone missing from storage, an upload that no longer
    parses, a plan that cannot be executed. A worker has nobody to raise at, and a run
    row carrying the reason is what the interface reads and what the user came back to
    look at. The one exception is a run, plan or dataset that is not there at all, which
    is not a failed run but a lost one, and is raised so the task is recorded as failed
    rather than quietly succeeding at nothing.
    """
    from app.db import SessionLocal

    session = SessionLocal()
    try:
        run = session.get(Run, run_id)
        if run is None:
            raise PlanningError(f"There is no run {run_id!r} to carry out.")
        plan_row = session.get(Plan, run.plan_id)
        if plan_row is None:
            raise PlanningError(f"Run {run_id!r} refers to a plan that is gone.")
        dataset = session.get(Dataset, run.dataset_id)
        if dataset is None:
            raise PlanningError(f"Run {run_id!r} refers to a dataset that is gone.")

        watching: tuple[str, ...] = tuple(dict.fromkeys([run_id, *streams]))

        # Reading the file is inside the failure handling, not before it. It used to sit
        # in the request, where a missing or unparseable upload could be answered with a
        # 410 or a 400 before a run existed at all. Queued, there is no request left to
        # answer: the run is already a row the user can open, so the reason belongs on
        # that row.
        try:
            ingested = read_dataset_frame(dataset)
        except Exception as exc:
            _record_failure(session, run, watching, exc)
            session.commit()
            return "failed"

        carry_out(session, run, plan_row, ingested.frame, ingested, streams=streams)
        session.commit()
        return run.status
    finally:
        session.close()


def delete_run_artifacts(run: Run) -> list[str]:
    """Remove a run's stored artifacts. Returns the keys that could not be removed.

    Missing files are not failures — the point is that the key is gone afterwards, and
    a key that was never written is already in that state.
    """
    storage = get_storage()
    failed: list[str] = []
    for key in (run.artifacts or {}).values():
        try:
            storage.delete(key)
        except Exception:
            if storage.exists(key):
                failed.append(key)
    return failed
