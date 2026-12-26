"""Running one training job on the Celery workers.

Fit six families, score them on the held-out fold, rank them, explain the winner, store
the two artifacts. Each family is fitted in a worker process of its own, so a long fit
holds a worker rather than the web server, and six concurrent users queue against the
pool instead of competing for one process's CPU.

There used to be a second, in-process executor that fitted the families in a thread
pool. It was removed when the application became multi-user. It was never wrong, but it
put the work in the process answering HTTP: one person training a large table made the
API unresponsive for everyone, an unbounded number of pools could be created at once,
and a restart killed every job in flight with no record of where it had got to. None of
those is acceptable once more than one person is using the thing. Running the fits
somewhere the request cannot block, and that survives a redeploy, is the whole reason a
broker is here.

Each fit reads the folds back from the run's own stored artifacts rather than being
handed them, because a worker shares no memory with whoever dispatched it and the
alternative is putting two dataframes through a message broker.
"""

from __future__ import annotations

import time
from typing import Any

from sqlalchemy import update
from sqlalchemy.orm import Session

from app.config import SEED, TRAINING_CONCURRENCY
from app.db import CachedResult, Dataset, Run, SessionLocal, TrainingJob
from app.services import jobs, results, reuse, training
from app.services.families import label as family_label

__all__ = ["dispatch", "fit_part", "finish_job", "serve_from_cache"]


def _labels(run_id: str) -> dict[str, str]:
    """Every family's display name for this run's task.

    Sent with the opening event so the interface can draw six labelled lanes before any
    of them has a result. Regression and classification name the same family
    differently — "Ridge Regression" against "Logistic Regression" — which is exactly
    the kind of thing a client-side lookup table gets wrong.
    """
    session = SessionLocal()
    try:
        run = session.get(Run, run_id)
        kind = (
            "classification"
            if run is not None and training.is_classification(run.task)
            else "regression"
        )
    finally:
        session.close()
    return {family: family_label(family, kind) for family in training.FAMILIES}


def _load(session: Session, run_id: str) -> Run:
    run = session.get(Run, run_id)
    if run is None:
        raise jobs.JobError(f"There is no run {run_id!r}.")
    return run


def _folds(run: Run):
    """The four frames, read back from what the run stored."""
    train_frame = results.read_fold(run, "train")
    test_frame = results.read_fold(run, "test")
    X_train, y_train = results.split_target(train_frame, run.target, "training")
    X_test, y_test = results.split_target(test_frame, run.target, "held-out")
    return X_train, y_train, X_test, y_test


# --------------------------------------------------------------------------------------
# One family
# --------------------------------------------------------------------------------------


def fit_part(job_id: str, run_id: str, family: str) -> dict[str, Any]:
    """Fit and score one family, and leave its estimator where the winner can be found.

    Returns a JSON-safe part: the payload, and the span it occupied on the wall clock.
    Nothing here is a live object, because this value may have to cross a broker.

    Exceptions inside the fit are already caught by :func:`training.train_one`, which
    records a reason instead of a number. An exception *here* — storage gone, the folds
    unreadable — is a failure of this part alone, and is reported as one so the other
    five still produce a leaderboard.
    """
    session = SessionLocal()
    try:
        run = _load(session, run_id)
        classification = training.is_classification(run.task)
        kind = "classification" if classification else "regression"
        seed = run.seed or SEED

        jobs.record(session, job_id, jobs.event(
            phase="fit", subject=family, state="started",
            fact=f"Fitting {family_label(family, kind)}.",
            # The label travels with the event. The interface draws a lane for a family
            # before any score exists for it, and deriving the label from the family
            # name there would be a second naming scheme to keep in step with this one.
            evidence={"family": family, "label": family_label(family, kind)},
        ))
        session.commit()

        X_train, y_train, X_test, y_test = _folds(run)
        estimator = training.estimators_for(classification, seed)[family]
        outcome = training.train_one(
            family, estimator, X_train, y_train, X_test, y_test,
            classification, seed, time.time,
        )

        if outcome.model is not None:
            jobs.put_fitted(job_id, family, outcome.model, outcome.X_used)

        part = {
            "family": family,
            "payload": jobs._json_safe(outcome.payload),
            "started": outcome.started,
            "finished": outcome.finished,
        }

        metrics = outcome.payload.get("metrics") or {}
        primary = training.PRIMARY_METRIC[kind]
        jobs.record(session, job_id, jobs.event(
            phase="score",
            subject=family,
            state="finished" if outcome.payload["status"] == "succeeded" else outcome.payload["status"],
            fact=(
                f"{family_label(family, kind)} scored {metrics[primary]:.4f} on {primary} "
                f"in {outcome.payload['train_ms']:,} ms."
                if outcome.payload["status"] == "succeeded"
                else f"{family_label(family, kind)}: {outcome.payload.get('reason', 'no result')}"
            ),
            evidence={
                "family": family,
                "label": family_label(family, kind),
                "status": outcome.payload["status"],
                "metrics": jobs._json_safe(metrics),
                "primary_metric": primary,
                "train_ms": outcome.payload.get("train_ms"),
                "started": outcome.started,
                "finished": outcome.finished,
            },
        ))
        session.commit()
        return part
    except Exception as exc:  # noqa: BLE001 — one part's failure is not the job's
        session.rollback()
        try:
            jobs.record(session, job_id, jobs.event(
                phase="score", subject=family, state="failed",
                fact=f"{family} could not be run: {str(exc)[:200]}",
                evidence={"family": family, "type": type(exc).__name__},
            ))
            session.commit()
        except Exception:
            session.rollback()
        return {
            "family": family,
            "payload": {"status": "failed", "reason": f"{type(exc).__name__}: {str(exc)[:300]}"},
            "started": time.time(),
            "finished": time.time(),
        }
    finally:
        session.close()


# --------------------------------------------------------------------------------------
# Putting it together
# --------------------------------------------------------------------------------------


def finish_job(job_id: str, run_id: str, parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Rank the six parts, explain the winner, store the artifacts, close the job.

    The scratch estimators are deleted before this returns, whatever happened. Six
    pickled forests per job is not a rounding error, and a job that failed has no more
    claim on the disk than one that worked.
    """
    session = SessionLocal()
    families = [part["family"] for part in parts]
    try:
        job = session.get(TrainingJob, job_id)
        if job is None:
            raise jobs.JobError(f"There is no training job {job_id!r}.")
        run = _load(session, run_id)
        started_at = jobs.as_utc(job.started_at or job.created_at)

        jobs.record(session, job_id, jobs.event(
            phase="assemble", subject="leaderboard", state="started",
            fact=f"All {len(parts)} families reported. Ranking them against the baseline.",
            evidence={"families": families},
        ))
        session.commit()

        X_train, y_train, X_test, y_test = _folds(run)
        classification = training.is_classification(run.task)
        kind = "classification" if classification else "regression"
        metric = training.PRIMARY_METRIC[kind]
        seed = run.seed or SEED

        baseline = training.baseline_for(
            X_train, y_train, X_test, y_test, classification, metric, seed
        )
        jobs.record(session, job_id, jobs.event(
            phase="baseline", subject="dummy", state="finished",
            fact=(
                baseline.get("note")
                or f"Trivial baseline: {baseline.get('strategy', 'none')}."
            ),
            evidence=jobs._json_safe(baseline),
        ))
        session.commit()

        outcomes = {
            part["family"]: training.Outcome(
                family=part["family"],
                payload=part["payload"],
                started=float(part["started"]),
                finished=float(part["finished"]),
            )
            for part in parts
        }
        duration_ms = int((time.time() - started_at.timestamp()) * 1000) if started_at else 0

        report = training.assemble_report(
            outcomes=outcomes,
            baseline=baseline,
            task=run.task,
            seed=seed,
            workers=TRAINING_CONCURRENCY,
            duration_ms=max(duration_ms, 1),
            n_train_rows=int(len(X_train)),
            n_test_rows=int(len(X_test)),
            n_features=int(X_train.shape[1]),
            executor=job.backend,
        )

        # ---- the winner's explanation ------------------------------------------------
        if report.best_family:
            jobs.record(session, job_id, jobs.event(
                phase="explain", subject=report.best_family, state="started",
                fact=f"Explaining {family_label(report.best_family, kind)}, which came first.",
                evidence={"family": report.best_family},
            ))
            session.commit()
            try:
                model, background = jobs.load_fitted(job_id, report.best_family)
                report.fitted[report.best_family] = model
                if background is not None:
                    report.fit_frames[report.best_family] = background
            except jobs.JobError:
                # The leaderboard stands; only the explanation is lost, and
                # `persist_results` says so in the artifact rather than inventing one.
                pass

        payload = results.persist_results(session, run, report, X_train, X_test, y_test)
        overlap = report.concurrency.get("max_observed_overlap")
        jobs.record(session, job_id, jobs.event(
            phase="assemble", subject="leaderboard", state="finished",
            fact=(
                f"{report.best_family or 'No family'} came first on {metric}. "
                f"Up to {overlap} of {len(parts)} families were fitting at the same "
                f"moment, measured from their own spans."
            ),
            evidence={
                "best_family": report.best_family,
                "primary_metric": metric,
                "concurrency": jobs._json_safe(report.concurrency),
            },
        ))

        job = session.get(TrainingJob, job_id)
        jobs.mark_finished(session, job, report.duration_ms)
        jobs.record(session, job_id, jobs.event(
            phase="job", subject=job_id, state="finished",
            fact=(
                f"Trained {len(parts)} families in {report.duration_ms:,} ms on "
                f"{job.backend}."
            ),
            evidence={"job_id": job_id, "duration_ms": report.duration_ms},
        ))
        session.commit()
        return payload

    except Exception as exc:  # noqa: BLE001 — a job that fails is a job that is recorded
        session.rollback()
        job = session.get(TrainingJob, job_id)
        if job is not None:
            jobs.mark_failed(session, job, exc)
            try:
                jobs.record(session, job_id, jobs.event(
                    phase="job", subject=job_id, state="failed",
                    fact=f"The training job stopped: {str(exc)[:400]}",
                    evidence={"job_id": job_id, "type": type(exc).__name__},
                ))
            except Exception:
                pass
            session.commit()
        raise
    finally:
        jobs.discard_scratch(job_id, families)
        session.close()


# --------------------------------------------------------------------------------------
# Closing a job without fitting
# --------------------------------------------------------------------------------------


def serve_from_cache(session: Session, run: Run, cached: CachedResult) -> TrainingJob:
    """Close a job immediately with a stored experiment's results.

    A job row is opened even though nothing is fitted, and that is on purpose. The
    browser asked to train and is given something to watch; if a hit returned no job,
    every caller would need a second code path for "there is nothing to watch" and the
    screen would have no way to say why. So the job exists, it succeeds in milliseconds,
    and its narration carries one `reuse` event explaining what was skipped and whose
    experiment is being served.

    The elapsed time recorded is this job's own — the few milliseconds spent on the
    lookup and the copy — not the original's. How long the first one took is reported
    separately as `original_training_ms`, because conflating the two would make a
    leaderboard that was served in 40 ms claim it had been fitted in four minutes.
    """
    started = time.time()
    job = jobs.create_job(session, run, "cache")
    job_id = job.id
    jobs.mark_running(session, job)
    session.commit()

    payload = reuse.serve(session, run, cached)
    detail = reuse.describe(cached)
    session.commit()

    saved = max(cached.training_ms, 0)
    jobs.record(session, job_id, jobs.event(
        phase="reuse", subject=cached.id, state="finished",
        fact=(
            f"This exact table has been trained on {run.target} before, so none of the "
            f"{len(training.FAMILIES)} families was fitted again. "
            f"{family_label(cached.best_family, 'classification' if training.is_classification(run.task) else 'regression')} "
            f"won then and is the winner shown now"
            + (f", saving {saved:,} ms of fitting." if saved else ".")
        ),
        evidence=jobs._json_safe(detail),
    ))
    session.commit()

    duration_ms = max(int((time.time() - started) * 1000), 1)
    job = session.get(TrainingJob, job_id)
    jobs.mark_finished(session, job, duration_ms)
    jobs.record(session, job_id, jobs.event(
        phase="job", subject=job_id, state="finished",
        fact=(
            f"Served a stored leaderboard in {duration_ms:,} ms. Nothing was trained."
        ),
        evidence={"job_id": job_id, "duration_ms": duration_ms, "reuse": detail},
    ))
    session.commit()
    session.expire_all()
    return session.get(TrainingJob, job_id) or job


def dispatch(
    session: Session,
    run: Run,
    backend: str | None = None,
    force: bool = False,
) -> TrainingJob:
    """Open a job for this run and hand it to the workers.

    Returns as soon as the chord is *queued*, not when it is done: the request is over
    in milliseconds and the client watches the job's own event stream from there.

    Before the workers are involved, the stored experiments are checked: if this exact
    table has already been trained for this exact target and task, the job is closed
    with those results instead. ``force=True`` skips that check and trains anyway, which
    is the escape hatch for someone who does not believe the cached answer — the point
    of reuse is to save time, not to make a result unrepeatable.

    ``backend`` is still accepted so that a client asking for an executor that no longer
    exists is told so, rather than silently given a different one. ``"celery"`` is the
    only answer.
    """
    if run.status != "succeeded":
        raise jobs.JobError(
            f"This run's status is {run.status!r}. Only a run that finished has data to "
            "train on."
        )

    # The request is validated before the cache is consulted, not after. A nonsense
    # executor is a nonsense request whether or not the answer happens to be stored,
    # and letting a cache hit absolve it would mean the same call was rejected on a cold
    # database and accepted on a warm one.
    chosen = (backend or "celery").lower()
    if chosen == "threads":
        raise jobs.JobError(
            "The in-process 'threads' executor was removed. Training runs on the Celery "
            "workers; omit the backend or ask for 'celery'."
        )
    if chosen != "celery":
        raise jobs.JobError(f"{chosen!r} is not a training backend.")

    if not force:
        dataset = session.get(Dataset, run.dataset_id)
        cached = reuse.lookup(
            session,
            dataset.content_hash if dataset else None,
            run.target,
            run.task,
            dataset.fingerprint_version if dataset else 0,
        )
        if cached is not None:
            return serve_from_cache(session, run, cached)

    # The whole-matrix ceiling, checked here rather than inside a worker. Every family
    # would refuse a matrix this wide for the same reason, so queueing six fits to
    # collect six identical refusals wastes six workers to tell the user something this
    # request already knows. It is read from the run's own schema — no parquet is opened
    # in the web process to answer it.
    #
    # It sits after the cache because a stored leaderboard is not work: if this table
    # somehow has one, serving it is still the right answer.
    n_features = int((run.feature_schema or {}).get("n_features") or 0)
    if n_features > training.HARD_FEATURE_CEILING:
        raise jobs.JobError(
            f"No model was trained: the encoded matrix is {n_features:,} columns wide, "
            f"above the ceiling of {training.HARD_FEATURE_CEILING:,}. This almost always "
            "means a high-cardinality column was one-hot encoded; change its encoding in "
            "the plan to frequency or target encoding and run again."
        )

    job = jobs.create_job(session, run, chosen)
    job_id, run_id = job.id, run.id

    # Committed before anything is told to go and work on it. `create_job` only
    # flushes, and a flush is invisible outside this transaction: a worker that picked
    # the task up in the window between the dispatch and the commit would look for this
    # job and not find it. That is not hypothetical — running the chord eagerly, where
    # the gap is the whole task, failed with exactly that: "There is no training job".
    # A fast broker makes the window small, not absent.
    session.commit()

    from app.tasks import QueueUnavailable, dispatch_chord

    # Everything this request has to say about the job is said *before* the work is
    # handed over, and nothing about its state is written afterwards. The first
    # version marked the job running after dispatching, which is a write racing six
    # workers for the same row: run eagerly, where the whole chord completes inside
    # the dispatch call, it overwrote a job the callback had already marked
    # succeeded, and left it reading "running" for ever. A real broker makes that
    # window small rather than absent — the workers are the authority on a job's
    # state from the moment they are told about it.
    jobs.mark_running(session, job)
    jobs.record(session, job_id, jobs.event(
        phase="queued", subject=job_id, state="started",
        fact=(
            f"Queued {len(training.FAMILIES)} families for the workers. Each one is "
            "fitted in its own process."
        ),
        evidence={
            "job_id": job_id,
            "families": list(training.FAMILIES),
            "labels": _labels(run.id),
            "workers": TRAINING_CONCURRENCY,
            "backend": "celery",
        },
    ))
    session.commit()

    # An unreachable queue is now the difference between training and not training at
    # all, so it is caught here and reported as what it is rather than surfacing as a
    # 500. The job is marked failed rather than left open: a queue that is down will not
    # come up because a row is waiting for it, and a job stuck on "running" for ever is
    # a state this codebase has already been bitten by once.
    try:
        dispatch_id = dispatch_chord(job_id, run_id)
    except QueueUnavailable as exc:
        unreachable = jobs.JobError(
            "The training queue could not be reached, so this job was not started. "
            "Check that the broker is running and that MLBENCHX_BROKER_URL points at "
            "it."
        )
        # `mark_failed` stores the message it is given, not the driver's, because the
        # driver's names a host and a port and this field is served to the browser.
        jobs.mark_failed(session, job, unreachable)
        session.commit()
        raise unreachable from exc

    # Column-scoped, so it cannot carry a stale status back over whatever the
    # workers have written since.
    session.execute(
        update(TrainingJob)
        .where(TrainingJob.id == job_id)
        .values(dispatch_id=dispatch_id)
    )
    session.commit()
    session.expire_all()
    return session.get(TrainingJob, job_id) or job
