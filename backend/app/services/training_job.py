"""Running one training job, by either executor.

The work is the same whoever does it: fit six families, score them on the held-out
fold, rank them, explain the winner, store the two artifacts. What changes between the
thread path and the Celery path is only *where* each fit happens — and because the
pieces below are written once and called from both, that is all that changes. There is
no second leaderboard implementation to drift from the first.

Each fit reads the folds back from the run's own stored artifacts rather than being
handed them. Under Celery that is necessary: a worker shares no memory with whoever
dispatched it, and the alternative is putting two dataframes through a message broker.
The thread path pays six parquet reads it did not strictly need, which measured in the
tens of milliseconds and buys one code path instead of two.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from sqlalchemy import update
from sqlalchemy.orm import Session

from app.config import SEED, TRAINING_BACKEND, TRAINING_CONCURRENCY
from app.db import Run, SessionLocal, TrainingJob
from app.services import jobs, results, training
from app.services.families import label as family_label

__all__ = ["dispatch", "fit_part", "finish_job", "run_with_threads"]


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
# The two executors
# --------------------------------------------------------------------------------------


def run_with_threads(job_id: str, run_id: str) -> None:
    """Fit the six families here, in a pool, and finish the job.

    The in-process path, and the default. It needs no broker, no worker and nothing
    installed, which is why it is the one the application falls back to and why it is
    kept exactly as capable as the other: same events, same artifacts, same leaderboard.
    """
    session = SessionLocal()
    try:
        job = session.get(TrainingJob, job_id)
        if job is None:
            return
        jobs.mark_running(session, job)
        jobs.record(session, job_id, jobs.event(
            phase="job", subject=job_id, state="started",
            fact=(
                f"Training {len(training.FAMILIES)} families, up to "
                f"{TRAINING_CONCURRENCY} at a time, in this process."
            ),
            evidence={
                "job_id": job_id,
                "families": list(training.FAMILIES),
                "labels": _labels(run_id),
                "workers": TRAINING_CONCURRENCY,
                "backend": "threads",
            },
        ))
        session.commit()
    finally:
        session.close()

    with ThreadPoolExecutor(
        max_workers=TRAINING_CONCURRENCY, thread_name_prefix="train"
    ) as pool:
        parts = list(pool.map(lambda f: fit_part(job_id, run_id, f), training.FAMILIES))

    finish_job(job_id, run_id, parts)


def dispatch(session: Session, run: Run, backend: str | None = None) -> TrainingJob:
    """Open a job for this run and set it going.

    Returns as soon as the work is *under way*, not when it is done — under either
    executor. The thread path gets a thread of its own rather than running inline,
    because the alternative is a request held open for the length of the job and a
    client that cannot watch its own job until after it has finished.
    """
    if run.status != "succeeded":
        raise jobs.JobError(
            f"This run's status is {run.status!r}. Only a run that finished has data to "
            "train on."
        )

    chosen = (backend or TRAINING_BACKEND).lower()
    if chosen not in {"threads", "celery"}:
        raise jobs.JobError(f"{chosen!r} is not a training backend.")

    job = jobs.create_job(session, run, chosen)
    job_id, run_id = job.id, run.id

    # Committed before anything is told to go and work on it. `create_job` only
    # flushes, and a flush is invisible outside this transaction: a worker that picked
    # the task up in the window between the dispatch and the commit would look for this
    # job and not find it. That is not hypothetical — running the chord eagerly, where
    # the gap is the whole task, failed with exactly that: "There is no training job".
    # A fast broker makes the window small, not absent.
    session.commit()

    if chosen == "celery":
        from app.tasks import dispatch_chord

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

        dispatch_id = dispatch_chord(job_id, run_id)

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

    threading.Thread(
        target=run_with_threads, args=(job_id, run_id),
        name=f"train-{job_id[:8]}", daemon=True,
    ).start()
    return job
