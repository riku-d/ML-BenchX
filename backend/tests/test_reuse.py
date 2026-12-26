"""Stage 8 — the same experiment is answered from the database, not run twice.

Everything here goes over HTTP against the real sample file, because the claim being
checked is a claim about what two different users of the product experience: the first
one waits for six model fits, the second one does not, and both see the same numbers.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.fingerprint import FINGERPRINT_VERSION, content_hash
from app.services.ingest import read_upload

SAMPLE = Path(__file__).resolve().parent.parent / "app" / "sample" / "campus_records.csv"
TARGET = "has_backlog"
GOAL = "predict whether a student has a backlog"


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


def _upload(client: TestClient, filename: str) -> str:
    with SAMPLE.open("rb") as handle:
        response = client.post(
            "/api/datasets", files={"file": (filename, handle, "text/csv")}
        )
    assert response.status_code in (200, 201), response.text
    return response.json()["id"]


def _run(client: TestClient, dataset_id: str) -> str:
    plan = client.post(
        f"/api/datasets/{dataset_id}/plan", json={"goal": GOAL, "target": TARGET}
    )
    assert plan.status_code in (200, 201), plan.text
    run = client.post(f"/api/plans/{plan.json()['id']}/run")
    assert run.status_code in (200, 201), run.text
    body = run.json()
    assert body["status"] == "succeeded", body
    return body["id"]


def _await_job(client: TestClient, job_id: str, limit: float = 180.0) -> dict:
    """Poll until the job is terminal. Training really does take a while."""
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        body = client.get(f"/api/training-jobs/{job_id}").json()
        if body["status"] in {"succeeded", "failed"}:
            return body
        time.sleep(0.25)
    raise AssertionError(f"training job {job_id} never finished")


# --------------------------------------------------------------------------------------
# The fingerprint itself
# --------------------------------------------------------------------------------------


def test_same_bytes_under_two_names_share_a_fingerprint() -> None:
    """The filename is not part of the identity. That is the entire point."""
    raw = SAMPLE.read_bytes()
    one = read_upload(raw, "campus_records.csv").frame
    two = read_upload(raw, "campus records (1).csv").frame
    assert content_hash(one) == content_hash(two)


def test_an_edited_cell_changes_the_fingerprint() -> None:
    """One different value is a different dataset, and must not reuse the old answer."""
    frame = read_upload(SAMPLE.read_bytes(), "campus_records.csv").frame
    numeric = [c for c in frame.columns if pd.api.types.is_float_dtype(frame[c])]
    assert numeric, "the sample has no float column to perturb"

    edited = frame.copy()
    # Adding one guarantees a different value, where copying a neighbouring cell only
    # guarantees it when the two happened to differ — which is why this test used to
    # skip itself on some files.
    edited.loc[edited.index[0], numeric[0]] = float(frame[numeric[0]].iloc[0]) + 1.0
    assert content_hash(edited) != content_hash(frame)


def test_reordered_rows_are_a_different_experiment() -> None:
    """Deliberate: the split is taken in file order, so a shuffle changes the scores."""
    frame = read_upload(SAMPLE.read_bytes(), "campus_records.csv").frame
    shuffled = frame.iloc[::-1].reset_index(drop=True)
    assert content_hash(shuffled) != content_hash(frame)


def test_upload_records_the_fingerprint(client: TestClient) -> None:
    from app.db import Dataset, SessionLocal

    dataset_id = _upload(client, "fingerprint_probe.csv")
    session = SessionLocal()
    try:
        row = session.get(Dataset, dataset_id)
        assert row is not None
        assert row.content_hash
        assert row.fingerprint_version == FINGERPRINT_VERSION
    finally:
        session.close()


# --------------------------------------------------------------------------------------
# The reuse itself
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def first_experiment(client: TestClient) -> dict:
    """One dataset trained for real, filling the cache for everything below.

    ``force`` because this fixture's whole job is to put a *fresh* leaderboard in the
    cache: every test in this file uploads the same bytes under a different name, so
    whichever of them ran first may already have filled it, and a fixture that quietly
    served someone else's stored answer would make `test_training_fills_the_cache` pass
    without anything ever being trained.
    """
    dataset_id = _upload(client, "first_upload.csv")
    run_id = _run(client, dataset_id)

    started = client.post(f"/api/runs/{run_id}/training-jobs", json={"force": True})
    assert started.status_code == 202, started.text
    finished = _await_job(client, started.json()["id"])
    assert finished["status"] == "succeeded", finished

    board = client.get(f"/api/runs/{run_id}/models")
    assert board.status_code == 200, board.text
    return {"dataset_id": dataset_id, "run_id": run_id, "board": board.json()}


def test_training_fills_the_cache(client: TestClient, first_experiment: dict) -> None:
    body = client.get(f"/api/runs/{first_experiment['run_id']}/reuse").json()
    assert body["available"] is True
    assert body["best_family"] == first_experiment["board"]["best_family"]
    assert body["source_run_id"] == first_experiment["run_id"]


def test_an_untrained_run_reports_why_not(client: TestClient) -> None:
    dataset_id = _upload(client, "never_trained.csv")
    # A different target, so the cache filled by `first_experiment` cannot match.
    plan = client.post(
        f"/api/datasets/{dataset_id}/plan",
        json={"goal": "predict the attendance percentage", "target": "attendance_pct"},
    )
    assert plan.status_code in (200, 201), plan.text
    run = client.post(f"/api/plans/{plan.json()['id']}/run")
    assert run.status_code in (200, 201), run.text

    body = client.get(f"/api/runs/{run.json()['id']}/reuse").json()
    assert body["available"] is False
    assert "attendance_pct" in body["reason"]


def test_a_second_upload_is_served_from_the_database(
    client: TestClient, first_experiment: dict
) -> None:
    """The whole user story: same file, same question, no training."""
    second_dataset = _upload(client, "someone_elses_copy.csv")
    second_run = _run(client, second_dataset)

    ahead = client.get(f"/api/runs/{second_run}/reuse").json()
    assert ahead["available"] is True, ahead
    assert ahead["source_run_id"] == first_experiment["run_id"]

    started = client.post(f"/api/runs/{second_run}/training-jobs", json={})
    assert started.status_code == 202, started.text
    job = started.json()
    assert job["backend"] == "cache"

    finished = _await_job(client, job["id"])
    assert finished["status"] == "succeeded", finished

    board = client.get(f"/api/runs/{second_run}/models").json()
    assert board["reuse"]["reused"] is True
    assert board["reuse"]["source_run_id"] == first_experiment["run_id"]
    assert board["best_family"] == first_experiment["board"]["best_family"]
    assert [row["family"] for row in board["models"]] == [
        row["family"] for row in first_experiment["board"]["models"]
    ]

    # The explanation travels with the leaderboard, or a reused result would be a
    # leaderboard with the black box back in it.
    explanation = client.get(f"/api/runs/{second_run}/explanation")
    assert explanation.status_code == 200, explanation.text
    assert explanation.json()["family"] == first_experiment["board"]["best_family"]


def test_the_narration_says_nothing_was_trained(
    client: TestClient, first_experiment: dict
) -> None:
    """A hit that did not explain itself would be the worst kind of magic here."""
    dataset_id = _upload(client, "narration_copy.csv")
    run_id = _run(client, dataset_id)
    job = client.post(f"/api/runs/{run_id}/training-jobs", json={}).json()
    _await_job(client, job["id"])

    stream = client.get(f"/api/training-jobs/{job['id']}/stream?after=0")
    assert stream.status_code == 200
    assert "reuse" in stream.text
    assert "Nothing was trained" in stream.text


def test_force_trains_anyway(client: TestClient, first_experiment: dict) -> None:
    """The escape hatch. Reuse saves time; it must not make a result unrepeatable."""
    dataset_id = _upload(client, "forced_copy.csv")
    run_id = _run(client, dataset_id)

    started = client.post(
        f"/api/runs/{run_id}/training-jobs", json={"force": True}
    )
    assert started.status_code == 202, started.text
    job = started.json()
    assert job["backend"] == "celery"

    finished = _await_job(client, job["id"])
    assert finished["status"] == "succeeded", finished

    board = client.get(f"/api/runs/{run_id}/models").json()
    assert "reuse" not in board
    # Determinism is the premise reuse rests on, so a forced retrain of identical data
    # had better agree with the stored answer.
    assert board["best_family"] == first_experiment["board"]["best_family"]


def test_a_different_question_is_not_reused(
    client: TestClient, first_experiment: dict
) -> None:
    """Same table, different target. The cache must not answer it."""
    plan = client.post(
        f"/api/datasets/{first_experiment['dataset_id']}/plan",
        json={"goal": "predict the attendance percentage", "target": "attendance_pct"},
    )
    assert plan.status_code in (200, 201), plan.text
    run = client.post(f"/api/plans/{plan.json()['id']}/run")
    assert run.status_code in (200, 201), run.text

    body = client.get(f"/api/runs/{run.json()['id']}/reuse").json()
    assert body["available"] is False
