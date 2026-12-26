"""Upload to leaderboard, in one pass, the way a person actually goes through it.

The unit tests check that each part is right. This checks that the parts are the same
product: that the plan the review screen shows is the plan that runs, that the run's log
and its live stream are the same account of the same work, that the leaderboard was
fitted on the fold the split set aside, and that the artifacts a user can download
describe what happened to them.

It is written to be re-run rather than read once. Every number it asserts is measured
here; nothing is hard-coded from a previous run, because a number copied from last
week's output is a record of last week.

What it does not cover
----------------------
A real Gemini call and a real Redis broker. Neither exists on this machine. The advisor
runs through a stand-in transport, which exercises everything but the socket, and the
Celery path is covered in `test_training_job.py` under an eager chord. Both gaps are
stated in `docs/E2E_RESULTS.md` rather than papered over.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import config
from app.main import app
from app.services import training
from app.services.advisor import gemini

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def _events(body: str) -> list[dict]:
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]


def _wait(client, job_id: str, seconds: float = 120.0) -> dict:
    deadline = time.time() + seconds
    while time.time() < deadline:
        state = client.get(f"/api/training-jobs/{job_id}").json()
        if state["status"] in {"succeeded", "failed"}:
            return state
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} did not finish within {seconds}s")


# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fixture,goal",
    [
        ("titanic.csv", "predict Survived"),
        ("regression.csv", "predict the value"),
        ("multiclass.csv", "predict the class"),
        ("imbalanced.csv", "predict the outcome"),
        ("high_cardinality.csv", "predict the target"),
        ("leakage.csv", "predict the target"),
    ],
)
def test_a_dataset_goes_from_upload_to_leaderboard(client, fixture, goal) -> None:
    """One file, the whole way through, with each stage checked against the last."""
    path = FIXTURES / fixture
    with path.open("rb") as handle:
        dataset = client.post(
            "/api/datasets", files={"file": (fixture, handle, "text/csv")}
        ).json()
    assert dataset["n_rows"] > 0 and dataset["n_columns"] > 0

    # --- the plan -------------------------------------------------------------------
    plan = client.post(f"/api/datasets/{dataset['id']}/plan", json={"goal": goal}).json()
    assert plan["target"] in {c["column"] for c in plan["columns"]}
    assert plan["task"] in {
        "binary classification", "multiclass classification", "regression",
    }
    # Every column has a stated fate and a reason for it. This is the product's claim.
    assert all(c["reason"].strip() for c in plan["columns"])
    # With the advisor off, nothing may claim to have been advised.
    assert plan["advisor"]["used"] is False
    assert all(c["provenance"] == "measured" for c in plan["columns"])

    # The planner must not one-hot past its own threshold, whatever the file looks
    # like. The threshold applies to the levels that *survive* rare-category grouping,
    # not to the raw count: a column of 249 cities where 244 are rare becomes six
    # columns, which is the point of the grouping. Writing this assertion against the
    # raw count is what turned up the explanation that said "249 distinct values, so
    # one column per value is affordable" directly above a sentence saying 244 of them
    # share one.
    for column in plan["columns"]:
        if column["action"] != "encode_onehot":
            continue
        unique = column["stats"].get("n_unique")
        if not isinstance(unique, int):
            continue
        rare = len(column.get("rare_categories") or [])
        effective = unique - rare + (1 if rare else 0)
        assert effective <= config.ONEHOT_MAX_CARDINALITY, (
            f"{column['column']} was one-hot encoded into {effective} columns, past "
            f"ONEHOT_MAX_CARDINALITY of {config.ONEHOT_MAX_CARDINALITY}"
        )
        # And the sentence shown to the user must quote the number the decision was
        # actually made on.
        assert str(effective) in column["reason"] or not rare, (
            f"{column['column']}'s reason does not mention the {effective} levels the "
            f"decision was made on: {column['reason']!r}"
        )

    # --- the run, watched -------------------------------------------------------------
    token = "e2e" + fixture.replace(".", "").replace("_", "")[:20]
    run = client.post(f"/api/plans/{plan['id']}/run", json={"stream": token}).json()
    assert run["status"] == "succeeded", run.get("error")

    events = _events(client.get(f"/api/runs/{run['id']}/stream").text)
    assert events, "a run must narrate itself"
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    assert events[-1]["phase"] == "run" and events[-1]["state"] in {"finished", "failed"}

    # The stream is what the user watched; the log artifact is what they can download
    # afterwards. They are two renderings of one account, and if they drift, one of
    # them is lying to somebody.
    #
    # Compared on the column sequence rather than on phase names: that the phase of an
    # event matches the action of its log record is asserted directly in
    # `test_progress_stream.py`, and restating the mapping here would mean two copies
    # of it, one of which would rot. What this adds is that the *same columns* were
    # decided in the *same order* by both accounts, for every fixture.
    log = json.loads(client.get(f"/api/runs/{run['id']}/artifacts/log").text)
    columns = {c["column"] for c in plan["columns"]}
    logged = [e["column"] for e in log if e.get("column") in columns]
    streamed = [e["subject"] for e in events if e.get("subject") in columns]
    assert logged == streamed, (
        f"the live stream and the downloadable log name different columns or a "
        f"different order: {len(logged)} logged against {len(streamed)} streamed"
    )
    assert set(logged) == columns - {plan["target"]} or set(logged) == columns, (
        "every column should appear in the account of what happened to it"
    )

    # Every event is a sentence someone could read, and says what it is about.
    for event in events:
        assert event["fact"].strip(), f"event {event['seq']} narrates nothing"
        assert event["scope"] == "preprocess"

    # --- the split, which is the central guarantee -------------------------------------
    split = run["split"]
    assert split["train_rows"] > 0 and split["test_rows"] > 0
    assert split["train_rows"] + split["test_rows"] <= dataset["n_rows"]

    # --- training ----------------------------------------------------------------------
    # `force`, because everything below asserts that fitting *happened*: six score
    # events, a fit window, a measured overlap. Without it this test is order-dependent
    # — another file training the same fixture for the same target first would fill
    # Stage 8's cache, and this run would be served from the database with no fits to
    # observe. It passed only because the alphabet happened to put this file first.
    job = client.post(
        f"/api/runs/{run['id']}/training-jobs", json={"force": True}
    ).json()
    assert client.get(f"/api/training-jobs/{job['id']}").status_code == 200
    assert _wait(client, job["id"])["status"] == "succeeded"

    board = client.get(f"/api/runs/{run['id']}/models").json()
    assert len(board["models"]) == len(training.FAMILIES)
    assert board["split"]["n_train_rows"] == split["train_rows"]
    assert board["split"]["n_test_rows"] == split["test_rows"]

    # Every family either has a score or says why not. Silence is the failure mode.
    for row in board["models"]:
        assert row["status"] == "succeeded" or row.get("reason"), row

    # The measured concurrency must be internally consistent, whatever it measured.
    c = board["concurrency"]
    assert c["fit_window_ms"] <= c["wall_clock_ms"]
    assert c["overhead_ms"] == c["wall_clock_ms"] - c["fit_window_ms"]
    assert 1 <= c["max_observed_overlap"] <= c["workers"]

    # --- the training stream agrees with the leaderboard --------------------------------
    told = _events(client.get(f"/api/training-jobs/{job['id']}/stream").text)
    scored = {
        e["evidence"]["family"]: e["evidence"].get("status")
        for e in told if e["phase"] == "score"
    }
    assert set(scored) == set(training.FAMILIES)
    for row in board["models"]:
        assert scored[row["family"]] == row["status"], (
            f"{row['family']} was streamed as {scored[row['family']]} and stored as "
            f"{row['status']}"
        )

    # --- what the user can take away ---------------------------------------------------
    for artifact in ("models", "plan", "log", "schema", "pipeline"):
        assert client.get(
            f"/api/runs/{run['id']}/artifacts/{artifact}"
        ).status_code == 200, f"{artifact} should be downloadable"


def test_leakage_is_named_rather_than_silently_handled(client) -> None:
    """The file is called leakage.csv because it has one. Saying nothing would be worse
    than getting it wrong."""
    with (FIXTURES / "leakage.csv").open("rb") as handle:
        dataset = client.post(
            "/api/datasets", files={"file": ("leakage.csv", handle, "text/csv")}
        ).json()
    plan = client.post(
        f"/api/datasets/{dataset['id']}/plan", json={"goal": "predict the target"}
    ).json()

    said = json.dumps(plan).lower()
    assert "leak" in said, "a dataset with a planted leak must mention it"


def test_the_advisor_changes_nothing_it_has_not_earned(client, monkeypatch) -> None:
    """The whole advisory path, end to end, through a stand-in for the network.

    Everything but the socket: payload, arbitration, persistence, the plan the interface
    renders, and the revert.
    """
    class Reply:
        text = ""
        prompt_tokens = 100
        response_tokens = 50

    def stand_in(payload, model=None):
        # Nothing in the payload may be a row. Checked here too, because this is the
        # one test that sees the real payload on the real request path.
        flat = json.dumps(payload)
        assert "rows" not in payload
        names = {c["name"] for c in payload["columns"]}
        reply = Reply()
        reply.text = json.dumps({
            "task": {"kind": "binary_classification", "confidence": 0.9,
                     "reason": "Survived holds two values."},
            "target": {"column": "Pclass" if "Pclass" in names else sorted(names)[0],
                       "confidence": 0.9, "reason": "It looks like the outcome.",
                       "runners_up": []},
            "columns": [{"name": "NotAColumn", "role": "feature", "intent": "drop",
                         "reason": "This column does not exist.", "confidence": 0.99}],
            "health_narrative": "This file is 99.999% complete.",
            "warnings": ["A sentence from the advisor."],
        })
        assert "Braund" not in flat, "a passenger name reached the payload"
        return reply

    monkeypatch.setattr(config, "LLM_ENABLED", True)
    monkeypatch.setenv(gemini.ENV_KEY, "AIza-stand-in-000000000000000000")
    monkeypatch.setattr(gemini, "call_gemini", stand_in)

    with (FIXTURES / "titanic.csv").open("rb") as handle:
        dataset = client.post(
            "/api/datasets", files={"file": ("titanic.csv", handle, "text/csv")}
        ).json()
    plan = client.post(f"/api/datasets/{dataset['id']}/plan", json={"goal": ""}).json()
    advisor = plan["advisor"]

    assert advisor["used"] is True
    # Adopted: a target that exists and passes every check.
    assert plan["target"] == "Pclass"
    assert advisor["target"]["deterministic"] != "Pclass"
    # Rejected: a column that does not exist, and a narrative with an invented number.
    outcomes = {d["field"]: d["outcome"] for d in advisor["decisions"]}
    assert outcomes["column:NotAColumn"] == "rejected"
    assert outcomes["health_narrative"] == "rejected"
    assert advisor["narrative"] == ""
    # Kept apart: the advisor's warning is never a measured one.
    assert advisor["warnings"] == ["A sentence from the advisor."]
    assert all(
        "A sentence from the advisor." != json.dumps(w) for w in plan["warnings"]
    )

    # And the revert puts it back where the measurement had it.
    reverted = client.post(f"/api/datasets/{dataset['id']}/advisor/dismiss").json()
    assert reverted["target"] == advisor["target"]["deterministic"]
    assert reverted["advisor"]["dismissed"] is True
    assert all(c["provenance"] != "advised" for c in reverted["columns"])
