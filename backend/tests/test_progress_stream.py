"""Watching a run happen, and the guarantee that makes it worth watching.

The point of this transport is not that a progress bar moves. It is that what the bar
says is the same thing the step log will say afterwards. An animation narrating the run
in its own words would be a second account of the same events, and the two would drift —
invisibly, because each would look right on its own. So the test that matters here is
:func:`test_the_stream_and_the_log_are_the_same_account`: it runs a plan, reads the
stream, reads the stored log, and holds them to each other action by action and sentence
by sentence.

The rest covers the transport itself: replay for a client that arrived late (which is
every client, since execution is synchronous), resumption after a dropped connection,
and the bounds that stop a long-lived server from remembering every run forever.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import config, progress
from app.main import app

FIXTURES = Path(__file__).parent / "fixtures"
TITANIC = FIXTURES / "titanic.csv"


@pytest.fixture(autouse=True)
def clean_streams():
    """No test sees another's events."""
    progress.reset()
    yield
    progress.reset()


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def plan_id(client) -> str:
    with TITANIC.open("rb") as handle:
        dataset = client.post(
            "/api/datasets", files={"file": ("titanic.csv", handle, "text/csv")}
        )
    assert dataset.status_code == 201, dataset.text
    plan = client.post(
        f"/api/datasets/{dataset.json()['id']}/plan", json={"goal": "predict Survived"}
    )
    assert plan.status_code == 201, plan.text
    return plan.json()["id"]


def read_events(response) -> list[dict]:
    """Parse an SSE body into its events, ignoring comments and keep-alives."""
    events: list[dict] = []
    for block in response.text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


# --------------------------------------------------------------------------------------
# The guarantee
# --------------------------------------------------------------------------------------


def test_the_stream_and_the_log_are_the_same_account(client, plan_id) -> None:
    """Every event matches its log record — same order, same sentence, same column.

    If this fails, something has started describing the run twice. The fix is never to
    adjust one description until it matches the other; it is to find the second source
    and delete it.
    """
    run = client.post(f"/api/plans/{plan_id}/run").json()
    assert run["status"] == "succeeded", run

    stream = client.get(f"/api/runs/{run['id']}/stream")
    assert stream.status_code == 200
    assert stream.headers["content-type"].startswith("text/event-stream")

    events = read_events(stream)
    log = client.get(f"/api/runs/{run['id']}/artifacts/log").json()

    # Only the events that claim to come from a log record are compared. The others
    # describe things the log does not cover: the run starting and ending, and the
    # artifacts being written, which happen after the log is closed.
    described = [event for event in events if "log_seq" in event["evidence"]]

    assert len(described) == len(log), (
        f"{len(described)} event(s) against {len(log)} log record(s) — one of the two "
        "is describing something the other does not."
    )
    for event, record in zip(described, log, strict=True):
        assert event["fact"] == record["reason"]
        assert event["evidence"]["log_seq"] == record["seq"]
        assert event["subject"] in {record["column"], record["step"]}
        assert event["phase"] == progress.phase_of(record["stage"], record["action"])


def test_every_column_is_named_once_in_the_stream(client, plan_id) -> None:
    """§5's invariant, read off the stream rather than the log."""
    run = client.post(f"/api/plans/{plan_id}/run").json()
    events = read_events(client.get(f"/api/runs/{run['id']}/stream"))

    plan = client.get(f"/api/runs/{run['id']}/artifacts/plan").json()
    planned = {entry["column"] for entry in plan["columns"]}
    named = {e["subject"] for e in events if e["phase"] in COLUMN_PHASES}
    assert named == planned


def test_the_run_brackets_itself(client, plan_id) -> None:
    run = client.post(f"/api/plans/{plan_id}/run").json()
    events = read_events(client.get(f"/api/runs/{run['id']}/stream"))

    assert events[0]["phase"] == "run" and events[0]["state"] == "started"
    assert events[0]["evidence"]["target"] == "Survived"
    assert events[-1]["phase"] == "run" and events[-1]["state"] == "finished"
    assert events[-1]["evidence"]["run_id"] == run["id"]
    assert events[-1]["evidence"]["n_features"] == run["n_features"]

    # Contiguous, so a client can tell a gap from a pause.
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))


COLUMN_PHASES = {"impute", "encode", "derive", "drop", "keep"}


def _counted(events, phases) -> list[dict]:
    return [e["progress"] for e in events if e["phase"] in phases and e["progress"]]


def test_the_column_rail_knows_how_far_along_it_is(client, plan_id) -> None:
    """Column events carry a position, so a reader can be told 4 of 11 rather than a %."""
    run = client.post(f"/api/plans/{plan_id}/run").json()
    events = read_events(client.get(f"/api/runs/{run['id']}/stream"))

    counted = _counted(events, COLUMN_PHASES)
    assert counted, "no event said how far through the columns it was"
    assert len({p["total"] for p in counted}) == 1, "the denominator moved mid-run"
    assert [p["done"] for p in counted] == list(range(1, len(counted) + 1))


def test_writing_the_artifacts_is_not_a_silent_stretch(client, plan_id) -> None:
    """The longest part of a run used to report nothing, which reads as a hang."""
    run = client.post(f"/api/plans/{plan_id}/run").json()
    events = read_events(client.get(f"/api/runs/{run['id']}/stream"))

    named = [e["evidence"]["artifact"] for e in events if e["phase"] == "assemble"]
    assert set(named) == set(run["artifacts"]), (
        "the stream and the run disagree about which artifacts exist"
    )
    counted = _counted(events, {"assemble"})
    assert [p["done"] for p in counted] == list(range(1, len(named) + 1))
    assert all(e["evidence"]["bytes"] > 0 for e in events if e["phase"] == "assemble")


# --------------------------------------------------------------------------------------
# The transport
# --------------------------------------------------------------------------------------


def test_the_long_step_says_so_before_it_starts(client, plan_id) -> None:
    """Hashing the output is the longest step in a run and must not be silent.

    Everything else reports a fact once the fact exists. Hashing cannot: on a large
    file it is well over a second of work, and a stream that says nothing for that long
    is indistinguishable from one that has stopped.
    """
    run = client.post(f"/api/plans/{plan_id}/run").json()
    events = read_events(client.get(f"/api/runs/{run['id']}/stream"))

    hashing = [e for e in events if e["subject"] == "output_hash"]
    assert [e["state"] for e in hashing] == ["started", "finished"]
    assert hashing[1]["evidence"]["output_hash"] == run["output_hash"]
    # Said before the run is over, not alongside the summary.
    assert events.index(hashing[0]) < events.index(hashing[1]) < len(events) - 1


def test_no_stretch_of_a_run_goes_unaccounted_for(client, plan_id) -> None:
    """Each named stage of a run appears, in the order a reader would expect it."""
    run = client.post(f"/api/plans/{plan_id}/run").json()
    events = read_events(client.get(f"/api/runs/{run['id']}/stream"))

    order = [e["phase"] for e in events]
    for earlier, later in (
        ("run", "split"), ("split", "fit"), ("fit", "check"),
        ("check", "verify"), ("verify", "assemble"),
    ):
        assert order.index(earlier) < order.index(later), f"{earlier} came after {later}"
    assert order[-1] == "run"


def test_a_run_that_stops_says_so_and_closes(client, plan_id, monkeypatch) -> None:
    """A failed run must end the stream, not leave a client waiting on a terminal event.

    Forced, because the real paths into this are well guarded: the uploader refuses a
    file too small to split and the planner refuses a target with nothing in it, so the
    inputs that would make `execute` raise do not survive long enough to reach it.
    """
    from app.services import planning as planning_module

    def explode(*args, **kwargs):
        raise ValueError("the fold could not be built")

    monkeypatch.setattr(planning_module, "execute", explode)
    token = "failure-watch-01"
    run = client.post(f"/api/plans/{plan_id}/run", json={"stream": token}).json()
    assert run["status"] == "failed"

    events = read_events(client.get(f"/api/progress/{token}"))
    assert [e["state"] for e in events if e["phase"] == "run"] == ["started", "failed"]
    assert "the fold could not be built" in events[-1]["fact"]
    assert events[-1]["evidence"]["type"] == "ValueError"
    # The failure is the last word: replaying adds nothing after it.
    assert read_events(client.get(f"/api/progress/{token}")) == events
    assert progress.is_done(token)


def test_a_token_lets_a_caller_name_the_stream_before_the_run_exists(client, plan_id) -> None:
    """The case the token exists for: the run id is not knowable in advance."""
    token = "watch-me-0001"
    run = client.post(f"/api/plans/{plan_id}/run", json={"stream": token}).json()

    by_token = read_events(client.get(f"/api/progress/{token}"))
    by_run_id = read_events(client.get(f"/api/runs/{run['id']}/stream"))

    assert [e["fact"] for e in by_token] == [e["fact"] for e in by_run_id]
    assert [e["seq"] for e in by_token] == [e["seq"] for e in by_run_id]


def test_a_late_client_is_told_the_whole_story(client, plan_id) -> None:
    """Execution is synchronous, so every client is a late client."""
    run = client.post(f"/api/plans/{plan_id}/run").json()
    first = read_events(client.get(f"/api/runs/{run['id']}/stream"))
    second = read_events(client.get(f"/api/runs/{run['id']}/stream"))
    assert first == second, "replaying a finished run gave two different accounts"


def test_a_reconnecting_client_resumes_rather_than_repeats(client, plan_id) -> None:
    run = client.post(f"/api/plans/{plan_id}/run").json()
    whole = read_events(client.get(f"/api/runs/{run['id']}/stream"))

    resumed = read_events(
        client.get(f"/api/runs/{run['id']}/stream", headers={"Last-Event-ID": "5"})
    )
    assert [e["seq"] for e in resumed] == [e["seq"] for e in whole if e["seq"] > 5]


def test_the_frames_carry_the_id_a_browser_resumes_from(client, plan_id) -> None:
    run = client.post(f"/api/plans/{plan_id}/run").json()
    body = client.get(f"/api/runs/{run['id']}/stream").text
    assert "id: 1\nevent: progress\ndata: " in body


def test_an_unknown_run_is_not_a_stream(client) -> None:
    assert client.get("/api/runs/nope/stream").status_code == 404


def test_a_token_that_could_not_be_one_is_refused(client) -> None:
    assert client.get("/api/progress/../etc").status_code in {400, 404}
    assert client.get("/api/progress/short").status_code == 400


def test_a_token_nothing_ever_runs_closes_itself(client, monkeypatch) -> None:
    """A mistyped token must not hold a connection open until the browser gives up."""
    monkeypatch.setattr(config, "PROGRESS_STREAM_TIMEOUT_SECONDS", 0)
    monkeypatch.setattr(config, "PROGRESS_POLL_SECONDS", 0.01)
    response = client.get("/api/progress/nothing-will-run-here")
    assert response.status_code == 200
    assert read_events(response) == []
    assert "timed out" in response.text


# --------------------------------------------------------------------------------------
# Bounds
# --------------------------------------------------------------------------------------


def test_a_stream_keeps_only_its_last_events(monkeypatch) -> None:
    """Trimming is periodic, so this asks for it on every event to see the bound.

    ``_TRIM_EVERY`` is a throttle on a DELETE, not part of the promise. The promise is
    that a stream is cut back to its last ``PROGRESS_BUFFER`` events and that the
    numbering is not restarted when it is — a client resuming from ``seq`` 7 must not be
    handed a fresh event numbered 1.
    """
    monkeypatch.setattr(progress, "PROGRESS_BUFFER", 3)
    monkeypatch.setattr(progress, "_TRIM_EVERY", 1)
    for index in range(10):
        progress.emit(["s"], {"phase": "keep", "fact": str(index)})
    kept = progress.since("s")
    assert [e["fact"] for e in kept] == ["7", "8", "9"]
    assert [e["seq"] for e in kept] == [8, 9, 10], "numbering must survive eviction"


def test_the_least_recently_written_stream_is_forgotten_first(monkeypatch) -> None:
    """Past the cap, the stream whose newest event is oldest goes.

    This changed when progress moved from a dict to a table, and the change is real
    rather than incidental: the buffer evicted by least-recently-*used*, where a read
    counted as a use. A read is a SELECT now, and giving it the power to postpone an
    eviction would mean writing a row every time somebody looked at one. So the order is
    by last write.

    What that gives up: a client still reading a stream nothing is writing to can have
    it swept out from under it. It takes ``PROGRESS_MAX_STREAMS`` newer streams to do
    that — 64 by default, where one run uses two — and the reader gets an empty stream
    rather than a wrong one.
    """
    monkeypatch.setattr(progress, "PROGRESS_MAX_STREAMS", 3)
    monkeypatch.setattr(progress, "_SWEEP_EVERY", 0.0)
    for name in ("a", "b", "c"):
        progress.emit([name], {"phase": "keep", "fact": name})
    progress.since("a")  # a read no longer protects anything
    progress.emit(["d"], {"phase": "keep", "fact": "d"})

    assert set(progress.known_streams()) == {"b", "c", "d"}
    assert progress.since("a") == []


def test_one_event_can_be_watched_through_two_names() -> None:
    progress.emit(["x", "y"], {"phase": "keep", "fact": "once"})
    progress.emit(["y"], {"phase": "keep", "fact": "twice"})
    assert [e["seq"] for e in progress.since("x")] == [1]
    assert [e["seq"] for e in progress.since("y")] == [1, 2]


def test_a_finished_stream_says_so() -> None:
    assert not progress.is_done("z")
    progress.emit(["z"], {"phase": "run", "state": "started"})
    assert not progress.is_done("z")
    progress.emit(["z"], {"phase": "run", "state": "finished"})
    assert progress.is_done("z")


def test_publishing_nowhere_costs_nothing() -> None:
    """The default path — nobody watching — must not allocate a buffer."""
    progress.publish_log_record([], {"stage": "split", "action": "split", "reason": "x"})
    assert list(progress.known_streams()) == []


# --------------------------------------------------------------------------------------
# The mapping
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("stage", "action", "phase"),
    [
        ("prepare", "drop_rows", "repair"),
        ("split", "split", "split"),
        ("columns", "impute_median", "impute"),
        ("columns", "encode_onehot", "encode"),
        ("columns", "datetime_expand", "derive"),
        ("columns", "drop", "drop"),
        ("columns", "passthrough", "keep"),
        ("fit", "fit_pipeline", "fit"),
        ("checks", "ks_test", "check"),
        ("verify", "verify_columns", "verify"),
    ],
)
def test_a_record_lands_in_the_phase_a_reader_would_name(stage, action, phase) -> None:
    assert progress.phase_of(stage, action) == phase


def test_every_phase_is_one_the_schema_admits(client, plan_id) -> None:
    run = client.post(f"/api/plans/{plan_id}/run").json()
    events = read_events(client.get(f"/api/runs/{run['id']}/stream"))
    assert {e["phase"] for e in events} <= progress.PREPROCESS_PHASES
    assert {e["state"] for e in events} <= {"started", "finished", "skipped", "failed"}
    assert {e["scope"] for e in events} == {"preprocess"}
