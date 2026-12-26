"""Stage 2 — the list of questions a file can answer, and the limits on wording it.

The two halves are tested separately on purpose. What is *possible* is measured and must
hold whatever the advisor says or does not say; what it *reads like* is advisory and must
degrade to the measured wording without anything breaking.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import config
from app.db import SessionLocal
from app.main import app
from app.services.advisor.problems import advise_problems
from app.services.advisor.prompt import ProblemsProposal
from app.services.glassbox import profile_frame
from app.services.ingest import read_upload
from app.services.problems import candidates

SAMPLE = Path(__file__).resolve().parent.parent / "app" / "sample" / "campus_records.csv"


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return read_upload(SAMPLE.read_bytes(), "campus_records.csv").frame


@pytest.fixture(scope="module")
def dataset_id(client: TestClient) -> str:
    """A real uploaded dataset, because the audit table has a real foreign key.

    Every advisory call is written to `advisor_calls`, which references `datasets`. A
    made-up id is refused by the database — correctly: an audit row about a dataset that
    does not exist is not an audit of anything.
    """
    with SAMPLE.open("rb") as handle:
        upload = client.post(
            "/api/datasets", files={"file": ("campus_records.csv", handle, "text/csv")}
        )
    assert upload.status_code in (200, 201), upload.text
    return upload.json()["id"]


# --------------------------------------------------------------------------------------
# What the file can be asked
# --------------------------------------------------------------------------------------


def test_the_outcome_column_is_offered_first(frame: pd.DataFrame) -> None:
    """`has_backlog` is what this file is about, and the ordering should find it."""
    problems, _ = candidates(frame, profile_frame(frame))
    assert problems
    assert problems[0].target == "has_backlog"
    assert problems[0].kind == "binary_classification"
    assert problems[0].task == "classification"


def test_every_candidate_names_a_real_column(frame: pd.DataFrame) -> None:
    problems, _ = candidates(frame, profile_frame(frame))
    for problem in problems:
        assert problem.target in frame.columns


def test_identifiers_constants_and_empty_columns_are_refused(frame: pd.DataFrame) -> None:
    """Each with a reason, because a missing column with no explanation reads as a bug."""
    _, rejected = candidates(frame, profile_frame(frame))
    assert "student_ref" in rejected          # every value distinct
    assert "campus" in rejected               # one value throughout
    assert "family_income" in rejected        # 72% blank
    for reason in rejected.values():
        assert reason and reason.endswith(".")
        assert reason[0].isupper() or reason[0].isdigit()


def test_a_lopsided_target_says_so_before_it_is_chosen(frame: pd.DataFrame) -> None:
    problems, _ = candidates(frame, profile_frame(frame))
    lopsided = [
        p for p in problems
        if p.balance and p.balance.get("imbalanced")
    ]
    for problem in lopsided:
        assert any("lopsided" in caveat for caveat in problem.caveats)


def test_ids_are_stable_across_calls(frame: pd.DataFrame) -> None:
    """They are sent to the browser and come back; `hash()` would not survive a restart."""
    first, _ = candidates(frame, profile_frame(frame))
    second, _ = candidates(frame, profile_frame(frame))
    assert [p.id for p in first] == [p.id for p in second]
    assert all(p.id.startswith("p_") for p in first)


def test_no_caveat_or_reason_mentions_a_library(frame: pd.DataFrame) -> None:
    """This screen is read by someone who does not write code."""
    banned = ("sklearn", "scikit", "OneHot", "SimpleImputer", "dtype", "float64", "NaN")
    problems, rejected = candidates(frame, profile_frame(frame))
    text = " ".join(
        [p.title + p.reason + " ".join(p.caveats) for p in problems]
        + list(rejected.values())
    )
    for word in banned:
        assert word not in text


# --------------------------------------------------------------------------------------
# What the advisor may and may not do to the list
# --------------------------------------------------------------------------------------


class _Reply:
    def __init__(self, text: str) -> None:
        self.text = text
        self.prompt_tokens = 0
        self.response_tokens = 0


@pytest.fixture
def fresh_dataset_id(client: TestClient) -> str:
    """A dataset of its own, so the advisory cache and budget start cold.

    The module-scoped `dataset_id` accumulates audit rows as the tests below run, which
    is fine for arbitration but useless for testing the cache itself: it would be warm
    before the test started.
    """
    with SAMPLE.open("rb") as handle:
        upload = client.post(
            "/api/datasets", files={"file": ("cache_probe.csv", handle, "text/csv")}
        )
    assert upload.status_code in (200, 201), upload.text
    return upload.json()["id"]


@pytest.fixture
def advisor_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """The flag is off by default in the suite, as it is in a fresh install.

    Turned on here rather than bypassed, because the transport seam standing in for the
    network must not also stand in for the switch: "the advisor is off" is a path with
    its own test below, and a seam that ignored the flag would hide it.
    """
    monkeypatch.setattr(config, "LLM_ENABLED", True)
    # And the advisory cache off. These tests share one dataset and send the same
    # payload, so the cache would correctly answer the second and third of them with the
    # first one's reply — which is the right behaviour and the wrong thing to be
    # exercising here. It has its own test below.
    monkeypatch.setattr(config, "LLM_CACHE_ENABLED", False)
    # And the per-dataset budget lifted, since every test here shares one dataset and
    # would otherwise exhaust it partway down the file. The budget has its own test.
    monkeypatch.setattr(config, "LLM_MAX_CALLS_PER_DATASET", 1000)


def _advise_with(
    frame: pd.DataFrame, dataset_id: str, proposal: dict
) -> tuple[list, list[dict]]:
    import json

    measured, _ = candidates(frame, profile_frame(frame))
    session = SessionLocal()
    try:
        advice = advise_problems(
            session,
            dataset_id=dataset_id,
            frame=frame,
            profiles=profile_frame(frame),
            measured=measured,
            transport=lambda _payload: _Reply(json.dumps(proposal)),
        )
        session.commit()
        return advice.problems, advice.decisions
    finally:
        session.rollback()
        session.close()


def test_the_advisor_can_reword_a_measured_problem(frame: pd.DataFrame, dataset_id: str, advisor_on) -> None:
    problems, decisions = _advise_with(frame, dataset_id, {
        "subject": "Student records from a university campus.",
        "problems": [{
            "target": "has_backlog",
            "kind": "binary_classification",
            "title": "Predict which students will finish with a backlog",
            "usefulness": "Lets the department reach students before they fall behind.",
        }],
    })
    first = next(p for p in problems if p.target == "has_backlog")
    assert first.title == "Predict which students will finish with a backlog"
    assert first.provenance == "advisor"
    assert any(d["adopted"] for d in decisions)


def test_an_invented_column_is_discarded(frame: pd.DataFrame, dataset_id: str, advisor_on) -> None:
    """The hard rule. A plausible-sounding column name must not reach the user."""
    problems, decisions = _advise_with(frame, dataset_id, {
        "problems": [{
            "target": "dropout_risk",
            "kind": "binary_classification",
            "title": "Predict which students will drop out",
        }],
    })
    assert all(p.target != "dropout_risk" for p in problems)
    assert decisions[0]["adopted"] is False
    assert "no column of that name" in decisions[0]["why"]


def test_a_changed_task_is_discarded(frame: pd.DataFrame, dataset_id: str, advisor_on) -> None:
    """A regression reworded as a yes-or-no question would be a lie about the data."""
    problems, decisions = _advise_with(frame, dataset_id, {
        "problems": [{
            "target": "prev_semester_score",
            "kind": "binary_classification",
            "title": "Predict whether a student passed",
        }],
    })
    kept = next(p for p in problems if p.target == "prev_semester_score")
    assert kept.kind == "regression"
    assert kept.provenance == "measured"
    assert decisions[0]["adopted"] is False
    assert "measures" in decisions[0]["why"]


def test_a_problem_the_advisor_ignored_is_still_offered(frame: pd.DataFrame, dataset_id: str, advisor_on) -> None:
    """Silence is not a vote to remove something the file supports."""
    measured, _ = candidates(frame, profile_frame(frame))
    problems, _ = _advise_with(frame, dataset_id, {
        "problems": [{
            "target": "has_backlog",
            "kind": "binary_classification",
            "title": "Predict which students will finish with a backlog",
        }],
    })
    assert {p.target for p in problems} == {p.target for p in measured}


def test_a_failed_call_leaves_the_measured_list_intact(frame: pd.DataFrame, dataset_id: str, advisor_on) -> None:
    measured, _ = candidates(frame, profile_frame(frame))
    session = SessionLocal()
    try:
        def explode(_payload):
            raise RuntimeError("the network is down")

        advice = advise_problems(
            session,
            dataset_id=dataset_id,
            frame=frame,
            profiles=profile_frame(frame),
            measured=measured,
            transport=explode,
        )
    finally:
        session.rollback()
        session.close()

    assert advice.used is False
    assert [p.target for p in advice.problems] == [p.target for p in measured]
    assert "could not be reached" in advice.reason


def test_a_reply_that_is_not_json_leaves_the_list_intact(frame: pd.DataFrame, dataset_id: str, advisor_on) -> None:
    measured, _ = candidates(frame, profile_frame(frame))
    session = SessionLocal()
    try:
        advice = advise_problems(
            session,
            dataset_id=dataset_id,
            frame=frame,
            profiles=profile_frame(frame),
            measured=measured,
            transport=lambda _payload: _Reply("not json at all"),
        )
    finally:
        session.rollback()
        session.close()
    assert advice.used is False
    assert [p.target for p in advice.problems] == [p.target for p in measured]


def test_the_payload_never_carries_a_row(frame: pd.DataFrame, dataset_id: str, advisor_on) -> None:
    """The privacy rule, asserted on the actual body the problems call would send."""
    captured: dict = {}

    measured, _ = candidates(frame, profile_frame(frame))
    session = SessionLocal()
    try:
        def capture(payload):
            captured.update(payload)
            return _Reply('{"problems": []}')

        advise_problems(
            session,
            dataset_id=dataset_id,
            frame=frame,
            profiles=profile_frame(frame),
            measured=measured,
            transport=capture,
        )
    finally:
        session.rollback()
        session.close()

    assert set(captured) <= {
        "dataset", "columns", "category_labels_included", "goal", "candidate_problems"
    }
    # A reference from the identifier column is the clearest thing that must not be in
    # there, so it is the thing checked.
    body = str(captured)
    assert str(frame["student_ref"].iloc[0]) not in body


# --------------------------------------------------------------------------------------
# Over HTTP
# --------------------------------------------------------------------------------------


def test_the_route_serves_a_choosable_list(client: TestClient) -> None:
    with SAMPLE.open("rb") as handle:
        upload = client.post(
            "/api/datasets", files={"file": ("campus_records.csv", handle, "text/csv")}
        )
    assert upload.status_code in (200, 201), upload.text
    dataset_id = upload.json()["id"]

    body = client.get(f"/api/datasets/{dataset_id}/problems").json()
    assert body["problems"], body
    assert body["not_predictable"]
    assert body["advisor"]["used"] is False      # no key in the suite
    assert body["advisor"]["reason"]

    first = body["problems"][0]
    assert first["target"] == "has_backlog"
    assert first["task"] == "classification"
    assert first["title"]
    assert first["reason"]

    # The whole point: the chosen problem's target is accepted by the planner.
    plan = client.post(
        f"/api/datasets/{dataset_id}/plan",
        json={"goal": first["title"], "target": first["target"]},
    )
    assert plan.status_code in (200, 201), plan.text
    assert plan.json()["target"] == first["target"]


def test_an_unknown_dataset_is_404(client: TestClient) -> None:
    assert client.get("/api/datasets/nope/problems").status_code == 404


def test_with_the_advisor_off_the_measured_list_is_served(
    frame: pd.DataFrame, dataset_id: str
) -> None:
    """The default install. Nothing waits on a key and nothing is missing without one."""
    measured, _ = candidates(frame, profile_frame(frame))
    session = SessionLocal()
    try:
        advice = advise_problems(
            session,
            dataset_id=dataset_id,
            frame=frame,
            profiles=profile_frame(frame),
            measured=measured,
            transport=lambda _payload: _Reply('{"problems": []}'),
        )
    finally:
        session.rollback()
        session.close()

    assert advice.used is False
    assert "switched off" in advice.reason
    assert [p.target for p in advice.problems] == [p.target for p in measured]
    assert all(p.provenance == "measured" for p in advice.problems)


def test_the_same_question_is_only_asked_once(
    frame: pd.DataFrame, fresh_dataset_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the cache on, a second identical request must not reach the transport.

    This is what keeps the product reproducible once the advisor is on: re-opening the
    problem list for the same file must not produce differently worded problems.
    """
    import json

    monkeypatch.setattr(config, "LLM_ENABLED", True)
    monkeypatch.setattr(config, "LLM_CACHE_ENABLED", True)
    monkeypatch.setattr(config, "LLM_MAX_CALLS_PER_DATASET", 1000)

    calls: list[dict] = []

    def counting(payload):
        calls.append(payload)
        return _Reply(json.dumps({
            "problems": [{
                "target": "has_backlog",
                "kind": "binary_classification",
                "title": "Predict which students will finish with a backlog",
            }],
        }))

    measured, _ = candidates(frame, profile_frame(frame))
    for _ in range(2):
        session = SessionLocal()
        try:
            advice = advise_problems(
                session,
                dataset_id=fresh_dataset_id,
                frame=frame,
                profiles=profile_frame(frame),
                measured=candidates(frame, profile_frame(frame))[0],
                transport=counting,
            )
            session.commit()
        finally:
            session.close()
        assert advice.used is True

    assert len(calls) == 1, "the second request should have been served from the cache"


def test_the_budget_stops_the_asking(
    frame: pd.DataFrame, dataset_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dataset cannot be asked about indefinitely, and says so when it stops."""
    monkeypatch.setattr(config, "LLM_ENABLED", True)
    monkeypatch.setattr(config, "LLM_CACHE_ENABLED", False)
    monkeypatch.setattr(config, "LLM_MAX_CALLS_PER_DATASET", 0)

    measured, _ = candidates(frame, profile_frame(frame))
    session = SessionLocal()
    try:
        advice = advise_problems(
            session,
            dataset_id=dataset_id,
            frame=frame,
            profiles=profile_frame(frame),
            measured=measured,
            transport=lambda _payload: pytest.fail("the transport should not be reached"),
        )
    finally:
        session.rollback()
        session.close()

    assert advice.used is False
    assert "advisory calls" in advice.reason
    assert [p.target for p in advice.problems] == [p.target for p in measured]
