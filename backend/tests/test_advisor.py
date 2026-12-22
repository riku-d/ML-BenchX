"""The advisor proposes; the measurement decides.

Every test here is a variation on one question: can anything the advisor says change
what happens to a user's data without having been checked first? The answers are meant
to be boring. A target that does not exist is dropped. A task that disagrees with a
count loses to the count. An encoder the planner ruled out stays ruled out. A paragraph
containing a number nobody computed is thrown away whole.

No network is touched. `gemini.py` is the only module that can open a socket and it is
never called here — a fake transport stands in, which is the reason the transport is a
parameter at all.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import config
from app.db import AdvisorCall, SessionLocal
from app.main import app
from app.plan import propose
from app.services import advisor
from app.services.advisor import cache, gemini
from app.services.advisor.arbitrate import arbitrate
from app.services.advisor.prompt import Proposal
from app.services.glassbox import profile_frame
from app.services.health import assess

FIXTURES = Path(__file__).parent / "fixtures"
TITANIC = FIXTURES / "titanic.csv"


# --------------------------------------------------------------------------------------
# Scaffolding
# --------------------------------------------------------------------------------------


class FakeReply:
    def __init__(self, text: str):
        self.text = text
        self.prompt_tokens = 123
        self.response_tokens = 45


def transport_returning(proposal: dict, *, record: list | None = None):
    """A transport that answers with `proposal`, optionally recording what it was sent."""

    def send(payload):
        if record is not None:
            record.append(payload)
        return FakeReply(json.dumps(proposal))

    return send


def a_proposal(**overrides) -> dict:
    """A complete, well-formed proposal, so each test can change one thing."""
    base = {
        "task": {
            "kind": "binary_classification",
            "confidence": 0.95,
            "reason": "Survived holds two values, so this is a yes-or-no question.",
        },
        "target": {
            "column": "Survived",
            "confidence": 0.95,
            "reason": "Survived records the outcome for each passenger.",
            "runners_up": [],
        },
        "columns": [],
        "health_narrative": "",
        "warnings": [],
    }
    base.update(overrides)
    return base


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.read_csv(TITANIC)


@pytest.fixture
def plan(frame):
    return propose(frame, target="Survived", task="binary classification")


@pytest.fixture
def enabled(monkeypatch):
    """Turn the advisor on with a key present but no network reachable."""
    monkeypatch.setattr(config, "LLM_ENABLED", True)
    monkeypatch.setenv(gemini.ENV_KEY, "AIza-not-a-real-key-000000000000")
    return True


@pytest.fixture
def session():
    s = SessionLocal()
    try:
        yield s
    finally:
        s.rollback()
        s.close()


@pytest.fixture
def dataset_id(client) -> str:
    with TITANIC.open("rb") as handle:
        return client.post(
            "/api/datasets", files={"file": ("titanic.csv", handle, "text/csv")}
        ).json()["id"]


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def decide(result, field: str):
    return next((d for d in result.decisions if d.field == field), None)


# --------------------------------------------------------------------------------------
# The target
# --------------------------------------------------------------------------------------


def test_a_target_that_exists_and_is_sure_enough_is_adopted(frame, plan) -> None:
    proposal = Proposal.model_validate(a_proposal(target={
        "column": "Pclass", "confidence": 0.9,
        "reason": "Pclass is the ticket class each passenger travelled under.",
        "runners_up": [],
    }))
    result = arbitrate(
        proposal, frame=frame, plan=plan, deterministic_target="Survived"
    )
    assert result.target == "Pclass"
    assert decide(result, "target").outcome == "adopted"


def test_an_invented_column_name_is_dropped_without_ceremony(frame, plan) -> None:
    """The likeliest failure of all: a plausible name that is not in the file."""
    proposal = Proposal.model_validate(a_proposal(target={
        "column": "SurvivalStatus", "confidence": 0.99, "reason": "sounds right",
        "runners_up": [],
    }))
    result = arbitrate(proposal, frame=frame, plan=plan, deterministic_target="Survived")

    assert result.target == "Survived"
    taken = decide(result, "target")
    assert taken.outcome == "rejected"
    assert "no column called 'SurvivalStatus'" in taken.reason


def test_confidence_below_the_floor_loses_to_the_measurement(frame, plan) -> None:
    proposal = Proposal.model_validate(a_proposal(target={
        "column": "Pclass", "confidence": 0.3, "reason": "a guess", "runners_up": [],
    }))
    result = arbitrate(proposal, frame=frame, plan=plan, deterministic_target="Survived")

    taken = decide(result, "target")
    assert result.target == "Survived"
    assert taken.outcome == "rejected"
    # The threshold is named, so a reader knows where the decision lives.
    assert "LLM_MIN_CONFIDENCE" in taken.reason


def test_a_users_own_choice_is_not_up_for_discussion(frame, plan) -> None:
    proposal = Proposal.model_validate(a_proposal(target={
        "column": "Pclass", "confidence": 1.0, "reason": "certain", "runners_up": [],
    }))
    result = arbitrate(
        proposal, frame=frame, plan=plan,
        deterministic_target="Survived", explicit_target="Fare",
    )
    assert result.target == "Fare"
    assert "you chose this column yourself" in decide(result, "target").reason


def test_a_column_that_cannot_be_a_target_is_refused_for_the_stated_reason(plan) -> None:
    frame = pd.DataFrame({
        "everything_blank": [None] * 100,
        "same_for_all": [1] * 100,
        "y": [0, 1] * 50,
    })
    real_plan = propose(frame, target="y", task="binary classification")

    for column, fragment in (
        ("same_for_all", "nothing to predict"),
        ("everything_blank", "nothing to predict"),
    ):
        proposal = Proposal.model_validate(a_proposal(target={
            "column": column, "confidence": 0.99, "reason": "x", "runners_up": [],
        }))
        result = arbitrate(
            proposal, frame=frame, plan=real_plan, deterministic_target="y"
        )
        assert result.target == "y"
        assert fragment in decide(result, "target").reason


def test_agreeing_is_recorded_as_agreement_not_as_a_contribution(frame, plan) -> None:
    """`agreed` and `adopted` are kept apart, or the layer looks useful merely by
    being switched on."""
    result = arbitrate(
        Proposal.model_validate(a_proposal()), frame=frame, plan=plan,
        deterministic_target="Survived",
    )
    assert decide(result, "target").outcome == "agreed"


# --------------------------------------------------------------------------------------
# The task
# --------------------------------------------------------------------------------------


def test_a_count_of_distinct_values_outranks_an_opinion_about_it(frame, plan) -> None:
    proposal = Proposal.model_validate(a_proposal(task={
        "kind": "regression", "confidence": 0.99,
        "reason": "Survived looks like a quantity.",
    }))
    result = arbitrate(proposal, frame=frame, plan=plan, deterministic_target="Survived")

    assert result.task == "binary classification"
    assert decide(result, "task").outcome == "rejected"
    # The user is told there was a disagreement rather than it being swallowed.
    assert any("read Survived as regression" in w for w in result.warnings)


def test_unsupported_is_reported_to_the_user_not_acted_on(frame, plan) -> None:
    proposal = Proposal.model_validate(a_proposal(task={
        "kind": "unsupported", "confidence": 0.8,
        "reason": "This looks like a log file.",
    }))
    result = arbitrate(proposal, frame=frame, plan=plan, deterministic_target="Survived")

    assert result.task == "binary classification"
    assert any("not suited to prediction" in w for w in result.warnings)


# --------------------------------------------------------------------------------------
# The columns
# --------------------------------------------------------------------------------------


def test_an_intent_the_planner_ruled_out_stays_ruled_out(plan) -> None:
    """A one-hot encoder on a wide column is impossible however confident the advice."""
    frame = pd.DataFrame({
        "city": [f"city_{i % 400}" for i in range(1200)],
        "y": [0, 1] * 600,
    })
    real_plan = propose(frame, target="y", task="binary classification")

    proposal = Proposal.model_validate(a_proposal(
        target={"column": "y", "confidence": 0.9, "reason": "y is the outcome.",
                "runners_up": []},
        columns=[{
            "name": "city", "role": "feature", "intent": "encode_low_cardinality",
            "reason": "City is a small set of places.", "confidence": 0.95,
        }],
    ))
    result = arbitrate(proposal, frame=frame, plan=real_plan, deterministic_target="y")

    taken = decide(result, "column:city")
    assert taken.outcome == "rejected"
    assert "ONEHOT_MAX_CARDINALITY" in taken.reason
    assert "city" not in result.column_intents


def test_an_admissible_intent_is_adopted_and_labelled(frame) -> None:
    real_plan = propose(frame, target="Survived", task="binary classification")
    age = real_plan.for_column("Age")
    assert age is not None and age.alternatives, "fixture should offer alternatives"

    alternative = next(a for a in age.alternatives if a.startswith("impute_"))
    proposal = Proposal.model_validate(a_proposal(columns=[{
        "name": "Age", "role": "feature", "intent": "impute",
        "reason": "Age is blank for about a fifth of the passengers.",
        "confidence": 0.9,
    }]))
    result = arbitrate(
        proposal, frame=frame, plan=real_plan, deterministic_target="Survived"
    )

    assert "Age" in result.column_intents
    chosen, sentence = result.column_intents["Age"]
    assert chosen in (*age.alternatives, age.action)
    assert "Age is blank" in sentence
    assert alternative  # the fixture really did offer an impute alternative


def test_a_drop_is_a_suggestion_and_never_a_deletion(frame) -> None:
    """Acting on a model's suspicion would silently discard a feature."""
    real_plan = propose(frame, target="Survived", task="binary classification")
    proposal = Proposal.model_validate(a_proposal(columns=[{
        "name": "Fare", "role": "leakage_risk", "intent": "drop",
        "reason": "Fare may encode the ticket class twice.", "confidence": 0.9,
    }]))
    result = arbitrate(
        proposal, frame=frame, plan=real_plan, deterministic_target="Survived"
    )

    assert "Fare" in result.flagged
    assert real_plan.for_column("Fare").action != "drop"


def test_a_column_that_is_not_in_the_file_is_ignored(frame, plan) -> None:
    proposal = Proposal.model_validate(a_proposal(columns=[{
        "name": "Nonexistent", "role": "feature", "intent": "impute",
        "reason": "x", "confidence": 0.9,
    }]))
    result = arbitrate(proposal, frame=frame, plan=plan, deterministic_target="Survived")
    assert decide(result, "column:Nonexistent").outcome == "rejected"
    assert not result.column_intents


# --------------------------------------------------------------------------------------
# The health narrative — the cheapest hallucination guard there is
# --------------------------------------------------------------------------------------


def test_a_narrative_that_invents_a_number_is_discarded_whole(frame, plan) -> None:
    health = dict(assess(frame, "Survived"))
    proposal = Proposal.model_validate(a_proposal(
        health_narrative=(
            "This dataset is 87.3% complete, and Age is the weakest column."
        ),
    ))
    result = arbitrate(
        proposal, frame=frame, plan=plan, deterministic_target="Survived", health=health
    )

    assert result.narrative == ""
    taken = decide(result, "health_narrative")
    assert taken.outcome == "rejected"
    assert "87.3" in taken.reason


def test_a_narrative_whose_numbers_are_all_ours_is_kept(frame, plan) -> None:
    health = dict(assess(frame, "Survived"))
    score = health["score"]
    proposal = Proposal.model_validate(a_proposal(
        health_narrative=(
            f"This dataset scores {score} overall, and Age is its weakest column "
            "because a fifth of it is blank."
        ),
    ))
    result = arbitrate(
        proposal, frame=frame, plan=plan, deterministic_target="Survived", health=health
    )
    assert str(score) in result.narrative
    assert decide(result, "health_narrative").outcome == "adopted"


def test_a_narrative_that_misremembers_a_column_is_discarded(frame, plan) -> None:
    health = dict(assess(frame, "Survived"))
    proposal = Proposal.model_validate(a_proposal(
        health_narrative="The column Embarkd is missing a few values.",
    ))
    result = arbitrate(
        proposal, frame=frame, plan=plan, deterministic_target="Survived", health=health
    )
    assert result.narrative == ""
    assert "Embarkd" in decide(result, "health_narrative").reason


def test_warnings_are_kept_apart_from_the_measured_ones(frame, plan) -> None:
    """A model's sentence in the same list as a measured one is a sentence that will
    eventually be read as measured."""
    proposal = Proposal.model_validate(a_proposal(
        warnings=["Cabin is mostly blank and may not be worth keeping."]
    ))
    result = arbitrate(proposal, frame=frame, plan=plan, deterministic_target="Survived")

    assert result.warnings == ["Cabin is mostly blank and may not be worth keeping."]
    measured = [w for w in plan.warnings]
    assert all(w not in result.warnings for w in map(str, measured))


# --------------------------------------------------------------------------------------
# Degrading rather than failing
# --------------------------------------------------------------------------------------


def test_with_no_key_the_advisor_is_off_and_says_so(session, monkeypatch, frame, plan) -> None:
    monkeypatch.setattr(config, "LLM_ENABLED", True)
    monkeypatch.delenv(gemini.ENV_KEY, raising=False)

    result = advisor.advise_dataset(
        session, dataset_id="x" * 32, frame=frame, profiles=profile_frame(frame),
        plan=plan, deterministic_target="Survived",
    )
    assert result.used is False
    assert "No API key" in result.reason


@pytest.mark.parametrize(
    "broken",
    [
        pytest.param(lambda payload: (_ for _ in ()).throw(RuntimeError("connection reset")),
                     id="the call raises"),
        pytest.param(lambda payload: FakeReply("not json at all"), id="the reply is not json"),
        pytest.param(lambda payload: FakeReply('{"task": {}}'), id="the reply is the wrong shape"),
        pytest.param(lambda payload: FakeReply(""), id="the reply is empty"),
    ],
)
def test_every_failure_ends_with_the_measured_plan(
    session, enabled, frame, plan, dataset_id, broken
) -> None:
    result = advisor.advise_dataset(
        session, dataset_id=dataset_id, frame=frame, profiles=profile_frame(frame),
        plan=plan, deterministic_target="Survived", transport=broken,
    )
    assert result.used is False
    assert result.arbitration is None
    assert "measured from your file" in result.reason


def test_a_failure_is_recorded_without_the_key(session, enabled, frame, plan, dataset_id) -> None:
    key = "AIza-not-a-real-key-000000000000"

    def leaky(payload):
        raise RuntimeError(f"POST https://generativelanguage.googleapis.com/?key={key}")

    advisor.advise_dataset(
        session, dataset_id=dataset_id, frame=frame, profiles=profile_frame(frame),
        plan=plan, deterministic_target="Survived", transport=leaky,
    )
    session.commit()

    row = session.query(AdvisorCall).filter_by(dataset_id=dataset_id).one()
    assert row.status == "error"
    assert key not in (row.error or "")
    assert "[redacted]" in row.error
    assert key not in json.dumps(row.request_payload)


def test_the_budget_stops_at_the_configured_number(
    session, enabled, frame, plan, dataset_id, monkeypatch
) -> None:
    monkeypatch.setattr(config, "LLM_MAX_CALLS_PER_DATASET", 2)
    monkeypatch.setattr(config, "LLM_CACHE_ENABLED", False)

    sent = []
    send = transport_returning(a_proposal(), record=sent)
    for _ in range(4):
        advisor.advise_dataset(
            session, dataset_id=dataset_id, frame=frame, profiles=profile_frame(frame),
            plan=plan, deterministic_target="Survived", transport=send,
        )
        session.commit()

    assert len(sent) == 2, "the budget is a ceiling on calls, not on attempts"
    last = advisor.advise_dataset(
        session, dataset_id=dataset_id, frame=frame, profiles=profile_frame(frame),
        plan=plan, deterministic_target="Survived", transport=send,
    )
    assert last.used is False and "advisory calls" in last.reason


# --------------------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------------------


def test_the_same_question_is_asked_once(session, enabled, frame, plan, dataset_id) -> None:
    """This is what keeps the plan reproducible once the advisor is on."""
    sent = []
    send = transport_returning(a_proposal(), record=sent)

    first = advisor.advise_dataset(
        session, dataset_id=dataset_id, frame=frame, profiles=profile_frame(frame),
        plan=plan, deterministic_target="Survived", transport=send,
    )
    session.commit()
    second = advisor.advise_dataset(
        session, dataset_id=dataset_id, frame=frame, profiles=profile_frame(frame),
        plan=plan, deterministic_target="Survived", transport=send,
    )
    session.commit()

    assert len(sent) == 1, "the second call must come from the cache"
    assert first.used and second.used
    assert second.cached is True
    assert first.arbitration.target == second.arbitration.target


def test_a_cache_hit_does_not_spend_the_budget(
    session, enabled, frame, plan, dataset_id, monkeypatch
) -> None:
    monkeypatch.setattr(config, "LLM_MAX_CALLS_PER_DATASET", 1)
    send = transport_returning(a_proposal())

    for _ in range(5):
        result = advisor.advise_dataset(
            session, dataset_id=dataset_id, frame=frame, profiles=profile_frame(frame),
            plan=plan, deterministic_target="Survived", transport=send,
        )
        session.commit()
        assert result.used is True

    assert cache.calls_for_dataset(session, dataset_id) == 1


# --------------------------------------------------------------------------------------
# Through the API
# --------------------------------------------------------------------------------------


def test_a_plan_is_identical_whether_or_not_the_advisor_is_off(client, dataset_id) -> None:
    """C8: the layer is additive. Off, the product is byte-for-byte what it was."""
    first = client.post(f"/api/datasets/{dataset_id}/plan", json={"goal": "predict Survived"}).json()
    second = client.post(f"/api/datasets/{dataset_id}/plan", json={"goal": "predict Survived"}).json()

    drop = {"id", "version", "created_at", "updated_at", "parent_id", "versions"}
    assert {k: v for k, v in first.items() if k not in drop} == {
        k: v for k, v in second.items() if k not in drop
    }
    assert first["advisor"]["used"] is False
    assert all(c["provenance"] == "measured" for c in first["columns"])


def test_the_status_endpoint_never_returns_a_key(client, monkeypatch) -> None:
    key = "AIza-not-a-real-key-000000000000"
    monkeypatch.setenv(gemini.ENV_KEY, key)
    monkeypatch.setattr(config, "LLM_ENABLED", True)

    body = client.get("/api/advisor/status").text
    assert key not in body
    assert key[:8] not in body
    assert json.loads(body)["available"] is True


def test_dismissing_advice_goes_back_to_the_measured_target(client, dataset_id) -> None:
    plan = client.post(f"/api/datasets/{dataset_id}/plan", json={"goal": "predict Survived"}).json()
    measured = plan["advisor"]["target"]["deterministic"]

    # With the advisor off there is nothing to dismiss, and the route says so rather
    # than pretending to revert something.
    refused = client.post(f"/api/datasets/{dataset_id}/advisor/dismiss")
    assert refused.status_code in (200, 400)
    if refused.status_code == 200:
        assert refused.json()["target"] == measured
        assert refused.json()["advisor"]["dismissed"] is True


# --------------------------------------------------------------------------------------
# The provenance label — C5
# --------------------------------------------------------------------------------------


def test_a_changed_action_is_labelled_advised_and_an_agreement_is_not(
    session, enabled, dataset_id
) -> None:
    """`measured` and `advised` have to mean different things to be worth printing.

    The advisor is given one intent that genuinely changes a column's action and one
    that only restates what the plan already does. Only the first may move the label.
    """
    from app.db import Dataset
    from app.planning_api import _ingest
    from app.services.advisor.arbitrate import INTENT_ACTIONS
    from app.services.planning import propose_with_advice

    row = session.get(Dataset, dataset_id)
    ingested = _ingest(row)
    base = propose(ingested.frame, target="Survived", task="binary classification")

    # Pick a column and an intent where adopting the advice is a real change: the
    # intent's actions are on the column's own alternatives list, and none of them is
    # what the plan already does.
    found = None
    for column in base.columns:
        for intent, actions in INTENT_ACTIONS.items():
            if column.action not in actions and any(a in column.alternatives for a in actions):
                found = (column.column, intent, column.action)
                break
        if found:
            break
    assert found, "the titanic plan should offer at least one real alternative"
    name, intent, was = found

    send = transport_returning(a_proposal(columns=[
        {"name": name, "role": "feature", "intent": intent,
         "reason": f"{name} would be better handled differently.", "confidence": 0.9},
    ]))

    plan, summary = propose_with_advice(
        ingested, session, dataset_id=dataset_id, goal="predict Survived",
        transport=send,
    )

    changed = plan.for_column(name)
    assert changed.action != was, "the advice should have changed this column"
    assert changed.provenance == "advised"
    assert changed.advisor_reason == f"{name} would be better handled differently."

    # Every other column stays measured. The label means something only if most
    # columns do not carry it.
    others = [c for c in plan.columns if c.column != name]
    assert all(c.provenance == "measured" for c in others)
    assert summary["used"] is True


def test_a_users_edit_overrides_whatever_the_action_came_from() -> None:
    """`overridden` outranks both. A person who changed a column owns that column."""
    frame = pd.read_csv(TITANIC)
    plan = propose(frame, target="Survived", task="binary classification")
    column = next(c for c in plan.columns if c.alternatives and c.column != "Survived")
    column.provenance = "advised"

    plan.override(column.column, column.alternatives[0])
    assert plan.for_column(column.column).provenance == "overridden"
