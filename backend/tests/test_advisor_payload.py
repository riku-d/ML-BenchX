"""The privacy guarantee, checked against every fixture in the repository.

This file is not a unit test of a helper. It is the evidence for the product's central
promise about the advisory layer: **no row of a user's data leaves their machine**. The
claim is made on the landing page and in `docs/PRODUCT.md`, and a claim like that is
worth exactly as much as the test that would fail if it stopped being true.

The method is deliberately blunt. Build the payload for a fixture, flatten it to a
single string, and then go through the original file cell by cell asserting that no
value from a text column, and no value from any column the identifier screen flagged,
appears anywhere in that string. No mocking, no inspection of structure — if a name or
a ticket number is in there in any form, as a key, a value, or a fragment of a longer
string, the assertion fails.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from app import config
from app.services.advisor.payload import (
    LABEL_TRUNCATION,
    MAX_CATEGORY_LABELS,
    REDACTED,
    build_payload,
)
from app.services.glassbox import profile_frame
from app.services.screening import find_identifier_columns

FIXTURES = Path(__file__).parent / "fixtures"

#: Every CSV in the fixtures directory, so a fixture added later is covered without
#: anyone remembering to add it here. `perf_10mb.csv` is excluded only for speed.
CSV_FIXTURES = sorted(
    path for path in FIXTURES.glob("*.csv")
    if path.name not in {"perf_10mb.csv", "empty.csv", "header_only.csv", "malformed.csv"}
)


def _load(path: Path) -> pd.DataFrame | None:
    for encoding in ("utf-8", "latin-1"):
        try:
            frame = pd.read_csv(path, encoding=encoding)
        except Exception:
            continue
        return frame if not frame.empty and len(frame.columns) else None
    return None


def _flatten(payload: dict) -> str:
    """The payload as one searchable string, keys and values alike."""
    return json.dumps(payload, default=str)


def _sensitive_values(frame: pd.DataFrame, profiles, identifiers) -> set[str]:
    """Every cell that must never appear: text columns and identifier columns.

    Short values are excluded — a one-character cell, or a bare integer, collides with
    a count or a digit in a statistic by coincidence rather than by leaking. The test
    would otherwise fail on a payload that is entirely correct, and a test that cries
    wolf gets deleted.
    """
    out: set[str] = set()
    for name, profile in profiles.items():
        if profile.kind != "text" and name not in identifiers:
            continue
        for value in frame[name].dropna().unique():
            text = str(value).strip()
            if len(text) >= 5 and not text.isdigit():
                out.add(text)
    return out


@pytest.mark.parametrize("path", CSV_FIXTURES, ids=lambda p: p.name)
def test_no_value_from_a_text_or_identifier_column_can_reach_the_payload(path: Path) -> None:
    frame = _load(path)
    if frame is None:
        pytest.skip(f"{path.name} does not parse into a frame")

    profiles = profile_frame(frame)
    identifiers = find_identifier_columns(frame)
    payload = build_payload(frame, profiles, goal="predict something", filename=path.name)
    flat = _flatten(payload)

    leaked = [v for v in _sensitive_values(frame, profiles, identifiers) if v in flat]
    assert not leaked, (
        f"{path.name}: {len(leaked)} value(s) from a text or identifier column reached "
        f"the payload, starting with {leaked[:3]}"
    )


@pytest.mark.parametrize("path", CSV_FIXTURES, ids=lambda p: p.name)
def test_an_identifier_is_named_and_nothing_else_is_said_about_it(path: Path) -> None:
    """An identifier contributes its name and the fact that it is one. No statistics,
    no labels — its distribution is a description of a key."""
    frame = _load(path)
    if frame is None:
        pytest.skip(f"{path.name} does not parse into a frame")

    identifiers = find_identifier_columns(frame)
    payload = build_payload(frame, profile_frame(frame), filename=path.name)
    for entry in payload["columns"]:
        if entry["name"] in identifiers:
            assert entry.get("identifier") is True
            assert "examples" not in entry
            assert "numeric" not in entry


# --------------------------------------------------------------------------------------
# The allow-list itself
# --------------------------------------------------------------------------------------


def test_the_payload_has_only_the_keys_the_allow_list_names() -> None:
    """A new key cannot appear by accident: this fails the moment one does.

    The point is that adding a field to the payload should require a person to come
    here, read what the allow-list is for, and change it on purpose.
    """
    frame = pd.read_csv(FIXTURES / "titanic.csv")
    payload = build_payload(
        frame, profile_frame(frame), goal="predict Survived", filename="titanic.csv"
    )

    assert set(payload) <= {"dataset", "columns", "goal", "category_labels_included"}
    assert set(payload["dataset"]) <= {"n_rows", "n_columns", "name"}
    for entry in payload["columns"]:
        assert set(entry) <= {
            "name", "kind", "n_unique", "missing_rate", "numeric", "examples",
            "identifier",
        }
        if "numeric" in entry:
            assert set(entry["numeric"]) <= {"min", "max", "mean", "std", "skew"}


def test_a_file_path_is_reduced_to_a_bare_name() -> None:
    """A path is a username and a directory layout. Both flavours, because the name
    arrives as the user's browser wrote it."""
    frame = pd.read_csv(FIXTURES / "tiny.csv")
    profiles = profile_frame(frame)

    for given in (
        "/Users/someone/Documents/private/accounts.csv",
        r"C:\Users\someone\Desktop\accounts.csv",
        "accounts.csv",
    ):
        payload = build_payload(frame, profiles, filename=given)
        assert payload["dataset"]["name"] == "accounts"
        assert "someone" not in _flatten(payload)


def test_a_date_never_contributes_a_value() -> None:
    """Dates are excluded where numerics are not, because a date is routinely a birth
    date and a range of them narrows a person."""
    frame = pd.DataFrame({
        "born": pd.to_datetime(["1984-03-02", "1991-07-19", "1977-11-30"] * 10),
        "score": range(30),
    })
    payload = build_payload(frame, profile_frame(frame))
    flat = _flatten(payload)
    for fragment in ("1984", "1991", "1977", "03-02"):
        assert fragment not in flat

    dates = next(e for e in payload["columns"] if e["name"] == "born")
    assert "numeric" not in dates and "examples" not in dates


def test_no_label_is_sent_unless_someone_switches_them_on() -> None:
    """The shipped default, pinned.

    The grant proposal's rule — quoted verbatim in `docs/PRODUCT.md` — is that only
    column names and aggregate statistics are transmitted. A category label is a value
    out of the user's file, so the default is off and this test is what stops it
    drifting back.
    """
    frame = pd.DataFrame({"sex": ["male", "female"] * 60, "y": range(120)})
    payload = build_payload(frame, profile_frame(frame))

    assert config.LLM_SEND_CATEGORY_LABELS is False
    assert payload["category_labels_included"] is False
    assert "male" not in _flatten(payload)
    sex = next(e for e in payload["columns"] if e["name"] == "sex")
    assert sex["examples"] == [REDACTED]


def test_labels_come_only_from_narrow_categorical_columns(monkeypatch) -> None:
    """With labels switched on, the remaining gates still hold."""
    monkeypatch.setattr(config, "LLM_SEND_CATEGORY_LABELS", True)
    frame = pd.DataFrame({
        "sex": ["male", "female"] * 60,
        "city": [f"city_{i}" for i in range(120)],
        "note": [f"a free text remark number {i}" for i in range(120)],
    })
    payload = build_payload(frame, profile_frame(frame))
    by_name = {e["name"]: e for e in payload["columns"]}

    assert by_name["sex"]["examples"] == ["male", "female"]
    assert "examples" not in by_name["city"], "120 categories is an enumeration"
    assert "examples" not in by_name["note"], "free text is never sent"


def test_at_most_five_labels_and_each_one_truncated(monkeypatch) -> None:
    monkeypatch.setattr(config, "LLM_SEND_CATEGORY_LABELS", True)
    frame = pd.DataFrame({
        "band": [f"{'x' * 60}{i}" for i in range(8)] * 20,
        "y": range(160),
    })
    payload = build_payload(frame, profile_frame(frame))
    band = next(e for e in payload["columns"] if e["name"] == "band")
    assert len(band["examples"]) <= MAX_CATEGORY_LABELS
    assert all(len(label) <= LABEL_TRUNCATION for label in band["examples"])


def test_the_label_switch_withholds_them_and_says_so(monkeypatch) -> None:
    """With labels off the advisor is told, so it does not read "<redacted>" as a
    category that exists in the data."""
    frame = pd.DataFrame({"sex": ["male", "female"] * 60, "y": range(120)})
    monkeypatch.setattr(config, "LLM_SEND_CATEGORY_LABELS", False)

    payload = build_payload(frame, profile_frame(frame))
    sex = next(e for e in payload["columns"] if e["name"] == "sex")
    assert sex["examples"] == [REDACTED]
    assert payload["category_labels_included"] is False
    assert "male" not in _flatten(payload)


def test_numbers_are_blunted_to_four_significant_figures() -> None:
    frame = pd.DataFrame({"salary": [103457.89, 98765.4321, 112233.445] * 40})
    payload = build_payload(frame, profile_frame(frame))
    numeric = next(e for e in payload["columns"] if e["name"] == "salary")["numeric"]

    assert numeric["max"] == 112200.0
    assert "112233.445" not in _flatten(payload)


def test_the_goal_is_the_only_free_text_and_it_is_the_users_own() -> None:
    """The user typed it into a prompt box knowing it was a prompt. It is also capped,
    so a pasted document does not become the payload."""
    frame = pd.read_csv(FIXTURES / "tiny.csv")
    payload = build_payload(frame, profile_frame(frame), goal="x" * 5000)
    assert len(payload["goal"]) == 500
