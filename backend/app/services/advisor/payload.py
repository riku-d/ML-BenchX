"""What is allowed to leave this machine, and nothing else.

This module is the whole of the privacy guarantee. Every other part of the advisor
takes the dictionary `build_payload` returns and may not add to it; the network call in
`gemini.py` serialises exactly this object and nothing it has not been given.

The rule is an **allow-list, not a deny-list**. A deny-list says "not the rows, not the
free text, not the identifiers" and is wrong the first time someone adds a field. This
builds an empty dictionary and puts named things into it, so a new column attribute is
absent until somebody writes a line here, reads this docstring, and decides.

What may go
-----------
Dataset: `n_rows`, `n_columns`, the filename's **stem** (never a path — a path is a
username and a directory layout), and the goal the user typed, if any.

Per column: the cleaned `name`, the inferred `kind`, `n_unique`, `missing_rate`, and for
numeric columns `min`/`max`/`mean`/`std`/`skew` at four significant figures.

Per low-cardinality categorical column only: up to five category *labels*, truncated to
32 characters, and only when `LLM_SEND_CATEGORY_LABELS` is on.

What may never go
-----------------
A row. An index. A value from a `text` column. A value from any column the identifier
screen flagged. A date, which is a value like any other and frequently a birthday. A
file path. Anything about the user.

Why numeric min/max are not "a value"
-------------------------------------
They are, strictly: the largest salary in the file is some person's salary. They are
included because an advisor cannot say anything useful about a numeric column without
its range — "ages from 0 to 120" and "ages from 0 to 1" want different handling — and
because the same two numbers are already shown on the plan screen and written into the
plan document. The line is drawn at *identifiability*: an extreme of a numeric
distribution does not say which row it came from, where a name or an account number is
the row. Four significant figures blunts it further.

Dates are the clearest illustration of the rule's edge. A date column's min and max
would be just as "useful" as a numeric column's and are excluded, because a date is
routinely a birth date and a range of birth dates narrows a person.
"""

from __future__ import annotations

import math
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

import pandas as pd

from app import config
from app.services.glassbox import ColumnProfile
from app.services.screening import find_identifier_columns

__all__ = ["build_payload", "MAX_CATEGORY_LABELS", "LABEL_TRUNCATION", "REDACTED"]

#: Enough labels to show what a column means, few enough that a 20-category column is
#: not reproduced wholesale.
MAX_CATEGORY_LABELS = 5

#: A label longer than this is a sentence, not a category, and sentences are free text.
LABEL_TRUNCATION = 32

#: Stands in for a label when `LLM_SEND_CATEGORY_LABELS` is off. The prompt tells the
#: advisor what it means, so it does not treat it as a category that exists.
REDACTED = "<redacted>"

#: A categorical column with more distinct values than this has its labels withheld
#: whatever the setting: at that width the labels stop describing a category and start
#: enumerating the contents.
MAX_CARDINALITY_FOR_LABELS = 20


def _significant(value: Any, figures: int = 4) -> float | None:
    """Round to `figures` significant figures, or return None if it is not a number.

    Significant figures rather than decimal places because a column may hold 0.00031 or
    310000 and a fixed number of decimals destroys one or reveals the other precisely.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    if number == 0:
        return 0.0
    return round(number, -int(math.floor(math.log10(abs(number)))) + (figures - 1))


def _stem(filename: str) -> str:
    """The filename with no directory and no extension.

    Both path flavours are tried because the name is stored as the user's browser gave
    it, and a Windows browser gives a Windows path.
    """
    without_dirs = PureWindowsPath(PurePosixPath(filename).name).name
    return PurePosixPath(without_dirs).stem[:64]


def _labels(series: pd.Series) -> list[str]:
    """Up to five category labels, truncated. Only ever called for a column that has
    passed every gate in `build_payload`."""
    counts = series.value_counts(dropna=True)
    out: list[str] = []
    for value in counts.index[:MAX_CATEGORY_LABELS]:
        text = str(value).strip()
        if text:
            out.append(text[:LABEL_TRUNCATION])
    return out


def build_payload(
    frame: pd.DataFrame,
    profiles: dict[str, ColumnProfile],
    *,
    goal: str = "",
    filename: str = "",
    identifiers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Describe a dataset in metadata, for an advisor that will never see it.

    Args:
        frame: the data. Read for column statistics and, for low-cardinality
            categoricals only, for labels. No row of it is ever placed in the result.
        profiles: `glassbox.profile_frame` output — the inferred kinds.
        goal: what the user typed they want to predict, verbatim. Their own words, and
            the one piece of free text in the payload; they wrote it knowing it was a
            prompt.
        filename: the uploaded name. Only its stem is used.
        identifiers: `{column: reason}` from the identifier screen. Computed here if not
            supplied, because forgetting to pass it must not be the thing that leaks an
            account number.

    Returns:
        A JSON-serialisable dictionary, built field by field from the empty dictionary.
    """
    if identifiers is None:
        identifiers = find_identifier_columns(frame)

    send_labels = config.LLM_SEND_CATEGORY_LABELS
    columns: list[dict[str, Any]] = []

    for name, profile in profiles.items():
        column = str(name)
        entry: dict[str, Any] = {
            "name": column,
            "kind": profile.kind,
            "n_unique": int(profile.n_unique),
            "missing_rate": round(float(profile.missing_rate), 4),
        }

        # An identifier is named and nothing else is said about it. Its statistics are a
        # description of a key — "35,910 distinct values, none missing" — and its labels
        # are account numbers. The advisor is told it is an identifier so it does not
        # propose it as a target; that is all it needs.
        if column in identifiers:
            entry["identifier"] = True
            columns.append(entry)
            continue

        if profile.kind == "numeric" and column in frame.columns:
            series = pd.to_numeric(frame[column], errors="coerce").dropna()
            if not series.empty:
                entry["numeric"] = {
                    key: value
                    for key, value in (
                        ("min", _significant(series.min())),
                        ("max", _significant(series.max())),
                        ("mean", _significant(series.mean())),
                        ("std", _significant(series.std())),
                        ("skew", _significant(series.skew())),
                    )
                    if value is not None
                }

        # Labels, under every gate at once: the column must be categorical, narrow
        # enough that its labels describe a category rather than enumerate the file,
        # not an identifier (checked above), and the setting must allow it.
        if (
            profile.kind == "categorical"
            and profile.n_unique <= MAX_CARDINALITY_FOR_LABELS
            and column in frame.columns
        ):
            entry["examples"] = (
                _labels(frame[column]) if send_labels else [REDACTED]
            )

        columns.append(entry)

    payload: dict[str, Any] = {
        "dataset": {
            "n_rows": int(len(frame)),
            "n_columns": int(len(profiles)),
        },
        "columns": columns,
        "category_labels_included": bool(send_labels),
    }
    if filename:
        payload["dataset"]["name"] = _stem(filename)
    if goal and goal.strip():
        payload["goal"] = goal.strip()[:500]
    return payload
