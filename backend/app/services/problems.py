"""Stage 2 — what questions this file could answer, for a user who has not decided yet.

The problem this solves
-----------------------
Until now the product asked the user to type what they wanted to predict and then went
looking for a column that matched. That works for someone who already knows their data
and knows what a prediction problem is. It is the wrong first question for everybody
else: it asks them to supply the answer before they have been shown the options.

So this module reads the file and offers the questions it can actually answer — one per
column that could be a target — in the user's own vocabulary, with the reason each one
is on the list and the reason some of them are poor choices. Choosing is then
recognition rather than recall.

Measured first, worded second
-----------------------------
Everything that decides whether a problem is *possible* is measured here, from the
file: a column that is constant cannot be predicted, a free-text column is not a label,
a column that is 70% blank will not support a model. Those are the same rules the
planner applies, read from the same thresholds, so the list can never offer a problem
the planner would then refuse.

What is *not* decided here is how the question reads. "has_backlog" becomes "Predict
whether a student has a backlog" only if something knows that a backlog is a thing a
student has, and statistics do not know that. That is the one job handed to the
advisory layer, in ``advisor/problems.py``, which may reword and reorder this list but
may not add to it. With no API key the measured wording below is what the user sees: it
is plainer, and it is never wrong.

Why the ranking is not a recommendation
---------------------------------------
The list is ordered, because an unordered list of fourteen columns is not a choice
either. But the order is a readability device, not advice: it puts outcome-shaped
columns first because those are what people usually came for. Every candidate carries
its own reason and its own caveats, and the user picks. Nothing is preselected.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from app.config import (
    IMBALANCE_RATIO,
    MAX_MISSING_RATE,
    MAX_TARGET_CLASSES,
)
from app.services.glassbox import ColumnProfile
from app.services.screening import find_identifier_columns
from app.services.target import class_balance, describe_task

__all__ = ["Problem", "candidates", "as_payload", "TASK_KINDS"]


#: The task kinds a problem can have, in the vocabulary the rest of the app already
#: uses. ``task`` is what the planner needs; ``kind`` is the finer label the interface
#: shows, because "predict one of five departments" and "predict yes or no" are
#: different enough to the reader to be worth distinguishing.
TASK_KINDS = {
    "binary classification": ("classification", "binary_classification"),
    "multiclass classification": ("classification", "multiclass_classification"),
    "regression": ("regression", "regression"),
}


#: Fragments that make a column name look like an outcome rather than an input. Drawn
#: from the same vocabulary ``services/target.py`` matches a typed goal against, so a
#: column that would have been found by typing "churn" is also offered without typing.
_OUTCOME_FRAGMENTS: tuple[str, ...] = (
    "outcome", "result", "label", "target", "status", "class",
    "churn", "attrition", "left", "cancelled", "retained",
    "fail", "failed", "pass", "passed", "backlog", "arrear",
    "dropout", "drop_out", "dropped", "withdraw",
    "default", "delinquent", "repaid", "repay", "charge_off",
    "placed", "placement", "hired", "offer", "recruit",
    "survived", "survival", "alive", "died", "death",
    "approved", "accepted", "rejected", "granted", "denied",
    "won", "win", "lost", "converted", "subscribed", "response",
    "price", "cost", "salary", "wage", "income", "revenue", "amount",
    "score", "grade", "rating", "satisfaction", "sales", "demand",
    "risk", "fraud", "spam", "diagnosis", "disease", "readmit",
)


@dataclass
class Problem:
    """One question this dataset could be asked, and everything known about asking it.

    ``provenance`` says where the *wording* came from, never where the possibility came
    from: a problem is only ever on this list because the file supports it.
    """

    #: Stable for a given column name, across processes and restarts. Built from a
    #: digest rather than ``hash()``, whose string hashing is randomised per process:
    #: an id that changed between two requests would be useless for exactly the thing
    #: an id is for.
    id: str
    target: str
    #: ``classification`` | ``regression`` — what the planner is given.
    task: str
    #: ``binary_classification`` | ``multiclass_classification`` | ``regression``.
    kind: str
    #: One line, in the second person, naming the user's own column.
    title: str
    #: Why this column can be a target at all, in the user's vocabulary.
    reason: str
    #: What knowing the answer would be good for. Only the advisory layer can say this
    #: — it needs to know what the data is about — so it is empty on the measured path
    #: rather than filled with a sentence that would be a guess.
    usefulness: str = ""
    #: Things that are true and unwelcome: heavy imbalance, many classes, blanks.
    caveats: list[str] = field(default_factory=list)
    #: 0..1. How well this column fits the shape of a thing people predict. Not a
    #: promise about model quality, and labelled as such wherever it is shown.
    fit: float = 0.0
    n_unique: int = 0
    missing_rate: float = 0.0
    #: Present for a classification target: the class list and the imbalance ratio.
    balance: dict[str, Any] | None = None
    #: ``measured`` until the advisory layer rewords it, then ``advisor``.
    provenance: str = "measured"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _problem_id(column: str) -> str:
    """A short, stable handle for one column's problem."""
    return "p_" + hashlib.sha1(column.encode("utf-8")).hexdigest()[:12]


def _looks_like_an_outcome(name: str) -> bool:
    lowered = str(name).lower()
    return any(fragment in lowered for fragment in _OUTCOME_FRAGMENTS)


def _humanise(name: str) -> str:
    """``has_backlog`` -> ``has backlog``. Not clever, and deliberately not."""
    return str(name).replace("_", " ").replace("-", " ").strip()


#: Pairs that mean "true or false" once ingestion has normalised them. A boolean
#: target reads badly as "which of False or True each row is", and these are common
#: enough in a spreadsheet to be worth the special case.
_BOOLEAN_PAIRS: tuple[frozenset[str], ...] = (
    frozenset({"true", "false"}),
    frozenset({"yes", "no"}),
    frozenset({"y", "n"}),
    frozenset({"1", "0"}),
    frozenset({"t", "f"}),
)


def _is_boolean_pair(balance: dict[str, Any] | None) -> bool:
    if not balance or len(balance.get("classes") or []) != 2:
        return False
    values = frozenset(str(entry["value"]).strip().lower() for entry in balance["classes"])
    return values in _BOOLEAN_PAIRS


def _title(name: str, kind: str, balance: dict[str, Any] | None) -> str:
    """A question a non-coder recognises, built only from what was measured.

    No attempt is made to read meaning into the column name — that is the advisory
    layer's job, and guessing it here with string rules produces sentences that are
    confidently wrong. "Predict whether each row is Yes or No in has_backlog" is plain
    and survives any column name; "Predict whether the student has a backlog" is nicer
    and requires knowing there is a student.
    """
    readable = _humanise(name)
    if kind == "regression":
        return f"Predict the value of {readable} for each row"
    if kind == "binary_classification" and balance and balance.get("classes"):
        if _is_boolean_pair(balance):
            return f"Predict whether {readable} is true for each row"
        values = [str(entry["value"]) for entry in balance["classes"][:2]]
        if len(values) == 2:
            return f"Predict which of {values[0]} or {values[1]} each row is, in {readable}"
    if kind == "multiclass_classification" and balance:
        return f"Predict which of the {balance.get('n_classes', 0)} values of {readable} each row is"
    return f"Predict {readable} for each row"


def _reason(profile: ColumnProfile, kind: str, balance: dict[str, Any] | None) -> str:
    rows = f"{profile.n_unique:,} distinct value" + ("" if profile.n_unique == 1 else "s")
    if kind == "regression":
        return (
            f"{profile.name} holds numbers that vary continuously — {rows} — so a model "
            "can learn to estimate it."
        )
    classes = (balance or {}).get("n_classes", profile.n_unique)
    if kind == "binary_classification":
        return (
            f"{profile.name} takes exactly two values, so every row falls into one of "
            "them and a model can learn which."
        )
    return (
        f"{profile.name} takes {classes} different values, few enough that a model can "
        "learn to tell them apart."
    )


def _caveats(profile: ColumnProfile, kind: str, balance: dict[str, Any] | None) -> list[str]:
    """Everything true and unwelcome about predicting this column.

    Stated here rather than discovered after training, because "your positives are 4% of
    the file" is the kind of thing that turns a 96% accuracy from good news into no news,
    and the moment to say it is before the user chooses.
    """
    out: list[str] = []

    if profile.missing_rate > 0:
        blank = f"{profile.missing_rate * 100:.1f}".rstrip("0").rstrip(".")
        out.append(
            f"{blank}% of rows have no value here. Those rows cannot be learned from "
            "and are left out."
        )

    if balance and balance.get("imbalanced"):
        out.append(
            f"The classes are lopsided at {balance['ratio']} : 1, so a model that always "
            "guesses the common one would look accurate while being useless. The "
            "leaderboard scores on a macro average, which does not reward that."
        )

    if kind == "multiclass_classification":
        classes = int((balance or {}).get("n_classes", profile.n_unique))
        if classes > 10:
            out.append(
                f"{classes} values is a lot to tell apart, so expect lower scores than a "
                "yes-or-no question on the same data."
            )

    return out


def _fit(profile: ColumnProfile, kind: str, balance: dict[str, Any] | None) -> float:
    """How well this column fits the shape of a thing people predict.

    Deliberately crude and deliberately not a quality estimate. It orders the list; it
    is never shown as a percentage, and the interface says "why this is on the list"
    rather than "how good this will be". A score that looked like an accuracy would be
    read as one.
    """
    score = 0.35
    if _looks_like_an_outcome(profile.name):
        score += 0.35
    if kind == "binary_classification":
        score += 0.15
    elif kind == "regression":
        score += 0.10
    # Blanks in the target cost rows, linearly.
    score -= min(profile.missing_rate, 0.5)
    if balance and balance.get("imbalanced"):
        score -= 0.10
    if kind == "multiclass_classification":
        classes = int((balance or {}).get("n_classes", profile.n_unique))
        score -= min(0.20, 0.01 * max(classes - 5, 0))
    return round(max(0.0, min(1.0, score)), 3)


def candidates(
    frame: pd.DataFrame,
    profiles: dict[str, ColumnProfile],
    limit: int = 8,
) -> tuple[list[Problem], dict[str, str]]:
    """Every question this file can answer, best-fitting first, and why the rest cannot.

    Args:
        frame: the ingested data.
        profiles: ``glassbox.profile_frame`` output — the same kinds the planner routes
            on, so this list and the planner can never disagree about a column.
        limit: how many to return. The remainder are still counted in the rejections,
            so nothing disappears without a reason.

    Returns:
        ``(problems, rejected)`` where ``rejected`` maps a column to the one-line reason
        it cannot be a target. The second half matters as much as the first: a user
        looking for a column that is not on the list needs to be told why, not left to
        conclude the tool did not see it.
    """
    identifiers = find_identifier_columns(frame)
    problems: list[Problem] = []
    rejected: dict[str, str] = {}

    for name, profile in profiles.items():
        column = str(name)

        if column in identifiers:
            # The screener's own sentence, with ours appended only once it has been
            # properly terminated — the two were running together into one long clause.
            said = identifiers[column].strip()
            if said and said[-1] not in ".!?":
                said += "."
            rejected[column] = (
                f"{said} A key identifies a row; it is not something a row can be "
                "asked about."
            )
            continue
        if profile.kind == "constant":
            rejected[column] = (
                "Every row holds the same value, so there is nothing to tell apart."
            )
            continue
        if profile.kind == "text":
            rejected[column] = (
                f"{profile.n_unique:,} distinct values across the file — this reads as "
                "free text or a reference, not a label."
            )
            continue
        if profile.kind == "datetime":
            rejected[column] = (
                "A timestamp is useful for predicting something else, but predicting "
                "the timestamp itself is a forecasting problem this tool does not do."
            )
            continue
        if profile.missing_rate > MAX_MISSING_RATE:
            rejected[column] = (
                f"{profile.missing_rate * 100:.0f}% of rows have no value here, so most "
                "of the file could not be learned from."
            )
            continue
        if column not in frame.columns:
            continue

        series = frame[column]
        described = describe_task(series)
        mapped = TASK_KINDS.get(described)
        if mapped is None:
            rejected[column] = f"Could not tell what kind of prediction {column} would be."
            continue
        task, kind = mapped

        # A categorical column with more classes than the planner will accept as a
        # target. `describe_task` already calls this classification; the planner would
        # refuse it, so offering it would be offering a dead end.
        if task == "classification" and int(series.nunique(dropna=True)) > MAX_TARGET_CLASSES:
            rejected[column] = (
                f"{int(series.nunique(dropna=True)):,} different values is too many to "
                f"learn as separate categories — the limit is {MAX_TARGET_CLASSES}."
            )
            continue

        balance = class_balance(series) if task == "classification" else None
        problems.append(
            Problem(
                id=_problem_id(column),
                target=column,
                task=task,
                kind=kind,
                title=_title(column, kind, balance),
                reason=_reason(profile, kind, balance),
                caveats=_caveats(profile, kind, balance),
                fit=_fit(profile, kind, balance),
                n_unique=int(profile.n_unique),
                missing_rate=round(float(profile.missing_rate), 4),
                balance=balance,
            )
        )

    # Ties broken by column order, which is the file's own order and therefore the one
    # the user recognises. `sorted` is stable, so this needs no second key.
    problems.sort(key=lambda p: p.fit, reverse=True)
    return problems[: max(limit, 1)], rejected


def as_payload(
    problems: list[Problem],
    rejected: dict[str, str],
    *,
    advisor: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The whole answer, as the API serves it."""
    return {
        "problems": [problem.to_dict() for problem in problems],
        "not_predictable": [
            {"column": column, "reason": reason} for column, reason in rejected.items()
        ],
        "imbalance_threshold": IMBALANCE_RATIO,
        "max_classes": MAX_TARGET_CLASSES,
        "advisor": advisor,
    }
