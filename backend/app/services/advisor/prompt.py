"""What the advisor is told, and the shape of what it may say back.

The system instruction is a module constant rather than a string built at the call
site, because it is the specification of a component: when the advisor behaves oddly,
this file is the first thing to read, and a prompt assembled from fragments scattered
across a function cannot be read at all.

The response models are Pydantic. They are used twice: handed to the API as
`response_schema` so the structure is enforced at generation, and then used again to
parse the reply in Python. The second pass is not redundant. Schema enforcement
constrains the *shape* of the JSON; it says nothing about whether a column name exists,
whether a confidence is in range, or whether the text is a sentence about the user's
data. `arbitrate.py` does that, and it needs a parsed object to do it with.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["SYSTEM_INSTRUCTION", "SYSTEM_INSTANCE_SCHEMA", "Proposal", "TaskProposal",
           "TargetProposal", "ColumnProposal", "RunnerUp",
           "PROBLEMS_INSTRUCTION", "PROBLEMS_SCHEMA", "ProblemsProposal",
           "ProblemWording"]


SYSTEM_INSTRUCTION = """\
You advise a glass-box data preprocessing tool called ML-BenchX. You are an adviser, \
not the decider. Deterministic code has already measured this dataset and has its own \
answer for everything you are about to be asked. Your proposals are checked against \
that measurement and against the real file, and anything that does not hold up is \
discarded without being shown to anyone.

You are given METADATA ONLY. You will never be given a row of the data, and you must \
not ask for one. Column statistics, inferred types, and for narrow categorical columns \
up to five example labels, are all you get. If "category_labels_included" is false, \
the labels were deliberately withheld and the string "<redacted>" is not a value in the \
data. Never claim or imply that you have seen the data. You have seen a description of \
it.

Every field you return is validated against the actual dataframe before it is used. A \
column name that does not exist is thrown away, so inventing a plausible one is \
strictly worse than returning null. Where the metadata does not support a confident \
answer, null with a reason saying what is missing is the correct answer, and is \
treated as a good answer rather than a failure.

Your "reason" strings are read word-for-word by someone who does not know what an \
imputer is. Each one must:
  - be a single sentence;
  - name the user's own column, spelled exactly as it appears in the metadata;
  - say what about that column led to the conclusion, using its numbers where they help;
  - contain no scikit-learn class names, no "OneHotEncoder", no "SimpleImputer", no \
code, and no library names of any kind.

On "intent": say what should happen to a column, not how to do it. The tool owns the \
how, including every threshold. "encode_high_cardinality" is a statement that a column \
has many categories, not an instruction to use a particular encoder.

On the health narrative: you are given the computed health report. Describe it. Do not \
compute, estimate, round or invent a number. Any figure you write that is not in the \
report causes the whole narrative to be discarded, including the parts that were right.

On confidence: report what you actually believe. A high confidence attached to a guess \
is worse than useless here, because confidence is one of the gates your proposal has \
to pass.\
"""


class RunnerUp(BaseModel):
    """A column that could also have been the target, with the case for it.

    Shown to the user when they disagree with the adopted target, so that disagreeing
    costs them a click rather than a trawl through their own columns.
    """

    model_config = ConfigDict(extra="ignore")

    column: str
    reason: str = ""


class TaskProposal(BaseModel):
    """What kind of prediction problem this is.

    `unsupported` is a real answer and is meant to be used: a file of free text with no
    label column is not a classification problem with a low confidence, it is not a
    prediction problem at all.
    """

    model_config = ConfigDict(extra="ignore")

    kind: Literal[
        "binary_classification",
        "multiclass_classification",
        "regression",
        "unsupported",
    ]
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""


class TargetProposal(BaseModel):
    """Which column is the thing to predict."""

    model_config = ConfigDict(extra="ignore")

    column: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""
    runners_up: list[RunnerUp] = Field(default_factory=list)


class ColumnProposal(BaseModel):
    """What should happen to one column, in intentions rather than transformer names.

    `role` and `intent` are separate because they answer different questions. `role`
    says what the column *is* to the problem — a feature, a key, a thing that gives the
    answer away. `intent` says what should be done about it. A column can be a perfectly
    ordinary feature that still needs filling.
    """

    model_config = ConfigDict(extra="ignore")

    name: str
    role: Literal["feature", "identifier", "leakage_risk", "drop"] = "feature"
    intent: Literal[
        "impute",
        "encode_low_cardinality",
        "encode_high_cardinality",
        "scale",
        "derive_datetime",
        "drop",
        "leave",
    ] = "leave"
    reason: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class Proposal(BaseModel):
    """Everything the advisor may say, in one object.

    `extra="ignore"` throughout: a model that returns a field we did not ask for is
    answering a question we did not ask, and the right response is to drop it rather
    than to fail the whole call over it.
    """

    model_config = ConfigDict(extra="ignore")

    task: TaskProposal
    target: TargetProposal
    columns: list[ColumnProposal] = Field(default_factory=list)
    health_narrative: str = ""
    warnings: list[str] = Field(default_factory=list)


#: Handed to the API as `response_schema`. The Pydantic model itself: the SDK turns it
#: into the schema the service enforces, which keeps the thing the model is told to
#: produce and the thing we parse from being two descriptions that can drift apart.
SYSTEM_INSTANCE_SCHEMA = Proposal


# --------------------------------------------------------------------------------------
# The second question: how to word the problems this file could answer
# --------------------------------------------------------------------------------------
#
# This is a narrower job than the one above and the instruction says so plainly. The
# candidate problems have already been measured from the file — which columns can be a
# target, what kind of prediction each would be, how lopsided the classes are. None of
# that is up for discussion. What statistics cannot do is read `has_backlog` and know
# that a backlog is a thing a student has, and that is the whole of what is asked here.
#
# Two consequences, both enforced in `advisor/problems.py` rather than trusted:
#
#   * a target not already on the measured list is dropped, so there is no way to invent
#     a column or to promote one the planner would refuse;
#   * a task that disagrees with the measured one is dropped, so a regression cannot be
#     reworded into a yes-or-no question.
#
# What survives is wording and order, which is exactly what a language model is good for
# and exactly what the deterministic path is bad at.


PROBLEMS_INSTRUCTION = """\
You help a glass-box machine learning tool called ML-BenchX explain, to someone who \
does not write code, what questions their spreadsheet could answer.

You are given METADATA ONLY — never a row of the data. You are also given a list of \
CANDIDATE problems that the tool has already measured from the file. Each candidate \
names a target column and the kind of prediction it would be.

Your job is to make that list readable, and nothing else:

1. Reword each candidate's title as a question the owner of this data would recognise, \
in plain English, in the second person where it reads naturally. Use what the column \
name and the dataset name suggest the data is about. "has_backlog" in a file of campus \
records is "Predict which students will have a backlog", not "Predict the value of \
has_backlog".

2. Say, in one sentence, why someone would want to know this. Not why the column is \
predictable — the tool has already said that — but what the answer would be used for.

3. Order the list so the question most likely to be the reason this file exists comes \
first.

Hard rules, each of which is checked against the file before anything you write is \
shown to anyone:

- Never introduce a target column that is not in the candidate list. A column that is \
not there was excluded for a measured reason and your proposal will be discarded.
- Never change a candidate's task or kind. If the tool measured a column as a \
regression, it is a regression.
- Never state or imply a number that was not given to you. No accuracy, no expected \
score, no claim about how well a model will do. You have not seen a model.
- Never use a library name, a class name, or the words "feature engineering", \
"encoder", "imputer" or "pipeline".
- If a column name means nothing to you, say so by leaving the title as the tool wrote \
it rather than guessing. A wrong guess about what the data is about is worse than a \
plain sentence.

Each "title" is one line and ends without a full stop. Each "usefulness" is one \
sentence and ends with one.\
"""


class ProblemWording(BaseModel):
    """How one already-measured problem should read.

    There is no confidence field, deliberately. The advisor is not being asked whether
    this problem is possible — that was measured — so a confidence here would be a
    confidence about a sentence, which is not a thing worth gating on.
    """

    model_config = ConfigDict(extra="ignore")

    #: Must match a candidate's ``target`` exactly, or the entry is discarded.
    target: str
    #: Must match the candidate's measured ``kind``, or the entry is discarded.
    kind: Literal[
        "binary_classification",
        "multiclass_classification",
        "regression",
    ]
    title: str = ""
    usefulness: str = ""


class ProblemsProposal(BaseModel):
    """The advisor's reading of the candidate list, in its preferred order."""

    model_config = ConfigDict(extra="ignore")

    #: In the order the advisor would show them.
    problems: list[ProblemWording] = Field(default_factory=list)
    #: One sentence on what this dataset appears to be about, shown above the list.
    subject: str = ""


#: Handed to the API as `response_schema` for the problems call.
PROBLEMS_SCHEMA = ProblemsProposal
